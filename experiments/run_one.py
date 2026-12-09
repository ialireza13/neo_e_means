"""Run one (method, dataset, seed) configuration and print a JSON result line.

Each run is its own process so torch (MPS) and faiss never share a process
(both bundle libomp on macOS). Datasets are generated once and cached.

Usage: run_one.py '<json config>'
config keys: method, n, d, k, alpha, beta, seed, T (epochs), data_seed, iters
methods: kmeans | emeans (+ post-hoc NEO assignment), neokm, neoem, neoem-thr,
         neoem-numpy (no faiss), neoem-{cuda,mps}, neoem-thr-{cuda,mps}, neoem-cuda-fp32
"""
import json
import os
import sys
import time

cfg = json.loads(sys.argv[1])
_m = cfg["method"]
DEV = "mps" if _m.endswith("-mps") else "cuda" if "-cuda" in _m else None
TORCH = DEV is not None
if TORCH and sys.platform == "darwin":  # faiss + torch libomp clash on macOS only
    os.environ["NEO_EMEANS_NO_FAISS"] = "1"
if _m.endswith("-numpy"):  # minimal install: pure NumPy/BLAS kernels, no faiss
    os.environ["NEO_EMEANS_NO_FAISS"] = "1"

import numpy as np  # noqa: E402

from neo_e_means import (NeoEmeans, average_f1, neo_assign, outlier_scores,  # noqa: E402
                        overlap_stats)
from neo_e_means._recipe import resolve_recipe  # noqa: E402

CACHE = os.path.join(os.path.dirname(__file__), "..", "data_cache")


def dataset_path(c):
    return os.path.join(CACHE, "blobs_n%d_d%d_k%d_a%g_b%g_s%d_nn%s_cs%s.npz" % (
        c["n"], c["d"], c["k"], c["alpha"], c["beta"], c.get("data_seed", 0),
        c.get("nn_dist"), c.get("center_scale")))


def load(c):
    import scipy.sparse as sp
    z = np.load(dataset_path(c))
    U = sp.csr_matrix((z["U_data"], z["U_indices"], z["U_indptr"]), shape=(c["n"], c["k"]))
    return z["X"], U, z["iso"], z["Xt"], z["isot"], z["centers"]


def meth_has(c, tag):
    return tag in c["method"]


def main():
    c = cfg
    X, Ut, iso, Xt, isot, centers = load(c)
    n, d, k, a, b, seed = len(X), c["d"], c["k"], c["alpha"], c["beta"], c["seed"]
    T = c.get("T", 3)
    init = X[np.random.RandomState(seed).permutation(n)[:k]]
    B, a0 = resolve_recipe(n, k, d, T)
    from neo_e_means._assign import faiss as _faiss
    ev = (dict(backend="faiss") if _faiss is not None else
          dict(backend="numpy") if not TORCH else dict(backend="torch", device=DEV))
    own_U = None
    prec = "fp32" if meth_has(c, "-fp32") else None
    if c.get("threads"):  # CPU thread-scaling runs
        import faiss as _f
        _f.omp_set_num_threads(int(c["threads"]))
    if TORCH and c["method"].startswith("neoem"):  # untimed warm-up: kernels compile on first use
        from neo_e_means.torch_backend import NeoEmeansTorch
        NeoEmeansTorch(d, k, a, b, nepochs=1, seed=seed, device=DEV,
                       precision=prec).train(X[:min(n, max(50000, 4 * k))])
    t0 = time.perf_counter()
    meth = c["method"]
    extra = {}
    if meth == "truth":  # the generating centers, for reference
        C = centers
    elif meth == "kmeans":
        import faiss
        km = faiss.Kmeans(d, k, niter=c.get("iters", 25), seed=seed, max_points_per_centroid=10 ** 9)
        km.train(X, init_centroids=init)
        C = km.centroids
    elif meth == "emeans-cuda":  # e-means GPU baseline (faiss contrib, Triton kernels)
        import torch
        from faiss.contrib.e_means import Emeans
        xg = torch.from_numpy(X).cuda()
        Emeans(d, k, nepochs=1, seed=seed).train(xg[:min(n, max(50000, 4 * k))])  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        em = Emeans(d, k, nepochs=T, seed=seed, batch_size=B, alpha0=a0)
        C, _ = em.train(xg, init_centroids=torch.from_numpy(init).cuda())
        C = C.float().cpu().numpy()
        extra["backend"] = em.recipe.get("assignment_backend")
    elif meth == "emeans":
        from faiss.contrib.e_means import NumpyEmeans
        em = NumpyEmeans(d, k, nepochs=T, seed=seed, batch_size=B, alpha0=a0)
        C, _ = em.train(X, init_centroids=init)
    elif meth == "neokm":
        from neo_e_means import neo_kmeans
        C, own_U, hist = neo_kmeans(X, k, a, b, init_centroids=init, max_iter=c.get("iters", 25))
        extra["iters_run"] = len(hist)
    elif meth.startswith("neoem"):
        mode = "threshold" if "-thr" in meth else "batch"
        kw = dict(nepochs=T, seed=seed, assign_mode=mode, batch_size=c.get("batch_size"),
                  alpha0=c.get("alpha0"), finalize=c.get("finalize", True))
        if TORCH:
            from neo_e_means.torch_backend import NeoEmeansTorch
            em = NeoEmeansTorch(d, k, a, b, device=DEV, precision=prec, **kw)
        else:
            em = NeoEmeans(d, k, a, b, **kw)
        C, own_U = em.train(X, init_centroids=init)
        if n <= 10 ** 6:  # best of 2 timed runs for small problems (same result)
            t1 = time.perf_counter()
            em2 = (NeoEmeansTorch(d, k, a, b, device=DEV, precision=prec, **kw) if TORCH
                   else NeoEmeans(d, k, a, b, **kw))
            em2.train(X, init_centroids=init)
            extra["time_rep"] = time.perf_counter() - t1
        extra.update(batch=em.recipe["batch_size"], splits=em.n_splits, m=em.m_used,
                     moving=[dict(assign=h["assignments"], obj=h["obj"]) for h in em.history])
        if b > 0 and "outliers" in em.history[-1]:
            extra["moving_out"] = em.history[-1]["outliers"] / (b * n)
        if c.get("finalize", True):
            extra["widened"] = em.final_info["widened_rows"]
    else:
        raise ValueError(meth)
    if own_U is None:  # baselines: post-hoc NEO assignment, timed as part of the method
        own_U = neo_assign(X, C, a, b, **ev)
    t_train = time.perf_counter() - t0
    if "time_rep" in extra:
        t_train = min(t_train - extra["time_rep"], extra["time_rep"])
    U_eval, info = neo_assign(X, C, a, b, return_info=True, **ev)
    Ut_eval, info_t = neo_assign(Xt, C, a, b, return_info=True, **ev)
    out = dict(cfg=c, time=t_train,
               train_obj=info["objective"] / n, test_obj=info_t["objective"] / len(Xt),
               f1=average_f1(own_U, Ut), f1_exact=average_f1(U_eval, Ut),
               outlier=outlier_scores(own_U, iso)["f1"],
               outlier_test=outlier_scores(Ut_eval, isot)["f1"],
               overlap=overlap_stats(own_U), **extra)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
