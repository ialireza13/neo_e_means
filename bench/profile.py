"""Time and peak memory against n, and CPU thread scaling; one JSON line per run.

Every run is a fresh subprocess, so peak memory (CPU: max RSS of that process; CUDA:
torch.cuda.max_memory_allocated) is not polluted by earlier runs. The data are generated once
per (n, d, seed) by another subprocess and cached as .npy (--cache), so the peak RSS covers
loading the data and fitting only. Data: make_neo_blobs
(Gaussian clusters, nearest centers 4 sigma apart, planted outliers), alpha=0.1, beta=0.01.

Methods
  neo-cpu      NeoEmeans, T=3 epochs (NumPy backend)
  neo-cuda     NeoEmeansTorch on CUDA, T=3, TF32; one untimed warm-up run on the same shape
               (Triton compiles once per shape)
  emeans-neo   NeoEmeans with alpha=beta=0 (e-means) + one exact NEO assignment
  neokm        full-batch NEO-K-Means, 25 iterations from the same random rows

Usage
  python bench/profile.py scaling --out scaling.jsonl [--n 1e5,1e6,1e7] [--d 32]
         [--methods neo-cpu,neo-cuda,emeans-neo,neokm] [--threads 32] [--timeout 1800]
  python bench/profile.py threads --out threads.jsonl [--n 1e6] [--threads 1,2,4,8,16,32,64]
k grows with n as in RESULTS.md: k = 64 at 1e5, 256 at 1e6, 1024 at 1e7 (k = 2^(2 log10 n - 4)).
"""
import argparse
import json
import os
import subprocess
import sys
import time


def k_for(n):
    import math
    return int(round(2 ** (2 * math.log10(n) - 4)))


def data_path(cache, n, d, seed):
    return os.path.join(cache, "blobs_n%d_d%d_s%d" % (n, d, seed))


def generate(a):
    import numpy as np
    import scipy.sparse as sp

    from neo_e_means import make_neo_blobs
    X, Ut, _, _ = make_neo_blobs(a.n, a.d, k_for(a.n), alpha=0.1, beta=0.01, nn_dist=4.0,
                                 seed=a.seed)
    base = data_path(a.cache, a.n, a.d, a.seed)
    os.makedirs(a.cache, exist_ok=True)
    np.save(base + "_X.npy", X)
    sp.save_npz(base + "_U.npz", sp.csr_matrix(Ut))


def worker(a):
    import resource

    import numpy as np
    import scipy.sparse as sp
    if a.method == "neo-cuda":
        os.environ["NEO_EMEANS_NO_FAISS"] = "1"
    from neo_e_means import (NeoEmeans, average_f1, cluster_means, neo_assign, neo_kmeans,
                             neo_objective)
    n, d, k, al, be = a.n, a.d, k_for(a.n), 0.1, 0.01
    base = data_path(a.cache, n, d, a.seed)
    X = np.load(base + "_X.npy")
    Ut = sp.load_npz(base + "_U.npz")
    data_bytes = X.nbytes
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    init = X[np.random.RandomState(a.seed).permutation(n)[:k]].copy()
    gpu_peak = None
    if a.method == "neo-cpu":
        t = time.perf_counter()
        C, U = NeoEmeans(d, k, al, be, nepochs=3, seed=a.seed).train(X, init_centroids=init)
        el = time.perf_counter() - t
    elif a.method == "emeans-neo":
        t = time.perf_counter()
        C, _ = NeoEmeans(d, k, 0.0, 0.0, nepochs=3, seed=a.seed).train(X, init_centroids=init)
        U = neo_assign(X, C, al, be)
        el = time.perf_counter() - t
    elif a.method == "neokm":
        t = time.perf_counter()
        C, U, _ = neo_kmeans(X, k, al, be, init_centroids=init, max_iter=25)
        el = time.perf_counter() - t
    elif a.method == "neo-cuda":
        import torch

        from neo_e_means.torch_backend import NeoEmeansTorch
        NeoEmeansTorch(d, k, al, be, nepochs=3, seed=a.seed + 1, device="cuda").train(X, init)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        C, U = NeoEmeansTorch(d, k, al, be, nepochs=3, seed=a.seed, device="cuda").train(
            X, init_centroids=init)
        torch.cuda.synchronize()
        el = time.perf_counter() - t
        gpu_peak = torch.cuda.max_memory_allocated()
    else:
        raise SystemExit("unknown method " + a.method)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    C, _ = cluster_means(X, U, previous=np.asarray(C, np.float32))
    print(json.dumps(dict(
        method=a.method, n=n, d=d, k=k, alpha=al, beta=be, seed=a.seed,
        threads=int(os.environ.get("OMP_NUM_THREADS", "0")), seconds=round(el, 4),
        peak_rss_gb=round(rss * scale / 1e9, 3), rss_before_fit_gb=round(rss0 * scale / 1e9, 3),
        data_gb=round(data_bytes / 1e9, 3),
        gpu_peak_gb=None if gpu_peak is None else round(gpu_peak / 1e9, 3),
        objective_per_row=neo_objective(X, C, U) / n, f1=average_f1(U, Ut))), flush=True)


def run(method, n, d, threads, seed, timeout, out, cache):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads))
    base = [sys.executable, os.path.abspath(__file__)]
    args = ["--n", str(n), "--d", str(d), "--seed", str(seed), "--cache", cache]
    if not os.path.exists(data_path(cache, n, d, seed) + "_U.npz"):
        subprocess.run(base + ["generate"] + args, env=env, check=True)
    cmd = base + ["worker", "--method", method] + args
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("{")), None)
        rec = json.loads(line) if line else dict(method=method, n=n, d=d, threads=threads,
                                                   error=p.stderr[-2000:])
    except subprocess.TimeoutExpired:
        rec = dict(method=method, n=n, d=d, k=k_for(n), threads=threads, seed=seed,
                   error="timeout after %ds" % timeout)
    print(json.dumps(rec), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scaling", "threads", "worker", "generate"])
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache",
                                                    "neo_e_means_bench"))
    ap.add_argument("--out", default="profile.jsonl")
    ap.add_argument("--n", default=None)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--methods", default="neo-cpu,neo-cuda,emeans-neo,neokm")
    ap.add_argument("--method")
    ap.add_argument("--threads", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    if a.mode in ("worker", "generate"):
        a.n = int(float(a.n))
        return worker(a) if a.mode == "worker" else generate(a)
    if a.mode == "scaling":
        ns = [int(float(v)) for v in (a.n or "1e5,1e6,1e7").split(",")]
        th = int(a.threads or 32)
        for n in ns:
            for meth in a.methods.split(","):
                for s in range(a.seeds):
                    run(meth, n, a.d, th, s, a.timeout, a.out, a.cache)
    else:
        n = int(float(a.n or "1e6"))
        for th in [int(v) for v in (a.threads or "1,2,4,8,16,32,64").split(",")]:
            run("neo-cpu", n, a.d, th, 0, a.timeout, a.out, a.cache)


if __name__ == "__main__":
    main()
