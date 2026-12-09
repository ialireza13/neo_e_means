"""Real multi-label data from the NEO-K-Means paper (Table 1/2): yeast, music
(emotions), scene, loaded from their OpenML copies of the Mulan files.

Protocol (Section 5.2): every label is a ground-truth cluster; all methods start
from the same k-means centroids; each method runs 5 times and the run with the
best objective is scored by average F1. The paper does not state the delta
used in its alpha/beta heuristics for each dataset, so two settings are
reported:

* "heuristic": alpha from the normalized-distance strategy (Section 2.5.2,
  strategy 2), beta from the mean + 6 std rule (Section 2.5.1);
* "oracle": alpha = (#labels - n)/n and beta = fraction of unlabeled rows,
  read from the ground truth (upper bound on what parameter selection can give).

Features are min-max scaled (see ``load``).

Besides the paper's best-of-5, the mean and std of F1 over 20 seeds are
reported, which is less sensitive to a lucky run.
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neo_e_means import (NeoEmeans, average_f1, estimate_alpha_beta, labels_to_csr,  # noqa: E402
                        neo_kmeans, neo_objective)

DATASETS = {"yeast": 40597, "music (emotions)": 40589, "scene": 40595}
PAPER_F1 = {  # Table 2: moc, fuzzy, esp, isp, okm, rokm, NEO
    "yeast": dict(moc=None, fuzzy=0.308, esp=0.289, isp=0.203, okm=0.311, rokm=0.203, NEO=0.366),
    "music (emotions)": dict(moc=0.534, fuzzy=0.533, esp=0.527, isp=0.508, okm=0.527, rokm=0.454,
                             NEO=0.550),
    "scene": dict(moc=0.467, fuzzy=0.431, esp=0.572, isp=0.586, okm=0.571, rokm=0.593, NEO=0.626),
}


def load(name):
    b = fetch_openml(data_id=DATASETS[name], as_frame=False, parser="liac-arff",
                     data_home=os.path.join(ROOT, "data_cache", "openml"))
    X = np.asarray(b.data, dtype=np.float32)
    # min-max scaling per feature: the music features span very different
    # ranges (e.g. -99..237) and the paper's F1 values are only reached on
    # scaled features; yeast and scene are already in a comparable range.
    X = ((X - X.min(0)) / np.maximum(X.max(0) - X.min(0), 1e-9)).astype(np.float32)
    Y = np.asarray(b.target) == "TRUE"
    return X, sp.csr_matrix(Y)


def main(n_seeds=20, best_of=5):
    rows = []
    for name in DATASETS:
        X, Ut = load(name)
        n, d = X.shape
        k = Ut.shape[1]
        deg = np.asarray(Ut.sum(1)).ravel()
        oracle = ((deg.sum() - n) / n, float((deg == 0).mean()))
        km0 = KMeans(k, n_init=10, random_state=0).fit(X)
        a_h, _ = estimate_alpha_beta(X, km0.cluster_centers_, None, 6)
        _, b_h = estimate_alpha_beta(X, km0.cluster_centers_, 1.0, 6)
        print("%s: n=%d d=%d k=%d  avg |C|=%.1f  oracle alpha=%.3f beta=%.4f  heuristic alpha=%.3f "
              "beta=%.4f" % (name, n, d, k, deg.sum() / k, *oracle, a_h, b_h), flush=True)
        runs = {}
        for s in range(n_seeds):
            km = KMeans(k, n_init=1, random_state=s).fit(X)
            init, lab = km.cluster_centers_.astype(np.float32), km.labels_
            runs.setdefault("k-means", []).append((km.inertia_, labels_to_csr(lab, k), 0.0))
            from faiss.contrib.e_means import NumpyEmeans
            em = NumpyEmeans(d, k, nepochs=5, seed=s)
            C, el = em.train(X, init_centroids=init)
            runs.setdefault("e-means", []).append(
                (float(((X - C[el]) ** 2).sum()), labels_to_csr(el, k), 0.0))
            for tag, (a, b) in (("heuristic", (a_h, b_h)), ("oracle", oracle)):
                t = time.perf_counter()
                C, U, h = neo_kmeans(X, k, a, b, init_labels=lab)
                runs.setdefault("NEO-K-Means [%s]" % tag, []).append(
                    (h[-1], U, time.perf_counter() - t))
                for mode in ("batch", "threshold"):
                    t = time.perf_counter()
                    ne = NeoEmeans(d, k, a, b, nepochs=5, seed=s, assign_mode=mode)
                    C, U = ne.train(X, init_centroids=init)
                    runs.setdefault("NEO-e-means %s [%s]" % (mode, tag), []).append(
                        (neo_objective(X, C, U), U, time.perf_counter() - t))
        for meth, rs in runs.items():
            f1s = [average_f1(U, Ut) for _, U, _ in rs]
            best = min(range(best_of), key=lambda i: rs[i][0])
            rows.append(dict(dataset=name, method=meth, f1_best_of_5=f1s[best],
                             f1_mean=float(np.mean(f1s)), f1_std=float(np.std(f1s)),
                             time=float(np.mean([r[2] for r in rs])), n=n, d=d, k=k,
                             oracle_alpha=oracle[0], oracle_beta=oracle[1],
                             heuristic_alpha=a_h, heuristic_beta=b_h,
                             paper_neo=PAPER_F1[name]["NEO"]))
            print("  %-34s best-of-5 F1 %.3f   mean F1 %.3f +- %.3f" % (
                meth, f1s[best], np.mean(f1s), np.std(f1s)), flush=True)
        print("  paper Table 2: %s" % PAPER_F1[name], flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(rows, open(os.path.join(ROOT, "results", "real.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
