"""Per-stage timing of one NEO-e-means epoch's batch operations (faiss path)."""
import sys, time
import numpy as np
from neo_e_means import make_neo_blobs, neo_select, topm_search
from neo_e_means.neo_e_means import _cluster_sums, _removal_stats
n, d, k, m = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
B = int(sys.argv[5]) if len(sys.argv) > 5 else 32768
X, _, _, _ = make_neo_blobs(n, d, k, alpha=0.1, beta=0.01, seed=0)
C = X[:k].copy(); rng = np.random.default_rng(0)
T = dict(gather=0, knn=0, select=0, nonzero=0, sums=0, removal=0, store=0)
order = rng.permutation(n); last = np.empty((n, m), np.float32); lasti = np.empty((n, m), np.int64)
acc = np.zeros((k, d + 1), np.float32); rs = np.zeros((k, d + 1), np.float32)
axes = np.ascontiguousarray(np.eye(d, dtype=np.float32)[np.arange(k) % d])
for b in range(0, n, B):
    t = time.perf_counter(); ids = order[b:b + B]; xb = X[ids]; t1 = time.perf_counter(); T["gather"] += t1 - t
    dist, idx = topm_search(xb, C, m); t2 = time.perf_counter(); T["knn"] += t2 - t1
    mask = neo_select(dist, idx, int(0.1 * len(ids)), int(0.01 * len(ids))); t3 = time.perf_counter(); T["select"] += t3 - t2
    rr, cc = np.nonzero(mask); lab = idx[rr, cc]; t4 = time.perf_counter(); T["nonzero"] += t4 - t3
    acc.fill(0); _cluster_sums(xb[rr], lab, k, acc); t5 = time.perf_counter(); T["sums"] += t5 - t4
    p = np.flatnonzero(mask[:, 0]); _removal_stats(xb[p], idx[p, 0], dist[p, 0], dist[p, 1], C, axes, rs); t6 = time.perf_counter(); T["removal"] += t6 - t5
    last[ids], lasti[ids] = dist, idx; T["store"] += time.perf_counter() - t6
tot = sum(T.values()); print("total %.3fs  " % tot + "  ".join("%s %.0f%%" % (a, 100 * v / tot) for a, v in T.items()))
