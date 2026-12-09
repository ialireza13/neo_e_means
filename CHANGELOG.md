# Changelog

## 0.1.1

- **Faster CPU search.** The top-m search now runs blocked NumPy work items on a thread pool:
  a 1024-row GEMM, then m passes of SIMD argmin, with BLAS limited to one thread via
  threadpoolctl. On a 30-core server it is 3–5× faster than `faiss.knn` (whose k-selection
  barely scales with threads), and NEO-e-means training is ~1.6× faster. It is the default
  for `backend="auto"` and works without faiss. faiss, when installed, still accelerates the
  per-batch statistics kernels.
- The thread count follows `NEO_E_MEANS_THREADS`, else `OMP_NUM_THREADS`, else the process's
  CPU quota (cgroup limit, affinity).
- New dependency: `threadpoolctl>=3`.
- Full-batch `neo_kmeans` uses the exact small-m search with widening by default (identical
  memberships, much less memory).

## 0.1.0

First release (published as `neo-e-means`; import `neo_e_means`).
