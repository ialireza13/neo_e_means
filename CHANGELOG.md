# Changelog

## Unreleased (all defaults unchanged)

- `threshold_lr="rm"`: Robbins–Monro step 1/(t+20)^0.7 for `assign_mode="threshold"`. The
  default constant step (0.05) settles into a 2-cycle in log t2 for realistic batch sizes, biasing
  training-time assignments (the returned budgets stay exact).
- Research options: `secondary_weight` (float or `"likelihood"`), `overlap_exclusion`
  (`"bimodal"`, `"penalty"`), `removal_cost="likelihood"`.
- `make_overlap_blobs`: synthetic data with genuine multi-membership points.
- `ghost_pairs(U, threshold=0.8)`: lists near-duplicate ("ghost") cluster pairs by membership
  Jaccard.
- `overlap="auto"` (experimental; default `"budget"` unchanged): after training, each row's
  extra memberships are decided by a per-cluster likelihood rule whose threshold is chosen
  without labels; α is a ceiling and the βn outliers are kept. With it, `secondary_weight`
  defaults to 0 (otherwise still 1). `assign()` applies the trained rule to new rows. In our
  benchmark: no ghosts, better on separated data, fewer memberships than the truth under heavy
  overlap.
- Fix (exclusion path only): exact finalization widens when the stored candidates cannot fill the
  budget; `overlap_exclusion` warns when the exact budget is infeasible.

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
