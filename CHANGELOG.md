# Changelog

## 0.2.3 (2026-12-27; default settings unchanged, `overlap="auto"` results change)

- Fix: `overlap="auto"` no longer adds memberships that chance explains. On separated clusters 6 to 10
  standard deviations apart it added up to 0.9 extra memberships per row and could blur more than
  half of the groups. It now compares the rows with their reflections about the nearest centroid,
  which keep each cluster's shape but not the overlap, and adds extras only if the rows get at
  least 0.02 more per row. Otherwise every row keeps its nearest cluster, and `overlap_info["eps"]`
  is `-inf`. When the check finds overlap, the memberships are the same as before.
  `overlap_info["excess"]` holds the measured value. Costs one more nearest-centroid search.
  Not applied with a nonzero `secondary_weight`, where the centroids are off their clusters' centers.

## 0.2.2 (2026-12-27; default settings unchanged, `overlap="auto"` results change: see the two fixes)

- Fix: the torch backend ignored `secondary_weight`, so `secondary_weight=0` and `overlap="auto"`
  on a GPU returned the centroids of `secondary_weight=1`. It now matches the NumPy backend. It
  raises `ValueError` for `secondary_weight="likelihood"`, `removal_cost="likelihood"` and
  `overlap_exclusion`, which it does not implement (they were ignored, or treated as another option).
- Fix: `removal_cost="auto"` now means `"primary"` whenever `secondary_weight=0` (also the default
  of `overlap="auto"`). For alpha >= 0.5 it chose the overlap-aware cost, which protected duplicate
  centroids that the update no longer uses: revival stalled and groups were missed.
- `min_separation` (default `None`, results identical to before): opt-in guard against
  duplicate ("ghost") centroids. At each revival check, a centroid pair closer than
  `min_separation * sqrt(d * (s_i^2 + s_j^2) / 2)` (`s^2` the per-dimension within-cluster
  variance, `d` the dimension, so the floor is in units of the typical cluster radius and does
  not depend on the dimension) has its lighter centroid freed and re-seeded as a split of a donor chosen by the
  revival rule, so `k` is unchanged. Works with `revival="cost"` and `"mass"`; raises
  `ValueError` with `revival=None`. Both the NumPy and torch backends; `n_separated` counts the
  re-seeded centroids. New helpers `choose_separation_splits` and `close_centroid_pairs`.

## 0.2.1 (2026-12-11; all defaults unchanged)

- `max_points_per_centroid` must be a positive integer (0 and negative values now raise
  `ValueError`, as in faiss e-means). The docstring now says what happens to rows left out
  of the training subset: label -1, no memberships, budgets taken over the subset;
  `assign_neo(x)` gives memberships for every row.
- CI: Python 3.10 and 3.13 on Linux and macOS; a CPU-torch job runs the torch backend tests
  and reports coverage.
- Documentation site (MkDocs, API reference from the docstrings, user guide), built on every
  pull request and deployed to GitHub Pages from main. NumPy-style parameter sections in the
  public docstrings.
- `bench/profile.py`: time and peak memory (CPU RSS, CUDA) against n and CPU thread scaling,
  one fresh process per run, JSON lines out.
- `CITATION.cff`, `CONTRIBUTING.md` and issue templates.

## 0.2.0 (2026-12-10; all defaults unchanged)

New:
- `ghost_pairs(U, threshold=0.8)`: lists near-duplicate ("ghost") cluster pairs by membership
  Jaccard. The exact NEO budget can create such pairs on data that does not overlap.
- `overlap="auto"` (experimental; default `"budget"` unchanged): after training, each row's
  extra memberships are decided by a per-cluster likelihood rule whose threshold is chosen
  without labels; α is a ceiling and the βn outliers are kept. With it, `secondary_weight`
  defaults to 0 (otherwise still 1). `assign()` / `assign_neo()` apply the trained rule to new
  rows. In our benchmark: no ghosts, better on separated data, fewer memberships than the
  truth under heavy overlap.
- `make_overlap_blobs`: synthetic data with genuine multi-membership points.
- Research options (opt-in): `secondary_weight` (float or `"likelihood"`), `overlap_exclusion`
  (`"bimodal"`, `"penalty"`), `removal_cost="likelihood"`, and `threshold_lr="rm"`, a
  Robbins–Monro step 1/(t+20)^0.7 for `assign_mode="threshold"` (the default constant step
  0.05 settles into a 2-cycle in log t2 for realistic batch sizes, biasing training-time
  assignments; the returned budgets stay exact).

Fixes:
- `Emeans.train` no longer imports torch for NumPy input. On macOS with faiss installed, that
  import loaded a second OpenMP runtime and could crash.
- Exclusion path only: exact finalization widens when the stored candidates cannot fill the
  budget; `overlap_exclusion` warns when the exact budget is infeasible.

Tests and tooling:
- The core and API tests run without faiss; only the faiss comparisons are skipped.
- GitHub Actions: tests on Linux and macOS (Python 3.10 and 3.12, with and without faiss), and
  a publish workflow for version tags (PyPI trusted publishing).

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
