# NEO-e-means: design notes and findings

## Sources

- NEO-K-Means: Whang, Dhillon, Gleich, SDM 2015 (`Whang 2015 - neokm.pdf`). The authors'
  MATLAB code is from the KAIST BDI lab page and lives in
  `external/neo-k-means/` (GPL; used only as a reference and for `synth2.mat`).
- e-means: Bessa et al., arXiv 2611.09501 (`2611.09501v1.pdf`). Code is
  `faiss/contrib/e_means` (MIT): a sparse clone of faiss HEAD in `external/faiss/`,
  plus faiss-cpu 1.16.1 from pip.
- Initial idea review: `neo-emeans-initial-gemini-conversation.pdf`.

## Review of the Gemini conversation

| Gemini claim | Verdict after implementing it |
|---|---|
| NEO changes only the assignment step and e-means only the update step, so they compose. | **Correct.** With α=β=0, NeoEmeans reproduces faiss `NumpyEmeans` exactly: same labels, centroids to 1e-5, same revival splits (`tests/test_core.py::test_reduces_to_e_means_*`). |
| Apply the NEO budgets per mini-batch: ⌊(1−β)B⌋ in phase 1, ⌊(α+β)B⌋ in phase 2. | Works, but plain floor() biases the budgets when βB < 1. We use **stochastic rounding**, so the expected budget is exactly βB at any batch size. |
| Run a final exact NEO pass "if exact global α, β are required". | Free: the last epoch already computes each row's top-m distances, so we keep them and run one exact global selection (no extra distance pass). The constraints then always hold exactly. |
| Restrict overlap candidates to the top-m centroids per row. | Done. But with m < k, Algorithm 1 is only exact when no row has all m candidates selected. We detect such saturated rows and re-search *only those rows* with doubled width until none remain (ragged blocks; memory scales with the number of saturated rows). m also adapts during training. |
| Scaling laws need recalibration because overlap inflates the counts to (1+α)B. | **Not needed for the step size.** The EMA move c += (a·n_j/N_j′)(mean − c) depends only on the ratio n_j/N_j, so a uniform (1+α) scaling of all counts cancels. The batch law is kept on the number of rows. |
| Cost-based revival assumes disjoint cells; compute removal costs on primary memberships only. | Done this way. The removal cost R_j and Oja axis use only rows whose nearest centroid is j and that are assigned to it; outliers are excluded. |
| Fused GPU kernels are the bottleneck; use a fused top-m kernel. | **Confirmed and implemented** (`neo_e_means/triton_topm.py`). On an A100, `torch.topk` on the full distance matrix costs 10–15× the GEMM at d ≤ 64. The fused per-tile top-m kernel is 4–6× faster in exact FP32 and 5–9× faster in TF32. |
| EMA/quantile thresholds instead of per-batch sorting (the "paper angle"). | Implemented as `assign_mode="threshold"`: the cut-offs follow a Robbins–Monro z-score update in log-distance space, with O(1) work per candidate. It matches batch mode in quality; see the tiny-β ablation for where the two differ. |

## Algorithm (one batch)

1. Top-m search: threaded blocked GEMM + SIMD argmin on CPU (finding 11), the fused Triton kernel on CUDA, GEMM + two-stage `topk` on MPS.
2. NEO selection on the batch, in batch mode (rank budgets) or threshold mode (cut-offs).
3. Accumulate s_j and n_j over all memberships (multi-membership rows count once per cluster).
4. Update cost-based revival statistics on the primary memberships.
5. EMA update of (N_j, c_j) with the cosine-annealed step (Equation 2 and 5 of e-means).
6. Every 5 updates, revive dead clusters (not in the last epoch, where the finalization labels are being recorded).
7. Last epoch: store the candidates. At the end, run the exact global NEO selection and set each centroid to the mean of its members.

## Findings

1. **Correctness.** The vectorized selection equals a literal port of the authors' MATLAB
   greedy loop. On the authors' synth2, full-batch NEO-K-Means reproduces F1 = 0.996
   (Table 2) and recovers all 5 outliers. With α=β=0, NEO-e-means reproduces faiss e-means
   (labels, centroids, revival splits) and runs at the same speed.
2. **The NEO objective has a degenerate optimum when clusters are well separated.**
   At large separation (nearest centers ≥ ~6σ in 32-D), the objective prefers placing *two
   centroids inside one true cluster*. Overlapping members are then almost free (d₂ ≈ d₁) instead
   of costing real boundary distances, and another true cluster is merged in exchange.
   NEO-e-means finds these lower-objective solutions (48.3 vs 57.8 for the true centers at 17σ).
   When clusters really overlap (≤ 4σ), the true centers are near the optimum. This is an
   objective-design issue and a possible research contribution: e.g. a margin on secondary
   memberships, or forbidding overlap between near-duplicate centroids.
3. **Dead-cluster revival must know about overlap, in two opposite ways.**
   - Primary-only removal cost (e-means' d₂ − d₁ on primary memberships, as Gemini
     suggested) churns clusters at high overlap: on yeast (α=3.2) F1 drops to 0.340 vs 0.357
     and the objective is worse.
   - The exact NEO accounting ("removing membership (i, j) costs τ − d_ij if i keeps another
     membership, else d_next − d_ij") fixes that. At low overlap, though, it makes duplicate
     centroids look *expensive* to remove: their shared memberships are cheap, which is the
     degeneracy of finding 2. Revival then stalls, with F1 0.91 vs 0.96 at n=10⁶, k=256, α=0.1.
   - Default `removal_cost="auto"`: primary below α=0.5, NEO-aware above, from these
     measurements. A principled single rule is open; it is tied to finding 2.
4. **Exactness where it matters.** Making every batch's NEO selection exact (widening
   saturated rows) gave no measurable quality gain and cost ~30% CPU time, so batches use
   the top-m truncated selection. Finalization is exact (ragged widening), so the returned
   memberships always satisfy the global constraints exactly. Adaptive m likewise gave no
   quality gain and is off by default.
5. **Real data needs feature scaling.** The music (emotions) features span −99..237. The
   paper's F1 values are only reachable after min-max scaling (k-means F1 0.35 → 0.49,
   NEO-K-Means 0.39 → 0.52).
6. **Speed.**
   - CPU: with overlap, NEO-e-means T=3 now runs as fast as or faster than e-means plus its NEO
     assignment (v0.1.1 kernel, RESULTS.md §3). With v0.1.0's `faiss.knn` search it cost
     ~1.6–1.9× e-means at the same recipe. At α=β=0 the cost is identical.
   - CUDA: the fused Triton top-m kernel is 4–9× faster than `torch.topk`, and finalization
     runs on the GPU (exact k-th value by bisection on float bit patterns).
7. **Bugs found by the tests and fuzzing (fixed).**
   - With `nepochs < 1` the last epoch skips rows, and their memberships were garbage.
   - Phase 1 could select non-finite pairs.
   - Widening padded *every* row to the new width, an OOM risk (~n×k).
   - The installed faiss 1.16.1 ships older scaling-law constants than faiss HEAD; the port
     follows HEAD, and the tests check it against the cloned HEAD.
8. **Server notes.**
   - The vast.ai container reports 256 cores but has a ~30-core CPU quota. With 256 OpenMP
     threads faiss slowed down ~4.5×, so all server CPU runs use `OMP_NUM_THREADS=32`.
   - Concurrent jobs on the box corrupt timings; the final pipeline runs everything
     sequentially.
9. **Full-batch baseline cost.** `neo_kmeans` used to search all k candidates per row (m = k).
   At n=10⁷, k=1024 that means ~80 GB of candidates and 3.75 h per run. It now uses the small
   default m, with exact widening of saturated rows: identical memberships (tested), 19× faster
   (708 s). All the NEO-K-Means numbers in RESULTS.md use the fast version.
10. **Generated data at high d.** With 4σ center spacing, the clusters at d ≥ 128 overlap almost
    completely (noise norm √d·σ). F1 is near zero for every method, so the CPU suite uses those
    shapes only for time and objective.
11. **faiss' k-selection barely scales with threads.** On the 30-core server, `faiss.knn` with
    m=5 took 184 ms per 65k×1024 block at 32 threads vs 237 ms on one thread, although the GEMM
    inside it takes only 9.7 ms. At 32 threads a whole training run burned 266 CPU-seconds for a
    9.9 s run, vs 12.6 s on one core. The CPU top-m now runs as blocked NumPy work items on a
    thread pool: a 1024-row GEMM, then m passes of SIMD argmin (7× faster than argpartition
    for m ≤ 16), with BLAS limited to one thread via threadpoolctl. That makes the top-m 3–5×
    faster and training 1.6× faster on the server, and it is on par with faiss on an M-series
    laptop. It is now the default (`backend="auto"`) and does not need faiss.
