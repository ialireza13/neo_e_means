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
| Fused GPU kernels are the bottleneck; use a fused top-m kernel. | **Confirmed and implemented** (`neo_emeans/triton_topm.py`). On an A100, `torch.topk` on the full distance matrix costs 10–15× the GEMM at d ≤ 64. The fused per-tile top-m kernel is 4–6× faster in exact FP32 and 5–9× faster in TF32. |
| EMA/quantile thresholds instead of per-batch sorting (the "paper angle"). | Implemented as `assign_mode="threshold"`: the cut-offs follow a Robbins–Monro z-score update in log-distance space, with O(1) work per candidate. It matches batch mode in quality; see the tiny-β ablation for where the two differ. |

## Algorithm (one batch)

1. Top-m search: Faiss k-NN on CPU, the fused Triton kernel on CUDA, GEMM + two-stage `topk` on MPS.
2. NEO selection on the batch, in batch mode (rank budgets) or threshold mode (cut-offs).
3. Accumulate s_j and n_j over all memberships (multi-membership rows count once per cluster).
4. Update cost-based revival statistics on the primary memberships.
5. EMA update of (N_j, c_j) with the cosine-annealed step (Equation 2 and 5 of e-means).
6. Every 5 updates, revive dead clusters (not in the last epoch, where the finalization labels are being recorded).
7. Last epoch: store the candidates. At the end, run the exact global NEO selection and set each centroid to the mean of its members.

## Findings so far

1. **Correctness.** The vectorized selection equals a literal port of the authors' MATLAB greedy
   loop. On the authors' synth2, full-batch NEO-K-Means reproduces F1 = 0.996
   (Table 2) and recovers all 5 outliers.
2. **The NEO objective has a degenerate optimum when clusters are well separated.**
   At large separation (nearest centers ≥ ~6σ in 32-D), the objective prefers placing *two
   centroids inside one true cluster*. Overlapping members are then almost free (d₂ ≈ d₁) instead
   of costing real boundary distances; another true cluster is merged in exchange. NEO-e-means
   finds these lower-objective solutions (e.g. 48.3 vs 57.8 for the true centers at 17σ), so its
   F1 falls below e-means + post-hoc NEO assignment there. When clusters really overlap (≤ 4σ),
   the true centers are near the optimum and NEO training gives the best F1. Full-batch
   NEO-K-Means (Lloyd-style) usually gets stuck before reaching either. This is an
   objective-design issue, and a possible research contribution: e.g. a margin on secondary
   memberships, or forbidding overlap between near-duplicate centroids.
3. **Speed.** On CPU, NEO-e-means costs ~1.6× e-means at the same recipe. The overhead is the
   m=5 vs m=2 k-NN heap plus the selection. On GPU, the Triton kernel removes most of the
   top-m cost.
4. **Server note.** The vast.ai container reports 256 cores but has a ~30-core CPU quota.
   With 256 OpenMP threads Faiss slows down ~4.5×, so all server CPU runs use
   `OMP_NUM_THREADS=32`.
