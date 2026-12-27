# neo-e-means

**NEO-e-means**: non-exhaustive, overlapping k-means
([NEO-K-Means](https://doi.org/10.1137/1.9781611974010.105), Whang, Dhillon & Gleich, SDM 2015)
trained with the mini-batch EMA recipe of
[e-means](https://arxiv.org/abs/2611.09501) (Bessa et al., Meta FAIR, 2026).
It is a drop-in replacement for `faiss.contrib.e_means`: with `alpha=beta=0` it *is* e-means
(same labels and centroids, same speed). With `alpha > 0` points may join several
clusters, and with `beta > 0` up to `beta * n` far-away points are left unassigned as
outliers.

```python
# before
from faiss.contrib.e_means import NumpyEmeans
# after
from neo_e_means import NumpyEmeans

em = NumpyEmeans(d, k, nepochs=3, alpha=0.1, beta=0.01)   # 10% extra memberships, <=1% outliers
centroids, labels = em.train(x)       # labels: nearest assigned centroid, -1 = outlier
em.memberships                        # (n, k) boolean scipy CSR: all memberships
em.outliers                           # (n,) bool
distances, nearest = em.assign(x_new) # e-means semantics (nearest centroid)
U_new = em.assign_neo(x_new)          # exact NEO memberships of new data
ghost_pairs(em.memberships)           # near-duplicate cluster pairs, if any (from neo_e_means)
```

## Install

```bash
pip install neo-e-means                 # NumPy/SciPy only: multithreaded CPU kernels
pip install "neo-e-means[faiss]"        # + faiss-cpu: slightly faster per-batch statistics
pip install "neo-e-means[torch]"        # + torch: CUDA (fused Triton kernel) and Apple MPS
```

The import name is `neo_e_means`. Requires Python ≥ 3.10. You can also install the latest code
from GitHub with `pip install "neo-e-means[faiss] @ git+https://github.com/ialireza13/neo_e_means"`,
or get the wheel from the [Releases](https://github.com/ialireza13/neo_e_means/releases) page.

## GPU

```python
import torch
from neo_e_means import Emeans
xg = torch.from_numpy(x).cuda()                 # or .to("mps") on Apple silicon
em = Emeans(d, k, nepochs=3, alpha=0.1, beta=0.01, precision="tf32")  # "fp32" for exact distances
centroids, labels = em.train(xg)                # tensors on the input's device
```

- **CUDA:** a fused Triton kernel computes distance tiles in registers and keeps only each
  row's per-tile top-m. The distance matrix never reaches HBM, mirroring e-means' fused
  argmin kernels. It is 4–6× faster than `torch.topk` at d ≤ 64 in exact FP32, and 4–9×
  in TF32.
- **Apple MPS:** chunked GEMM with an exact two-stage top-m.
- On macOS, faiss and torch each ship their own libomp. In a torch process set
  `NEO_EMEANS_NO_FAISS=1` before importing `neo_e_means`. Other wheels that bundle libomp
  (e.g. scikit-learn) can also deadlock torch's CPU kernels when loaded in the same process.
  This is a known macOS wheel issue, not specific to this package. On Linux they all work together.

## What it does

Per mini-batch (batch size and step from the e-means scaling laws, cosine-annealed step):

1. **Top-m search:** the m nearest centroids per row (default m = max(4, ⌈2(1+α+β)⌉+2), capped at k).
2. **NEO assignment** (Algorithm 1 of NEO-K-Means): phase 1 assigns the (1−β)B rows closest
   to their nearest centroid; phase 2 adds the (α+β)B smallest remaining (row, centroid)
   pairs. Budgets are stochastically rounded, so they stay unbiased when βB < 1.
   `assign_mode="threshold"` replaces the per-batch ranks by distance cut-offs tracked with
   a Robbins–Monro rule (O(1) per candidate).
3. **EMA update** c_j = S_j / N_j, with multi-membership rows counted in every cluster they
   join. The e-means step law transfers unchanged: overlap scales every count by about
   (1+α), and the EMA move only depends on the ratio n_j / N_j.
4. **Overlap-aware cost-based revival:** a membership (i, j) costs r_i − d_ij to remove,
   where r_i is the phase-2 cut-off if row i has other memberships, or its next candidate
   otherwise. This reduces to e-means' d₂ − d₁ when α=β=0. The variant computed on primary
   memberships only (`removal_cost="primary"`) hurt badly at high overlap, e.g. F1 0.340 vs
   0.357 on yeast.
5. **Exact finalization:** the last epoch keeps each row's candidates (no extra distance
   pass). One global NEO selection, with saturated rows re-searched until provably exact,
   fixes the memberships, so trace(UᵀU) = (1+α)n and #unassigned ≤ βn hold *exactly*
   (with the default `overlap="budget"`; `overlap="auto"` makes α a ceiling). The
   centroids are then the means of their members.

Options beyond the e-means arguments: `alpha`, `beta`, `m`, `assign_mode`, `removal_cost`,
`refine_iters` (extra exact full-batch NEO-K-Means steps), `overlap` (`"budget"` or the
experimental `"auto"`, below), `precision`, `device`. Opt-in research options:
`secondary_weight`, `overlap_exclusion`, `removal_cost="likelihood"`, `threshold_lr="rm"`. The lower-level
classes `neo_e_means.NeoEmeans` (NumPy) and `neo_e_means.torch_backend.NeoEmeansTorch` expose
everything. `neo_e_means.neo_kmeans` is a vectorized full-batch NEO-K-Means.

**Duplicate ("ghost") clusters and `overlap="auto"` (experimental).** The exact budget makes
αn extra memberships whether or not the data overlap. On well-separated data this can create
near-duplicate clusters that share most of their members. `neo_e_means.ghost_pairs(U)` lists
cluster pairs whose membership Jaccard is above 0.8; a non-empty result is worth a look.
`overlap="auto"` lets the data decide each row's extra memberships after training (a per-cluster
likelihood rule, threshold chosen without labels), with α as a ceiling and the βn outliers kept.
If the data give no more extra memberships than chance, no row gets any.
In our benchmark it removed the ghosts on most datasets and raised ONMI on separated data (1.000 vs 0.887
at 9σ), but with heavy overlap (RCV1, text embeddings) it assigns fewer memberships than the
truth and loses on ONMI. Default: `overlap="budget"` (unchanged). Rule of thumb: try `"auto"`
when `ghost_pairs` reports duplicates or the clusters are expected to be mostly separate; keep
`"budget"` when most points truly belong to several clusters.

```python
model = Emeans(d, k, alpha=0.3, beta=0.01, overlap="auto")
model.train(x)
pairs, jaccard = ghost_pairs(model.memberships)
```

**Not supported (vs faiss e-means):** the caller-driven `begin/accumulate/update/finalize`
loop, `spherical=True`, quantizers, and the distributed and sharded classes.

## Correctness

- `alpha=beta=0` reproduces faiss `NumpyEmeans` labels exactly and centroids to 1e-5,
  including the cost-based revival splits.
- The vectorized NEO selection equals a literal port of the authors' MATLAB greedy loop.
  Full-batch NEO-K-Means reproduces the paper's synth2 F1 = 0.996 and finds all outliers.
- Fuzz tests over random (n, d, k, α, β, mode, m, fractional epochs, ties) check the exact
  budgets on every backend. The CUDA kernel in FP32 matches float64 nearest-neighbour
  indices exactly.

```bash
pip install -e ".[dev]" torch && scripts/fetch_external.sh   # reference code for 2 tests
pytest -q                                                    # NumPy/faiss tests
NEO_EMEANS_NO_FAISS=1 pytest -q tests/test_torch.py          # torch CPU/MPS/CUDA tests
```

## Results

Headline numbers (A100 server; synthetic d=32, α=0.1, β=0.01; objective relative to 25
iterations of full-batch NEO-K-Means):

| n, k | NEO-K-Means (CPU) | NEO-e-means, CPU (faiss) | NEO-e-means, A100 |
|---|---|---|---|
| 10⁶, 256 | 29.1 s, F1 0.896 | 3.5 s, −0.27%, F1 0.961 | 0.29 s, −0.26%, F1 0.960 |
| 10⁷, 1024 | 708 s, F1 0.851 | 60 s (T=2), −0.16%, F1 0.946 | 3.0 s (T=2), −0.16%, F1 0.946 |
| 10⁸, 4096 | (not run: hours) | 1112 s (T=1), F1 0.678 | 48.5 s (T=3), F1 0.932 |

CPU times above are from v0.1.0. The v0.1.1 CPU kernel is 1–6× faster, with the most gain at
large k ([RESULTS.md §3](https://github.com/ialireza13/neo_e_means/blob/main/RESULTS.md#3-cpu-only)).

On the paper's real datasets it matches NEO-K-Means and the published F1 (yeast 0.373 vs
0.366, music 0.554 vs 0.550 with the paper's α heuristic).

See [RESULTS.md](https://github.com/ialireza13/neo_e_means/blob/main/RESULTS.md) (A100 scaling 10⁴→10⁸, paper datasets, ablations) and
[NOTES.md](https://github.com/ialireza13/neo_e_means/blob/main/NOTES.md) (design decisions, review of the original idea, open questions).

## Reproduce the experiments

```bash
python experiments/run_suite.py scale_gpu        # A100: n = 1e4 .. 1e8, CPU and CUDA methods
python experiments/real_data.py                  # yeast / music / scene (paper Table 2)
python experiments/paper_synth.py                # synth1-3 (paper Table 2) + Figure 1 style plot
python experiments/revival_ablation.py
python experiments/run_suite.py separation
python experiments/run_suite.py beta
python experiments/report.py                     # results/summary.md + plots
```

## License

MIT (see LICENSE and NOTICE: the scaling-law constants and the revival rules are ported from
faiss, which is MIT-licensed, copyright Meta). If you use this, please cite the NEO-K-Means
and e-means papers.
