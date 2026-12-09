# NEO-e-means

Non-exhaustive, overlapping k-means (NEO-K-Means, Whang, Dhillon & Gleich, SDM 2015)
trained with the mini-batch EMA recipe of e-means (Bessa et al., Meta FAIR, 2026).

- **Assignment side (NEO).** Each mini-batch is assigned with the two-phase NEO rule.
  Phase 1 sends the closest (1−β) fraction of rows to their nearest centroid. Phase 2
  adds the (α+β) fraction of smallest remaining (row, centroid) pairs. Rows can
  therefore join several clusters or none.
- **Update side (e-means).** Centroids are EMAs `c_j = S_j / N_j` of the batch
  sums and counts. The batch size and peak step come from the e-means scaling laws;
  the step follows a cosine schedule; dead clusters are revived based on cost.
- **Finalization.** The last epoch stores each row's m candidate distances, at no
  extra distance cost. One *exact global* NEO selection then fixes the memberships,
  so the α·n / β·n constraints of objective (2.3) hold exactly, and each centroid
  becomes the mean of its members (the NEO version of e-means' last-epoch mean).

See [NOTES.md](NOTES.md) for the design decisions, findings and open research questions.

## Layout

```
neo_emeans/
  _assign.py       top-m search (faiss / NumPy / torch) and the exact vectorized NEO selection
  _recipe.py       e-means scaling laws + cosine schedule (port of faiss HEAD, MIT)
  neo_kmeans.py    full-batch NEO-K-Means (vectorized port of the authors' MATLAB), alpha/beta heuristics
  neo_emeans.py    NeoEmeans (NumPy + faiss kernels, CPU)
  torch_backend.py NeoEmeansTorch (device-resident: Apple MPS, CUDA, or CPU)
  data.py          synthetic generator following the paper's Section 5.2.1
  metrics.py       average F1 (paper's metric), outlier P/R/F1, overlap statistics
tests/             correctness tests (29)
bench/             kernel microbenchmarks and profilers
experiments/       paper protocol, scaling suite, separation sweep, tiny-beta ablation, report
external/          faiss (sparse clone, contrib/e_means) and the NEO-K-Means code from the authors' lab page
```

## Usage

```python
from neo_emeans import NeoEmeans, make_neo_blobs, average_f1

X, U_true, centers, is_outlier = make_neo_blobs(100_000, 32, 64, alpha=0.1, beta=0.01, nn_dist=4)
model = NeoEmeans(d=32, k=64, alpha=0.1, beta=0.01, nepochs=3)
centroids, U = model.train(X)          # U: (n, k) boolean CSR memberships
print(average_f1(U, U_true), model.recipe)
U_new = model.assign(X_new)            # exact NEO assignment of new data
```

On a GPU (Apple MPS or CUDA), in a process that does not import faiss:

```python
import os; os.environ["NEO_EMEANS_NO_FAISS"] = "1"   # faiss and torch both ship libomp on macOS
from neo_emeans.torch_backend import NeoEmeansTorch
model = NeoEmeansTorch(32, 64, alpha=0.1, beta=0.01, nepochs=3, device="mps")
```

Main options: `assign_mode="batch"` (per-batch rank budgets, stochastically rounded) or
`"threshold"` (Robbins–Monro tracked distance cut-offs, O(1) per candidate);
`m` (candidates per row; adaptive by default, and finalization widens rows until
the selection is exact); `revival="cost" | "mass" | None`; `refine_iters` (extra
exact full-batch NEO-K-Means steps after training).

## Tests and experiments

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]" torch
.venv/bin/python -m pytest -q                                        # faiss/NumPy tests
NEO_EMEANS_NO_FAISS=1 .venv/bin/python -m pytest -q tests/test_torch.py   # torch/MPS tests
.venv/bin/python experiments/paper_synth.py                          # NEO-K-Means paper protocol
.venv/bin/python experiments/run_suite.py scale                      # n = 1e4 .. 1e7
.venv/bin/python experiments/run_suite.py separation
.venv/bin/python experiments/run_suite.py beta
.venv/bin/python experiments/report.py                               # results/summary.md + plots
```
