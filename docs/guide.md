# User guide

## The two budgets

NEO-K-Means asks for two numbers besides `k`:

- **`alpha`**: how many extra memberships to hand out, as a fraction of n. In the default
  `overlap="budget"` mode the total number of memberships is exactly `(1 + alpha) * n`.
- **`beta`**: the most points that may stay unassigned, as a fraction of n. At most
  `beta * n` rows end up with no cluster (`em.outliers`).

Both are exact after training: the last step is one global NEO selection over all rows,
not a per-batch approximation.

## Choosing alpha and beta

**From the data's labels or domain knowledge.** If you know the average number of clusters
per point (for example labels per document), `alpha` is that number minus 1. If you know the
share of noise rows, use it for `beta`.

**From a first clustering.** `estimate_alpha_beta(x, centroids)` ports the heuristics of the
NEO-K-Means paper (Section 2.5). Train once with `alpha = beta = 0` (plain e-means), then
estimate:

```python
from neo_e_means import NumpyEmeans, estimate_alpha_beta

C, _ = NumpyEmeans(d, k, nepochs=3).train(x)
alpha, beta = estimate_alpha_beta(x, C)
em = NumpyEmeans(d, k, nepochs=3, alpha=alpha, beta=beta)
```

The estimate builds a dense n × k distance matrix, so run it on a random sample of rows when
n × k is large.

Treat this estimate with care. In our benchmarks it landed close to the right value on only
3 of 9 datasets and was far off on several others (for example 58 where the true value was 1).
When you do not know `alpha`, prefer giving a generous ceiling with `overlap="auto"` below.

**Let the data decide the extra memberships.** With `overlap="auto"` (experimental),
`alpha` becomes a ceiling: after training, each row joins further clusters only when a
per-cluster likelihood rule says it fits them nearly as well as its nearest one. The rule's
threshold is picked without labels. The `beta` outliers stay exact.

```python
em = NumpyEmeans(d, k, nepochs=3, alpha=0.5, beta=0.01, overlap="auto")
em.train(x)
em.model.overlap_info      # chosen threshold and extra memberships per row
```

`overlap_info["extra_per_cluster"]` lists how many extra memberships each cluster received.
If a few tight, repetitive clusters take most of the ceiling while diffuse clusters get
none, pass `max_extra_share` (default `None`: no cap). No cluster then receives more than
`max_extra_share * size` extra members, where `size` is the number of non-outlier rows whose
nearest centroid it is; the extras with the largest distance ratio are dropped first and
each row keeps a prefix of its set. `assign_neo` applies the same cap to new rows (with sizes
taken from those rows). The cap is only for `overlap="auto"`: the exact `"budget"` mode
hands out exactly `round(alpha * n)` extras and is unaffected (the option raises there).

```python
em = NumpyEmeans(d, k, nepochs=3, alpha=0.5, beta=0.01, overlap="auto", max_extra_share=0.2)
```

Use `"auto"` when the clusters are expected to be mostly separate or when the duplicate
check below finds pairs. Keep the default `"budget"` when most points truly belong to
several clusters: on heavily overlapping data `"auto"` assigns fewer memberships than the
truth.

When `alpha` is wrong by a factor of 4 in either direction, `"auto"` lost less F1 than the
exact budget on 8 of 9 datasets in our benchmarks. On 1M Wikipedia passages with planted
boilerplate, the exact budget split most boilerplate families into duplicate clusters while
`"auto"` produced none.

## Checking for duplicate clusters

An exact budget hands out `alpha * n` extra memberships whether or not the data overlap. On
well-separated data this can create near-duplicate ("ghost") clusters that share most of
their members. `ghost_pairs` lists cluster pairs whose membership Jaccard is above a
threshold (0.8 by default):

```python
from neo_e_means import ghost_pairs

pairs, jaccard = ghost_pairs(em.memberships)
if len(pairs):
    print(len(pairs), "near-duplicate cluster pairs; try overlap='auto' or a smaller alpha")
```

## Outliers and labels

- `labels` (returned by `train`) is each row's nearest *assigned* centroid, or -1 for an
  outlier.
- `em.memberships` is an (n, k) boolean `scipy.sparse.csr_matrix` with every membership.
- `em.outliers` marks rows with no membership.
- `em.assign(x_new)` keeps e-means semantics (nearest centroid, distance);
  `em.assign_neo(x_new)` gives exact NEO memberships of new data with the same budgets
  (or the trained `"auto"` rule).

## Training on a subset

`max_points_per_centroid=c` trains on a seeded random subset of `c * k` rows when the input
is larger, as in faiss e-means. Rows left out get label -1, no memberships, and
`outliers` False; the budgets apply to the subset. Call `em.assign_neo(x)` after training to
get memberships for every row.

## GPU

```python
import torch
from neo_e_means import Emeans

xg = torch.from_numpy(x).cuda()             # or .to("mps") on Apple silicon
em = Emeans(d, k, nepochs=3, alpha=0.1, beta=0.01, precision="tf32")
centroids, labels = em.train(xg)            # tensors on the input's device
```

- CUDA uses a fused Triton kernel that keeps each row's top-m candidates in registers;
  the distance matrix never reaches GPU memory. `precision="fp32"` gives exact distances,
  `"tf32"` and `"bf16"` are faster.
- On macOS, faiss and torch each ship an OpenMP runtime. In a process that uses torch, set
  `NEO_EMEANS_NO_FAISS=1` before importing `neo_e_means`. NumPy input to `Emeans` does not
  import torch.

## Reproducibility

Training is deterministic for a given `seed` on the NumPy backend. GPU runs can differ in
the last bits of floating-point sums; the final NEO selection is exact for the distances it
receives.
