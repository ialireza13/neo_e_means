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
threshold is picked without labels. If the data give no more extra memberships than chance
would, every row keeps only its nearest cluster. The `beta` outliers stay exact.

```python
em = NumpyEmeans(d, k, nepochs=3, alpha=0.5, beta=0.01, overlap="auto")
em.train(x)
em.model.overlap_info      # chosen threshold, extra memberships per row, excess over chance
```

`overlap_info["excess"]` is how many more extra memberships per row the data give than chance.
Below 0.02 no overlap was found, no extras are added, and `eps` is `-inf`. Clusters about 4
standard deviations apart look the same as overlapping ones to this check, so there the ceiling
`alpha` still decides how many extras are added. The check is made only with
`secondary_weight=0` (the default of `overlap="auto"`).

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

### Keeping centroids apart during training

`min_separation=f` (default `None`, no change) is an opt-in guard that works while training.
It runs with the revival check (every few updates, not in the last epoch). A pair of
centroids is too close when `|c_i - c_j| <= f * r_ij`, with
`r_ij = sqrt(d * (s_i^2 + s_j^2) / 2)`, `d` the dimension and `s_i^2` the per-dimension
within-cluster variance of centroid `i`. `sqrt(d) * s_i` is the RMS distance of a cluster's
members to its centre, so `f` is the centre-to-centre distance in units of the typical cluster
radius, and one value means the same thing in any dimension. The lighter centroid of each
too-close pair is freed and re-seeded as a split of a donor picked by the revival rule
(`revival="cost"` or `"mass"`; it is an error with `revival=None`), so `k` stays the same.

```python
em = Emeans(d, k, alpha=0.2, min_separation=0.4)
```

Start around `f = 0.3` to `0.5` and watch `n_separated`, the number of re-seeded centroids. A floor above the real separation of the clusters, or a `k` larger
than the number of distinct clusters, keeps re-seeding centroids. The final means are still
taken over the exact NEO budget, so a large `alpha` on data that do not overlap can bring
duplicates back after training: check with `ghost_pairs`, and see `overlap="auto"`.
`em.model.n_separated` counts the centroids re-seeded by the guard.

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
