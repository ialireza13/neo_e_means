# neo-e-means

**NEO-e-means** clusters data where points may belong to several clusters and a few points
belong to none. It trains [NEO-K-Means](https://doi.org/10.1137/1.9781611974010.105)
(Whang, Dhillon & Gleich, SDM 2015) with the mini-batch EMA recipe of
[e-means](https://arxiv.org/abs/2611.09501) (Bessa et al., 2026), and it is a drop-in
replacement for `faiss.contrib.e_means`.

- `alpha`: extra memberships, as a fraction of n (0.1 = 10% more memberships than points).
- `beta`: at most `beta * n` points are left unassigned as outliers.
- With `alpha = beta = 0` it is e-means: same labels and centroids, same speed.

```python
from neo_e_means import NumpyEmeans, ghost_pairs

em = NumpyEmeans(d, k, nepochs=3, alpha=0.1, beta=0.01)
centroids, labels = em.train(x)       # labels: nearest assigned centroid, -1 = outlier
em.memberships                        # (n, k) boolean scipy CSR: all memberships
em.outliers                           # (n,) bool
U_new = em.assign_neo(x_new)          # exact NEO memberships of new data
ghost_pairs(em.memberships)           # near-duplicate cluster pairs, if any
```

## Install

```bash
pip install neo-e-means                 # NumPy/SciPy only: multithreaded CPU kernels
pip install "neo-e-means[faiss]"        # faiss search for the top-m candidates
pip install "neo-e-means[torch]"        # CUDA (fused Triton kernel) and Apple MPS
```

## Where to go next

- The [user guide](guide.md) covers choosing `alpha` and `beta`, checking for duplicate
  clusters, `overlap="auto"`, GPU training and training on a subset.
- The [API reference](api.md) documents every public class and function.
- The [repository](https://github.com/ialireza13/neo_e_means) has the benchmarks and the
  correctness tests.
