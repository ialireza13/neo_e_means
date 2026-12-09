"""Synthetic overlapping / non-exhaustive clustering benchmarks.

``make_neo_blobs`` follows Section 5.2.1 of the NEO-K-Means paper: draw
n - beta*n points from unit-covariance Gaussians around fixed centers, build
the ground truth by assigning each point to its closest center and then making
alpha*n extra assignments with the smallest remaining distances, and finally
add beta*n outliers that belong to no cluster.

The paper does not say how outliers are drawn. Here they are sampled uniformly
in an enlarged bounding box and kept only if they lie farther than
``outlier_min_dist`` standard deviations from every center.
"""

import numpy as np
import scipy.sparse as sp

from ._assign import topm_search

__all__ = ["make_neo_blobs", "PAPER_SYNTH"]

# synth1-3 of Table 1 (n, d, k, alpha, beta); alpha for synth1/3 is not given
# in the paper, 0.1 matches synth2 (Figure 1).
PAPER_SYNTH = {
    "synth1": dict(n=5000, d=2, k=2, alpha=0.1, beta=0.0),
    "synth2": dict(n=1000, d=2, k=2, alpha=0.1, beta=0.005),
    "synth3": dict(n=6000, d=2, k=2, alpha=0.1, beta=0.001),
}


def make_neo_blobs(n, d, k, alpha=0.1, beta=0.005, center_scale=None, sigma=1.0,
                   outlier_min_dist=6.0, seed=0, centers=None, nn_dist=None):
    """Return (X, U_true, centers, outlier_mask).

    ``center_scale`` sets the spread of the centers, N(0, center_scale^2 I);
    the default 2.5 * sigma * k^(1/d). ``nn_dist`` instead rescales the centers
    so that the mean distance from a center to its nearest other center is
    nn_dist * sigma (about 3-4 gives touching clusters at any d and k).
    U_true is an (n, k) boolean CSR matrix.
    """
    rng = np.random.default_rng(seed)
    n_out = int(round(beta * n))
    n_in = n - n_out
    if centers is None:
        if center_scale is None:
            center_scale = 2.5 * sigma * k ** (1.0 / max(d, 1))
        centers = rng.normal(0.0, center_scale, size=(k, d))
        if nn_dist is not None and k > 1:
            c32 = centers.astype(np.float32)
            nd, _ = topm_search(c32, c32, 2)
            centers *= nn_dist * sigma / np.sqrt(np.maximum(nd[:, 1], 1e-12)).mean()
    centers = np.asarray(centers, dtype=np.float64)
    labels = rng.integers(0, k, size=n_in)
    X_in = centers[labels] + sigma * rng.standard_normal((n_in, d))
    X_in = X_in.astype(np.float32)
    # ground truth: closest center first, then alpha*n smallest remaining pairs
    from .neo_e_means import exact_global_select
    c32 = centers.astype(np.float32)
    dist, idx = topm_search(X_in, c32, min(k, 8))
    U_in, _ = exact_global_select(dist, idx, k, int(round(alpha * n)), 0,
                                  lambda rows, mm: topm_search(X_in[rows], c32, mm))
    # outliers: uniform in an enlarged box, far from every center
    lo, hi = X_in.min(0), X_in.max(0)
    span = hi - lo
    outs = []
    while sum(len(o) for o in outs) < n_out:
        cand = rng.uniform(lo - 0.5 * span, hi + 0.5 * span, size=(4 * n_out + 16, d))
        cd, _ = topm_search(cand.astype(np.float32), centers.astype(np.float32), 1)
        outs.append(cand[np.sqrt(cd[:, 0]) > outlier_min_dist * sigma])
    X_out = np.concatenate(outs)[:n_out].astype(np.float32) if n_out else np.empty((0, d), np.float32)
    X = np.concatenate([X_in, X_out])
    U = sp.vstack([U_in, sp.csr_matrix((n_out, k), dtype=bool)]).tocsr()
    is_out = np.zeros(n, dtype=bool)
    is_out[n_in:] = True
    perm = rng.permutation(n)
    return X[perm], U[perm], centers.astype(np.float32), is_out[perm]
