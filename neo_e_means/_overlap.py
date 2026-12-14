"""Data-decided overlap (``NeoEmeans(overlap="auto")``), experimental.

NEO-K-Means makes exactly round(alpha * n) extra memberships. On data whose clusters do not
overlap, this budget forces duplicate ("ghost") clusters and mixed memberships. The "auto"
mode keeps NEO-e-means' centroids (trained with ``secondary_weight=0`` by default) and its
beta n outliers, then decides each row's extra memberships from the data:

* candidates are the row's ``AUTO_CANDIDATES`` nearest centroids, in distance order;
* each cluster j gets a per-dimension variance v_j from the rows whose nearest centroid it is,
  and a row's negative log-likelihood under j is nll_j = ||x - c_j||^2 / (2 v_j) + d/2 log v_j;
* the row joins candidate j (and every nearer one) while nll_j - nll_nearest <= eps * d, with
  at most ``AUTO_MAX_MEMBERSHIPS`` clusters per row;
* eps is chosen without labels from ``AUTO_EPS_GRID``: the value whose sets reconstruct the
  assigned rows best, sum ||x - mean(c_S)||^2 (the centroids do not depend on eps);
* with ``overlap_rule="ratio"`` the likelihood margin is replaced by a scale-free distance
  ratio: the row joins candidate j (and every nearer one) while
  ||x - c_j|| / ||x - c_nearest|| <= 1 + eps (Euclidean distances, not squared; no per-cluster
  variance is used). eps comes from ``AUTO_RATIO_EPS_GRID`` by the same reconstruction
  criterion, or is fixed by the user (``overlap_eps``);
* alpha is a ceiling: if more than round(alpha * n) extra memberships pass, the ones with the
  largest distance ratio d_j / d_nearest are dropped first (a row keeps a prefix of its set).

"""

import numpy as np
import scipy.sparse as sp

from ._assign import topm_search

AUTO_EPS_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
AUTO_RATIO_EPS_GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
AUTO_RULES = ("likelihood", "ratio")
AUTO_CANDIDATES = 8
AUTO_MAX_MEMBERSHIPS = 5


def _cluster_logvar(dist, idx, keep, k, d):
    p = idx[keep, 0]
    v = np.bincount(p, weights=dist[keep, 0], minlength=k) / np.maximum(
        np.bincount(p, minlength=k), 1) / d
    v[v <= 0] = np.median(v[v > 0]) if (v > 0).any() else 1.0
    return np.log(v)


def _sets(dist, idx, eps, logv, d, s_max):
    nll = dist / (2 * np.exp(logv[idx])) + 0.5 * d * logv[idx]
    ok = (nll - nll[:, :1]) <= eps * d
    ok[:, s_max:] = False
    ok = np.logical_and.accumulate(ok, axis=1)      # a prefix in distance order
    return np.where(ok, idx, -1)


def _ratio_sets(dist, idx, eps, s_max):
    # dist holds squared distances; the rule is on Euclidean distances: d_j <= (1 + eps) d_0
    d = np.sqrt(np.maximum(dist, 0.0).astype(np.float64))
    ok = d <= (1.0 + eps) * d[:, :1]
    ok[:, s_max:] = False
    ok = np.logical_and.accumulate(ok, axis=1)      # a prefix in distance order
    return np.where(ok, idx, -1)


def _cap(S, dist, n_extra):
    extra = S[:, 1:] >= 0
    if extra.sum() <= n_extra:
        return S
    g = np.where(extra, -(dist[:, 1:] / np.maximum(dist[:, :1], 1e-12)), -np.inf)
    g = np.minimum.accumulate(g, axis=1)
    flat = g.ravel()
    keep = np.zeros(flat.size, bool)
    if n_extra > 0:
        keep[np.argpartition(-flat, n_extra - 1)[:n_extra]] = True
    keep &= np.isfinite(flat)
    S = S.copy()
    S[:, 1:][~keep.reshape(g.shape)] = -1
    return S


def _set_cost(x, C, S):
    ok = S >= 0
    size = np.maximum(ok.sum(1), 1)
    mean = np.zeros((x.shape[0], C.shape[1]), dtype=np.float64)
    for t in range(S.shape[1]):
        r = np.flatnonzero(ok[:, t])
        mean[r] += C[S[r, t]]
    mean /= size[:, None]
    diff = x - mean
    return np.einsum("ij,ij->i", diff, diff)


def _to_csr(S, k):
    r, c = np.nonzero(S >= 0)
    return sp.csr_matrix((np.ones(r.size, bool), (r, S[r, c])), shape=(S.shape[0], k))


def auto_overlap(x, centroids, keep, alpha, eps=None, logv=None, backend="auto",
                 rule="likelihood"):
    """Data-decided memberships of x (n, d) to fixed centroids.

    keep : (n,) bool, rows that are not outliers. alpha : ceiling on the extra memberships
    per row (None = no ceiling). eps / logv : reuse the values of a trained model (both None:
    estimate them from x; a fixed eps skips the grid search). rule : "likelihood" (default) or
    "ratio" (distance ratio d_j / d_nearest <= 1 + eps; logv is unused and returned as None).
    Returns (U (n, k) bool CSR, eps, logv).
    """
    if rule not in AUTO_RULES:
        raise ValueError("rule must be one of %s" % (AUTO_RULES,))
    x = np.ascontiguousarray(x, dtype=np.float32)
    C = np.asarray(centroids, dtype=np.float32)
    n, d = x.shape
    k = C.shape[0]
    keep = np.asarray(keep, dtype=bool)
    L = int(min(AUTO_CANDIDATES, k))
    s_max = int(min(AUTO_MAX_MEMBERSHIPS, L))
    dist, idx = topm_search(x, C, L, backend=backend)
    if rule == "ratio":
        logv = None
    elif logv is None:
        logv = _cluster_logvar(dist, idx, keep, k, d) if keep.any() else np.zeros(k)
    n_extra = None if alpha is None else int(round(alpha * n))
    default_grid = AUTO_RATIO_EPS_GRID if rule == "ratio" else AUTO_EPS_GRID
    grid = default_grid if eps is None else (float(eps),)
    best = None
    for e in grid:
        S = (_ratio_sets(dist, idx, e, s_max) if rule == "ratio"
             else _sets(dist, idx, e, logv, d, s_max))
        if n_extra is not None:
            S = _cap(S, dist, n_extra)
        S[~keep] = -1
        if len(grid) == 1:
            best = (0.0, e, S)
            break
        err = float(_set_cost(x[keep], C, S[keep]).sum())
        if best is None or err < best[0]:
            best = (err, e, S)
    _, e, S = best
    return _to_csr(S, k), float(e), logv
