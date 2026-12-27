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
* the row gets extras only if the data give more of them than chance. A row off its centroid is
  often reconstructed better by two centroids even if it belongs to one cluster, so the choice
  of eps alone adds extras on data without overlap. The reference is every row reflected about
  its nearest centroid, 2 c - x: this keeps the cluster's size, spread and covariance, but moves
  a row that lies between two clusters because it belongs to both to the far side. If at no
  threshold the rows get ``AUTO_MIN_EXCESS`` more extras per row than their reflections, nobody
  gets any (eps = -inf). This needs centroids at the cluster centers, so ``NeoEmeans`` does it
  only for ``secondary_weight=0`` (overlap in training pulls centroids between clusters);
* alpha is a ceiling: if more than round(alpha * n) extra memberships pass, the ones with the
  largest distance ratio d_j / d_nearest are dropped first (a row keeps a prefix of its set).

"""

import numpy as np
import scipy.sparse as sp

from ._assign import topm_search

AUTO_EPS_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
AUTO_CANDIDATES = 8
AUTO_MAX_MEMBERSHIPS = 5
AUTO_MIN_EXCESS = 0.02
_EXCESS_GRID = np.concatenate([[0.0], np.geomspace(0.002, 1.0, 40)])


def _cluster_logvar(dist, idx, keep, k, d):
    p = idx[keep, 0]
    v = np.bincount(p, weights=dist[keep, 0], minlength=k) / np.maximum(
        np.bincount(p, minlength=k), 1) / d
    v[v <= 0] = np.median(v[v > 0]) if (v > 0).any() else 1.0
    return np.log(v)


def _sets(dist, idx, eps, logv, d, s_max):
    nll = dist / (2 * np.exp(logv[idx])) + 0.5 * d * logv[idx]
    ok = (nll - nll[:, :1]) <= eps * d
    ok[:, 0] = True
    ok[:, s_max:] = False
    ok = np.logical_and.accumulate(ok, axis=1)      # a prefix in distance order
    return np.where(ok, idx, -1)


def _extras_at(dist, idx, logv, d, s_max):
    """Extra memberships over all rows (before the ceiling) at each eps of ``_EXCESS_GRID``."""
    nll = dist / (2 * np.exp(logv[idx])) + 0.5 * d * logv[idx]
    gap = np.maximum.accumulate((nll[:, 1:s_max] - nll[:, :1]) / d, axis=1).ravel()
    first = np.searchsorted(_EXCESS_GRID, gap)      # the first eps at which the extra passes
    return np.cumsum(np.bincount(first, minlength=_EXCESS_GRID.size + 1)[:-1])


def _max_excess(x, C, dist, idx, keep, logv, s_max, backend):
    """Largest (extras of the rows - extras of their reflections) over eps, per row of x."""
    n, d = x.shape
    x0 = 2 * C[idx[keep, 0]] - x[keep]
    dist0, idx0 = topm_search(x0, C, dist.shape[1], backend=backend)
    diff = _extras_at(dist[keep], idx[keep], logv, d, s_max) - _extras_at(dist0, idx0, logv, d, s_max)
    return float(diff.max()) / n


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
                 min_excess=AUTO_MIN_EXCESS, info=None):
    """Data-decided memberships of x (n, d) to fixed centroids.

    keep : (n,) bool, rows that are not outliers. alpha : ceiling on the extra memberships
    per row (None = no ceiling). eps / logv : reuse the values of a trained model (both None:
    estimate them from x). min_excess : no row gets extras unless the rows get this many more
    per row than chance (0 = skip this check); not used with a given eps. info : an optional
    dict, filled with ``excess``, the measured value. Returns (U (n, k) bool CSR, eps, logv);
    eps is -inf when the check finds no overlap.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    C = np.asarray(centroids, dtype=np.float32)
    n, d = x.shape
    k = C.shape[0]
    keep = np.asarray(keep, dtype=bool)
    L = int(min(AUTO_CANDIDATES, k))
    s_max = int(min(AUTO_MAX_MEMBERSHIPS, L))
    dist, idx = topm_search(x, C, L, backend=backend)
    if logv is None:
        logv = _cluster_logvar(dist, idx, keep, k, d) if keep.any() else np.zeros(k)
    n_extra = None if alpha is None else int(round(alpha * n))
    grid = AUTO_EPS_GRID if eps is None else (float(eps),)
    if eps is None and min_excess > 0:
        excess = _max_excess(x, C, dist, idx, keep, logv, s_max, backend) if keep.any() else 0.0
        if info is not None:
            info["excess"] = excess
        if excess < min_excess:
            grid = (-np.inf,)
    best = None
    for e in grid:
        S = _sets(dist, idx, e, logv, d, s_max)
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
