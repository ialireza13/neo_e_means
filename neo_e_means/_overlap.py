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
* alpha is a ceiling: if more than round(alpha * n) extra memberships pass, the ones with the
  largest distance ratio d_j / d_nearest are dropped first (a row keeps a prefix of its set);
* optionally (``max_extra_share``), no cluster receives more than max_extra_share * its size
  extra members, so that tight, repetitive clusters cannot use the whole alpha budget while
  diffuse ones get none (see ``_fair_share``).

"""

import numpy as np
import scipy.sparse as sp

from ._assign import topm_search

AUTO_EPS_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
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


def _fair_share(S, dist, keep, share, k):
    """Per-cluster cap on the extra members a cluster may receive.

    A cluster of size s (rows of ``keep`` whose nearest centroid it is) receives at most
    floor(share * s) extra members. Within a cluster the extras with the largest distance
    ratio d_j / d_nearest are dropped first. A row's set stays a prefix in distance order:
    it is cut at its first dropped extra (so a cluster can end up below its cap).
    """
    extra = (S[:, 1:] >= 0) & keep[:, None]
    if not extra.any():
        return S
    p = S[:, 0]
    size = np.bincount(p[keep], minlength=k)
    cap = np.floor(share * size + 1e-9).astype(np.int64)
    r, t = np.nonzero(extra)
    rcv = S[r, t + 1]
    ratio = dist[r, t + 1] / np.maximum(dist[r, 0], 1e-12)
    order = np.lexsort((ratio, rcv))                     # by receiver, smallest ratio first
    rcv_s = rcv[order]
    first = np.searchsorted(rcv_s, rcv_s, side="left")
    rank = np.arange(rcv_s.size) - first
    drop = np.zeros(rcv.size, bool)
    drop[order] = rank >= cap[rcv_s]
    if not drop.any():
        return S
    cut = np.full(S.shape[0], S.shape[1], dtype=np.int64)     # first dropped column per row
    np.minimum.at(cut, r[drop], t[drop] + 1)
    S = S.copy()
    S[np.arange(S.shape[1])[None, :] >= cut[:, None]] = -1
    return S


def extra_per_cluster(S, keep, k):
    """Extra memberships (all but a row's nearest centroid) each cluster received, (k,) ints."""
    r, c = np.nonzero(S[:, 1:] >= 0)
    r_keep = keep[r]
    return np.bincount(S[r[r_keep], c[r_keep] + 1], minlength=k).astype(np.int64)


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
                 max_extra_share=None, info=None):
    """Data-decided memberships of x (n, d) to fixed centroids.

    keep : (n,) bool, rows that are not outliers. alpha : ceiling on the extra memberships
    per row (None = no ceiling). eps / logv : reuse the values of a trained model (both None:
    estimate them from x). max_extra_share : None (default, no cap) or a number >= 0: no
    cluster receives more than max_extra_share * its size extra members (size = rows of
    ``keep`` whose nearest centroid it is), applied before the alpha ceiling. info : an
    optional dict, filled with ``extra_per_cluster`` (k,). Returns (U (n, k) bool CSR,
    eps, logv).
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
    best = None
    for e in grid:
        S = _sets(dist, idx, e, logv, d, s_max)
        if max_extra_share is not None:
            S = _fair_share(S, dist, keep, float(max_extra_share), k)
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
    if info is not None:
        info["extra_per_cluster"] = extra_per_cluster(S, keep, k)
    return _to_csr(S, k), float(e), logv
