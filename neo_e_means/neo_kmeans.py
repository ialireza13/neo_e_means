"""Full-batch NEO-K-Means (Whang, Dhillon & Gleich, SDM 2015).

``neo_kmeans`` is a vectorized port of the authors' MATLAB code
(external/neo-k-means/neo_k_means_vector/neo_kmeans/neo_kmeans.m): the same
squared-distance objective, round() budgets, stopping rule and iteration cap,
but the phase-2 greedy loop (one global argmin per assignment, O(alpha n * nk))
is replaced by one selection over the candidate pairs (O(nm)).

``neo_assign_greedy`` is a literal, slow transcription of Algorithm 1's inner
loop, used by the tests to show that ``neo_select`` returns the same pairs.
"""

import numpy as np
import scipy.sparse as sp

from ._assign import neo_select, topm_search

__all__ = ["neo_kmeans", "neo_assign", "neo_assign_greedy", "estimate_alpha_beta",
           "memberships_to_csr", "neo_objective", "cluster_means"]


def memberships_to_csr(mask, idx, k):
    """(n, m) candidate mask + ids -> (n, k) boolean CSR membership matrix."""
    n = mask.shape[0]
    rows, cols = np.nonzero(mask)
    return sp.csr_matrix((np.ones(rows.size, dtype=bool), (rows, idx[rows, cols])),
                         shape=(n, k))


def cluster_means(x, U, previous=None):
    """Mean of each cluster's members; empty clusters keep ``previous``."""
    U = sp.csr_matrix(U, dtype=np.float32)
    counts = np.asarray(U.sum(axis=0)).ravel()
    sums = np.asarray(U.T @ x, dtype=np.float64)
    means = sums / np.maximum(counts, 1)[:, None]
    if previous is not None:
        empty = counts == 0
        means[empty] = previous[empty]
    return means.astype(np.float32), counts


def neo_objective(x, centroids, U):
    """Sum over memberships of squared distances: objective (2.3)."""
    U = sp.coo_matrix(U)
    total, chunk = 0.0, 1 << 20
    for b in range(0, U.nnz, chunk):
        diff = x[U.row[b:b + chunk]] - centroids[U.col[b:b + chunk]]
        total += float(np.einsum("ij,ij->i", diff, diff).sum(dtype=np.float64))
    return total


def neo_assign(x, centroids, alpha, beta, m=None, backend="auto", return_info=False,
               device="cpu"):
    """Exact NEO assignment of x to fixed centroids (Algorithm 1, lines 3-14).

    With m < k, saturated rows are widened until the selection is exact.

    Parameters
    ----------
    x : ndarray of shape (n, d)
    centroids : ndarray of shape (k, d)
    alpha, beta : float
        Overlap and outlier fractions of n.
    m : int, optional
        Initial candidates per row.
    backend : {"auto", "numpy", "faiss", "torch"}
        Top-m search backend (see ``topm_search``; "auto" is the NumPy kernel).
    return_info : bool, default False
        Also return a dict with the selection's thresholds and ``objective``.

    Returns
    -------
    U : scipy.sparse.csr_matrix of shape (n, k), bool
        Exactly ``round((1 + alpha) * n)`` memberships, at most ``round(beta * n)``
        empty rows.
    """
    from .neo_e_means import exact_global_select, default_m
    n, k = x.shape[0], centroids.shape[0]
    m = default_m(k, alpha, beta) if m is None else min(m, k)
    search = lambda q, mm: topm_search(q, centroids, mm, backend=backend, device=device)
    dist, idx = search(x, m)
    if m < k:
        U, info = exact_global_select(dist, idx, k, int(round(alpha * n)),
                                      int(round(beta * n)), lambda r, mm: search(x[r], mm))
    else:
        mask, info = neo_select(dist, idx, int(round(alpha * n)), int(round(beta * n)),
                                return_info=True)
        U = memberships_to_csr(mask, idx, k)
    info["objective"] = neo_objective(x, centroids, U)
    return (U, info) if return_info else U


def neo_assign_greedy(D, alpha, beta):
    """Literal port of the MATLAB inner loop on a dense (n, k) distance matrix.

    Phase 1 sorts rows by nearest distance (sortrows, stable) and assigns the
    first n - betaN; phase 2 repeatedly takes the global minimum
    (column-major first match, as MATLAB's find) and masks it with Inf.
    Returns the (n, k) boolean assignment. Quadratic; for tests only.
    """
    D = np.array(D, dtype=np.float64)
    n, k = D.shape
    alphaN, betaN = int(round(alpha * n)), int(round(beta * n))
    ind = D.argmin(axis=1)
    dist = D[np.arange(n), ind]
    order = np.lexsort((np.arange(n), dist))  # sortrows on column 1, stable
    U = np.zeros((n, k), dtype=bool)
    num = n - betaN
    U[order[:num], ind[order[:num]]] = True
    D[order[:num], ind[order[:num]]] = np.inf
    for _ in range(alphaN + betaN):
        flat_cm = D.ravel(order="F")
        p = int(np.argmin(flat_cm))
        if not np.isfinite(flat_cm[p]):
            break
        i, j = p % n, p // n
        U[i, j] = True
        D[i, j] = np.inf
    return U


def neo_kmeans(x, k, alpha, beta, init_centroids=None, init_labels=None, max_iter=100,
               tol=0.0, m=None, backend="auto", seed=0, verbose=False):
    """Full-batch NEO-K-Means.

    Initialize from ``init_labels`` (as the MATLAB driver does, from a k-means
    run) or ``init_centroids``; with neither, from k random rows. Iterates
    until the objective change is <= tol or ``max_iter`` iterations, keeping
    the previous centroid for empty clusters.

    Returns (centroids, U, history) with U an (n, k) boolean CSR matrix and
    history the objective at each iteration (non-increasing, Theorem 1).

    Parameters
    ----------
    x : ndarray of shape (n, d)
    k : int
    alpha, beta : float
        Overlap and outlier fractions; the result has exactly ``(1 + alpha) * n``
        memberships (rounded) and at most ``beta * n`` unassigned rows.
    init_centroids : ndarray of shape (k, d), optional
    init_labels : ndarray of shape (n,), optional
    max_iter : int, default 100
    tol : float, default 0
        Stop when the objective decreases by at most this much.
    m : int, optional
        Candidates per row for the assignment (default ``default_m``); the selection
        stays exact for any m.
    backend : {"auto", "numpy", "faiss", "torch"}
        Top-m search backend (see ``topm_search``; "auto" is the NumPy kernel).

    Returns
    -------
    centroids : ndarray of shape (k, d)
    U : scipy.sparse.csr_matrix of shape (n, k), bool
    history : ndarray
        Objective after each iteration.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = x.shape[0]
    from .neo_e_means import default_m, exact_global_select
    # A small candidate width is exact too: saturated rows are re-searched wider.
    m = default_m(k, alpha, beta) if m is None else min(m, k)
    if init_labels is not None:
        U0 = sp.csr_matrix((np.ones(n, bool), (np.arange(n), np.asarray(init_labels))),
                           shape=(n, k))
        C, _ = cluster_means(x, U0, previous=np.zeros((k, x.shape[1]), np.float32))
    elif init_centroids is not None:
        C = np.array(init_centroids, dtype=np.float32)
    else:
        rng = np.random.default_rng(seed)
        C = x[rng.choice(n, k, replace=False)].copy()
    alphaN, betaN = int(round(alpha * n)), int(round(beta * n))
    history, J_old, U = [], np.inf, None
    for t in range(max_iter):
        dist, idx = topm_search(x, C, m, backend=backend)
        if m < k:  # widen saturated rows so the assignment stays exact
            U, _ = exact_global_select(
                dist, idx, k, alphaN, betaN,
                lambda rows, mm: topm_search(x[rows], C, mm, backend=backend))
        else:
            U = memberships_to_csr(neo_select(dist, idx, alphaN, betaN), idx, k)
        J = neo_objective(x, C, U)
        history.append(J)
        if verbose:
            print("iteration %d objective %.6f" % (t + 1, J))
        if abs(J_old - J) <= tol:
            break
        J_old = J
        C, _ = cluster_means(x, U, previous=C)
    return C, U, np.array(history)


def estimate_alpha_beta(x, centroids, alpha_delta=1.9, beta_delta=6.0):
    """Section 2.5 heuristics (port of estimate_alpha_beta.m).

    ``alpha_delta=None`` selects the second (normalized distance) strategy.
    Uses Euclidean (not squared) distances, as the MATLAB code does.

    Parameters
    ----------
    x : ndarray of shape (n, d)
    centroids : ndarray of shape (k, d)
        Centroids of a first, non-overlapping clustering (e.g. e-means).
    alpha_delta : float or None, default 1.9
        A row counts toward overlap with cluster j when its distance to j is within
        mean + alpha_delta * std of j's own members' distances.
    beta_delta : float, default 6.0
        A row counts as an outlier when its nearest distance exceeds
        mean + beta_delta * std over all rows.

    Returns
    -------
    alpha, beta : float

    Notes
    -----
    Builds a dense (n, k) distance matrix: use a random sample of rows when n * k is
    large.
    """
    x = np.asarray(x, dtype=np.float64)
    C = np.asarray(centroids, dtype=np.float64)
    n, k = x.shape[0], C.shape[0]
    D = np.sqrt(np.maximum(
        (x * x).sum(1)[:, None] - 2 * x @ C.T + (C * C).sum(1)[None, :], 0))
    ind = D.argmin(axis=1)
    dist = D[np.arange(n), ind]
    beta = np.count_nonzero(dist > dist.mean() + beta_delta * dist.std(ddof=1)) / n
    if alpha_delta is None:
        rdist = D / D.sum(axis=1, keepdims=True)
        alpha = np.count_nonzero(rdist < 1.0 / (k + 1)) / n
    else:
        ovlap = 0
        for j in range(k):
            own = ind == j
            if own.any():
                cd = dist[own]
                thr = cd.mean() + alpha_delta * (cd.std(ddof=1) if cd.size > 1 else 0.0)
                ovlap += np.count_nonzero(D[~own, j] <= thr)
        alpha = ovlap / n
    return alpha, beta
