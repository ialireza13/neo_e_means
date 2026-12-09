"""Evaluation metrics for overlapping, non-exhaustive clusterings."""

import numpy as np
import scipy.sparse as sp

__all__ = ["average_f1", "outlier_scores", "overlap_stats", "labels_to_csr"]


def labels_to_csr(labels, k=None):
    """Disjoint labels (-1 = unassigned) -> (n, k) boolean CSR."""
    labels = np.asarray(labels)
    k = int(labels.max()) + 1 if k is None else k
    keep = labels >= 0
    rows = np.flatnonzero(keep)
    return sp.csr_matrix((np.ones(rows.size, bool), (rows, labels[keep])),
                         shape=(len(labels), k))


def average_f1(U_pred, U_true):
    """Average F1 of Section 5.1: each ground-truth cluster is matched to the
    predicted cluster with the best F1, and these F1 scores are averaged.
    Empty predicted clusters are ignored (as in the paper)."""
    P = sp.csc_matrix(U_pred, dtype=np.float64)
    T = sp.csc_matrix(U_true, dtype=np.float64)
    inter = (T.T @ P).toarray()                      # |S_i ∩ C_j|
    size_t = np.asarray(T.sum(axis=0)).ravel()[:, None]
    size_p = np.asarray(P.sum(axis=0)).ravel()[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(inter > 0, 2 * inter / (size_t + size_p), 0.0)
    f1[:, size_p.ravel() == 0] = 0
    return float(f1.max(axis=1).mean())


def outlier_scores(U_pred, is_outlier):
    """Precision / recall / F1 of 'unassigned' as an outlier detector."""
    pred = np.asarray(sp.csr_matrix(U_pred).sum(axis=1)).ravel() == 0
    tp = int((pred & is_outlier).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int(is_outlier.sum()), 1)
    f = 2 * p * r / (p + r) if p + r else 0.0
    if not is_outlier.any() and not pred.any():
        p = r = f = 1.0
    return dict(precision=p, recall=r, f1=f, n_pred=int(pred.sum()), n_true=int(is_outlier.sum()))


def overlap_stats(U):
    """Total assignments / n (= 1 + alpha) and fraction of unassigned rows."""
    deg = np.asarray(sp.csr_matrix(U).sum(axis=1)).ravel()
    return dict(assign_per_row=float(deg.mean()), unassigned=float((deg == 0).mean()),
                multi=float((deg > 1).mean()))
