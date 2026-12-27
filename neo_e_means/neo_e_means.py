"""NEO-e-means: non-exhaustive, overlapping clustering with e-means updates.

Assignment side (NEO-K-Means, Whang et al. 2015): every mini-batch is assigned
with the two-phase NEO rule over each row's m nearest centroids, so a row can
join several clusters (overlap budget alpha) or none (outlier budget beta).

Update side (e-means, Bessa et al. 2026): centroids are exponential moving
averages c_j = S_j / N_j of the batch sums s_j and counts n_j, with the e-means
scaling laws for the batch size B and peak step alpha0, the cosine step
schedule, and cost-based dead-cluster revival.

Two ways to enforce the NEO budgets inside a batch (``assign_mode``):

* ``"batch"``: the exact NEO rule on the batch with budgets beta*B and
  (alpha+beta)*B, stochastically rounded so their expectation is exact even
  when beta*B < 1.
* ``"threshold"``: two distance cut-offs (t1 for phase 1, t2 for phase 2)
  tracked by stochastic approximation (Robbins-Monro in log space) so that the
  phase-1 rejection rate converges to beta and the phase-2 pair rate to
  alpha+beta. Each candidate is then assigned by an O(1) comparison, with no
  sort and no dependence on order statistics of a small batch.
  ``threshold_lr`` is a constant step (default 0.05) or "rm" for the decreasing
  Robbins-Monro step 1/(t+20)^0.7. The update standardizes the rate error, so
  its gain grows like sqrt(B): with a constant step it is unstable for
  realistic batch sizes and settles into a 2-cycle of +-5*lr/2 in log t2,
  which biases the training-time phase-2 rate (finalization keeps the returned
  budgets exact). "rm" converges.

Finalization (``finalize=True``): the last epoch records each row's m candidate
distances (no extra distance computation), then one exact *global* NEO
selection over those n*m pairs fixes the memberships, which meets the alpha*n /
beta*n constraints of objective (2.3) exactly, and every centroid becomes the
mean of its members (the NEO analogue of e-means' last-epoch mean).

Why the e-means step law transfers unchanged: overlap multiplies every count
n_j (and so every mass N_j) by about (1+alpha). The EMA move of a centroid,
c += (a n_j / N_j') (s_j / n_j - c), depends only on the ratio n_j / N_j', so
a uniform scaling of the counts cancels. B and alpha0 are therefore taken from
the e-means laws with n = number of rows.
"""

import math
import numbers
import time

import numpy as np
import scipy.sparse as sp

from . import _recipe as R
from ._assign import faiss, neo_select, stochastic_round, threshold_select, topm_search
from .neo_kmeans import cluster_means

__all__ = ["NeoEmeans", "default_m", "exact_global_select", "choose_cost_splits",
           "choose_mass_splits", "choose_separation_splits", "close_centroid_pairs",
           "split_offsets", "overlap_adjust", "weighted_means",
           "split_primary"]


# threshold_lr="rm": eta_t = 1 / (t + RM_T0) ** RM_POWER (sum eta = inf, sum eta^2 < inf)
RM_T0, RM_POWER = 20, 0.7

# removal_cost="auto": overlap-aware removal cost from this alpha on (see NeoEmeans)
AUTO_NEO_COST_MIN_ALPHA = 0.5


def default_m(k, alpha, beta):
    """Candidates per row: enough for the expected overlap, at least 2
    (the second nearest distance feeds cost-based revival)."""
    if alpha == 0 and beta == 0:  # plain e-means: nearest + second nearest (revival)
        return int(min(k, 2))
    return int(min(k, max(4, math.ceil(2 * (1 + alpha + beta)) + 2)))


def _select_pieces(n, pieces, n_alpha, n_beta, t2_hint=None):
    """NEO two-phase selection over candidate blocks.

    ``pieces`` is a list of (rows, dist, idx); a row's candidates live in the
    last piece that lists it (earlier copies are ignored). Returns one mask
    per piece and the phase-2 cut-off.
    """
    owner = np.full(n, -1, dtype=np.int64)
    for p, (rows, _, _) in enumerate(pieces):
        owner[rows] = p
    d1 = np.full(n, np.inf, dtype=np.float32)
    for p, (rows, dist, _) in enumerate(pieces):
        live = owner[rows] == p
        d1[rows[live]] = dist[live, 0]
    n_beta = int(min(max(n_beta, 0), n))
    n1 = n - n_beta
    primary = np.zeros(n, dtype=bool)
    if n1 >= n:
        primary[:] = np.isfinite(d1)
    elif n1 > 0:
        first = np.argpartition(d1, n1 - 1)[:n1]
        primary[first[np.isfinite(d1[first])]] = True
    masks, rems = [], []
    for p, (rows, dist, _) in enumerate(pieces):
        live = owner[rows] == p
        mask = np.zeros(dist.shape, dtype=bool)
        mask[:, 0] = primary[rows] & live
        masks.append(mask)
        rem = np.where(mask | ~live[:, None], np.inf, dist)
        rems.append(rem.ravel())
    n2 = int(max(n_alpha, 0)) + n_beta
    t2 = -np.inf
    if n2 > 0:
        pool = np.concatenate(rems) if len(rems) > 1 else rems[0]
        from ._assign import _smallest
        sel = _smallest(pool, n2, t2_hint)
        if sel.size:
            t2 = float(pool[sel].max())
        if sel.size < n2:  # budget not filled from these candidates: any unseen pair is needed
            t2 = np.inf
        offsets = np.cumsum([0] + [r.size for r in rems])
        for p in range(len(pieces)):
            part = sel[(sel >= offsets[p]) & (sel < offsets[p + 1])] - offsets[p]
            masks[p].ravel()[part] = True
    return masks, owner, t2


def exact_global_select(dist, idx, k, n_alpha, n_beta, search_rows, adjust=None):
    """Global NEO selection on stored candidates, made exact by widening.

    A row whose m candidates are all selected may be missing a pair (its
    (m+1)-th distance could be under the phase-2 cut-off). Only those rows
    get their candidates recomputed with twice the width (``search_rows(rows,
    width)`` returns (dist, idx) for them), held in a separate block, and the
    selection is redone, until no row is saturated or the width reaches k.
    Memory grows with the number of saturated rows only. Without saturation
    the result equals Algorithm 1 over all n*k pairs.

    ``adjust(dist, idx)`` (optional) maps raw candidate distances to selection
    costs >= raw (excluded pairs: inf), e.g. the overlap exclusion of
    ``NeoEmeans``. A row is then re-searched when every finite candidate is
    selected and its raw m-th distance is below the phase-2 cut-off, since a
    further candidate costs at least its raw distance.

    Returns (U, info): U is the (n, k) boolean CSR membership matrix in the
    row order of ``dist``.
    """
    n = dist.shape[0]
    raw_last = [dist[:, -1]]
    if adjust is not None:
        dist = adjust(dist, idx)
    pieces = [(np.arange(n), dist, idx)]
    widened = 0
    t2 = None
    while True:
        masks, owner, t2 = _select_pieces(n, pieces, n_alpha, n_beta, t2)
        sat_rows, widths = [], []
        for p, (rows, d_, _) in enumerate(pieces):
            if d_.shape[1] >= k:
                continue
            if adjust is None:
                full = masks[p].all(axis=1)
            else:  # excluded pairs are inf; an unseen candidate costs >= its raw distance
                full = ((masks[p] | ~np.isfinite(d_)).all(axis=1)
                        & (raw_last[p] <= (t2 if t2 is not None else np.inf)))
            s_ = full & (owner[rows] == p)
            if s_.any():
                sat_rows.append(rows[s_])
                widths.append(min(k, 2 * d_.shape[1]))
        if not sat_rows:
            break
        for rows_, w in zip(sat_rows, widths):
            d_new, i_new = search_rows(rows_, w)
            d_new = d_new.astype(np.float32, copy=False)
            raw_last.append(d_new[:, -1])
            if adjust is not None:
                d_new = adjust(d_new, i_new)
            pieces.append((rows_, d_new, i_new))
            widened += len(rows_)
    rr, cc = [], []
    for p, (rows, _, ids) in enumerate(pieces):
        r_, c_ = np.nonzero(masks[p])
        rr.append(rows[r_])
        cc.append(ids[r_, c_])
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    U = sp.csr_matrix((np.ones(rr.size, dtype=bool), (rr, cc)), shape=(n, k))
    info = dict(t2=t2, saturated=0, widened_rows=widened, phase2=int(rr.size - (n - n_beta)),
                max_width=max(p[1].shape[1] for p in pieces), pieces=len(pieces))
    return U, info


def split_primary(x, centroids, U):
    """Split memberships into primary (nearest assigned centroid) and secondary."""
    coo = sp.coo_matrix(U)
    order = np.lexsort((coo.col, coo.row))
    r, c = coo.row[order], coo.col[order]
    dd = np.empty(r.size, dtype=np.float64)
    for b in range(0, r.size, 1 << 20):
        diff = x[r[b:b + (1 << 20)]] - centroids[c[b:b + (1 << 20)]]
        dd[b:b + (1 << 20)] = np.einsum("ij,ij->i", diff, diff)
    o = np.lexsort((dd, r))  # per row, nearest first
    r, c = r[o], c[o]
    first = np.ones(r.size, dtype=bool)
    first[1:] = r[1:] != r[:-1]
    shape = U.shape
    P = sp.csr_matrix((np.ones(first.sum(), np.float32), (r[first], c[first])), shape=shape)
    S = sp.csr_matrix((np.ones((~first).sum(), np.float32), (r[~first], c[~first])), shape=shape)
    return P, S


def likelihood_weight(d_sec, d_prim, s2):
    """Gaussian likelihood ratio p(x | secondary) / p(x | primary), in [0, 1]."""
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.exp(-np.maximum(d_sec - d_prim, 0) / np.maximum(2 * s2, 1e-30))
    return np.nan_to_num(w, nan=0.0).astype(np.float32)


def weighted_means(x, centroids, U, secondary_weight, previous=None, spread2=None):
    """Cluster means with weighted secondary memberships.

    ``secondary_weight`` is a number in [0, 1], or "likelihood": each secondary
    membership (i, j) then weighs exp(-(d_ij - d_ip) / (2 s^2)) with p the
    row's primary centroid and s^2 = (s_j^2 + s_p^2) / 2 from ``spread2``.
    """
    if secondary_weight == 1.0:
        return cluster_means(x, U, previous=previous)
    P, S = split_primary(x, centroids, U)
    if secondary_weight == "likelihood":
        Sc = S.tocoo()
        # rows with a secondary always have a primary: P has one entry per such row
        prow = np.repeat(np.arange(P.shape[0]), np.diff(P.indptr))
        pcol = np.full(P.shape[0], -1, dtype=np.int64)
        pcol[prow] = P.indices
        prim = pcol[Sc.row]
        dsec = np.einsum("ij,ij->i", x[Sc.row] - centroids[Sc.col], x[Sc.row] - centroids[Sc.col])
        dpri = np.einsum("ij,ij->i", x[Sc.row] - centroids[prim], x[Sc.row] - centroids[prim])
        s2 = 0.5 * (spread2[Sc.col] + spread2[prim])
        S = sp.csr_matrix((likelihood_weight(dsec, dpri, s2), (Sc.row, Sc.col)), shape=S.shape)
        W = P + S
    else:
        W = P + np.float32(secondary_weight) * S
    counts = np.asarray(W.sum(axis=0)).ravel()
    means = np.asarray(W.T @ x, dtype=np.float64) / np.maximum(counts, 1e-30)[:, None]
    if previous is not None:
        empty = counts <= 0
        means[empty] = previous[empty]
    return means.astype(np.float32), counts


def overlap_adjust(dist, idx, centroids, spread2, mode, strength=1.0, chunk=16384):
    """Selection costs for secondary candidates (columns >= 1) of each row.

    gap_jp = |c_j - c_p| between candidate j and the row's nearest centroid p,
    s^2 = (s_j^2 + s_p^2) / 2 the per-dimension within-cluster variance.
    "bimodal": exclude (inf) when gap < 2 s. An equal mixture of two
    Gaussians with standard deviation s is bimodal iff their means are more
    than 2 s apart, so overlap is only allowed between distinct clusters.
    "penalty": add strength * d * s^2 * exp(-gap^2 / (8 s^2)) instead (a soft
    version of the same rule, on the scale of a typical squared distance).
    """
    n, m = dist.shape
    out = np.array(dist, dtype=np.float32, copy=True)
    if m < 2:
        return out
    cn = np.einsum("ij,ij->i", centroids, centroids)
    d = centroids.shape[1]
    for b in range(0, n, chunk):
        p = idx[b:b + chunk, 0]
        q = idx[b:b + chunk, 1:]
        dot = np.einsum("bmd,bd->bm", centroids[q], centroids[p])
        gap2 = np.maximum(cn[q] + cn[p][:, None] - 2 * dot, 0)
        s2 = 0.5 * (spread2[q] + spread2[p][:, None])
        blk = out[b:b + chunk, 1:]
        if mode == "bimodal":
            blk[gap2 < 4 * s2] = np.inf
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                pen = strength * d * s2 * np.exp(-gap2 / np.maximum(8 * s2, 1e-30))
            blk += np.nan_to_num(pen, nan=0.0).astype(np.float32)
    return out


def spread2_from(D1, D1n, d):
    """Per-dimension within-cluster variance from EMA sums of primary d1 and counts."""
    ok = D1n > 1e-12
    glob = D1[ok].sum() / max(D1n[ok].sum(), 1e-12) if ok.any() else 0.0
    s = np.where(ok, D1 / np.where(ok, D1n, 1.0), glob)
    return (s / d).astype(np.float32)


def _check_input(x, d, k):
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError("x must have shape (n, %d), got %s" % (d, tuple(x.shape)))
    if x.shape[0] < k:
        raise ValueError("need at least k=%d rows, got %d" % (k, x.shape[0]))
    if not np.isfinite(x).all():
        raise ValueError("x contains NaN or infinite values")


def _epoch_seed(seed, iteration):
    s = (seed * 1000003 + iteration) % 2 ** 32
    if s == seed % 2 ** 32:
        s = (s + 0x9E3779B9) % 2 ** 32
    return s


# -- statistics kernels: faiss when available, NumPy otherwise ---------------

def _cluster_sums(x, labels, k, out):
    """out[:, :d] += per-cluster sums, out[:, d] += counts (out is float32)."""
    if faiss is not None:
        x = np.ascontiguousarray(x, dtype=np.float32)
        labels = np.ascontiguousarray(labels, dtype=np.int64)
        faiss.accumulate_cluster_sums(x.shape[1], len(labels), k,
                                      faiss.swig_ptr(x), faiss.swig_ptr(labels),
                                      faiss.swig_ptr(out))
        return
    d = x.shape[1]
    out[:, d] += np.bincount(labels, minlength=k)
    M = sp.csr_matrix((np.ones(len(labels), np.float32), (labels, np.arange(len(labels)))),
                      shape=(k, len(labels)))
    out[:, :d] += M @ x


def _removal_stats(x, labels, d1, d2, centroids, axes, out):
    """Per cluster: sum of p*y (Oja axis term) and of d2 - d1 (removal cost)."""
    k, d = centroids.shape
    if faiss is not None:
        args = [np.ascontiguousarray(a, dtype=t) for a, t in (
            (x, np.float32), (labels, np.int64), (d1, np.float32), (d2, np.float32))]
        faiss.accumulate_removal_stats(d, len(labels), k, *map(faiss.swig_ptr, (
            *args, centroids, axes, out)))
        return
    labels = np.asarray(labels, dtype=np.int64)
    y = x - centroids[labels]
    p = np.einsum("ij,ij->i", y, axes[labels])
    # Scatter-add as a sparse product (np.add.at is ~10x slower).
    M = sp.csr_matrix((p.astype(np.float32), (labels, np.arange(len(labels)))),
                      shape=(k, len(labels)))
    out[:, :d] += M @ y
    diff = (d2 - d1).astype(np.float64)
    diff[~np.isfinite(diff)] = 0
    out[:, d] += np.bincount(labels, weights=diff, minlength=k).astype(np.float32)


def neo_removal_gain(dist, mask):
    """Removal cost contribution of every selected (row, candidate) pair.

    Removing centroid j drops each membership (i, j). The objective then pays
    for a replacement pair: if row i keeps another membership, the freed budget
    unit goes to the globally cheapest unselected pair, which costs about the
    phase-2 cut-off tau (here the largest selected non-primary distance); if
    (i, j) was row i's only membership, i moves to its next unselected
    candidate. Gain = max(replacement - d_ij, 0). With alpha = beta = 0 every
    row has one membership and this is e-means' d2 - d1.
    Returns a (B, m) float32 matrix, zero for unselected pairs.
    """
    B = dist.shape[0]
    deg = mask.sum(axis=1)
    sec = mask[:, 1:]
    tau = float(dist[:, 1:][sec].max()) if sec.any() else np.inf
    unsel = ~mask
    first = unsel.argmax(axis=1)
    d_next = np.where(unsel.any(axis=1), dist[np.arange(B), first], np.inf)
    repl = np.where(deg >= 2, tau, d_next)
    with np.errstate(invalid="ignore"):
        gain = repl[:, None] - dist
    ok = mask & np.isfinite(gain)
    return np.where(ok, np.maximum(gain, 0), 0).astype(np.float32)


def likelihood_removal_gain(dist, idx, mask, s2):
    """Removal cost of every selected pair under the likelihood-weighted objective.

    The objective of ``secondary_weight="likelihood"`` charges a membership (i, j)
    w_ij * d_ij, with w = 1 for the row's primary (column 0) and the Gaussian
    likelihood ratio for secondaries. The freed budget unit is priced at the
    weighted cost of the marginal pair (the selected secondary with the largest
    distance): price = w_tau * tau. Removing centroid j changes the objective by
      secondary (i, j):          price - w_ij d_ij
      primary, row keeps l:      price - d_ij + (1 - w_il) d_il   (l is promoted)
      primary, only membership:  d_next - d_ij                    (e-means d2 - d1)
    Not clipped: a negative cost (e.g. a near-duplicate centroid, whose shared
    memberships have w ~ 1) means removing j lowers the objective. This
    interpolates between "primary" (price 0, separated clusters: w_tau ~ 0) and
    "neo" (price tau, heavy overlap: w_tau ~ 1).
    Returns a (B, m) float32 matrix, zero for unselected pairs.
    """
    B, m = dist.shape
    w = np.ones((B, m), dtype=np.float32)
    if m > 1:
        w[:, 1:] = likelihood_weight(dist[:, 1:], dist[:, :1],
                                     0.5 * (s2[idx[:, 1:]] + s2[idx[:, :1]]))
    sec = mask.copy()
    sec[:, 0] = False
    if sec.any():
        r, c = np.nonzero(sec)
        t = np.argmax(np.where(np.isfinite(dist[r, c]), dist[r, c], -np.inf))
        price = float(w[r[t], c[t]]) * float(dist[r[t], c[t]])
    else:
        price = np.inf
    deg = mask.sum(axis=1)
    gain = np.zeros((B, m), dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        gain[sec] = price - (w * dist)[sec]
        rows = np.arange(B)
        prim = mask[:, 0]
        multi = prim & (deg >= 2)
        if multi.any():
            l = sec.argmax(axis=1)  # nearest selected secondary (columns are sorted)
            dl, wl = dist[rows, l], w[rows, l]
            gain[multi, 0] = (price - dist[multi, 0] + (1 - wl[multi]) * dl[multi])
        single = prim & (deg == 1)
        if single.any():
            unsel = ~mask
            first = unsel.argmax(axis=1)
            d_next = np.where(unsel.any(axis=1), dist[rows, first], np.inf)
            gain[single, 0] = d_next[single] - dist[single, 0]
    gain[~(mask & np.isfinite(gain))] = 0
    return gain.astype(np.float32)


def _update_axes(touched, weight, batch, stats, axes):
    d = axes.shape[1]
    if faiss is not None:
        touched = np.ascontiguousarray(touched, dtype=np.int64)
        faiss.update_removal_axes(d, len(touched), faiss.swig_ptr(touched), float(weight),
                                  *map(faiss.swig_ptr, (batch, stats, axes)))
        return
    u = stats[touched, :d] + np.float32(weight) * batch[touched, :d]
    stats[touched, :d] = u
    norm = np.linalg.norm(u.astype(np.float64), axis=1)
    ok = norm > 0
    axes[touched[ok]] = (u[ok] / norm[ok, None]).astype(np.float32)
    batch[touched] = 0


def choose_cost_splits(removal, usage, axis_norm):
    """Cost-based revival (e-means default): move centroids whose removal cost
    R_j (EMA of d2 - d1 over their primary rows) is <= 0 or below 0.3 x the
    median onto the donors with the longest axes, while the split gain
    (2/pi)|U_l| pays for R_j. Ported from faiss/contrib/e_means (MIT)."""
    cand = np.flatnonzero((removal <= 0) | (removal < R.REMOVAL_THRESHOLD * np.median(removal)))
    if len(cand) == 0:
        return None, None
    kept = cand[np.argsort(removal[cand], kind="stable")]
    donors = usage > 0
    donors[kept] = False
    donors = np.flatnonzero(donors)
    donors = donors[np.argsort(-axis_norm[donors].astype(np.float32), kind="stable")]
    n = min(len(kept), len(donors))
    donors, kept = donors[:n], kept[:n]
    gain = R.SPLIT_GAIN * axis_norm[donors].astype(np.float32).astype(np.float64)
    pays = (removal[kept] <= 0) | (gain > removal[kept])
    n = int(np.cumprod(pays).sum())
    return (donors[:n], kept[:n]) if n else (None, None)


def choose_mass_splits(usage, tau, k, rng):
    """Mass-based revival: revive N_j < tau * mean(N), donors sampled by mass."""
    thr = np.float32(usage.sum(dtype=np.float32) * np.float32(tau) / k)
    unused = usage < thr
    donors = (~unused) & (usage > 0)
    nsplit = min(int(unused.sum()), int(donors.sum()))
    if nsplit == 0:
        return None, None
    u = np.maximum(rng.random_sample(k), np.finfo(np.float64).tiny)
    keys = np.full(k, -np.inf)
    keys[donors] = np.log(usage[donors]) - np.log(-np.log(u[donors]))
    return np.argsort(keys)[-nsplit:][::-1], np.flatnonzero(unused)[:nsplit]


def close_centroid_pairs(centroids, spread2, min_separation, chunk=1024):
    """Centroid pairs closer than the minimum-separation floor.

    The floor for a pair (i, j) is ``min_separation * r_ij`` with
    ``r_ij = sqrt(d * (s_i^2 + s_j^2) / 2)``, where ``s_i^2`` is the per-dimension
    within-cluster variance ``spread2[i]`` and ``d`` the dimension. ``sqrt(d) * s_i`` is
    the RMS distance of a cluster's members to its centre, so ``min_separation`` is the
    centre-to-centre distance in units of the typical cluster radius. Equivalently the
    pair is flagged when
    ``|c_i - c_j|^2 <= min_separation^2 * d * (s_i^2 + s_j^2) / 2``. Unlike a floor in
    per-dimension standard deviations, one value means the same thing in any dimension.

    Returns (i, j, ratio) with i < j and ratio = |c_i - c_j|^2 / floor^2 <= 1, sorted
    by ratio (closest first).
    """
    C = np.asarray(centroids, dtype=np.float64)
    s2 = np.asarray(spread2, dtype=np.float64)
    k = len(C)
    cn = np.einsum("ij,ij->i", C, C)
    out_i, out_j, out_r = [], [], []
    for b in range(0, k, chunk):
        e = min(b + chunk, k)
        gap2 = np.maximum(cn[b:e, None] + cn[None, :] - 2.0 * (C[b:e] @ C.T), 0.0)
        floor2 = (min_separation ** 2) * C.shape[1] * 0.5 * (s2[b:e, None] + s2[None, :])
        bad = gap2 <= floor2
        bad &= np.arange(k)[None, :] > np.arange(b, e)[:, None]  # i < j, no diagonal
        ii, jj = np.nonzero(bad)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(floor2[ii, jj] > 0, gap2[ii, jj] / floor2[ii, jj], 0.0)
        out_i.append(ii + b)
        out_j.append(jj)
        out_r.append(r)
    i, j, r = (np.concatenate(a) for a in (out_i, out_j, out_r))
    order = np.argsort(r, kind="stable")
    return i[order].astype(np.int64), j[order].astype(np.int64), r[order]


def choose_separation_splits(centroids, usage, spread2, min_separation, axis_norm, rng,
                             exclude=None):
    """Minimum-separation guard: free the lighter centroid of each too-close pair.

    Pairs come from ``close_centroid_pairs``, closest first. For each pair neither
    of whose members is already freed or in ``exclude``, the centroid with the lower
    mass ``usage`` (the higher index on a tie) is freed. Each freed centroid is
    re-seeded on a donor chosen by the revival rule in use: with ``axis_norm`` given
    (cost-based revival) the donors with the longest axes, otherwise (mass-based
    revival) donors sampled by mass. Donors are centroids with mass > 0 that are
    not freed. Returns (donors, freed) arrays of equal length, or (None, None).
    """
    i, j, _ = close_centroid_pairs(centroids, spread2, min_separation)
    if len(i) == 0:
        return None, None
    blocked = np.zeros(len(usage), dtype=bool)
    if exclude is not None and len(exclude):
        blocked[exclude] = True
    freed = np.zeros(len(usage), dtype=bool)
    order = []
    for a, b in zip(i.tolist(), j.tolist()):
        if blocked[a] or blocked[b] or freed[a] or freed[b]:
            continue
        v = a if usage[a] < usage[b] else b  # lighter one; the later index on a tie
        freed[v] = True
        order.append(v)
    ok = (usage > 0) & ~freed & ~blocked
    n = min(len(order), int(ok.sum()))
    if n == 0:
        return None, None
    victims = np.asarray(order[:n], dtype=np.int64)
    if axis_norm is not None:
        donors = np.flatnonzero(ok)
        donors = donors[np.argsort(-np.asarray(axis_norm)[donors].astype(np.float32),
                                   kind="stable")][:n]
    else:
        u = np.maximum(rng.random_sample(len(usage)), np.finfo(np.float64).tiny)
        keys = np.full(len(usage), -np.inf)
        keys[ok] = np.log(usage[ok]) - np.log(-np.log(u[ok]))
        donors = np.argsort(keys)[-n:][::-1]
    return donors.astype(np.int64), victims


def split_offsets(centroids, norm, mass, axes, cost):
    """Donor/child positions c -/+ s u, s = sqrt(2 |U| / (pi N))."""
    C = centroids.astype(np.float64)
    offset = 0.0
    if cost:
        valid = (norm > 0) & (mass > 0) & np.isfinite(norm) & np.isfinite(mass)
        spread = np.sqrt(2.0 * np.where(valid, norm / np.where(valid, mass, 1.0), 0.0) / np.pi)
        offset = spread[:, None] * axes.astype(np.float64)
    donor = (C - offset).astype(np.float32)
    child = (C + offset).astype(np.float32)
    same = (donor == child).all(axis=1)  # separate coincident copies
    child[same, 0] = np.nextafter(child[same, 0], np.float32(np.inf))
    return donor, child


class NeoEmeans:
    """Mini-batch NEO-K-Means with e-means EMA centroid updates.

    Parameters
    ----------
    d, k : dimension and number of clusters.
    alpha, beta : NEO overlap and outlier fractions (objective 2.3).
    nepochs : epoch budget T (fractional allowed).
    batch_size, alpha0, batch_law : e-means recipe; None/"auto" uses its laws.
    m : candidate centroids per row (default ``default_m``). m = k is exact.
    adaptive_m : double m after an epoch whose batches saturated more than
        ``saturation_tol`` of their rows (all m candidates selected).
    assign_mode : "batch" or "threshold" (see module docstring).
    threshold_lr : step of the threshold-mode cut-off updates: a constant
        (default 0.05, the released behaviour) or "rm" for the decreasing
        Robbins-Monro step 1/(t+20)^0.7, which converges (research option).
    revival : "cost" (e-means default), "mass", or None.
    min_separation : None (default, no change) or a float > 0. Minimum-separation guard
        against duplicate ("ghost") centroids, checked with the revival (every
        ``CHECK_UNUSED_EVERY`` updates, and not in the last epoch unless
        ``revive_last_epoch``). Two centroids i, j are too close when
        ``|c_i - c_j| <= min_separation * r_ij``, ``r_ij = sqrt(d * (s_i^2 + s_j^2) / 2)``,
        s_i^2 the per-dimension within-cluster variance (see ``spread2``), d the
        dimension: the separation in units of the typical cluster radius (``sqrt(d) * s``
        is the RMS distance of members to their centre), so one value works in any
        dimension. Start around 0.3 to 0.5 and watch ``n_separated``: a floor above the
        real separation re-seeds centroids over and over. The lighter centroid
        (lower mass) of each close pair is
        freed and re-seeded as a split of a donor picked by the revival rule, so k is
        unchanged. Needs ``revival`` "cost" or "mass".
    removal_cost : "auto" (default), "neo" (overlap-aware, see
        ``neo_removal_gain``) or "primary" (e-means' d2 - d1 on primary
        memberships only). Identical when alpha = beta = 0. "auto" uses
        "primary" below alpha = 0.5 and "neo" above: at low overlap the NEO
        accounting makes duplicate centroids look expensive to remove (their
        shared memberships are cheap) and revival stalls (F1 0.91 vs 0.96 at
        n=1e6, k=256, alpha=0.1); at high overlap the primary-only cost churns
        clusters (F1 0.340 vs 0.357 on yeast, alpha=3.2). With ``secondary_weight=0``
        (also the default of ``overlap="auto"``) "auto" is always "primary". "likelihood" prices
        memberships with the weights of ``secondary_weight="likelihood"`` (see
        ``likelihood_removal_gain``); research option.
    secondary_weight : weight of secondary memberships (all but a row's nearest
        assigned centroid) in the centroid updates and final means. 1 is
        NEO-K-Means; 0 learns centroids from primary memberships only while
        the NEO selection (and its exact budgets) is unchanged. None (default)
        means 1, or 0 with ``overlap="auto"``.
    overlap : "budget" (default) makes exactly round(alpha * n) extra
        memberships, as NEO-K-Means. "auto" (experimental) decides each row's
        extra memberships from the data after training, with alpha as a
        ceiling, so separated clusters get no forced overlap and no duplicate
        ("ghost") clusters. If the data give no more extras than chance, no row
        gets any (checked with ``secondary_weight=0``, the default here). It
        suits separated or lightly overlapping data; with heavy overlap it
        tends to assign fewer memberships than the truth. See
        ``neo_e_means._overlap`` and ``ghost_pairs``.
    overlap_exclusion : None, "bimodal" or "penalty" (see ``overlap_adjust``):
        restrict secondary memberships to centroids that are distinct from the
        row's primary centroid (more than 2 s apart, s the per-dimension
        within-cluster spread), hard or as a soft penalty.
    exclusion_strength : penalty scale for overlap_exclusion="penalty".
    finalize : exact global NEO assignment on last-epoch candidates + means.
    refine_iters : extra full-batch NEO-K-Means iterations after training.
    backend : "auto" (= "numpy"), "numpy" or "faiss" for the CPU top-m search.
    """

    def __init__(self, d, k, alpha=0.0, beta=0.0, nepochs=5, *, batch_size=None,
                 alpha0=None, batch_law="auto", m=None, assign_mode="batch",
                 revival="cost", unused_threshold=R.UNUSED_THRESHOLD,
                 revive_last_epoch=False, finalize=True, refine_iters=0,
                 threshold_lr=0.05, adaptive_m=False, saturation_tol=0.01,
                 removal_cost="auto", secondary_weight=None, overlap_exclusion=None,
                 exclusion_strength=1.0, min_separation=None,
                 backend="auto", seed=1234, verbose=False, overlap="budget"):
        if overlap not in ("budget", "auto"):
            raise ValueError("overlap must be 'budget' or 'auto'")
        self.overlap = overlap
        if secondary_weight is None:
            secondary_weight = 0.0 if overlap == "auto" else 1.0
        if assign_mode not in ("batch", "threshold"):
            raise ValueError("assign_mode must be 'batch' or 'threshold'")
        if revival not in ("cost", "mass", None):
            raise ValueError("revival must be 'cost', 'mass' or None")
        if min_separation is not None:
            if (isinstance(min_separation, bool) or not isinstance(min_separation, numbers.Real)
                    or not math.isfinite(min_separation) or min_separation <= 0):
                raise ValueError("min_separation must be None or a finite number > 0")
            if revival is None:
                raise ValueError("min_separation needs revival='cost' or 'mass' "
                                 "(it re-seeds freed centroids with the revival split)")
            min_separation = float(min_separation)
        self.min_separation = min_separation
        if not (0 <= beta < 1) or alpha < 0:
            raise ValueError("need alpha >= 0 and 0 <= beta < 1")
        self.d, self.k = int(d), int(k)
        self.alpha, self.beta = float(alpha), float(beta)
        self.nepochs = nepochs
        self.batch_size, self.alpha0, self.batch_law = batch_size, alpha0, batch_law
        self.m = default_m(self.k, self.alpha, self.beta) if m is None else int(min(m, k))
        self.assign_mode = assign_mode
        self.revival = revival if self.k > 1 else None
        if self.revival == "cost" and self.m < 2:
            raise ValueError("cost-based revival needs m >= 2")
        self.unused_threshold = unused_threshold
        self.revive_last_epoch = revive_last_epoch
        if removal_cost not in ("auto", "neo", "primary", "likelihood"):
            raise ValueError("removal_cost must be 'auto', 'neo', 'primary' or 'likelihood'")
        if removal_cost == "auto":
            # centroids that ignore secondary memberships need the cost that ignores them too:
            # "neo" protects duplicates through their shared memberships and revival stalls
            removal_cost = ("neo" if self.alpha >= AUTO_NEO_COST_MIN_ALPHA
                            and secondary_weight != 0 else "primary")
        self.removal_cost = removal_cost
        if secondary_weight != "likelihood" and not 0.0 <= float(secondary_weight) <= 1.0:
            raise ValueError("secondary_weight must be in [0, 1] or 'likelihood'")
        if overlap_exclusion not in (None, "bimodal", "penalty"):
            raise ValueError("overlap_exclusion must be None, 'bimodal' or 'penalty'")
        self.secondary_weight = (secondary_weight if secondary_weight == "likelihood"
                                 else float(secondary_weight))
        self.overlap_exclusion = overlap_exclusion
        self.exclusion_strength = float(exclusion_strength)
        self.finalize = finalize
        self.refine_iters = int(refine_iters)
        if threshold_lr != "rm":
            threshold_lr = float(threshold_lr)
        self.threshold_lr = threshold_lr
        self.adaptive_m, self.saturation_tol = bool(adaptive_m), float(saturation_tol)
        self.backend = backend
        self.seed = int(seed)
        self.verbose = verbose
        self.centroids = self.U = None
        self.n_splits = 0
        self.overlap_info = None

    def _apply_overlap(self, x):
        """overlap="auto": replace the budgeted memberships by data-decided ones."""
        if self.overlap != "auto" or self.U is None:
            return
        from ._overlap import AUTO_MIN_EXCESS, auto_overlap
        keep = np.diff(self.U.indptr) > 0          # keep NEO's beta n outliers
        # overlap in training moves the centroids off their clusters, and a reflection about
        # them is then no reference without overlap: no check against chance in that case
        need = AUTO_MIN_EXCESS if self.secondary_weight == 0 else 0
        backend = self.backend if self.backend in ("numpy", "faiss") else "auto"
        info = {}
        self.U, eps, logv = auto_overlap(x, self.centroids, keep, self.alpha, backend=backend,
                                         min_excess=need, info=info)
        self._auto_logv = logv
        n = x.shape[0]
        self.overlap_info = dict(eps=eps, extra_per_row=(self.U.nnz - int(keep.sum())) / n, **info)

    # -- assignment ---------------------------------------------------------

    def _select_batch(self, dist, idx, rng):
        B = dist.shape[0]
        nb = stochastic_round(self.beta * B, rng)
        na = stochastic_round((self.alpha + self.beta) * B, rng) - nb
        hint = None if self._t2_prev is None else 1.05 * self._t2_prev
        mask, info = neo_select(dist, idx, na, nb, return_info=True, t2_hint=hint)
        if np.isfinite(info["t2"]):
            self._t2_prev = info["t2"]
        return mask, info

    def _select(self, dist, idx, rng):
        if self.assign_mode == "batch":
            mask, info = self._select_batch(dist, idx, rng)
            return mask, info["saturated"]
        B = dist.shape[0]
        if self._t1 is None:  # bootstrap the cut-offs from the first batch
            mask, info = self._select_batch(dist, idx, rng)
            self._log_t1 = math.log(max(info["t1"], 1e-30)) if self.beta > 0 else math.inf
            self._log_t2 = (math.log(max(info["t2"], 1e-30))
                            if np.isfinite(info["t2"]) else -math.inf)
            self._t1 = True
            return mask, int(mask.all(axis=1).sum())
        # keep the cut-offs inside the float32 range of the distances
        for name in ("_log_t1", "_log_t2"):
            v = getattr(self, name)
            if np.isfinite(v):
                setattr(self, name, min(max(v, -69.0), 88.0))
        t1 = math.exp(self._log_t1) if np.isfinite(self._log_t1) else math.inf
        t2 = math.exp(self._log_t2) if np.isfinite(self._log_t2) else -math.inf
        mask = threshold_select(dist, t1, t2)
        lr = self._threshold_step()
        if self.beta > 0:
            rate1 = float(np.mean(dist[:, 0] > t1))
            z = (rate1 - self.beta) / math.sqrt(self.beta * (1 - self.beta) / B)
            self._log_t1 += lr * float(np.clip(z, -5, 5))
        target2 = self.alpha + self.beta
        if target2 > 0:
            phase1 = dist[:, 0] <= t1
            rate2 = (mask.sum() - phase1.sum()) / B
            z = (rate2 - target2) / math.sqrt(target2 / B)
            if not np.isfinite(self._log_t2):
                self._log_t2 = math.log(max(float(dist[:, 0].max()), 1e-30))
            self._log_t2 -= lr * float(np.clip(z, -5, 5))
        return mask, int(mask.all(axis=1).sum())

    def _threshold_step(self):
        """Step of the threshold update: constant, or Robbins-Monro 1/(t+20)^0.7."""
        self._thr_step = getattr(self, "_thr_step", 0) + 1
        if self.threshold_lr == "rm":
            return 1.0 / (self._thr_step + RM_T0) ** RM_POWER
        return self.threshold_lr

    def spread2(self):
        """Per-cluster per-dimension within-cluster variance (EMA of primary d1 / d)."""
        return spread2_from(self._D1, self._D1n, self.d)

    def _adjust(self, dist, idx):
        return overlap_adjust(dist, idx, self._C, self.spread2(), self.overlap_exclusion,
                              self.exclusion_strength)

    # -- revival (ported from faiss/contrib/e_means, MIT) ---------------------

    def _choose_splits(self, rng):
        if self.revival == "cost":
            removal = self._rstats[:, self.d].astype(np.float64)
            usage = self._N.astype(np.float64)
            axis_norm = self._axis_scale * np.linalg.norm(
                self._rstats[:, :self.d].astype(np.float64), axis=1)
            return choose_cost_splits(removal, usage, axis_norm)
        return choose_mass_splits(self._N, self.unused_threshold, self.k, rng)

    def _separate(self, rng, fresh=None):
        """Minimum-separation guard (see ``min_separation``): re-seed ghost centroids."""
        axis_norm = None
        if self.revival == "cost":
            axis_norm = self._axis_scale * np.linalg.norm(
                self._rstats[:, :self.d].astype(np.float64), axis=1)
        fresh = np.zeros(0, dtype=np.int64) if fresh is None else fresh
        src, tgt = choose_separation_splits(
            self._C, self._N.astype(np.float64), self.spread2(), self.min_separation,
            axis_norm, rng, exclude=np.concatenate([self._recent, fresh]))
        # centroids split now or at the previous check get one check interval to move apart
        self._recent = fresh if src is None else np.concatenate([fresh, src, tgt])
        if src is not None:
            self._apply_splits(src, tgt)
            self.n_separated += len(src)

    def _apply_splits(self, source, target):
        cost = self.revival == "cost"
        norm = (self._axis_scale * np.linalg.norm(self._rstats[source, :-1].astype(np.float64), axis=1)
                if cost else None)
        donor, child = split_offsets(self._C[source], norm, self._N[source].astype(np.float64),
                                     self._axes[source] if cost else None, cost)
        half = self._N[source] / 2.0
        self._N[source] = half
        self._C[source] = donor
        self._N[target] = half
        self._C[target] = child
        self._D1[source] /= 2
        self._D1[target] = self._D1[source]
        self._D1n[source] /= 2
        self._D1n[target] = self._D1n[source]
        if self.revival == "cost":
            self._rstats[source] /= 2
            self._rstats[target] = self._rstats[source]
            self._axes[target] = self._axes[source]
        self.n_splits += len(source)

    # -- training -------------------------------------------------------------

    def train(self, x, init_centroids=None):
        """Train on x (n, d). Returns (centroids, U) with U an (n, k) bool CSR."""
        t0 = time.perf_counter()
        x = np.ascontiguousarray(x, dtype=np.float32)
        _check_input(x, self.d, self.k)
        n, d, k, m = x.shape[0], self.d, self.k, self.m
        if init_centroids is None:
            init_centroids = x[np.random.RandomState(self.seed).permutation(n)[:k]]
        B, a0 = R.resolve_recipe(n, k, d, self.nepochs, self.batch_law,
                                 self.batch_size, self.alpha0)
        rows = R.epoch_rows(n, self.nepochs)
        steps = [-(-r // B) for r in rows]
        total = sum(steps)
        self.recipe = dict(batch_size=B, alpha0=a0, epoch_rows=rows, total_steps=total,
                           m_initial=m, assign_mode=self.assign_mode, revival=self.revival)
        rng = np.random.default_rng(self.seed)
        split_rng = np.random.RandomState(self.seed)
        self._C = np.array(init_centroids, dtype=np.float32, copy=True)
        self._N = np.full(k, R.INIT_USAGE, dtype=np.float32)
        acc = np.zeros((k, d + 1), dtype=np.float32)
        if self.revival == "cost":
            self._rstats = np.zeros((k, d + 1), dtype=np.float32)
            self._brem = np.zeros((k, d + 1), dtype=np.float32)
            ax = split_rng.standard_normal((k, d))
            self._axes = (ax / np.linalg.norm(ax, axis=1, keepdims=True)).astype(np.float32)
            self._axis_scale = 1.0
        self._t1 = None
        self._thr_step = 0
        self._t2_prev = None
        self._D1 = np.zeros(k, dtype=np.float64)   # EMA of primary d1 sums (spread)
        self._D1n = np.zeros(k, dtype=np.float64)  # EMA of primary counts
        self.n_splits = 0
        self.n_separated = 0
        self._recent = np.zeros(0, dtype=np.int64)
        plain = self.alpha == 0 and self.beta == 0  # e-means: one membership per row
        self.history = []
        last_dist = last_idx = None
        buf = np.empty((min(B, n), d), dtype=np.float32)
        step = 0
        for epoch, r in enumerate(rows):
            order = np.random.RandomState(_epoch_seed(self.seed, epoch)).permutation(n)
            last = epoch == len(rows) - 1
            if last and self.finalize:
                last_dist = np.full((n, m), np.inf, dtype=np.float32)
                last_idx = np.zeros((n, m), dtype=np.int64)
            obj, nassign, nout, nsat = 0.0, 0, 0, 0
            for b in range(0, r, B):
                ids = order[b:min(b + B, r)]
                xb = np.take(x, ids, axis=0, out=buf[:len(ids)])
                dist, idx = topm_search(xb, self._C, m, backend=self.backend)
                acc.fill(0)
                if plain:  # fast path: nearest centroid only, no gather of member rows
                    mask = None
                    _cluster_sums(xb, idx[:, 0], k, acc)
                    obj += float(dist[:, 0].sum(dtype=np.float64))
                    nassign += len(ids)
                else:
                    sel = dist if self.overlap_exclusion is None else self._adjust(dist, idx)
                    mask, sat = self._select(sel, idx, rng)
                    nsat += sat
                    rr, cc = np.nonzero(mask)
                    if self.secondary_weight == 1.0:
                        _cluster_sums(xb[rr], idx[rr, cc], k, acc)
                    else:
                        prim = cc == 0
                        _cluster_sums(xb[rr[prim]], idx[rr[prim], 0], k, acc)
                        sec = ~prim
                        if self.secondary_weight == "likelihood" and sec.any():
                            rs, cs = rr[sec], cc[sec]
                            js, ps = idx[rs, cs], idx[rs, 0]
                            s2 = self.spread2()
                            wt = likelihood_weight(dist[rs, cs], dist[rs, 0],
                                                   0.5 * (s2[js] + s2[ps]))
                            M = sp.csr_matrix((wt, (js, np.arange(rs.size))), shape=(k, rs.size))
                            acc[:, :d] += M @ xb[rs]
                            acc[:, d] += np.bincount(js, weights=wt, minlength=k).astype(np.float32)
                        elif self.secondary_weight > 0 and sec.any():
                            acc2 = np.zeros_like(acc)
                            _cluster_sums(xb[rr[sec]], idx[rr[sec], cc[sec]], k, acc2)
                            acc += np.float32(self.secondary_weight) * acc2
                    obj += float(dist[rr, cc].sum(dtype=np.float64))
                    nassign += rr.size
                    nout += int((~mask.any(axis=1)).sum())
                if last_dist is not None:
                    last_dist[b:b + len(ids)], last_idx[b:b + len(ids)] = dist, idx
                a = R.scheduled_alpha(a0, step, total)
                decay = 1.0 - a
                track = (self.overlap_exclusion is not None or self.secondary_weight == "likelihood"
                         or self.removal_cost == "likelihood") and mask is not None
                if track or self.min_separation is not None:  # per-cluster spread from primaries
                    pr = np.flatnonzero(mask[:, 0]) if mask is not None else np.arange(len(ids))
                    self._D1 *= decay
                    self._D1n *= decay
                    self._D1 += a * np.bincount(idx[pr, 0], weights=dist[pr, 0], minlength=k)
                    self._D1n += a * np.bincount(idx[pr, 0], minlength=k)
                if self.revival == "cost":
                    if plain:
                        _removal_stats(xb, idx[:, 0], dist[:, 0], dist[:, 1], self._C,
                                       self._axes, self._brem)
                    elif self.removal_cost == "primary":
                        p = np.flatnonzero(mask[:, 0])
                        _removal_stats(xb[p], idx[p, 0], dist[p, 0], dist[p, 1],
                                       self._C, self._axes, self._brem)
                    else:  # Oja axis terms from primary rows, NEO-aware removal gains
                        p = np.flatnonzero(mask[:, 0])
                        d1p = dist[p, 0]
                        _removal_stats(xb[p], idx[p, 0], d1p, d1p, self._C, self._axes,
                                       self._brem)
                        gain = (neo_removal_gain(dist, mask) if self.removal_cost == "neo"
                                else likelihood_removal_gain(dist, idx, mask, self.spread2()))
                        self._brem[:, d] += np.bincount(idx.ravel(), weights=gain.ravel(),
                                                        minlength=k).astype(np.float32)
                    self._rstats[:, d] = decay * self._rstats[:, d] + a * self._brem[:, d]
                    self._brem[:, d] = 0
                    scale = self._axis_scale * decay
                    if not scale > 2.0 ** -32:
                        self._rstats[:, :d] *= scale
                        scale = 1.0
                    self._axis_scale = scale
                    _update_axes(np.flatnonzero(acc[:, d]), a / scale, self._brem,
                                 self._rstats, self._axes)
                # EMA update, Equation 2 in (N_j, c_j) form
                counts, sums = acc[:, d], acc[:, :d]
                touched = counts > 0
                self._N *= np.float32(decay)
                mass = self._N[touched] + np.float32(a) * counts[touched]
                mean = sums[touched] / counts[touched, None]
                w = (np.float32(a) * counts[touched] / mass)[:, None]
                self._C[touched] += w * (mean - self._C[touched])
                self._N[touched] = mass
                step += 1
                if (self.revival is not None and step % R.CHECK_UNUSED_EVERY == 0
                        and (not last or self.revive_last_epoch)):
                    src, tgt = self._choose_splits(split_rng)
                    if src is not None:
                        self._apply_splits(src, tgt)
                    if self.min_separation is not None:
                        self._separate(split_rng, None if src is None
                                       else np.concatenate([src, tgt]))
            self.history.append(dict(epoch=epoch, obj=obj, assignments=nassign,
                                     outliers=nout, splits=self.n_splits, m=m, saturated=nsat,
                                     time=time.perf_counter() - t0))
            if (self.adaptive_m and m < k and epoch < len(rows) - 2
                    and nsat > self.saturation_tol * r):
                m = min(k, 2 * m)  # widen before the next epoch (not the last)
            if self.verbose:
                print("epoch %d: moving objective %.6g, %d assignments, %d unassigned, "
                      "%d splits, %.2fs" % (epoch, obj, nassign, nout, self.n_splits,
                                            time.perf_counter() - t0))
        if self.finalize:
            # candidates are stored in the last epoch's visiting order
            search = lambda rows, mm: topm_search(x[order[rows]], self._C, mm, backend=self.backend)
            if rows[-1] < n:  # fractional budget below one pass: search the unvisited rows
                rest = np.arange(rows[-1], n)
                last_dist[rest, :m], last_idx[rest, :m] = search(rest, m)
            U_visit, info = exact_global_select(
                last_dist, last_idx, k, int(round(self.alpha * n)),
                int(round(self.beta * n)), search,
                adjust=None if self.overlap_exclusion is None else self._adjust)
            self.final_info = info
            short = int(round((1 + self.alpha) * n)) - U_visit.nnz
            if short > 0 and self.overlap_exclusion is not None:
                import warnings
                warnings.warn("overlap_exclusion leaves only %d allowed pairs, %d short of the "
                              "(1+alpha)n budget; returning all allowed pairs"
                              % (U_visit.nnz, short), RuntimeWarning)
            inverse = np.empty(n, dtype=np.int64)
            inverse[order] = np.arange(n)
            self.U = U_visit[inverse]
            self.centroids, _ = weighted_means(x, self._C, self.U, self.secondary_weight,
                                               previous=self._C, spread2=self.spread2())
        else:
            self.centroids = self._C.copy()
            self.U = None
        if self.refine_iters:
            from .neo_kmeans import neo_kmeans
            self.centroids, self.U, h = neo_kmeans(
                x, k, self.alpha, self.beta, init_centroids=self.centroids,
                max_iter=self.refine_iters, m=m, backend=self.backend)
            self.refine_history = h
        self._apply_overlap(x)
        self.m_used = m
        self.train_time = time.perf_counter() - t0
        return self.centroids, self.U

    def _assign_auto(self, x, alpha, beta, backend):
        """overlap="auto" on new rows: exact beta outliers, then the trained rule."""
        from ._overlap import auto_overlap
        from .neo_kmeans import neo_assign
        x = np.ascontiguousarray(x, dtype=np.float32)
        U0 = neo_assign(x, self.centroids, 0.0, self.beta if beta is None else beta, m=1,
                        backend=backend)
        keep = np.diff(U0.indptr) > 0
        U, _, _ = auto_overlap(x, self.centroids, keep, self.alpha if alpha is None else alpha,
                               eps=self.overlap_info["eps"], logv=self._auto_logv)
        return U

    def assign(self, x, alpha=None, beta=None):
        """Exact NEO assignment of x to the trained centroids (with overlap="auto": the
        trained data-decided rule, alpha as a ceiling)."""
        from .neo_kmeans import neo_assign
        if self.overlap == "auto" and self.overlap_info is not None:
            return self._assign_auto(x, alpha, beta, self.backend)
        return neo_assign(x, self.centroids, self.alpha if alpha is None else alpha,
                          self.beta if beta is None else beta, m=self.m, backend=self.backend)
