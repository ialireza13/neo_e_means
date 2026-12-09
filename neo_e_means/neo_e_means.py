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
import time

import numpy as np
import scipy.sparse as sp

from . import _recipe as R
from ._assign import faiss, neo_select, stochastic_round, threshold_select, topm_search
from .neo_kmeans import cluster_means

__all__ = ["NeoEmeans", "default_m", "exact_global_select", "choose_cost_splits",
           "choose_mass_splits", "split_offsets"]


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
        offsets = np.cumsum([0] + [r.size for r in rems])
        for p in range(len(pieces)):
            part = sel[(sel >= offsets[p]) & (sel < offsets[p + 1])] - offsets[p]
            masks[p].ravel()[part] = True
    return masks, owner, t2


def exact_global_select(dist, idx, k, n_alpha, n_beta, search_rows):
    """Global NEO selection on stored candidates, made exact by widening.

    A row whose m candidates are all selected may be missing a pair (its
    (m+1)-th distance could be under the phase-2 cut-off). Only those rows
    get their candidates recomputed with twice the width (``search_rows(rows,
    width)`` returns (dist, idx) for them), held in a separate block, and the
    selection is redone, until no row is saturated or the width reaches k.
    Memory grows with the number of saturated rows only. Without saturation
    the result equals Algorithm 1 over all n*k pairs.

    Returns (U, info): U is the (n, k) boolean CSR membership matrix in the
    row order of ``dist``.
    """
    n = dist.shape[0]
    pieces = [(np.arange(n), dist, idx)]
    widened = 0
    t2 = None
    while True:
        masks, owner, t2 = _select_pieces(n, pieces, n_alpha, n_beta, t2)
        sat_rows, widths = [], []
        for p, (rows, d_, _) in enumerate(pieces):
            if d_.shape[1] >= k:
                continue
            s_ = masks[p].all(axis=1) & (owner[rows] == p)
            if s_.any():
                sat_rows.append(rows[s_])
                widths.append(min(k, 2 * d_.shape[1]))
        if not sat_rows:
            break
        for rows_, w in zip(sat_rows, widths):
            d_new, i_new = search_rows(rows_, w)
            pieces.append((rows_, d_new.astype(np.float32, copy=False), i_new))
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
    revival : "cost" (e-means default), "mass", or None.
    removal_cost : "auto" (default), "neo" (overlap-aware, see
        ``neo_removal_gain``) or "primary" (e-means' d2 - d1 on primary
        memberships only). Identical when alpha = beta = 0. "auto" uses
        "primary" below alpha = 0.5 and "neo" above: at low overlap the NEO
        accounting makes duplicate centroids look expensive to remove (their
        shared memberships are cheap) and revival stalls (F1 0.91 vs 0.96 at
        n=1e6, k=256, alpha=0.1); at high overlap the primary-only cost churns
        clusters (F1 0.340 vs 0.357 on yeast, alpha=3.2).
    finalize : exact global NEO assignment on last-epoch candidates + means.
    refine_iters : extra full-batch NEO-K-Means iterations after training.
    backend : "auto" (= "numpy"), "numpy" or "faiss" for the CPU top-m search.
    """

    def __init__(self, d, k, alpha=0.0, beta=0.0, nepochs=5, *, batch_size=None,
                 alpha0=None, batch_law="auto", m=None, assign_mode="batch",
                 revival="cost", unused_threshold=R.UNUSED_THRESHOLD,
                 revive_last_epoch=False, finalize=True, refine_iters=0,
                 threshold_lr=0.05, adaptive_m=False, saturation_tol=0.01,
                 removal_cost="auto",
                 backend="auto", seed=1234, verbose=False):
        if assign_mode not in ("batch", "threshold"):
            raise ValueError("assign_mode must be 'batch' or 'threshold'")
        if revival not in ("cost", "mass", None):
            raise ValueError("revival must be 'cost', 'mass' or None")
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
        if removal_cost not in ("auto", "neo", "primary"):
            raise ValueError("removal_cost must be 'auto', 'neo' or 'primary'")
        if removal_cost == "auto":
            removal_cost = "neo" if self.alpha >= AUTO_NEO_COST_MIN_ALPHA else "primary"
        self.removal_cost = removal_cost
        self.finalize = finalize
        self.refine_iters = int(refine_iters)
        self.threshold_lr = float(threshold_lr)
        self.adaptive_m, self.saturation_tol = bool(adaptive_m), float(saturation_tol)
        self.backend = backend
        self.seed = int(seed)
        self.verbose = verbose
        self.centroids = self.U = None
        self.n_splits = 0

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
        lr = self.threshold_lr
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

    # -- revival (ported from faiss/contrib/e_means, MIT) ---------------------

    def _choose_splits(self, rng):
        if self.revival == "cost":
            removal = self._rstats[:, self.d].astype(np.float64)
            usage = self._N.astype(np.float64)
            axis_norm = self._axis_scale * np.linalg.norm(
                self._rstats[:, :self.d].astype(np.float64), axis=1)
            return choose_cost_splits(removal, usage, axis_norm)
        return choose_mass_splits(self._N, self.unused_threshold, self.k, rng)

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
        self._t2_prev = None
        self.n_splits = 0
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
                    mask, sat = self._select(dist, idx, rng)
                    nsat += sat
                    rr, cc = np.nonzero(mask)
                    _cluster_sums(xb[rr], idx[rr, cc], k, acc)
                    obj += float(dist[rr, cc].sum(dtype=np.float64))
                    nassign += rr.size
                    nout += int((~mask.any(axis=1)).sum())
                if last_dist is not None:
                    last_dist[b:b + len(ids)], last_idx[b:b + len(ids)] = dist, idx
                a = R.scheduled_alpha(a0, step, total)
                decay = 1.0 - a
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
                        gain = neo_removal_gain(dist, mask)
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
                int(round(self.beta * n)), search)
            self.final_info = info
            inverse = np.empty(n, dtype=np.int64)
            inverse[order] = np.arange(n)
            self.U = U_visit[inverse]
            self.centroids, _ = cluster_means(x, self.U, previous=self._C)
        else:
            self.centroids = self._C.copy()
            self.U = None
        if self.refine_iters:
            from .neo_kmeans import neo_kmeans
            self.centroids, self.U, h = neo_kmeans(
                x, k, self.alpha, self.beta, init_centroids=self.centroids,
                max_iter=self.refine_iters, m=m, backend=self.backend)
            self.refine_history = h
        self.m_used = m
        self.train_time = time.perf_counter() - t0
        return self.centroids, self.U

    def assign(self, x, alpha=None, beta=None):
        """Exact NEO assignment of x to the trained centroids."""
        from .neo_kmeans import neo_assign
        return neo_assign(x, self.centroids, self.alpha if alpha is None else alpha,
                          self.beta if beta is None else beta, m=self.m, backend=self.backend)
