"""Device-resident NEO-e-means in PyTorch (CPU, Apple MPS or CUDA).

Same algorithm, recipe, visiting order and revival as ``NeoEmeans``; the batch
loop runs entirely on the device without host synchronization except at the
revival checks (every 5 updates) and in finalization:

* top-m search: one GEMM + ``topk`` per batch,
* NEO selection: ``topk`` over the batch's d1 (phase 1) and over the flattened
  remaining candidate pairs (phase 2); threshold mode keeps its cut-offs as
  device scalars,
* statistics: m ``index_add_`` calls weighted by the membership mask (no
  data-dependent shapes, hence no sync),
* EMA, removal statistics and Oja axis updates as masked dense ops.

On macOS, faiss and torch each bundle libomp: set NEO_EMEANS_NO_FAISS=1 (or
import torch first in a process that never touches faiss).
"""

import math
import time

import numpy as np
import torch

from . import _recipe as R
from ._assign import stochastic_round
from .neo_e_means import (NeoEmeans, _epoch_seed, choose_cost_splits, choose_mass_splits,
                         choose_separation_splits, exact_global_select, spread2_from,
                         split_offsets)

__all__ = ["NeoEmeansTorch", "default_device"]


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


_TOPM_CHUNK = 32768   # rows per distance block: larger blocks fall off a cliff on MPS
_TOPM_GROUP = 128     # column block of the exact two-stage top-m


def _topm_block(xb, C, cn, m, mm_dtype):
    if mm_dtype is None:
        dd = torch.addmm(cn[None], xb, C.T, alpha=-2)
    else:  # low-precision GEMM, FP32 norms and selection
        dd = (xb.to(mm_dtype) @ C.to(mm_dtype).T).float().mul_(-2).add_(cn[None])
    dd.add_((xb * xb).sum(1, keepdim=True))
    B, k = dd.shape
    g = _TOPM_GROUP
    if dd.device.type == "mps" and k % g == 0 and k >= 4 * g and m <= g:
        # exact: the m smallest of a row are among the m smallest of its blocks
        v, i = torch.topk(dd.view(B, k // g, g), m, dim=2, largest=False, sorted=False)
        i = (i + torch.arange(0, k, g, device=dd.device)[None, :, None]).reshape(B, -1)
        v, j = torch.topk(v.reshape(B, -1), m, dim=1, largest=False, sorted=True)
        i = torch.gather(i, 1, j)
    else:
        v, i = torch.topk(dd, m, dim=1, largest=False, sorted=True)
    return v.clamp_min_(0), i


_TRITON_MIN_K = 256   # below this, plain topk on the small matrix is faster
_TRITON_CHUNK = 131072
_triton = None


def _triton_topm():
    global _triton
    if _triton is None:
        try:
            from .triton_topm import topm_triton
            _triton = topm_triton
        except Exception:  # triton missing or unusable
            _triton = False
    return _triton


def _topm(xb, C, cn, m, precision="fp32"):
    """Top-m nearest centroids on the device of xb.

    CUDA with k >= 256: fused Triton distance + per-tile top-m kernel.
    Otherwise GEMM + topk in row chunks (two-stage topk on MPS, where it is
    faster); ``precision`` "bf16"/"fp16" lowers only the GEMM there.
    """
    k = C.shape[0]
    if xb.device.type == "cuda" and k >= _TRITON_MIN_K and _triton_topm():
        prec = {"fp32": "ieee", "tf32": "tf32", "bf16": "bf16", "fp16": "bf16"}[precision]
        if xb.shape[0] <= _TRITON_CHUNK:
            return _triton(xb, C, cn, m, prec)
        parts = [_triton(xb[b:b + _TRITON_CHUNK], C, cn, m, prec)
                 for b in range(0, xb.shape[0], _TRITON_CHUNK)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    mm_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    if xb.shape[0] <= _TOPM_CHUNK:
        return _topm_block(xb, C, cn, m, mm_dtype)
    parts = [_topm_block(xb[b:b + _TOPM_CHUNK], C, cn, m, mm_dtype)
             for b in range(0, xb.shape[0], _TOPM_CHUNK)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def _neo_select_t(dist, nb, n2, return_phase1=False):
    """Device version of ``neo_select`` (equal up to distance ties)."""
    B, m = dist.shape
    mask = torch.zeros_like(dist, dtype=torch.bool)
    mask[:, 0] = True
    if nb > 0:
        rej = torch.topk(dist[:, 0], min(nb, B), largest=True, sorted=False).indices
        mask[rej, 0] = False
    phase1 = mask[:, 0].clone() if return_phase1 else None
    if n2 > 0:
        rem = dist.masked_fill(mask, float("inf")).view(-1)
        v, sel = torch.topk(rem, min(n2, rem.numel()), largest=False, sorted=False)
        # unavailable (infinite) pairs are never selected: scatter their flag as-is
        mask.view(-1)[sel] = torch.isfinite(v) | mask.view(-1)[sel]
    return (mask, phase1) if return_phase1 else mask


def _neo_removal_gain_t(dist, mask):
    """Device version of ``neo_removal_gain``: (B, m) gains, zero off-mask."""
    B = dist.shape[0]
    deg = mask.sum(dim=1)
    neg = torch.tensor(float("-inf"), device=dist.device)
    sec = torch.where(mask[:, 1:], dist[:, 1:], neg)
    tau = sec.max() if sec.numel() else neg
    tau = torch.where(torch.isfinite(tau), tau, torch.tensor(float("inf"), device=dist.device))
    unsel = ~mask
    first = unsel.to(torch.int8).argmax(dim=1)
    d_next = torch.where(unsel.any(dim=1), dist[torch.arange(B, device=dist.device), first],
                         torch.tensor(float("inf"), device=dist.device))
    repl = torch.where(deg >= 2, tau, d_next)
    gain = repl[:, None] - dist
    gain = torch.where(mask & torch.isfinite(gain), gain.clamp_min(0), torch.zeros_like(gain))
    return gain


def _kth_smallest_t(v, kth):
    """Exact k-th smallest (1-based) of a non-negative float32 tensor (inf allowed).

    Bisection on the IEEE bit pattern, which is monotone for non-negative
    floats: 32 counting passes, no sort, O(len(v)) memory.
    """
    bits = v.contiguous().view(torch.int32)
    lo, hi = 0, 0x7F800000  # 0.0 .. +inf
    while lo < hi:
        mid = (lo + hi) // 2
        if int((bits <= mid).sum().item()) >= kth:
            hi = mid
        else:
            lo = mid + 1
    return torch.tensor(lo, dtype=torch.int32).view(torch.float32).item()


def _smallest_mask_t(v, count):
    """Boolean mask of the ``count`` smallest finite entries (ties by position)."""
    finite = torch.isfinite(v)
    count = min(int(count), int(finite.sum().item()))
    if count <= 0:
        return torch.zeros_like(v, dtype=torch.bool)
    t = _kth_smallest_t(v, count)
    sel = v < t
    need = count - int(sel.sum().item())
    if need > 0:
        eq = v == t
        sel |= eq & (torch.cumsum(eq.to(torch.int64), 0) <= need)
    return sel


_MEANS_CHUNK = 1 << 22  # memberships per block of the weighted final means


def _primary_mask_t(x, C, rows, cols):
    """Which memberships (rows[i], cols[i]) are primary: the row's nearest assigned centroid
    under C (ties by the smaller id), as ``split_primary`` on the CPU."""
    dd = torch.empty(rows.numel(), dtype=torch.float32, device=rows.device)
    for b in range(0, rows.numel(), _MEANS_CHUNK):
        diff = x[rows[b:b + _MEANS_CHUNK]] - C[cols[b:b + _MEANS_CHUNK]]
        dd[b:b + _MEANS_CHUNK] = (diff * diff).sum(1)
    n = x.shape[0]
    best = torch.full((n,), float("inf"), device=rows.device).scatter_reduce_(
        0, rows, dd, "amin")
    near = dd <= best[rows]
    k = C.shape[0]
    first = torch.full((n,), k, dtype=torch.int64, device=rows.device).scatter_reduce_(
        0, rows, torch.where(near, cols, k), "amin")
    return near & (cols == first[rows])


def exact_global_select_t(dist, idx, k, n_alpha, n_beta, search_rows):
    """Device version of ``exact_global_select`` (same rule, same widening).

    Returns (rows, cols, info) as device tensors: memberships (rows[i], cols[i])
    in the row order of ``dist``.
    """
    n, dev = dist.shape[0], dist.device
    pieces = [(torch.arange(n, device=dev), dist, idx)]
    widened = 0
    n_beta = int(min(max(n_beta, 0), n))
    n2 = int(max(n_alpha, 0)) + n_beta
    while True:
        owner = torch.full((n,), -1, dtype=torch.int64, device=dev)
        for p, (rows, _, _) in enumerate(pieces):
            owner[rows] = p
        d1 = torch.full((n,), float("inf"), device=dev)
        lives = []
        for p, (rows, d_, _) in enumerate(pieces):
            live = owner[rows] == p
            lives.append(live)
            d1[rows[live]] = d_[live, 0]
        primary = (torch.ones(n, dtype=torch.bool, device=dev) if n_beta == 0
                   else _smallest_mask_t(d1, n - n_beta))
        masks, rems = [], []
        for p, (rows, d_, _) in enumerate(pieces):
            mask = torch.zeros(d_.shape, dtype=torch.bool, device=dev)
            mask[:, 0] = primary[rows] & lives[p]
            masks.append(mask)
            rems.append(d_.masked_fill(mask | ~lives[p][:, None], float("inf")).reshape(-1))
        if n2 > 0:
            pool = torch.cat(rems) if len(rems) > 1 else rems[0]
            sel = _smallest_mask_t(pool, n2)
            off = 0
            for p in range(len(pieces)):
                size = rems[p].numel()
                masks[p].view(-1).logical_or_(sel[off:off + size])
                off += size
        new = []
        for p, (rows, d_, _) in enumerate(pieces):
            if d_.shape[1] >= k:
                continue
            sat = masks[p].all(dim=1) & lives[p]
            if bool(sat.any()):
                new.append((rows[sat], min(k, 2 * d_.shape[1])))
        if not new:
            break
        for rows_, w in new:
            d_new, i_new = search_rows(rows_, w)
            pieces.append((rows_, d_new, i_new))
            widened += int(rows_.numel())
    rr, cc = [], []
    for p, (rows, _, ids) in enumerate(pieces):
        r_, c_ = masks[p].nonzero(as_tuple=True)
        rr.append(rows[r_])
        cc.append(ids[r_, c_])
    info = dict(saturated=0, widened_rows=widened, pieces=len(pieces),
                max_width=max(p[1].shape[1] for p in pieces))
    return torch.cat(rr), torch.cat(cc), info


class NeoEmeansTorch(NeoEmeans):
    """``NeoEmeans`` on a torch device.

    Extra arguments: ``device`` (default: cuda, else mps, else cpu) and
    ``precision`` of the distance computation: "fp32" (exact), "tf32" (CUDA
    tensor cores), "bf16" or "fp16". Default: "tf32" on CUDA, "fp32"
    elsewhere. Norms, selection, statistics and the EMA always stay FP32.

    Not supported here (``ValueError``; use ``NeoEmeans``): ``secondary_weight="likelihood"``,
    ``removal_cost="likelihood"`` and ``overlap_exclusion``.
    """

    def __init__(self, d, k, alpha=0.0, beta=0.0, nepochs=5, *, device=None,
                 precision=None, **kw):
        kw.setdefault("backend", "torch")
        super().__init__(d, k, alpha, beta, nepochs, **kw)
        for name, bad in (("secondary_weight", self.secondary_weight == "likelihood"),
                          ("removal_cost", self.removal_cost == "likelihood"),
                          ("overlap_exclusion", self.overlap_exclusion is not None)):
            if bad:
                raise ValueError("%s=%r is not supported by the torch backend; use the NumPy "
                                 "backend (NeoEmeans)" % (name, getattr(self, name)))
        self.device = torch.device(device or default_device())
        self.precision = precision or ("tf32" if self.device.type == "cuda" else "fp32")

    # -- threshold mode on device -----------------------------------------------

    def _select_t(self, dist, rng):
        B = dist.shape[0]
        nb = stochastic_round(self.beta * B, rng)
        n2 = stochastic_round((self.alpha + self.beta) * B, rng)
        if self.assign_mode == "batch":
            return _neo_select_t(dist, nb, n2)
        if self._lt1 is None:  # bootstrap from the first batch's rank cut-offs
            mask, p1 = _neo_select_t(dist, nb, n2, return_phase1=True)
            inf = torch.tensor(float("inf"), device=dist.device)
            t1 = torch.where(p1, dist[:, 0], -inf).max() if self.beta > 0 else inf
            sec = mask.clone()
            sec[:, 0] &= ~p1
            t2 = torch.where(sec, dist, -inf).max() if n2 > 0 else -inf
            self._lt1 = torch.log(t1.clamp_min(1e-30))
            self._lt2 = torch.log(t2.clamp_min(1e-30))
            return mask
        if torch.is_tensor(self._lt1):
            self._lt1 = self._lt1.clamp(-69.0, 88.0)
        if torch.is_tensor(self._lt2):
            self._lt2 = self._lt2.clamp(-69.0, 88.0)
        t1, t2 = torch.exp(self._lt1), torch.exp(self._lt2)
        mask = dist <= t2
        p1 = dist[:, 0] <= t1
        mask[:, 0] |= p1
        lr = self._threshold_step()
        if self.beta > 0:
            rate1 = (~p1).float().mean()
            z = (rate1 - self.beta) / math.sqrt(self.beta * (1 - self.beta) / B)
            self._lt1 = self._lt1 + lr * z.clamp(-5, 5)
        target2 = self.alpha + self.beta
        if target2 > 0:
            rate2 = (mask.sum() - p1.sum()).float() / B
            z = (rate2 - target2) / math.sqrt(target2 / B)
            self._lt2 = self._lt2 - lr * z.clamp(-5, 5)
        return mask

    # -- training ---------------------------------------------------------------

    def train(self, x, init_centroids=None):
        t0 = time.perf_counter()
        dev = self.device
        x_t = torch.as_tensor(x, dtype=torch.float32).to(dev)
        if x_t.ndim != 2 or x_t.shape[1] != self.d:
            raise ValueError("x must have shape (n, %d), got %s" % (self.d, tuple(x_t.shape)))
        if x_t.shape[0] < self.k:
            raise ValueError("need at least k=%d rows, got %d" % (self.k, x_t.shape[0]))
        if not bool(torch.isfinite(x_t).all()):
            raise ValueError("x contains NaN or infinite values")
        n, d, k, m = x_t.shape[0], self.d, self.k, self.m
        if init_centroids is None:
            init = np.random.RandomState(self.seed).permutation(n)[:k]
            init_centroids = x_t[torch.as_tensor(init, device=dev)]
        B, a0 = R.resolve_recipe(n, k, d, self.nepochs, self.batch_law, self.batch_size, self.alpha0)
        rows = R.epoch_rows(n, self.nepochs)
        total = sum(-(-r // B) for r in rows)
        self.recipe = dict(batch_size=B, alpha0=a0, epoch_rows=rows, total_steps=total,
                           m_initial=m, assign_mode=self.assign_mode, revival=self.revival,
                           device=str(dev))
        rng = np.random.default_rng(self.seed)
        split_rng = np.random.RandomState(self.seed)
        C = torch.as_tensor(init_centroids, dtype=torch.float32, device=dev).clone()
        N = torch.full((k,), R.INIT_USAGE, dtype=torch.float32, device=dev)
        sums_k = torch.zeros((k + 1, d), dtype=torch.float32, device=dev)
        counts_k = torch.zeros(k + 1, dtype=torch.float32, device=dev)
        sums, counts = sums_k[:k], counts_k[:k]
        ones = torch.ones(0, dtype=torch.float32, device=dev)
        cost = self.revival == "cost"
        sw = self.secondary_weight
        if cost:
            ax = split_rng.standard_normal((k, d))
            axes = torch.as_tensor((ax / np.linalg.norm(ax, axis=1, keepdims=True)).astype(np.float32),
                                   device=dev)
            U = torch.zeros((k, d), dtype=torch.float32, device=dev)   # Oja sums / axis_scale
            Rc = torch.zeros(k, dtype=torch.float32, device=dev)       # removal cost EMA
            bU = torch.zeros_like(U)
            bR = torch.zeros_like(Rc)
            axis_scale = 1.0
        self._lt1 = self._lt2 = None
        self._thr_step = 0
        self.n_splits = 0
        self.n_separated = 0
        sep = self.min_separation is not None
        D1 = torch.zeros(k, dtype=torch.float32, device=dev)   # EMA of primary d1 sums (spread)
        D1n = torch.zeros(k, dtype=torch.float32, device=dev)  # EMA of primary counts
        self.history = []
        last_dist = last_idx = None
        step = 0

        def _choose():
            if cost:
                return choose_cost_splits(
                    Rc.cpu().double().numpy(), N.cpu().double().numpy(),
                    axis_scale * U.cpu().double().norm(dim=1).numpy())
            return choose_mass_splits(N.cpu().numpy(), self.unused_threshold, k, split_rng)

        def _apply(src, tgt):
            s_t = torch.as_tensor(src, device=dev)
            t_t = torch.as_tensor(tgt, device=dev)
            norm = (axis_scale * U[s_t].cpu().double().norm(dim=1).numpy()) if cost else None
            donor, child = split_offsets(
                C[s_t].cpu().numpy(), norm, N[s_t].cpu().double().numpy(),
                axes[s_t].cpu().numpy() if cost else None, cost)
            half = N[s_t] / 2
            N[s_t] = half
            N[t_t] = half
            C[s_t] = torch.as_tensor(donor, device=dev)
            C[t_t] = torch.as_tensor(child, device=dev)
            if cost:
                U[s_t] /= 2
                Rc[s_t] /= 2
                U[t_t] = U[s_t]
                Rc[t_t] = Rc[s_t]
                axes[t_t] = axes[s_t]
            D1[s_t] /= 2
            D1[t_t] = D1[s_t]
            D1n[s_t] /= 2
            D1n[t_t] = D1n[s_t]
            self.n_splits += len(src)

        recent = [np.zeros(0, dtype=np.int64)]  # centroids split at the previous check

        def _separate(fresh):  # minimum-separation guard (see NeoEmeans.min_separation)
            fresh = np.zeros(0, dtype=np.int64) if fresh is None else fresh
            src, tgt = choose_separation_splits(
                C.cpu().numpy(), N.cpu().double().numpy(),
                spread2_from(D1.cpu().double().numpy(), D1n.cpu().double().numpy(), d),
                self.min_separation,
                axis_scale * U.cpu().double().norm(dim=1).numpy() if cost else None,
                split_rng, exclude=np.concatenate([recent[0], fresh]))
            recent[0] = fresh if src is None else np.concatenate([fresh, src, tgt])
            if src is not None:
                _apply(src, tgt)
                self.n_separated += len(src)

        for epoch, r in enumerate(rows):
            order_np = np.random.RandomState(_epoch_seed(self.seed, epoch)).permutation(n)
            order = torch.as_tensor(order_np, device=dev)
            last = epoch == len(rows) - 1
            if last and self.finalize:
                last_dist = torch.empty((n, m), dtype=torch.float32, device=dev)
                last_idx = torch.empty((n, m), dtype=torch.int64, device=dev)
            nassign = torch.zeros((), dtype=torch.int64, device=dev)
            nout = torch.zeros((), dtype=torch.int64, device=dev)
            nsat = torch.zeros((), dtype=torch.int64, device=dev)
            objs = []
            for b in range(0, r, B):
                ids = order[b:min(b + B, r)]
                xb = x_t[ids]
                dist, idx = _topm(xb, C, (C * C).sum(1), m, self.precision)
                mask = self._select_t(dist, rng)
                w = mask.to(torch.float32)
                sums_k.zero_()
                counts_k.zero_()
                if sw == 1.0:
                    # one flat index_add over all candidate pairs; non-members go to slot k
                    lab = torch.where(mask, idx, k).view(-1)
                    sums_k.index_add_(0, lab, xb.repeat_interleave(m, dim=0))
                    if ones.numel() < lab.numel():
                        ones = torch.ones(lab.numel(), dtype=torch.float32, device=dev)
                    counts_k.index_add_(0, lab, ones[:lab.numel()])
                else:
                    if sw > 0 and m > 1:  # secondaries first, scaled, then the primaries
                        lab = torch.where(mask[:, 1:], idx[:, 1:], k).reshape(-1)
                        sums_k.index_add_(0, lab, xb.repeat_interleave(m - 1, dim=0), alpha=sw)
                        counts_k.index_add_(0, lab, torch.full((lab.numel(),), sw, device=dev))
                    # an assigned row always holds its nearest candidate (column 0): the primary
                    lab = torch.where(mask[:, 0], idx[:, 0], k)
                    sums_k.index_add_(0, lab, xb)
                    counts_k.index_add_(0, lab, torch.ones(len(ids), device=dev))
                objs.append((dist * w).sum())
                nassign += mask.sum()
                nsat += mask.all(dim=1).sum()
                nout += (~mask.any(dim=1)).sum()
                if last_dist is not None:
                    last_dist[b:b + len(ids)] = dist
                    last_idx[b:b + len(ids)] = idx
                a = R.scheduled_alpha(a0, step, total)
                decay = 1.0 - a
                if sep:  # per-cluster spread from primaries
                    D1.mul_(decay)
                    D1n.mul_(decay)
                    pw = w[:, 0]
                    D1.index_add_(0, idx[:, 0], a * pw * torch.where(
                        pw > 0, dist[:, 0], torch.zeros_like(pw)))
                    D1n.index_add_(0, idx[:, 0], a * pw)
                if cost:
                    p = w[:, 0]
                    lab = idx[:, 0]
                    y = xb - C[lab]
                    pr = (y * axes[lab]).sum(1) * p
                    bU.index_add_(0, lab, y * pr[:, None])
                    if self.removal_cost == "primary":
                        gap = dist[:, 1] - dist[:, 0]
                        gap = torch.where(torch.isfinite(gap), gap, torch.zeros_like(gap)) * p
                        bR.index_add_(0, lab, gap)
                    else:  # overlap-aware removal cost (see neo_removal_gain)
                        bR.index_add_(0, idx.reshape(-1), _neo_removal_gain_t(dist, mask).reshape(-1))
                    Rc.mul_(decay).add_(bR, alpha=a)
                    bR.zero_()
                    scale = axis_scale * decay
                    if not scale > 2.0 ** -32:
                        U.mul_(scale)
                        scale = 1.0
                    axis_scale = scale
                    U.add_(bU, alpha=a / scale)
                    bU.zero_()
                    nrm = U.norm(dim=1, keepdim=True)
                    axes = torch.where(nrm > 0, U / nrm.clamp_min(1e-38), axes)
                # EMA (Equation 2) as a masked dense update
                N.mul_(decay)
                mass = N + a * counts
                wgt = torch.where(counts > 0, a * counts / mass, torch.zeros_like(mass))
                mean = sums / counts.clamp_min(1 if sw == 1.0 else 1e-30)[:, None]
                C.add_(wgt[:, None] * (mean - C))
                N.copy_(mass)
                step += 1
                if (self.revival is not None and step % R.CHECK_UNUSED_EVERY == 0
                        and (not last or self.revive_last_epoch)):
                    src, tgt = _choose()
                    if src is not None:
                        _apply(src, tgt)
                    if sep:
                        _separate(None if src is None else np.concatenate([src, tgt]))
            obj = float(torch.stack(objs).sum().item()) if objs else 0.0
            nsat = int(nsat.item())
            self.history.append(dict(epoch=epoch, obj=obj, assignments=int(nassign.item()),
                                     outliers=int(nout.item()),
                                     splits=self.n_splits, m=m, saturated=nsat,
                                     time=time.perf_counter() - t0))
            if (self.adaptive_m and m < k and epoch < len(rows) - 2
                    and nsat > self.saturation_tol * r):
                m = min(k, 2 * m)
            if self.verbose:
                h = self.history[-1]
                print("epoch %d: moving objective %.6g, %d assignments, %d splits, m=%d, %.2fs"
                      % (epoch, obj, h["assignments"], self.n_splits, m, h["time"]))
        self._C = C
        if self.finalize:
            Cn = (C * C).sum(1)

            def search_rows(rows_, mm):
                return _topm(x_t[order[rows_]], C, Cn, mm, self.precision)

            if rows[-1] < n:  # fractional budget below one pass: search the unvisited rows
                rest = torch.arange(rows[-1], n, device=dev)
                last_dist[rest], last_idx[rest] = search_rows(rest, m)

            if dev.type == "mps":  # int32 bit views + many syncs: host selection is faster
                def search_np(rows_, mm):
                    v, i = search_rows(torch.as_tensor(rows_, device=dev), mm)
                    return v.cpu().numpy(), i.cpu().numpy()
                U_visit, info = exact_global_select(
                    last_dist.cpu().numpy(), last_idx.cpu().numpy(), k,
                    int(round(self.alpha * n)), int(round(self.beta * n)), search_np)
                coo = U_visit.tocoo()
                rr_t = torch.as_tensor(coo.row.astype(np.int64), device=dev)
                lab = torch.as_tensor(coo.col.astype(np.int64), device=dev)
            else:
                rr_t, lab, info = exact_global_select_t(
                    last_dist, last_idx, k, int(round(self.alpha * n)),
                    int(round(self.beta * n)), search_rows)
            self.final_info = info
            src_rows = order[rr_t]
            S = torch.zeros((k, d), dtype=torch.float32, device=dev)
            cnt = torch.zeros(k, dtype=torch.float32, device=dev)
            if sw == 1.0:
                S.index_add_(0, lab, x_t[src_rows])
                cnt.index_add_(0, lab, torch.ones_like(lab, dtype=torch.float32))
            else:
                wt = torch.where(_primary_mask_t(x_t, C, src_rows, lab), 1.0, sw)
                for b in range(0, lab.numel(), _MEANS_CHUNK):
                    lb, wb = lab[b:b + _MEANS_CHUNK], wt[b:b + _MEANS_CHUNK]
                    S.index_add_(0, lb, x_t[src_rows[b:b + _MEANS_CHUNK]] * wb[:, None])
                    cnt.index_add_(0, lb, wb)
            C = torch.where(cnt[:, None] > 0,
                            S / cnt.clamp_min(1 if sw == 1.0 else 1e-30)[:, None], C)
            import scipy.sparse as sp
            r_np, c_np = src_rows.cpu().numpy(), lab.cpu().numpy()
            self.U = sp.csr_matrix((np.ones(len(r_np), dtype=bool), (r_np, c_np)), shape=(n, k))
        else:
            self.U = None
        self.centroids = C.cpu().numpy()
        if self.refine_iters:
            from .neo_kmeans import neo_kmeans
            self.centroids, self.U, self.refine_history = neo_kmeans(
                np.asarray(x_t.cpu()), k, self.alpha, self.beta, init_centroids=self.centroids,
                max_iter=self.refine_iters, m=m, backend="torch")
        _sync(dev)
        if self.overlap == "auto" and self.U is not None:
            self._apply_overlap(np.asarray(x_t.detach().float().cpu()))
        self.m_used = m
        self.train_time = time.perf_counter() - t0
        return self.centroids, self.U

    def assign(self, x, alpha=None, beta=None):
        from .neo_kmeans import neo_assign
        if hasattr(x, "detach"):
            x = x.detach().float().cpu().numpy()
        if self.overlap == "auto" and self.overlap_info is not None:
            return self._assign_auto(x, alpha, beta, "auto")
        return neo_assign(np.asarray(x, dtype=np.float32), self.centroids,
                          self.alpha if alpha is None else alpha,
                          self.beta if beta is None else beta, m=self.m, backend="torch",
                          device=str(self.device))
