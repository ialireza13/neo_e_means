"""Assignment primitives shared by NEO-K-Means and NEO-e-means.

* ``topm_search``: the m nearest centroids of every row (squared L2, sorted).
* ``neo_select``: the exact two-phase NEO assignment of Whang et al. (SDM 2015,
  Algorithm 1, lines 4-14), vectorized over candidate (row, centroid) pairs.
* ``threshold_select``: the same two-phase rule with given distance cut-offs
  instead of rank constraints (used by the streaming threshold mode).

Candidate pairs are restricted to each row's m nearest centroids. With m = k
this is exactly Algorithm 1. With m < k it is exact unless some row has all of
its m candidates selected *and* its (m+1)-th distance is below the phase-2
cut-off; ``neo_select`` reports the number of such saturated rows so callers
can detect truncation.
"""

import numpy as np

import os

# faiss is optional: its C++ kernels speed up the per-batch statistics
# (cluster sums, revival statistics); faiss.knn is available as a backend.
# NEO_EMEANS_NO_FAISS=1 skips it, e.g. in a process that uses torch: on macOS
# both wheels ship their own libomp and cannot be loaded together.
faiss = None
if os.environ.get("NEO_EMEANS_NO_FAISS", "0") in ("", "0"):
    try:
        import faiss
    except ImportError:  # pragma: no cover - exercised only without faiss
        faiss = None

__all__ = ["topm_search", "neo_select", "threshold_select", "stochastic_round",
           "squared_norms"]


def squared_norms(x):
    return np.einsum("ij,ij->i", x, x)


SMALL_M = 16      # up to this width, repeated SIMD argmin beats argpartition
BLOCK_ELEMS = 1 << 20  # distances per CPU work item (~4 MB); rows = BLOCK_ELEMS / k
BLOCK_ROWS = None      # fixed rows per work item (overrides BLOCK_ELEMS; for benchmarks)
_POOL = None


def cpu_threads():
    """Worker threads for the NumPy kernels.

    NEO_E_MEANS_THREADS, else OMP_NUM_THREADS, else the CPU quota of this
    process (cgroup limit and affinity), so containers that report many more
    cores than they may use do not oversubscribe.
    """
    for var in ("NEO_E_MEANS_THREADS", "OMP_NUM_THREADS"):
        v = os.environ.get(var, "")
        if v.strip().isdigit() and int(v) > 0:
            return int(v)
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        n = os.cpu_count() or 1
    try:  # cgroup v2 CPU quota ("max 100000" when unlimited)
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) // int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def _pool(threads):
    global _POOL
    if _POOL is None or _POOL._max_workers != threads:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(threads, thread_name_prefix="neo_e_means")
    return _POOL


def _blas_single_thread():
    """Limit BLAS to one thread while the row blocks run in parallel."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1, user_api="blas")
    except ImportError:  # pragma: no cover - threadpoolctl is a dependency
        import contextlib
        return contextlib.nullcontext()


def _topm_block(x, centroids, c_norms, m, out_d, out_i):
    """Top-m of one row block, written into out_d / out_i (views of the outputs)."""
    dist = x @ centroids.T
    dist *= -2.0
    dist += c_norms[None, :]
    k = centroids.shape[0]
    if m <= SMALL_M and m < k:
        rows = np.arange(len(x))
        for j in range(m):  # argmin is SIMD-vectorized; m passes over the block
            a = dist.argmin(axis=1)
            out_i[:, j] = a
            out_d[:, j] = dist[rows, a]
            dist[rows, a] = np.inf
    else:
        part = (np.argpartition(dist, m - 1, axis=1)[:, :m] if m < k
                else np.broadcast_to(np.arange(k), dist.shape))
        dpart = np.take_along_axis(dist, part, axis=1)
        order = np.argsort(dpart, axis=1, kind="stable")
        out_d[:] = np.take_along_axis(dpart, order, axis=1)
        out_i[:] = np.take_along_axis(part, order, axis=1)
    out_d += squared_norms(x)[:, None]
    np.maximum(out_d, 0, out=out_d)


def _topm_numpy(x, centroids, m, c_norms=None, threads=None):
    """Blocked BLAS distances + top-m selection, row blocks run in parallel threads.

    NumPy releases the GIL in matmul, argmin and the fancy-indexing kernels, so
    the blocks scale across cores; BLAS itself is limited to one thread meanwhile.
    """
    if c_norms is None:
        c_norms = squared_norms(centroids)
    n = x.shape[0]
    out_d = np.empty((n, m), np.float32)
    out_i = np.empty((n, m), np.int64)
    threads = cpu_threads() if threads is None else threads
    # Measured on a 30-core server: ~1M distances per block is best from k=64 to k=4096
    # (smaller blocks pay per-call overhead, larger ones fall out of cache).
    rows = BLOCK_ROWS or int(np.clip(BLOCK_ELEMS // centroids.shape[0], 512, 8192))
    starts = range(0, n, rows)
    if threads <= 1 or n <= rows:
        for b in starts:
            _topm_block(x[b:b + rows], centroids, c_norms, m, out_d[b:b + rows], out_i[b:b + rows])
        return out_d, out_i
    with _blas_single_thread():
        jobs = [_pool(threads).submit(_topm_block, x[b:b + rows], centroids, c_norms, m,
                                      out_d[b:b + rows], out_i[b:b + rows])
                for b in starts]
        for j in jobs:
            j.result()
    return out_d, out_i


def _topm_torch(x, centroids, m, device, chunk):
    import torch
    c = torch.as_tensor(centroids, device=device)
    cn = (c * c).sum(1)
    out_d = np.empty((x.shape[0], m), np.float32)
    out_i = np.empty((x.shape[0], m), np.int64)
    for b in range(0, x.shape[0], chunk):
        xb = torch.as_tensor(x[b:b + chunk], device=device)
        dd = torch.addmm(cn[None], xb, c.T, alpha=-2).add_((xb * xb).sum(1, keepdim=True))
        v, i = torch.topk(dd, m, dim=1, largest=False, sorted=True)
        out_d[b:b + chunk] = v.clamp_min_(0).cpu().numpy()
        out_i[b:b + chunk] = i.cpu().numpy()
    return out_d, out_i


def topm_search(x, centroids, m, backend="auto", chunk=65536, device="cpu"):
    """Return (dist, idx), both (n, m): the m nearest centroids of each row.

    Squared Euclidean distances, ascending along each row. ``backend`` is
    "numpy" (threaded blocked BLAS + SIMD selection, the CPU default), "faiss"
    (faiss.knn), "torch" (CPU/MPS/CUDA via ``device``) or "auto" (= "numpy").
    The NumPy kernel was 3-5x faster than faiss.knn for small m on a 30-core
    server (faiss' k-selection barely scales with threads) and on par on a
    laptop.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    k = centroids.shape[0]
    m = int(min(m, k))
    if backend == "auto":
        backend = "numpy"
    n = x.shape[0]
    if backend == "torch":
        return _topm_torch(x, centroids, m, device, chunk)
    if backend == "faiss":
        if n <= chunk:
            dist, idx = faiss.knn(x, centroids, m)
            return dist, idx
        dist = np.empty((n, m), np.float32)
        idx = np.empty((n, m), np.int64)
        for b in range(0, n, chunk):
            dist[b:b + chunk], idx[b:b + chunk] = faiss.knn(x[b:b + chunk], centroids, m)
        return dist, idx
    if backend != "numpy":
        raise ValueError("unknown backend %r" % backend)
    return _topm_numpy(x, centroids, m)


def stochastic_round(value, rng):
    """Round ``value`` up with probability equal to its fractional part.

    The expectation is exactly ``value``, so per-batch rank budgets such as
    beta * B stay unbiased even when beta * B < 1.
    """
    base = np.floor(value)
    return int(base + (rng.random() < value - base))


def _smallest(flat, count, hint=None):
    """Indices of the ``count`` smallest finite entries of a 1-D array.

    ``hint``: a guess of the cut-off. If at least ``count`` entries are <= hint,
    the answer lies among them and only that subset is partitioned (exact);
    otherwise the whole array is.
    """
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    if hint is not None and np.isfinite(hint) and count < flat.size:
        cand = np.flatnonzero(flat <= hint)
        if cand.size >= count:
            sub = flat[cand]
            if cand.size > count:
                cand = cand[np.argpartition(sub, count - 1)[:count]]
            return cand
    if count >= flat.size:
        sel = np.arange(flat.size)
    else:
        sel = np.argpartition(flat, count - 1)[:count]
    return sel[np.isfinite(flat[sel])]


def neo_select(dist, idx, n_alpha, n_beta, return_info=False, t2_hint=None):
    """Exact NEO two-phase assignment on candidate pairs.

    Parameters
    ----------
    dist, idx : (n, m) arrays
        Candidate squared distances (ascending per row) and centroid ids.
        Entries with non-finite distance are unavailable.
    n_alpha, n_beta : int
        alpha * n and beta * n (already rounded, as in the reference MATLAB
        code which uses round()).

    Returns
    -------
    mask : (n, m) bool
        mask[i, r] is True when row i belongs to cluster idx[i, r].
    info : dict (if return_info)
        ``t1``: largest phase-1 distance, ``t2``: largest phase-2 distance,
        ``saturated``: rows whose m candidates were all selected (possible
        truncation when m < k), ``phase2``: number of phase-2 pairs made.

    Phase 1 assigns the n - n_beta rows with the smallest nearest-centroid
    distance to that centroid. Phase 2 then makes n_alpha + n_beta more
    assignments: the smallest distances among all pairs not yet assigned
    (including the primary pairs of rows left out of phase 1).
    """
    n, m = dist.shape
    n_beta = int(min(max(n_beta, 0), n))
    n_alpha = int(max(n_alpha, 0))
    mask = np.zeros((n, m), dtype=bool)
    d1 = dist[:, 0]
    n1 = n - n_beta
    if n1 >= n:
        mask[:, 0] = True
        t1 = float(d1.max()) if n else -np.inf
    elif n1 > 0:
        first = np.argpartition(d1, n1 - 1)[:n1]
        first = first[np.isfinite(d1[first])]  # never select an unavailable pair
        mask[first, 0] = True
        t1 = float(d1[first].max())
    else:
        t1 = -np.inf
    n2 = n_alpha + n_beta
    t2 = -np.inf
    sel = np.empty(0, dtype=np.int64)
    if n2 > 0:
        rem = np.where(mask, np.inf, dist).ravel()
        sel = _smallest(rem, n2, t2_hint)
        mask.ravel()[sel] = True
        if sel.size:
            t2 = float(rem[sel].max())
    if not return_info:
        return mask
    saturated = int(mask.all(axis=1).sum()) if m > 1 or n2 > 0 else 0
    return mask, dict(t1=t1, t2=t2, saturated=saturated, phase2=int(sel.size))


def threshold_select(dist, t1, t2):
    """Two-phase NEO rule with fixed cut-offs instead of rank budgets.

    Phase 1: row i joins its nearest centroid if d1 <= t1.
    Phase 2: every other candidate pair (including the primary pair of rows
    rejected by phase 1) joins if its distance is <= t2.
    """
    mask = dist <= t2
    mask[:, 0] |= dist[:, 0] <= t1
    return mask
