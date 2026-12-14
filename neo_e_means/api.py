"""Drop-in replacements for ``faiss.contrib.e_means.NumpyEmeans`` / ``Emeans``.

    # before
    from faiss.contrib.e_means import NumpyEmeans, Emeans
    # after: same calls; alpha=beta=0 (the default) is e-means
    from neo_e_means import NumpyEmeans, Emeans
    em = NumpyEmeans(d, k, nepochs=5, alpha=0.1, beta=0.01)
    centroids, labels = em.train(x)          # labels: nearest assigned centroid, -1 = outlier
    em.memberships                           # (n, k) boolean CSR: overlapping memberships
    distances, labels = em.assign(x_new)     # nearest centroid, as in e-means
    U_new = em.assign_neo(x_new)             # NEO memberships of new data

Same constructor arguments, ``train`` / ``assign`` signatures and result
attributes (``centroids``, ``assignments``, ``obj``, ``iteration_stats``,
``recipe``, ``n_splits``) as e-means. Not provided: the caller-driven batch API
(``begin`` / ``accumulate`` / ``update`` / ``finalize``), ``spherical=True``,
quantizers and the distributed / sharded classes.
"""

import sys

import numpy as np
import scipy.sparse as sp

from ._recipe import UNUSED_THRESHOLD
from .neo_e_means import NeoEmeans

__all__ = ["NumpyEmeans", "Emeans", "primary_labels"]


def primary_labels(x, centroids, U):
    """Nearest assigned centroid of every row (-1 for rows with no membership)."""
    U = sp.csr_matrix(U)
    n = U.shape[0]
    deg = np.diff(U.indptr)
    labels = np.full(n, -1, dtype=np.int64)
    one = deg == 1
    labels[one] = U.indices[U.indptr[:-1][one]]
    multi = np.flatnonzero(deg > 1)
    if len(multi):
        sub = U[multi].tocoo()
        rows = multi[sub.row]
        diff = x[rows] - centroids[sub.col]
        dist = np.einsum("ij,ij->i", diff, diff)
        order = np.lexsort((dist, sub.row))          # by row, then distance
        first = np.ones(len(order), bool)
        first[1:] = sub.row[order][1:] != sub.row[order][:-1]
        labels[multi[sub.row[order][first]]] = sub.col[order][first]
    return labels


class _Compat:
    _torch = False

    def __init__(self, d, k, nepochs=5, batch_size=None, alpha0=None, batch_law="auto",
                 seed=1234, verbose=False, assignment_chunk_size=None,
                 capture_assignments=True, spherical=False, *, unused_threshold=None,
                 max_points_per_centroid=None, alpha=0.0, beta=0.0, **neo_kwargs):
        if spherical:
            raise NotImplementedError("spherical=True is not supported by NEO-e-means")
        self.d, self.k = int(d), int(k)
        self.nepochs, self.batch_size, self.alpha0 = nepochs, batch_size, alpha0
        self.batch_law, self.seed, self.verbose = batch_law, int(seed), bool(verbose)
        self.assignment_chunk_size = assignment_chunk_size
        self.capture_assignments = bool(capture_assignments)
        self.spherical = False
        self.unused_threshold = unused_threshold
        if max_points_per_centroid is not None and int(max_points_per_centroid) < 1:
            raise ValueError("max_points_per_centroid must be a positive integer or None")
        self.max_points_per_centroid = (None if max_points_per_centroid is None
                                        else int(max_points_per_centroid))
        self.alpha, self.beta = float(alpha), float(beta)
        if unused_threshold is None:
            revival = neo_kwargs.pop("revival", "cost")
        else:  # e-means: a number selects mass-based revival with that tau, 0 disables
            revival = "mass" if float(unused_threshold) > 0 else None
        self._kwargs = dict(neo_kwargs, revival=revival,
                            unused_threshold=(UNUSED_THRESHOLD if unused_threshold is None
                                              else float(unused_threshold)))
        self.centroids = self.assignments = self.memberships = self.outliers = None
        self.obj = self.iteration_stats = self.recipe = None
        self.n_splits = 0
        self.model = None

    def _make(self):
        kw = dict(self._kwargs, nepochs=self.nepochs, batch_size=self.batch_size,
                  alpha0=self.alpha0, batch_law=self.batch_law, seed=self.seed,
                  verbose=self.verbose)
        return NeoEmeans(self.d, self.k, self.alpha, self.beta, **kw)

    def _subset(self, n):
        if self.max_points_per_centroid is None or n <= self.max_points_per_centroid * self.k:
            return None
        rng = np.random.default_rng(self.seed % 2 ** 64)
        keep = rng.choice(n, self.max_points_per_centroid * self.k, replace=False, shuffle=False)
        keep.sort()
        return keep

    def _finish(self, model, x_np, keep, n):
        self.model = model
        C = model.centroids
        self.iteration_stats = [dict(obj=h["obj"], time=h["time"], nsplit=h["splits"],
                                     assignments=h["assignments"], m=h.get("m"))
                                for h in model.history]
        self.obj = np.array([h["obj"] for h in model.history], dtype=np.float64)
        self.recipe = dict(model.recipe, alpha=self.alpha, beta=self.beta)
        self.n_splits = model.n_splits
        U = model.U
        if keep is not None and U is not None:  # subset rows -> rows of the full input
            rows = np.repeat(keep, np.diff(U.indptr))
            U = sp.csr_matrix((U.data, (rows, U.indices)), shape=(n, self.k))
        self.memberships = U
        labels = None
        if U is not None and self.capture_assignments:
            labels = primary_labels(x_np, C, U)
            if keep is not None:
                missing = np.ones(n, bool)
                missing[keep] = False
                labels[missing] = -1  # rows left out of the training subset
        self.outliers = None if U is None else (np.diff(U.indptr) == 0)
        if keep is not None and self.outliers is not None:
            self.outliers[np.setdiff1d(np.arange(n), keep)] = False
        return C, labels

    def assign_neo(self, x, alpha=None, beta=None, max_extra_share=None):
        """Exact NEO memberships (n, k) CSR of x with the trained centroids. With
        overlap="auto" the trained data-decided rule is applied instead (alpha is a
        ceiling, the beta outliers stay exact, and ``max_extra_share`` defaults to the
        trained value)."""
        if max_extra_share is None:
            return self.model.assign(np.asarray(x, dtype=np.float32), alpha, beta)
        return self.model.assign(np.asarray(x, dtype=np.float32), alpha, beta,
                                 max_extra_share=max_extra_share)


class NumpyEmeans(_Compat):
    """NEO-e-means with the interface of ``faiss.contrib.e_means.NumpyEmeans``.

    Extra keyword arguments: ``alpha``, ``beta`` (overlap and outlier
    fractions; 0, 0 gives e-means) and any ``neo_e_means.NeoEmeans`` option
    (``m``, ``assign_mode``, ``removal_cost``, ``refine_iters``, ``overlap``, ...).

    With ``max_points_per_centroid`` set and ``n > max_points_per_centroid * k``,
    training uses a seeded subset of that many rows, as in faiss e-means. Rows left
    out get label -1, no memberships and ``outliers`` False; the alpha/beta budgets
    apply to the subset. To get memberships for every row, call
    ``assign_neo(x)`` after training.

    Parameters
    ----------
    d, k : int
        Dimension and number of clusters.
    nepochs : float, default 5
        Passes over the data (fractional values allowed).
    batch_size, alpha0, batch_law
        e-means recipe: mini-batch size and peak EMA step. ``None`` / ``"auto"`` use
        the e-means scaling laws.
    seed : int, default 1234
        Seed for initialization, batching and subsampling.
    alpha : float, default 0
        Extra memberships as a fraction of n: ``(1 + alpha) * n`` memberships in total
        (a ceiling with ``overlap="auto"``).
    beta : float, default 0
        At most ``beta * n`` rows are left unassigned as outliers.
    unused_threshold : float, optional
        e-means' mass-based revival threshold; 0 disables revival. The default uses
        overlap-aware cost-based revival.
    max_points_per_centroid : int, optional
        Train on a seeded subset of ``max_points_per_centroid * k`` rows (see above).
    capture_assignments : bool, default True
        Return labels from ``train``.
    assignment_chunk_size, verbose
        Accepted for faiss compatibility.
    **neo_kwargs
        Any ``NeoEmeans`` option, e.g. ``overlap``, ``max_extra_share``, ``m``,
        ``assign_mode``, ``refine_iters``.

    Attributes
    ----------
    centroids : ndarray of shape (k, d)
    assignments : ndarray of shape (n,)
        Nearest assigned centroid per row; -1 for outliers and for rows left out of
        the training subset.
    memberships : scipy.sparse.csr_matrix of shape (n, k), bool
        All memberships.
    outliers : ndarray of shape (n,), bool
        Rows with no membership.
    obj, iteration_stats, recipe, n_splits
        Training history, as in faiss e-means.
    model : NeoEmeans
        The underlying model (``model.overlap_info`` with ``overlap="auto"``).
    ``overlap="auto"`` (experimental) decides the extra memberships from the
    data with alpha as a ceiling; ``neo_e_means.ghost_pairs(em.memberships)``
    lists near-duplicate clusters.
    """

    def train(self, x, init_centroids=None):
        x = np.ascontiguousarray(x, dtype=np.float32)
        n = len(x)
        keep = self._subset(n)
        xs = x if keep is None else x[keep]
        model = self._make()
        model.train(xs, init_centroids=init_centroids)
        C, labels = self._finish(model, x, keep, n)
        self.centroids, self.assignments = C, labels
        return C, labels

    def assign(self, x):
        """Squared L2 distance to and id of the nearest centroid (as e-means)."""
        from ._assign import topm_search
        dist, idx = topm_search(np.asarray(x, dtype=np.float32), self.centroids, 1)
        return dist[:, 0], idx[:, 0]


class Emeans(_Compat):
    """NEO-e-means with the interface of ``faiss.contrib.e_means.Emeans``.

    Accepts torch tensors and trains on their device (CUDA uses a fused
    Triton top-m kernel, Apple GPUs use MPS); returns tensors on that device.
    NumPy input trains on the CPU like ``NumpyEmeans``. Extra keyword
    arguments: ``alpha``, ``beta``, ``precision`` ("fp32", "tf32", "bf16") and
    ``NeoEmeans`` options (including the experimental ``overlap="auto"``). ``assignment_backend`` is accepted and ignored.
    """

    def __init__(self, d, k, nepochs=5, *args, assignment_backend="auto", precision=None,
                 **kwargs):
        super().__init__(d, k, nepochs, *args, **kwargs)
        self.assignment_backend = assignment_backend
        self.precision = precision

    def train(self, x, init_centroids=None):
        # a tensor means torch is already imported; importing it here for NumPy input
        # would load a second OpenMP runtime next to faiss' on macOS (crash)
        torch = sys.modules.get("torch")
        is_tensor = torch is not None and isinstance(x, torch.Tensor)
        if not is_tensor:
            em = NumpyEmeans.__new__(NumpyEmeans)
            em.__dict__.update(self.__dict__)
            out = NumpyEmeans.train(em, x, init_centroids)
            self.__dict__.update(em.__dict__)
            return out
        from .torch_backend import NeoEmeansTorch
        dev = x.device
        n = x.shape[0]
        keep = self._subset(n)
        xs = x if keep is None else x[torch.as_tensor(keep, device=dev)]
        kw = dict(self._kwargs, nepochs=self.nepochs, batch_size=self.batch_size,
                  alpha0=self.alpha0, batch_law=self.batch_law, seed=self.seed,
                  verbose=self.verbose)
        model = NeoEmeansTorch(self.d, self.k, self.alpha, self.beta, device=dev,
                               precision=self.precision, **kw)
        if init_centroids is not None and isinstance(init_centroids, torch.Tensor):
            init_centroids = init_centroids.to(dev)
        model.train(xs, init_centroids=init_centroids)
        x_np = x.detach().float().cpu().numpy()
        C, labels = self._finish(model, x_np, keep, n)
        self.centroids = torch.as_tensor(C, device=dev)
        self.assignments = None if labels is None else torch.as_tensor(labels, device=dev)
        return self.centroids, self.assignments

    def assign(self, x):
        import torch
        if not isinstance(x, torch.Tensor):
            from ._assign import topm_search
            C = self.centroids.cpu().numpy() if hasattr(self.centroids, "cpu") else self.centroids
            dist, idx = topm_search(np.asarray(x, dtype=np.float32), C, 1)
            return dist[:, 0], idx[:, 0]
        C = self.centroids.to(x.device)
        out_d, out_i = [], []
        for b in range(0, x.shape[0], 65536):
            xb = x[b:b + 65536].float()
            dd = torch.addmm((C * C).sum(1)[None], xb, C.T, alpha=-2).add_(
                (xb * xb).sum(1, keepdim=True))
            v, i = dd.min(dim=1)
            out_d.append(v.clamp_min_(0))
            out_i.append(i)
        return torch.cat(out_d), torch.cat(out_i)

    def assign_neo(self, x, alpha=None, beta=None, max_extra_share=None):
        if hasattr(x, "detach"):
            x = x.detach().float().cpu().numpy()
        return self.model.assign(np.asarray(x, dtype=np.float32), alpha, beta,
                                 max_extra_share=max_extra_share)
