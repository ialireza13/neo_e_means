import numpy as np
import pytest
import scipy.sparse as sp

from neo_e_means import NeoEmeans, ghost_pairs, make_neo_blobs, make_overlap_blobs
from neo_e_means.api import primary_labels


def test_ghost_pairs():
    # clusters 0 and 1 share all members, 2 overlaps 0 at Jaccard 0.5, 3 is disjoint
    U = np.zeros((10, 4), bool)
    U[:4, 0] = U[:4, 1] = True
    U[2:6, 2] = True
    U[6:, 3] = True
    pairs, jac = ghost_pairs(sp.csr_matrix(U))
    assert pairs.tolist() == [[0, 1]]
    assert jac.tolist() == [1.0]
    pairs, jac = ghost_pairs(sp.csr_matrix(U), threshold=0.3)
    assert pairs.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert ghost_pairs(sp.csr_matrix((5, 3), dtype=bool))[0].shape == (0, 2)


def test_defaults_unchanged():
    m = NeoEmeans(4, 3, 0.1, 0.01)
    assert m.overlap == "budget" and m.secondary_weight == 1.0
    assert NeoEmeans(4, 3, overlap="auto").secondary_weight == 0.0
    assert NeoEmeans(4, 3, overlap="auto", secondary_weight=1).secondary_weight == 1.0
    with pytest.raises(ValueError):
        NeoEmeans(4, 3, overlap="free")


def test_budget_mode_matches_explicit_weight():
    X, _, _, _ = make_neo_blobs(3000, 8, 6, alpha=0.0, beta=0.01, nn_dist=9.0, seed=1)
    C0 = X[:6]
    a = NeoEmeans(8, 6, 0.1, 0.01, seed=3)
    b = NeoEmeans(8, 6, 0.1, 0.01, seed=3, secondary_weight=1.0, overlap="budget")
    Ca, Ua = a.train(X, C0)
    Cb, Ub = b.train(X, C0)
    assert np.array_equal(Ca, Cb) and (Ua != Ub).nnz == 0


def test_auto_separated_no_forced_overlap():
    X, U_true, _, iso = make_neo_blobs(6000, 16, 8, alpha=0.0, beta=0.01, nn_dist=12.0, seed=0)
    C0 = X[np.random.RandomState(0).permutation(len(X))[:8]]
    budget = NeoEmeans(16, 8, 0.2, 0.01, seed=0)
    _, Ub = budget.train(X, C0)
    auto = NeoEmeans(16, 8, 0.2, 0.01, seed=0, overlap="auto")
    _, Ua = auto.train(X, C0)
    n = len(X)
    assert Ub.nnz == round(1.2 * n)                            # the forced (1+alpha)n budget
    assert auto.overlap_info["extra_per_row"] < 0.05           # data says: no overlap
    assert (np.diff(Ua.indptr) == 0).sum() == round(0.01 * n)   # beta n outliers kept
    assert len(ghost_pairs(Ua)[0]) == 0


def test_auto_finds_overlap_and_respects_ceiling():
    X, U_true, _, _ = make_overlap_blobs(8000, 16, 8, alpha=1.0, beta=0.0, nn_dist=6.0, seed=0)
    C0 = X[np.random.RandomState(1).permutation(len(X))[:8]]
    m = NeoEmeans(16, 8, 1.0, 0.0, seed=0, overlap="auto")
    _, U = m.train(X, C0)
    extra = U.nnz - len(X)
    assert 0 < extra <= round(1.0 * len(X))
    assert np.diff(U.indptr).max() <= 5
    tight = NeoEmeans(16, 8, 0.05, 0.0, seed=0, overlap="auto")
    _, U2 = tight.train(X, C0)
    assert U2.nnz - len(X) <= round(0.05 * len(X))


def test_auto_assign_new_rows():
    X, _, _, _ = make_neo_blobs(4000, 8, 5, alpha=0.0, beta=0.01, nn_dist=9.0, seed=2)
    m = NeoEmeans(8, 5, 0.1, 0.01, seed=0, overlap="auto")
    _, U = m.train(X[:3000], X[:5])
    V = m.assign(X[3000:])
    assert V.shape == (1000, 5)
    assert (np.diff(V.indptr) == 0).sum() == 10                 # beta of the new rows
    assert V.nnz - 990 <= 100                                     # alpha ceiling


# -- max_extra_share (per-cluster fair-share cap) -----------------------------------------

def _tight_and_diffuse(seed=0):
    """Two close clusters with tight spread, two close clusters with wide spread."""
    from neo_e_means._overlap import auto_overlap  # noqa: F401
    rng = np.random.RandomState(seed)
    d = 4
    C = np.zeros((4, d), np.float32)
    C[1, 0] = 1.0
    C[2, 1] = 40.0
    C[3, 1] = 40.0
    C[3, 0] = 12.0
    sig = [0.4, 0.4, 3.0, 3.0]
    X = np.vstack([C[j] + sig[j] * rng.randn(1500, d) for j in range(4)]).astype(np.float32)
    return X, C


def _prefix_ok(X, C, U):
    D = ((X[:, None, :] - C[None]) ** 2).sum(-1)
    order = np.argsort(D, axis=1)
    for i in range(0, len(X), 7):
        s = set(U.indices[U.indptr[i]:U.indptr[i + 1]].tolist())
        if s and s != set(order[i, :len(s)].tolist()):
            return False
    return True


def test_max_extra_share_default_identical():
    X, _, _, _ = make_overlap_blobs(3000, 8, 6, alpha=0.5, beta=0.01, nn_dist=5.0, seed=3)
    C0 = X[np.random.RandomState(0).permutation(len(X))[:6]]
    a = NeoEmeans(8, 6, 0.5, 0.01, seed=0, overlap="auto")
    _, Ua = a.train(X, C0)
    b = NeoEmeans(8, 6, 0.5, 0.01, seed=0, overlap="auto", max_extra_share=None)
    _, Ub = b.train(X, C0)
    assert (Ua != Ub).nnz == 0
    assert a.max_extra_share is None
    assert (a.assign(X[:500]) != b.assign(X[:500])).nnz == 0
    # a cap too loose to bind gives the same memberships
    c = NeoEmeans(8, 6, 0.5, 0.01, seed=0, overlap="auto", max_extra_share=1e6)
    _, Uc = c.train(X, C0)
    assert (Ua != Uc).nnz == 0


def test_max_extra_share_caps_received_extras():
    from neo_e_means._overlap import auto_overlap
    X, C = _tight_and_diffuse()
    keep = np.ones(len(X), bool)
    info0, info1 = {}, {}
    U0, e, logv = auto_overlap(X, C, keep, None, eps=0.5, info=info0)
    for share in (0.0, 0.05, 0.2):
        info = {}
        U, _, _ = auto_overlap(X, C, keep, None, eps=0.5, logv=logv, max_extra_share=share,
                               info=info)
        prim = np.bincount(((X[:, None] - C[None]) ** 2).sum(-1).argmin(1), minlength=4)
        got = info["extra_per_cluster"]
        assert (got <= np.floor(share * prim + 1e-9)).all()
        assert (got <= info0["extra_per_cluster"]).all()
        assert np.diff(U.indptr).min() == 1 if share == 0.0 else True
        assert _prefix_ok(X, C, U)
        assert U.nnz == len(X) + got.sum()
    assert _prefix_ok(X, C, U0)
    # the imbalance is real without a cap, and the cap evens it out
    base = info0["extra_per_cluster"]
    assert base[:2].sum() > 3 * base[2:].sum()           # tight pair takes most of the extras
    info1 = {}
    auto_overlap(X, C, keep, None, eps=0.5, logv=logv, max_extra_share=0.05, info=info1)
    assert info1["extra_per_cluster"].max() <= 0.05 * 1500 + 1


def test_max_extra_share_with_alpha_ceiling_and_outliers():
    from neo_e_means._overlap import auto_overlap
    X, C = _tight_and_diffuse()
    keep = np.ones(len(X), bool)
    keep[::50] = False
    info = {}
    U, _, _ = auto_overlap(X, C, keep, 0.1, eps=0.5, max_extra_share=0.1, info=info)
    assert (np.diff(U.indptr)[~keep] == 0).all()
    assert U.nnz - keep.sum() <= round(0.1 * len(X))
    assert info["extra_per_cluster"].sum() == U.nnz - keep.sum()


def test_max_extra_share_validation():
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            NeoEmeans(4, 3, overlap="auto", max_extra_share=bad)
    with pytest.raises(ValueError):
        NeoEmeans(4, 3, max_extra_share=0.5)          # budget mode: no per-cluster cap
    assert NeoEmeans(4, 3, overlap="auto", max_extra_share=0).max_extra_share == 0.0
    assert NeoEmeans(4, 3, overlap="auto", max_extra_share=1).max_extra_share == 1.0


def test_overlap_info_extra_per_cluster():
    X, _, _, _ = make_overlap_blobs(4000, 8, 5, alpha=0.6, beta=0.0, nn_dist=5.0, seed=1)
    for share in (None, 0.1):
        m = NeoEmeans(8, 5, 0.6, 0.0, seed=0, overlap="auto", max_extra_share=share)
        _, U = m.train(X, X[:5])
        epc = m.overlap_info["extra_per_cluster"]
        assert epc.shape == (5,) and epc.dtype.kind == "i"
        assert epc.sum() == U.nnz - len(X)
        assert np.isclose(epc.sum() / len(X), m.overlap_info["extra_per_row"])
        if share is not None:
            prim = np.bincount(primary_labels(X, m.centroids, U), minlength=5)
            assert (epc <= np.floor(share * prim + 1e-9)).all()
    # new rows follow the trained cap; overriding with 0 gives no extras
    V = m.assign(X[:1000])
    assert V.nnz >= 1000
    assert m.assign(X[:1000], max_extra_share=0.0).nnz == 1000
    assert V.nnz - 1000 <= 0.1 * 1000 + 5
