import numpy as np
import pytest
import scipy.sparse as sp

from neo_e_means import NeoEmeans, ghost_pairs, make_neo_blobs, make_overlap_blobs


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
