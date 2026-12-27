import numpy as np
import pytest
import scipy.sparse as sp

from neo_e_means import NeoEmeans, average_f1, ghost_pairs, make_neo_blobs, make_overlap_blobs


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


def test_auto_removal_cost_follows_secondary_weight():
    assert NeoEmeans(4, 3, 1.0).removal_cost == "neo"
    assert NeoEmeans(4, 3, 0.1).removal_cost == "primary"
    assert NeoEmeans(4, 3, 1.0, secondary_weight=0.5).removal_cost == "neo"
    assert NeoEmeans(4, 3, 1.0, secondary_weight=0.0).removal_cost == "primary"
    assert NeoEmeans(4, 3, 1.0, overlap="auto").removal_cost == "primary"
    assert NeoEmeans(4, 3, 1.0, secondary_weight=0.0, removal_cost="neo").removal_cost == "neo"


def test_primary_centroids_find_every_group_at_high_alpha():
    """With the overlap-aware removal cost, revival stalled and w=0 missed groups at alpha=1."""
    for seed in range(5):
        X, _, T, _ = make_neo_blobs(20000, 32, 16, alpha=0.0, beta=0.01, nn_dist=9.0, seed=seed)
        C0 = X[np.random.RandomState(seed).permutation(len(X))[:16]]
        C, _ = NeoEmeans(32, 16, 1.0, 0.01, seed=seed, secondary_weight=0.0).train(X, C0)
        nearest = np.sqrt(((T[:, None] - C[None]) ** 2).sum(-1)).min(1)
        assert nearest.max() < 1.0


def test_auto_adds_no_chance_overlap():
    """Clusters 6 sd apart: reconstruction error alone added extras to a third of the rows."""
    from neo_e_means._overlap import AUTO_MIN_EXCESS, auto_overlap
    X, U_true, _, _ = make_neo_blobs(32000, 32, 32, alpha=0.0, beta=0.01, nn_dist=6.0, seed=0)
    C0 = X[np.random.RandomState(0).permutation(len(X))[:32]]
    for alpha in (0.3, 4.0):
        m = NeoEmeans(32, 32, alpha, 0.01, seed=0, overlap="auto")
        C, U = m.train(X, C0)
        assert m.overlap_info["excess"] < AUTO_MIN_EXCESS
        assert m.overlap_info["eps"] == -np.inf and m.overlap_info["extra_per_row"] == 0
        assert np.diff(U.indptr).max() == 1
        assert average_f1(U, U_true) > 0.99
        assert np.diff(m.assign(X[:1000]).indptr).max() == 1             # the trained decision
        old, eps, _ = auto_overlap(X, C, np.diff(U.indptr) > 0, alpha, min_excess=0)
        assert eps >= 0 and average_f1(old, U_true) < 0.95


def test_auto_unchanged_where_there_is_overlap():
    from neo_e_means._overlap import AUTO_MIN_EXCESS, auto_overlap
    for alpha in (0.1, 1.0):
        X, _, C, iso = make_overlap_blobs(16000, 32, 16, alpha, 0.01, nn_dist=9.0, seed=0)
        info = {}
        U, eps, _ = auto_overlap(X, C, ~iso, alpha, info=info)
        old, old_eps, _ = auto_overlap(X, C, ~iso, alpha, min_excess=0)
        assert info["excess"] > 2 * AUTO_MIN_EXCESS
        assert eps == old_eps and (U != old).nnz == 0 and U.nnz > (~iso).sum()


def test_auto_checks_chance_only_without_overlap_in_training():
    """Centroids trained with overlap sit between clusters: the check would find no overlap."""
    X, _, _, iso = make_overlap_blobs(16000, 32, 16, 1.0, 0.01, nn_dist=4.0, seed=0)
    C0 = X[np.random.RandomState(0).permutation(len(X))[:16]]
    m = NeoEmeans(32, 16, 1.0, 0.01, seed=0, overlap="auto", secondary_weight=1.0)
    _, U = m.train(X, C0)
    assert "excess" not in m.overlap_info and m.overlap_info["eps"] >= 0
    assert m.overlap_info["extra_per_row"] > 0.5
    m = NeoEmeans(32, 16, 1.0, 0.01, seed=0, overlap="auto")
    m.train(X, C0)
    assert m.overlap_info["excess"] > 0.02 and m.overlap_info["extra_per_row"] > 0.5


def test_auto_one_cluster_and_no_rows():
    from neo_e_means._overlap import auto_overlap
    X = np.random.RandomState(0).randn(50, 4).astype(np.float32)
    U, _, _ = auto_overlap(X, X[:1], np.ones(50, bool), 0.5)
    assert U.nnz == 50
    U, _, _ = auto_overlap(X, X[:3], np.zeros(50, bool), 0.5)
    assert U.nnz == 0
