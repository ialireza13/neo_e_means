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


# -- overlap_rule="ratio" ---------------------------------------------------------------

def _overlap_data():
    X, U_true, centers, _ = make_overlap_blobs(6000, 8, 6, alpha=0.5, beta=0.0, nn_dist=6.0,
                                               seed=0)
    return X, U_true, centers


def test_ratio_defaults_unchanged():
    from neo_e_means._overlap import auto_overlap
    m = NeoEmeans(4, 3)
    assert m.overlap_rule == "likelihood" and m.overlap_eps is None
    X, _, _ = _overlap_data()
    C0 = X[:6]
    a = NeoEmeans(8, 6, 0.5, 0.0, seed=0, overlap="auto")
    b = NeoEmeans(8, 6, 0.5, 0.0, seed=0, overlap="auto", overlap_rule="likelihood")
    Ca, Ua = a.train(X, C0)
    Cb, Ub = b.train(X, C0)
    assert np.array_equal(Ca, Cb) and (Ua != Ub).nnz == 0
    assert a.overlap_info["eps"] == b.overlap_info["eps"]
    # the function default is the original rule
    keep = np.ones(len(X), bool)
    U1, e1, _ = auto_overlap(X, Ca, keep, 0.5)
    U2, e2, _ = auto_overlap(X, Ca, keep, 0.5, rule="likelihood")
    assert e1 == e2 and (U1 != U2).nnz == 0


def test_ratio_overlap_between_close_clusters_not_inside():
    from neo_e_means._overlap import auto_overlap
    rng = np.random.default_rng(0)
    C = np.array([[0, 0], [4, 0], [100, 100]], np.float32)
    deep = rng.normal(0, 0.02, (200, 2)).astype(np.float32) + C[0]          # inside cluster 0
    between = rng.normal(0, 0.02, (200, 2)).astype(np.float32) + [2.0, 0.0]  # midway 0 and 1
    far = rng.normal(0, 0.02, (200, 2)).astype(np.float32) + C[2]
    X = np.concatenate([deep, between, far])
    U, eps, logv = auto_overlap(X, C, np.ones(len(X), bool), None, eps=0.2, rule="ratio")
    assert logv is None and eps == 0.2
    deg = np.diff(U.indptr)
    assert (deg[:200] == 1).all() and (deg[400:] == 1).all()
    assert (deg[200:400] == 2).all()


def test_ratio_trains_and_finds_overlap():
    X, _, _ = _overlap_data()
    m = NeoEmeans(8, 6, 1.0, 0.0, seed=0, overlap="auto", overlap_rule="ratio")
    _, U = m.train(X, X[:6])
    info = m.overlap_info
    assert info["rule"] == "ratio"
    from neo_e_means._overlap import AUTO_RATIO_EPS_GRID
    assert info["eps"] in AUTO_RATIO_EPS_GRID
    assert U.nnz > len(X) and info["extra_per_row"] > 0


def test_ratio_prefix_and_ceiling():
    from neo_e_means._overlap import AUTO_MAX_MEMBERSHIPS, auto_overlap
    from neo_e_means._assign import topm_search
    X, _, _ = _overlap_data()
    C = X[:6].copy()
    keep = np.ones(len(X), bool)
    U, _, _ = auto_overlap(X, C, keep, None, eps=0.5, rule="ratio")
    assert np.diff(U.indptr).max() <= AUTO_MAX_MEMBERSHIPS
    dist, idx = topm_search(np.ascontiguousarray(X, np.float32), C.astype(np.float32), 6)
    for r in range(0, len(X), 97):
        members = set(U.indices[U.indptr[r]:U.indptr[r + 1]].tolist())
        t = len(members)
        assert t >= 1 and members == set(idx[r, :t].tolist())         # nearest-first prefix
        if t < 6:
            assert np.sqrt(dist[r, t]) > 1.5 * np.sqrt(dist[r, 0]) - 1e-4
        assert np.sqrt(dist[r, t - 1]) <= 1.5 * np.sqrt(dist[r, 0]) + 1e-4
    for alpha in (0.0, 0.05, 0.3):
        Ua, _, _ = auto_overlap(X, C, keep, alpha, eps=0.5, rule="ratio")
        assert Ua.nnz - len(X) <= round(alpha * len(X))
        assert Ua.nnz >= len(X)
    # the ceiling keeps a prefix too
    Ua, _, _ = auto_overlap(X, C, keep, 0.05, eps=0.5, rule="ratio")
    for r in range(0, len(X), 97):
        members = set(Ua.indices[Ua.indptr[r]:Ua.indptr[r + 1]].tolist())
        assert members == set(idx[r, :len(members)].tolist())


def test_ratio_assign_follows_trained_rule():
    X, _, _ = _overlap_data()
    m = NeoEmeans(8, 6, 1.0, 0.0, seed=0, overlap="auto", overlap_rule="ratio",
                  overlap_eps=0.3)
    m.train(X[:5000], X[:6])
    assert m.overlap_info["eps"] == 0.3
    from neo_e_means._overlap import auto_overlap
    V = m.assign(X[5000:])
    Vref, _, _ = auto_overlap(X[5000:], m.centroids, np.ones(1000, bool), 1.0, eps=0.3,
                              rule="ratio")
    assert (V != Vref).nnz == 0
    # a wider fixed eps gives more memberships than a tighter one
    n_wide = auto_overlap(X[5000:], m.centroids, np.ones(1000, bool), None, eps=1.0,
                          rule="ratio")[0].nnz
    n_tight = auto_overlap(X[5000:], m.centroids, np.ones(1000, bool), None, eps=0.0,
                           rule="ratio")[0].nnz
    assert n_wide > V.nnz > n_tight - 1 and n_tight >= 1000


def test_ratio_validation():
    from neo_e_means._overlap import auto_overlap
    with pytest.raises(ValueError):
        NeoEmeans(4, 3, overlap="auto", overlap_rule="gauss")
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            NeoEmeans(4, 3, overlap="auto", overlap_eps=bad)
    with pytest.raises(ValueError):
        auto_overlap(np.zeros((4, 2), np.float32), np.zeros((2, 2), np.float32),
                     np.ones(4, bool), None, rule="nope")
