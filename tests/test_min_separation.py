"""Minimum-separation guard (``min_separation``) against duplicate centroids."""
import numpy as np
import pytest

from neo_e_means import Emeans, NeoEmeans, ghost_pairs, make_neo_blobs
from neo_e_means.neo_e_means import choose_separation_splits, close_centroid_pairs


def _blobs():
    return make_neo_blobs(6000, 16, 8, alpha=0.0, beta=0.01, nn_dist=12.0, seed=0)[0]


def _close_pairs(C, U, X, floor):
    """Centroid pairs closer than ``floor`` cluster radii, spread from the memberships."""
    Uc = U.tocsc()
    s2 = np.array([((X[Uc[:, j].indices] - C[j]) ** 2).sum(1).mean() / X.shape[1]
                   if Uc[:, j].nnz else 0.0 for j in range(len(C))])
    i, j, _ = close_centroid_pairs(C, s2, floor)
    return len(i)


# -- (a) the default changes nothing -------------------------------------------------------

# column sums of the first three coordinates, recorded from the code before the option existed
GOLDEN = {"cost": [5.528906, 2.612478, 7.621780], "mass": [7.340938, -0.996207, 8.911730]}


@pytest.mark.parametrize("revival", ["cost", "mass"])
def test_default_is_unchanged(revival):
    X = _blobs()
    C0 = X[np.random.RandomState(1).permutation(len(X))[:8]]
    kw = dict(seed=1, revival=revival, nepochs=6)
    assert NeoEmeans(16, 8).min_separation is None
    a = NeoEmeans(16, 8, 0.2, 0.01, **kw)
    b = NeoEmeans(16, 8, 0.2, 0.01, min_separation=None, **kw)
    Ca, Ua = a.train(X, C0)
    Cb, Ub = b.train(X, C0)
    assert np.array_equal(Ca, Cb) and (Ua != Ub).nnz == 0
    assert a.n_separated == 0
    np.testing.assert_allclose(Ca.sum(0)[:3], GOLDEN[revival], rtol=1e-4, atol=1e-4)


def test_unreachable_floor_changes_nothing():
    # a floor no pair is under never fires, so the run equals the default (cost and plain paths)
    X = _blobs()
    C0 = X[np.random.RandomState(1).permutation(len(X))[:8]]
    for alpha, beta in ((0.2, 0.01), (0.0, 0.0)):
        a = NeoEmeans(16, 8, alpha, beta, seed=1, nepochs=4)
        b = NeoEmeans(16, 8, alpha, beta, seed=1, nepochs=4, min_separation=1e-6)
        Ca, _ = a.train(X, C0)
        Cb, _ = b.train(X, C0)
        assert np.array_equal(Ca, Cb) and b.n_separated == 0


# -- (b) the guard reduces close pairs -----------------------------------------------------

def test_guard_reduces_close_pairs_mass_revival():
    # The exact NEO budget (alpha = 0.2) on separated blobs makes duplicate centroids.
    X = _blobs()
    before = after = ghosts_before = ghosts_after = separated = 0
    for seed in range(6):
        C0 = X[np.random.RandomState(seed).permutation(len(X))[:8]]
        kw = dict(seed=seed, revival="mass", nepochs=6)
        plain = NeoEmeans(16, 8, 0.2, 0.01, **kw)
        C, U = plain.train(X, C0)
        before += _close_pairs(C, U, X, 0.375)
        ghosts_before += len(ghost_pairs(U)[0])
        guarded = NeoEmeans(16, 8, 0.2, 0.01, min_separation=0.375, **kw)
        C, U = guarded.train(X, C0)
        assert C.shape == (8, 16) and np.isfinite(C).all()
        after += _close_pairs(C, U, X, 0.375)
        ghosts_after += len(ghost_pairs(U)[0])
        separated += guarded.n_separated
    assert before >= 6 and separated > 0
    assert after < before and ghosts_after < ghosts_before


@pytest.mark.parametrize("revival", ["cost", "mass"])
def test_guard_runs_and_keeps_k(revival):
    X = _blobs()
    m = NeoEmeans(16, 8, 0.2, 0.01, seed=0, revival=revival, nepochs=6, min_separation=0.75)
    C, U = m.train(X)
    assert C.shape == (8, 16) and np.isfinite(C).all() and U.shape == (len(X), 8)
    assert m.n_separated > 0 and m.n_splits >= m.n_separated
    plain = NeoEmeans(16, 8, seed=0, revival=revival, nepochs=3, min_separation=0.25)
    plain.train(X)  # alpha = beta = 0 fast path tracks the spread too
    assert plain._D1n.sum() > 0


@pytest.mark.parametrize("revival", ["cost", "mass"])
def test_choose_separation_splits(revival):
    rng = np.random.RandomState(0)
    C = np.array([[0, 0], [0.1, 0], [10, 0], [0, 10]], dtype=np.float32)
    usage = np.array([5.0, 9.0, 4.0, 3.0])
    spread2 = np.ones(4, dtype=np.float32)
    axis_norm = np.array([1.0, 1.0, 2.0, 7.0]) if revival == "cost" else None
    # pair (0, 1) is 0.1 apart: the lighter one (0) is freed
    donors, freed = choose_separation_splits(C, usage, spread2, 2.0, axis_norm, rng)
    assert freed.tolist() == [0]
    assert donors[0] != 0 and usage[donors[0]] > 0
    if revival == "cost":
        assert donors.tolist() == [3]  # the donor with the longest axis
    # a pair under the floor but excluded (just split) is left alone
    assert choose_separation_splits(C, usage, spread2, 2.0, axis_norm, rng, exclude=[1]) == (None, None)
    # nothing close enough
    assert choose_separation_splits(C, usage, spread2, 0.01, axis_norm, rng) == (None, None)
    # the same mass: the higher index is freed
    _, freed = choose_separation_splits(C, np.array([5.0, 5.0, 4.0, 3.0]), spread2, 2.0,
                                        axis_norm, rng)
    assert freed.tolist() == [1]


def test_floor_definition():
    # |ci - cj| <= f * sqrt(d * (si^2 + sj^2) / 2), in units of the cluster radius.
    # d = 4, s^2 = (1 + 7) / 2 = 4, radius = sqrt(4 * 4) = 4, distance 6 -> f = 1.5
    C = np.array([[0.0, 0.0, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0]])
    s2 = np.array([1.0, 7.0])
    assert len(close_centroid_pairs(C, s2, 1.5)[0]) == 1    # 6 <= 1.5 * 4
    assert len(close_centroid_pairs(C, s2, 1.49)[0]) == 0


def test_floor_is_dimension_free():
    # the same geometry padded with zero dimensions: the floor must not move (radius uses d)
    rng = np.random.RandomState(0)
    for d in (4, 64, 1024):
        base = rng.randn(2, d)
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        C = np.stack([base[0], base[0] + 0.3 * base[1]])
        s = 0.5 / np.sqrt(d)                      # members sit 0.5 from their centre in any d
        s2 = np.full(2, s * s)
        dist = np.linalg.norm(C[0] - C[1])
        f_edge = dist / 0.5                       # radius 0.5
        assert len(close_centroid_pairs(C, s2, f_edge * 1.001)[0]) == 1
        assert len(close_centroid_pairs(C, s2, f_edge * 0.999)[0]) == 0


def test_emeans_wrapper_passes_option():
    X = _blobs()
    em = Emeans(16, 8, nepochs=3, min_separation=1.0)
    em.train(X)
    assert em.model.min_separation == 1.0


# -- (c) validation ------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "2", [1.0]])
def test_invalid_min_separation(bad):
    with pytest.raises(ValueError, match="min_separation"):
        NeoEmeans(4, 3, min_separation=bad)


def test_min_separation_needs_revival():
    with pytest.raises(ValueError, match="revival"):
        NeoEmeans(4, 3, revival=None, min_separation=2.0)
    NeoEmeans(4, 3, revival=None)           # without the option, revival=None is fine
    NeoEmeans(4, 3, min_separation=2)       # an int is accepted
    NeoEmeans(4, 1, min_separation=2.0)     # k = 1: revival is off, the guard does nothing
