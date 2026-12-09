import numpy as np
import pytest
import scipy.io as sio
import scipy.sparse as sp

from neo_e_means import _assign, _recipe
from neo_e_means import neo_e_means as ne_mod
from neo_e_means import (NeoEmeans, average_f1, estimate_alpha_beta, make_neo_blobs,
                        neo_assign_greedy, neo_kmeans, neo_objective, neo_select,
                        outlier_scores, threshold_select, topm_search)

faiss = pytest.importorskip("faiss")
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTH2 = os.path.join(HERE, "external/neo-k-means/neo_k_means_vector/synth2.mat")
FAISS_HEAD_BASE = os.path.join(HERE, "external/faiss/contrib/e_means/base.py")
needs_synth2 = pytest.mark.skipif(not os.path.exists(SYNTH2),
                                  reason="run scripts/fetch_external.sh for the paper's synth2.mat")
needs_head = pytest.mark.skipif(not os.path.exists(FAISS_HEAD_BASE),
                                reason="run scripts/fetch_external.sh for faiss HEAD")


def dense(mask, idx, k):
    out = np.zeros((mask.shape[0], k), bool)
    r, c = np.nonzero(mask)
    out[r, idx[r, c]] = True
    return out


# --- recipe ---------------------------------------------------------------

@needs_head
@pytest.mark.parametrize("n,k,d,T", [(1000, 2, 2, 5), (10**5, 256, 32, 3),
                                     (10**6, 4096, 96, 2.5), (5000, 50, 17, 1)])
def test_recipe_matches_faiss(n, k, d, T):
    import importlib.util
    spec = importlib.util.spec_from_file_location("emeans_head_base", FAISS_HEAD_BASE)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)  # the cloned faiss HEAD, which the port follows
    law, _ = base._resolve_batch_law("auto", d)
    assert _recipe.resolve_recipe(n, k, d, T) == base._resolve_recipe(n, k, T, law, None, None)
    assert _recipe.epoch_rows(n, T) == base._epoch_rows(n, T)
    for s in (0, 7, 99):
        assert _recipe.scheduled_alpha(0.3, s, 100) == base._scheduled_alpha(0.3, s, 100)


# --- top-m search and NEO selection --------------------------------------------

def test_topm_backends_agree():
    if _assign.faiss is None:
        pytest.skip("faiss not installed")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 16)).astype("f4")
    c = rng.standard_normal((40, 16)).astype("f4")
    d1, i1 = topm_search(x, c, 5, backend="faiss")
    d2, i2 = topm_search(x, c, 5, backend="numpy", chunk=700)
    assert (i1 == i2).mean() > 0.999
    np.testing.assert_allclose(d1, d2, rtol=1e-4, atol=1e-4)
    full = ((x[:, None, :].astype("f8") - c[None]) ** 2).sum(-1)
    np.testing.assert_array_equal(i1[:, 0], full.argmin(1))


@pytest.mark.parametrize("alpha,beta", [(0, 0), (0.1, 0), (0, 0.02), (0.1, 0.005),
                                        (0.5, 0.05), (1.5, 0.1)])
def test_neo_select_equals_greedy_matlab_loop(alpha, beta):
    rng = np.random.default_rng(1)
    n, k = 300, 6
    D = rng.random((n, k)) * rng.random((n, 1))
    order = np.argsort(D, axis=1)
    mask = neo_select(np.take_along_axis(D, order, 1), order,
                      int(round(alpha * n)), int(round(beta * n)))
    np.testing.assert_array_equal(dense(mask, order, k), neo_assign_greedy(D, alpha, beta))


@pytest.mark.parametrize("alpha,beta", [(0.1, 0.005), (0.3, 0.02)])
def test_neo_select_budgets_and_topm_exactness(alpha, beta):
    rng = np.random.default_rng(2)
    n, k = 5000, 30
    x = rng.standard_normal((n, 8)).astype("f4")
    c = rng.standard_normal((k, 8)).astype("f4")
    na, nb = int(round(alpha * n)), int(round(beta * n))
    df, idf = topm_search(x, c, k)
    full = neo_select(df, idf, na, nb)
    assert full.sum() == n + na                     # trace(U^T U) = (1 + alpha) n
    assert (~full.any(1)).sum() <= nb               # at most beta n outliers
    dm, idm = topm_search(x, c, 12)
    mm, info = neo_select(dm, idm, na, nb, return_info=True)
    assert info["saturated"] == 0
    np.testing.assert_array_equal(dense(mm, idm, k), dense(full, idf, k))
    # the cut-offs reproduce the rank rule
    np.testing.assert_array_equal(threshold_select(dm, info["t1"], info["t2"]), mm)


def test_stochastic_round_unbiased():
    rng = np.random.default_rng(0)
    v = np.mean([_assign.stochastic_round(0.3, rng) for _ in range(20000)])
    assert abs(v - 0.3) < 0.02


# --- full-batch NEO-K-Means -------------------------------------------------------

@needs_synth2
def test_neo_kmeans_reproduces_paper_synth2():
    D = sio.loadmat(SYNTH2)
    X, Ut = D["X"].astype("f4"), sp.csr_matrix(D["ground_C"]).astype(bool)
    from sklearn.cluster import KMeans
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    a, b = estimate_alpha_beta(X, km.cluster_centers_, 1.9, 6)
    C, U, hist = neo_kmeans(X, 2, a, b, init_labels=km.labels_)
    assert round(average_f1(U, Ut), 3) == 0.996     # Table 2, synth2, NEO column
    out = outlier_scores(U, np.asarray(Ut.sum(1)).ravel() == 0)
    assert out["precision"] == out["recall"] == 1.0  # "perfectly finds all the outliers"


def test_neo_kmeans_monotone_and_feasible():
    X, Ut, _, _ = make_neo_blobs(4000, 5, 8, alpha=0.2, beta=0.01, seed=3)
    C, U, hist = neo_kmeans(X, 8, 0.2, 0.01, seed=1)
    assert np.all(np.diff(hist) <= 1e-6 * hist[0])  # Theorem 1
    assert U.nnz == 4000 + 800
    assert np.isclose(hist[-1], neo_objective(X, *neo_kmeans(X, 8, .2, .01, seed=1)[:2]), rtol=1e-3)


def test_neo_kmeans_alpha_beta_zero_is_lloyd():
    from sklearn.cluster import KMeans
    X, _, _, _ = make_neo_blobs(3000, 4, 6, alpha=0, beta=0, seed=4)
    init = X[:6].copy()
    C, U, _ = neo_kmeans(X, 6, 0, 0, init_centroids=init, max_iter=300)
    km = KMeans(6, init=init, n_init=1, algorithm="lloyd", max_iter=300, tol=0).fit(X)
    np.testing.assert_array_equal(U.indices, km.labels_)
    np.testing.assert_allclose(C, km.cluster_centers_, atol=1e-4)


# --- NEO-e-means ----------------------------------------------------------------

def _blobs(n=20000, d=16, k=32, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((k, d)) * 3)[rng.integers(0, k, n)] + rng.standard_normal((n, d))


def test_reduces_to_e_means_without_revival():
    from faiss.contrib.e_means import NumpyEmeans
    x = _blobs().astype("f4")
    ref = NumpyEmeans(16, 32, nepochs=3, seed=5, unused_threshold=0, closing_handover=False)
    c_ref, lab_ref = ref.train(x)
    em = NeoEmeans(16, 32, 0, 0, nepochs=3, seed=5, revival=None,
                   batch_size=ref.recipe["batch_size"], alpha0=ref.recipe["alpha0"])
    c, U = em.train(x)
    assert em.recipe["batch_size"] == ref.recipe["batch_size"]
    np.testing.assert_array_equal(U.indices, lab_ref)
    np.testing.assert_allclose(c, c_ref, rtol=1e-5, atol=1e-5)


def test_reduces_to_e_means_with_cost_revival():
    """Drive faiss' NumpyEmeans batch API on the same batches; compare EMA state."""
    from faiss.contrib.e_means import NumpyEmeans
    from faiss.contrib.e_means.base import _epoch_seed
    x = _blobs(n=12000, k=64, seed=1).astype("f4")
    n, k, T, seed = len(x), 64, 3, 9
    ref = NumpyEmeans(16, k, nepochs=T, seed=seed, closing_handover=False)
    ref.begin(n, x[np.random.RandomState(seed).permutation(n)[:k]])
    B = ref.recipe["batch_size"]
    for e, rows in enumerate(ref.recipe["epoch_rows"]):
        order = np.random.RandomState(_epoch_seed(seed, e)).permutation(n)
        for b in range(0, rows, B):
            ref.update(ref.accumulate(x[order[b:min(b + B, rows)]]))
        if e < T - 1:
            ref.end_epoch()
    em = NeoEmeans(16, k, 0, 0, nepochs=T, seed=seed, finalize=False, revive_last_epoch=True,
                   batch_size=B, alpha0=ref.recipe["alpha0"])
    em.train(x)
    assert ref.n_splits == em.n_splits > 0
    np.testing.assert_allclose(em.centroids, ref.current_centroids(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("mode", ["batch", "threshold"])
def test_neo_e_means_constraints_and_quality(mode):
    X, Ut, _, isout = make_neo_blobs(20000, 8, 10, alpha=0.15, beta=0.01, seed=7)
    runs = []  # best of 3 seeds by objective, as the paper picks best of 5
    for seed in range(3):
        em = NeoEmeans(8, 10, 0.15, 0.01, nepochs=5, assign_mode=mode, seed=seed)
        C, U = em.train(X)
        runs.append((neo_objective(X, C, U), seed, em, U))
    _, _, em, U = min(runs, key=lambda r: r[0])
    assert U.nnz == 20000 + 3000
    assert (np.asarray(U.sum(1)).ravel() == 0).sum() <= 200
    assert average_f1(U, Ut) > 0.9
    assert outlier_scores(U, isout)["f1"] > 0.9
    if mode == "threshold":  # moving-pass assignment rate tracks 1 + alpha
        h = em.history[-1]
        assert abs(h["assignments"] / 20000 - 1.15) < 0.03


def test_numpy_fallback_matches_faiss(monkeypatch):
    X, _, _, _ = make_neo_blobs(6000, 6, 12, alpha=0.1, beta=0.01, seed=8)
    a = NeoEmeans(6, 12, 0.1, 0.01, nepochs=2, seed=3).train(X)
    monkeypatch.setattr(ne_mod, "faiss", None)
    monkeypatch.setattr(_assign, "faiss", None)
    b = NeoEmeans(6, 12, 0.1, 0.01, nepochs=2, seed=3, backend="numpy").train(X)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-3, atol=1e-3)
    assert (a[1] != b[1]).nnz <= 0.01 * a[1].nnz


def test_assign_new_data_budgets():
    X, _, _, _ = make_neo_blobs(8000, 4, 5, alpha=0.1, beta=0.01, seed=9)
    em = NeoEmeans(4, 5, 0.1, 0.01, nepochs=3, seed=0)
    em.train(X[:6000])
    U = em.assign(X[6000:])
    assert U.nnz == 2000 + 200


def test_exact_global_select_ragged_widening_is_exact():
    """Start from m=2 so many rows saturate; the widened result must equal m=k."""
    from neo_e_means.neo_e_means import exact_global_select
    from neo_e_means import memberships_to_csr
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4000, 6)).astype("f4")
    c = (0.3 * rng.standard_normal((50, 6))).astype("f4")  # crowded centroids
    na, nb = 1200, 40
    df, idf = topm_search(x, c, 50)
    ref = memberships_to_csr(neo_select(df, idf, na, nb), idf, 50)
    d2, i2 = topm_search(x, c, 2)
    U, info = exact_global_select(d2, i2, 50, na, nb, lambda r, w: topm_search(x[r], c, w))
    assert info["widened_rows"] > 0 and info["pieces"] > 2
    assert (U != ref).nnz == 0


def test_neo_kmeans_small_m_is_exact():
    """The default small candidate width (with widening) equals the full m=k search."""
    rng = np.random.default_rng(3)
    X = (rng.normal(size=(3000, 8)) + rng.integers(0, 4, 3000)[:, None] * 2.0).astype(np.float32)
    init = X[:12].copy()
    for a, b in [(0.1, 0.01), (1.5, 0.05)]:
        C1, U1, h1 = neo_kmeans(X, 12, a, b, init_centroids=init, max_iter=8)
        C2, U2, h2 = neo_kmeans(X, 12, a, b, init_centroids=init, max_iter=8, m=12)
        assert (U1 != U2).nnz == 0
        np.testing.assert_allclose(h1, h2, rtol=1e-6)
        np.testing.assert_allclose(C1, C2, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n,k,m", [(5000, 64, 5), (3000, 40, 40), (2500, 300, 30), (7, 3, 2)])
def test_threaded_topm_matches_float64(n, k, m):
    """Threaded blocked top-m (both selection paths) vs a float64 brute force."""
    rng = np.random.default_rng(n + k)
    x = rng.standard_normal((n, 12)).astype(np.float32)
    c = rng.standard_normal((k, 12)).astype(np.float32)
    D = ((x[:, None, :].astype(np.float64) - c[None].astype(np.float64)) ** 2).sum(-1)
    ref = np.argsort(D, axis=1, kind="stable")[:, :m]
    for threads in (1, 4):
        d, i = _assign._topm_numpy(x, c, m, threads=threads)
        assert (i == ref).mean() > 0.9995
        np.testing.assert_allclose(d, np.take_along_axis(D, i, 1), rtol=1e-4, atol=1e-4)
        assert np.all(np.diff(d, axis=1) >= 0)
