"""The drop-in API: same calls as faiss.contrib.e_means, NEO extras."""
import importlib.util

import numpy as np
import pytest

needs_faiss = pytest.mark.skipif(importlib.util.find_spec("faiss") is None,
                                 reason="faiss not installed (optional)")
from neo_e_means import NumpyEmeans, Emeans, make_neo_blobs, primary_labels  # noqa: E402


def _x(n=12000, d=16, k=32, seed=0):
    rng = np.random.default_rng(seed)
    return ((rng.standard_normal((k, d)) * 3)[rng.integers(0, k, n)]
            + rng.standard_normal((n, d))).astype("f4")


@needs_faiss
def test_numpy_emeans_drop_in_matches_faiss_at_zero_overlap():
    from faiss.contrib.e_means import NumpyEmeans as Ref
    x = _x()
    ref = Ref(16, 32, nepochs=3, seed=4, unused_threshold=0, closing_handover=False)
    c_ref, lab_ref = ref.train(x)
    em = NumpyEmeans(16, 32, nepochs=3, seed=4, unused_threshold=0,
                     batch_size=ref.recipe["batch_size"], alpha0=ref.recipe["alpha0"])
    c, lab = em.train(x)
    np.testing.assert_array_equal(lab, lab_ref)
    np.testing.assert_allclose(c, c_ref, rtol=1e-5, atol=1e-5)
    d_ref, a_ref = ref.assign(x[:500])
    d_, a_ = em.assign(x[:500])
    np.testing.assert_array_equal(a_, a_ref)
    np.testing.assert_allclose(d_, d_ref, rtol=1e-4, atol=1e-3)
    for attr in ("centroids", "assignments", "obj", "iteration_stats", "recipe", "n_splits"):
        assert getattr(em, attr) is not None
    assert len(em.obj) == len(em.recipe["epoch_rows"])


def test_neo_extras():
    X, Ut, _, iso = make_neo_blobs(20000, 8, 10, alpha=0.15, beta=0.01, seed=7, nn_dist=4)
    em = NumpyEmeans(8, 10, nepochs=3, alpha=0.15, beta=0.01, seed=0)
    C, lab = em.train(X)
    assert em.memberships.nnz == 23000
    assert (lab == -1).sum() == em.outliers.sum() <= 200
    np.testing.assert_array_equal(lab, primary_labels(X, C, em.memberships))
    # primary label is the nearest assigned centroid
    i = np.flatnonzero(np.diff(em.memberships.indptr) > 1)[0]
    mem = em.memberships[i].indices
    assert lab[i] == mem[np.argmin(((X[i] - C[mem]) ** 2).sum(1))]
    assert em.assign_neo(X[:2000]).nnz == 2000 + 300


def test_max_points_per_centroid_and_validation():
    x = _x(n=20000)
    em = NumpyEmeans(16, 32, nepochs=2, max_points_per_centroid=100, alpha=0.1)
    C, lab = em.train(x)
    assert (lab == -1).sum() == 20000 - 3200
    assert em.memberships.shape == (20000, 32)
    out = lab == -1                     # rows left out of the training subset
    assert em.memberships[out].nnz == 0 and not em.outliers[out].any()
    kept = em.memberships[~out]
    assert kept.nnz == round(1.1 * 3200)  # the budgets apply to the subset
    full = em.assign_neo(x)             # every row, budgets of the full input
    assert full.shape == (20000, 32) and full.nnz == round(1.1 * 20000)
    for bad_cap in (0, -5):
        with pytest.raises(ValueError, match="max_points_per_centroid"):
            NumpyEmeans(16, 32, max_points_per_centroid=bad_cap)
    with pytest.raises(ValueError):
        NumpyEmeans(16, 32).train(x[:10])
    bad = x.copy(); bad[3, 2] = np.nan
    with pytest.raises(ValueError):
        NumpyEmeans(16, 32).train(bad)
    with pytest.raises(NotImplementedError):
        NumpyEmeans(16, 32, spherical=True)


def test_emeans_numpy_input_falls_back_to_cpu():
    x = _x(n=6000)
    c1, l1 = Emeans(16, 32, nepochs=2, seed=1, alpha=0.1).train(x)
    c2, l2 = NumpyEmeans(16, 32, nepochs=2, seed=1, alpha=0.1).train(x)
    np.testing.assert_array_equal(l1, l2)


def test_numpy_input_does_not_import_torch():
    # importing torch next to faiss loads two OpenMP runtimes on macOS (crash)
    import subprocess
    import sys
    code = ("import sys, numpy as np\n"
            "from neo_e_means import Emeans\n"
            "x = np.random.default_rng(0).standard_normal((2000, 8)).astype('f4')\n"
            "Emeans(8, 4, nepochs=1, alpha=0.1, beta=0.01).train(x)\n"
            "assert 'torch' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code], check=True)
