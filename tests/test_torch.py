"""Torch backend tests. Run in a separate process from faiss on macOS:
NEO_EMEANS_NO_FAISS=1 pytest tests/test_torch.py"""
import os

import numpy as np
import pytest

if os.environ.get("NEO_EMEANS_NO_FAISS", "0") in ("", "0"):
    pytest.skip("set NEO_EMEANS_NO_FAISS=1 to run torch tests (libomp clash with faiss)",
                allow_module_level=True)
torch = pytest.importorskip("torch")

from neo_e_means import NeoEmeans, average_f1, make_neo_blobs, neo_select, outlier_scores
from neo_e_means.torch_backend import NeoEmeansTorch, _neo_select_t

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) \
    + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_device_select_matches_numpy(device):
    rng = np.random.default_rng(0)
    dist = np.sort(rng.random((4000, 6)).astype("f4"), axis=1)
    idx = np.argsort(rng.random((4000, 6)), axis=1)
    ref = neo_select(dist, idx, 400, 40)
    got = _neo_select_t(torch.as_tensor(dist, device=device), 40, 440).cpu().numpy()
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,lr", [("batch", 0.05), ("threshold", 0.05), ("threshold", "rm")])
def test_torch_matches_numpy_backend(device, mode, lr):
    X, Ut, _, iso = make_neo_blobs(20000, 8, 10, alpha=0.15, beta=0.01, seed=7)
    a = NeoEmeans(8, 10, 0.15, 0.01, nepochs=3, seed=1, assign_mode=mode, backend="numpy",
                  threshold_lr=lr)
    ca, Ua = a.train(X)
    b = NeoEmeansTorch(8, 10, 0.15, 0.01, nepochs=3, seed=1, assign_mode=mode, device=device,
                       precision="fp32", threshold_lr=lr)
    cb, Ub = b.train(X)
    assert Ub.nnz == 20000 + 3000
    assert b.n_splits == a.n_splits
    np.testing.assert_allclose(cb, ca, rtol=2e-3, atol=2e-3)
    assert abs(average_f1(Ub, Ut) - average_f1(Ua, Ut)) < 0.01
    assert outlier_scores(Ub, iso)["f1"] > 0.95


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("k,d,m", [(1024, 32, 5), (1000, 17, 8), (300, 100, 3)])
def test_triton_topm_exact(k, d, m):
    from neo_e_means.triton_topm import topm_triton
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(20000, d, device="cuda", generator=g)
    C = torch.randn(k, d, device="cuda", generator=g)
    v, i = topm_triton(x, C, (C * C).sum(1), m, "ieee")
    ref = torch.topk(torch.cdist(x.double(), C.double()).pow(2), m, 1, largest=False)
    assert (i == ref.indices).float().mean() > 0.9999
    torch.testing.assert_close(v.double(), ref.values, rtol=1e-4, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_large_k_training_uses_triton():
    X, Ut, _, iso = make_neo_blobs(60000, 16, 512, alpha=0.1, beta=0.01, seed=3, nn_dist=4)
    a = NeoEmeans(16, 512, 0.1, 0.01, nepochs=2, seed=0).train(X)
    for prec in ("fp32", "tf32"):
        b = NeoEmeansTorch(16, 512, 0.1, 0.01, nepochs=2, seed=0, device="cuda", precision=prec)
        cb, Ub = b.train(X)
        assert Ub.nnz == 60000 + 6000
        assert abs(average_f1(Ub, Ut) - average_f1(a[1], Ut)) < 0.02


@pytest.mark.parametrize("device", DEVICES)
def test_device_global_select_matches_numpy(device):
    from neo_e_means import topm_search, memberships_to_csr
    from neo_e_means.torch_backend import exact_global_select_t
    import scipy.sparse as sp
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4000, 6)).astype("f4")
    c = (0.3 * rng.standard_normal((50, 6))).astype("f4")
    df, idf = topm_search(x, c, 50, backend="numpy")
    ref = memberships_to_csr(neo_select(df, idf, 1200, 40), idf, 50)
    d2, i2 = topm_search(x, c, 2, backend="numpy")
    xt = torch.as_tensor(x, device=device)

    def search(rows, w):
        d_, i_ = topm_search(xt[rows].cpu().numpy(), c, w, backend="numpy")
        return torch.as_tensor(d_, device=device), torch.as_tensor(i_, device=device)
    if device == "mps":
        pytest.skip("MPS uses the host selection path")
    r, cc, info = exact_global_select_t(torch.as_tensor(d2, device=device),
                                        torch.as_tensor(i2, device=device), 50, 1200, 40, search)
    U = sp.csr_matrix((np.ones(len(r), bool), (r.cpu().numpy(), cc.cpu().numpy())), shape=(4000, 50))
    assert info["widened_rows"] > 0
    assert (U != ref).nnz == 0


@pytest.mark.parametrize("device", DEVICES)
def test_emeans_tensor_drop_in(device):
    from neo_e_means import Emeans
    X, Ut, _, iso = make_neo_blobs(20000, 8, 10, alpha=0.15, beta=0.01, seed=7, nn_dist=4)
    xt = torch.as_tensor(X, device=device)
    em = Emeans(8, 10, nepochs=3, alpha=0.15, beta=0.01, seed=0, precision="fp32")
    C, lab = em.train(xt)
    assert C.device.type == xt.device.type and lab.device.type == xt.device.type
    assert em.memberships.nnz == 23000
    d_, a_ = em.assign(xt[:100])
    assert a_.shape == (100,) and d_.device.type == xt.device.type


def _fuzz_cases():
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_fuzz import _cases
    return list(_cases(25, seed=1))


@pytest.mark.parametrize("case", _fuzz_cases(), ids=lambda c: "case%d" % c[0])
def test_torch_invariants(case):
    _, n, d, k, alpha, beta, kw = case
    rng = np.random.default_rng(n)
    X = (rng.standard_normal((n, d)) * rng.uniform(0.1, 5)).astype("f4")
    em = NeoEmeansTorch(d, k, alpha, beta, device=DEVICES[-1], precision="fp32", **kw)
    C, U = em.train(X)
    assert np.isfinite(C).all()
    assert U.nnz == min(n + int(round(alpha * n)), n * k)
    assert (np.diff(U.indptr) == 0).sum() <= int(round(beta * n))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("revival", ["cost", "mass"])
def test_torch_min_separation(device, revival):
    from neo_e_means import ghost_pairs
    X, _, _, _ = make_neo_blobs(6000, 16, 8, alpha=0.0, beta=0.01, nn_dist=12.0, seed=0)
    C0 = X[np.random.RandomState(1).permutation(len(X))[:8]]
    kw = dict(seed=1, revival=revival, nepochs=6, device=device, precision="fp32")
    a = NeoEmeansTorch(16, 8, 0.2, 0.01, **kw)
    b = NeoEmeansTorch(16, 8, 0.2, 0.01, min_separation=None, **kw)
    Ca, Ua = a.train(X, C0)
    Cb, Ub = b.train(X, C0)
    # atomics make index_add_ order-dependent on some devices: compare up to float noise
    np.testing.assert_allclose(Ca, Cb, atol=1e-3)
    assert Ua.nnz == Ub.nnz and a.n_separated == 0
    g = NeoEmeansTorch(16, 8, 0.2, 0.01, min_separation=0.75, **kw)
    Cg, Ug = g.train(X, C0)
    assert Cg.shape == (8, 16) and np.isfinite(Cg).all() and g.n_separated > 0
    if revival == "mass":  # the numpy-backend test's case: fewer duplicate pairs
        ghosts = [len(ghost_pairs(NeoEmeansTorch(
            16, 8, 0.2, 0.01, min_separation=ms, **dict(kw, seed=s)).train(
            X, X[np.random.RandomState(s).permutation(len(X))[:8]])[1])[0])
            for ms in (None, 0.375) for s in range(4)]
        assert sum(ghosts[4:]) < sum(ghosts[:4])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kw", [dict(secondary_weight=0.0), dict(secondary_weight=0.5),
                                dict(overlap="auto"), dict(overlap="auto", secondary_weight=0.5)],
                         ids=["w0", "w0.5", "auto", "auto-w0.5"])
@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_torch_secondary_weight_matches_numpy(device, kw, alpha):
    """The torch backend used to ignore secondary_weight (w=0 returned the w=1 centroids)."""
    X, _, _, _ = make_neo_blobs(20000, 32, 16, alpha=0.0, beta=0.01, nn_dist=9.0, seed=0)
    a = NeoEmeans(32, 16, alpha, 0.01, nepochs=3, seed=1, **kw)
    ca, Ua = a.train(X)
    b = NeoEmeansTorch(32, 16, alpha, 0.01, nepochs=3, seed=1, device=device, precision="fp32", **kw)
    cb, Ub = b.train(X)
    assert b.n_splits == a.n_splits
    np.testing.assert_allclose(cb, ca, atol=1e-3)
    assert (Ua != Ub).nnz <= 1e-3 * Ua.nnz
    base, _ = NeoEmeansTorch(32, 16, alpha, 0.01, nepochs=3, seed=1, device=device,
                             precision="fp32").train(X)
    assert np.abs(cb - base).max() > 0.05                       # the option has an effect


def test_torch_rejects_unsupported_options():
    for kw in (dict(secondary_weight="likelihood"), dict(removal_cost="likelihood"),
               dict(overlap_exclusion="bimodal")):
        with pytest.raises(ValueError, match="torch backend"):
            NeoEmeansTorch(4, 3, 0.1, 0.01, device="cpu", **kw)
