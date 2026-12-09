"""Randomized invariants over many small configurations."""
import numpy as np
import pytest

from neo_e_means import NeoEmeans, NumpyEmeans, neo_objective


def _cases(n_cases, seed=0):
    rng = np.random.default_rng(seed)
    for c in range(n_cases):
        k = int(rng.choice([1, 2, 3, 7, 16, 40]))
        n = int(rng.integers(max(k, 5), 3000))
        d = int(rng.choice([1, 2, 5, 17]))
        alpha = float(rng.choice([0, 0.05, 0.3, 1.0, 2.5]))
        beta = float(rng.choice([0, 0.001, 0.02, 0.2]))
        kw = dict(nepochs=float(rng.choice([0.5, 1, 2.5, 3])),
                  assign_mode=str(rng.choice(["batch", "threshold"])),
                  revival=rng.choice(["cost", "mass", None]),
                  m=None if rng.random() < 0.6 else int(rng.integers(1, 6)),
                  seed=int(rng.integers(0, 1000)))
        if kw["revival"] == "cost" and kw["m"] is not None and kw["m"] < 2:
            kw["m"] = 2
        yield c, n, d, k, alpha, beta, kw


@pytest.mark.parametrize("case", list(_cases(60)), ids=lambda c: "case%d" % c[0])
def test_invariants(case):
    _, n, d, k, alpha, beta, kw = case
    rng = np.random.default_rng(n)
    X = (rng.standard_normal((n, d)) * rng.uniform(0.1, 5)
         + rng.standard_normal((1, d)) * 3).astype("f4")
    if rng.random() < 0.3:  # duplicated rows -> distance ties
        X[: n // 4] = X[0]
    em = NeoEmeans(d, k, alpha, beta, **kw)
    C, U = em.train(X)
    assert C.shape == (k, d) and np.isfinite(C).all()
    na, nb = int(round(alpha * n)), int(round(beta * n))
    assert U.shape == (n, k)
    assert U.nnz == min(n + na, n * k)             # exact global budget (capped by n*k pairs)
    assert (np.diff(U.indptr) == 0).sum() <= nb    # at most beta n outliers
    assert np.isfinite(neo_objective(X, C, U))
    api = NumpyEmeans(d, k, nepochs=kw["nepochs"], seed=kw["seed"], alpha=alpha, beta=beta)
    C2, lab = api.train(X)
    assert lab.shape == (n,) and lab.min() >= -1 and lab.max() < k
    assert ((lab == -1) == api.outliers).all()
