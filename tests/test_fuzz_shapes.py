"""Fuzz the C kernels against numpy on arbitrary shapes.

Targets the SIMD loop tails (m%8, k%8, n%32, m%4...) where an index bug hides
easily. Deterministic (fixed seeds), small sizes, runs anywhere.
"""
import numpy as np
import pytest

import spur_math as sm

DTYPES = ((np.float32, 2e-4), (np.float64, 1e-9))


def _shapes(n, seed=42):
    rng = np.random.default_rng(seed)
    edge = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33]
    out = [(rng.integers(1, 40), rng.integers(1, 40), rng.integers(1, 40))
           for _ in range(n)]
    out += [(m, k, nn) for m in (1, 8, 9) for k in (7, 8, 33) for nn in (1, 16, 32, 33)]
    return out


@pytest.mark.parametrize("trial", range(120))
def test_matmul_nt_matches_numpy(trial):
    m, k, n = _shapes(120)[trial]
    rng = np.random.default_rng(1000 + trial)
    for dt, tol in DTYPES:
        A = rng.standard_normal((m, k)).astype(dt)
        B = rng.standard_normal((n, k)).astype(dt)
        got = sm.matmul_nt(A, B)
        ref = A.astype(np.float64) @ B.astype(np.float64).T
        err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-9)
        assert err < tol, (dt.__name__, m, k, n, float(err))


def _gelu_ref(x):
    import math
    x = x.astype(np.float64)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / np.sqrt(2.0)))


@pytest.mark.parametrize("trial", range(40))
def test_matmul_nt_gelu_matches_reference(trial):
    m, k, n = _shapes(40, seed=7)[trial]
    rng = np.random.default_rng(2000 + trial)
    A = rng.standard_normal((m, k)).astype(np.float32)
    B = rng.standard_normal((n, k)).astype(np.float32)
    bias = rng.standard_normal(n).astype(np.float32)
    base = A.astype(np.float64) @ B.astype(np.float64).T
    for got, ref in ((sm.matmul_nt_gelu(A, B), _gelu_ref(base)),
                     (sm.matmul_nt_gelu(A, B, bias), _gelu_ref(base + bias))):
        err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-9)
        assert err < 1e-2, (m, k, n, float(err))


def test_packed_matches_unpacked():
    rng = np.random.default_rng(3)
    for _ in range(25):
        m, k, n = rng.integers(1, 40, 3)
        A = rng.standard_normal((m, k)).astype(np.float32)
        W = rng.standard_normal((n, k)).astype(np.float32)
        bias = rng.standard_normal(n).astype(np.float32)
        P = sm.PackedNT(W)
        for got, ref in ((P.matmul(A), sm.matmul_nt(A, W)),
                         (P.matmul_gelu(A, bias), sm.matmul_nt_gelu(A, W, bias))):
            err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-9)
            assert err < 1e-5, (m, k, n, float(err))


def test_gelu_backward_matches_finite_differences():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(500)
    x[:20] = [-5.0, -4.0, -3.5, -3.0, -1.0, 0.0, 1.0, 3.0, 3.5, 4.0] * 2
    dy = rng.standard_normal(500)
    h = 1e-6
    fd = (sm.gelu_erf(x + h) - sm.gelu_erf(x - h)) / (2 * h)
    ana = sm.gelu_backward(dy, x) / dy
    err = np.abs(fd - ana).max()
    assert err < 1e-6, float(err)
