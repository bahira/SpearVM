"""BF16 x FP32 AVX2 GEMV and the Kulisch exact f32 sum.

The bf16 widening is checked against a from-scratch scalar formula (not the
same shift expression), the GEMV against a float64 matvec of the widened
inputs, and the exact sum against Python's Fraction arithmetic.
"""
import math
from fractions import Fraction

import numpy as np

import spur_math as sm


def _bf16(x):
    """float32 -> bf16 bit patterns, round to nearest even."""
    u = np.asarray(x, np.float32).view(np.uint32)
    rb = u + (((u >> 16) & 1) + 0x7FFF)
    return (rb >> 16).astype(np.uint16)


def _scalar(b):
    """bf16 bits -> the exact value as a Python float (independent formula)."""
    s = -1.0 if b >> 15 else 1.0
    e, m = (b >> 7) & 0xFF, b & 0x7F
    if e == 0:
        return s * m * 2.0 ** -133
    if e == 255:
        return s * math.inf if m == 0 else math.nan
    return s * (1.0 + m / 128.0) * 2.0 ** (e - 127)


def test_bf16_widen_is_exact():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 65536, 2000, dtype=np.uint32).astype(np.uint16)
    bits[:4] = [0, 0x8000, 0x7F80, 0x3F80]        # +0, -0, +inf, 1.0
    got = sm.bf16_widen(bits)
    for b, g in zip(bits, got):
        ref = _scalar(int(b))
        if math.isnan(ref):
            assert math.isnan(g)
        else:
            assert np.float32(g) == np.float32(ref), (hex(b), g, ref)


def test_gemv_bf16a_matches_scalar_oracle():
    rng = np.random.default_rng(1)
    for m, n in [(3, 8), (5, 13), (1, 1), (17, 33)]:   # 13/33 hit the tail
        w = rng.standard_normal((m, n)).astype(np.float32)
        x = _bf16(rng.standard_normal(n))
        got = sm.gemv_bf16a_f32w(x, w)
        xf = np.array([_scalar(int(b)) for b in x], np.float64)
        ref = w.astype(np.float64) @ xf
        assert np.allclose(got, ref, rtol=1e-5, atol=1e-5), (m, n)
    with np.testing.assert_raises(ValueError):
        sm.gemv_bf16a_f32w(np.zeros(3, np.uint16), np.zeros((2, 4), np.float32))


def _exact(x):
    return sum((Fraction(float(v)) for v in x), Fraction(0))


def test_kulisch_cancellation():
    s, exact = sm.kulisch_sum(np.array([1e16, 1, -1e16, 1], np.float32))
    assert exact and s == 2.0


def test_kulisch_vs_fraction():
    rng = np.random.default_rng(2)
    cases = [rng.standard_normal(64) * 10.0 ** rng.integers(-30, 30, 64)
             for _ in range(20)]
    cases.append(rng.standard_normal(8).astype(np.float32) * 1e-44)  # subnormals
    for x in cases:
        x = x.astype(np.float32)
        s, exact = sm.kulisch_sum(x)
        ex = _exact(x)
        if exact:
            assert Fraction(s) == ex
        else:
            fd = float(ex)
            assert abs(s - fd) <= abs(fd) * 1e-15, (s, fd)


def test_kulisch_flags_inexact():
    # 2^60 + 2^-60 needs 120 bits: not representable in a double
    s, exact = sm.kulisch_sum(np.array([2.0 ** 60, 2.0 ** -60], np.float32))
    assert not exact and s == float(2.0 ** 60)


def test_kulisch_nonfinite_and_empty():
    inf, nan = np.float32(np.inf), np.float32(np.nan)
    assert sm.kulisch_sum(np.array([inf, 1.0], np.float32)) == (math.inf, False)
    assert sm.kulisch_sum(np.array([-inf], np.float32)) == (-math.inf, False)
    s, ex = sm.kulisch_sum(np.array([inf, -inf], np.float32))
    assert math.isnan(s) and not ex
    s, ex = sm.kulisch_sum(np.array([nan, 1.0], np.float32))
    assert math.isnan(s) and not ex
    assert sm.kulisch_sum(np.array([], np.float32)) == (0.0, True)


def test_kulisch_matches_fsum_when_exact():
    rng = np.random.default_rng(3)
    for _ in range(10):
        x = rng.standard_normal(1000).astype(np.float32)
        s, exact = sm.kulisch_sum(x)
        if exact:
            assert s == math.fsum(x.astype(np.float64))


def _ref_round(x):
    """xeno_py's own reference: (u + 0x7FFF + ((u >> 16) & 1)) >> 16."""
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def test_bf16_round_matches_reference_and_roundtrip():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(1001).astype(np.float32)
    x[:4] = [0.0, -0.0, np.inf, -1e-45]        # incl. a subnormal
    got = sm.f32_to_bf16(x)
    ref = _ref_round(x)
    np.testing.assert_array_equal(got, ref)
    nan_bits = sm.f32_to_bf16(np.array([np.nan], np.float32))[0]
    assert (nan_bits & 0x7F80) == 0x7F80 and (nan_bits & 0x7F) != 0
    # widen(round(x)) is the bf16 projection: rounding again is the identity
    np.testing.assert_array_equal(sm.f32_to_bf16(sm.bf16_to_f32(got)), got)
    # bf16 -> f32 -> bf16 is the identity on every bit pattern
    all16 = np.arange(65536, dtype=np.uint16)
    np.testing.assert_array_equal(sm.f32_to_bf16(sm.bf16_to_f32(all16)), all16)


def test_bf16_round_ties_to_even():
    # the exact midpoint between two bf16 neighbours rounds to the even one
    for b in (0x3F80, 0x3F81, 0x4000, 0x4001):
        u = np.uint32(b << 16 | 0x8000)
        mid = np.array([u], np.uint32).view(np.float32)
        want = b if (b & 1) == 0 else b + 1
        assert sm.f32_to_bf16(mid)[0] == want, hex(b)


def test_gemv_bf16a_backward_matches_reference():
    rng = np.random.default_rng(5)
    m, n = 4, 13                            # odd n: the scalar tail runs
    w = rng.standard_normal((m, n)).astype(np.float32)
    x = _bf16(rng.standard_normal(n))
    dy = rng.standard_normal(m).astype(np.float32)
    dx, dw = sm.gemv_bf16a_f32w_backward(dy, x, w)
    xf = sm.bf16_widen(x).astype(np.float64)
    assert np.allclose(dx, w.astype(np.float64).T @ dy, rtol=1e-5, atol=1e-5)
    assert np.allclose(dw, np.outer(dy, xf), rtol=1e-5, atol=1e-5)
    eps = 1e-3                              # finite differences on dW

    def loss(w2):
        return float(dy.astype(np.float64) @ (w2 @ xf))
    for i, j in [(0, 0), (2, 5), (3, 12)]:
        wp, wm = w.astype(np.float64).copy(), w.astype(np.float64).copy()
        wp[i, j] += eps
        wm[i, j] -= eps
        fd = (loss(wp) - loss(wm)) / (2 * eps)
        assert abs(fd - dw[i, j]) < 1e-3 * max(1.0, abs(fd)), (i, j)


def test_bf16_storage_mlp_trains():
    """bf16 storage, f32 compute: activations and weight copies are bf16,
    the master weights and gradients stay f32 - the loss must go down."""
    rng = np.random.default_rng(6)
    X = rng.standard_normal((32, 8)).astype(np.float32)
    T = (X @ rng.standard_normal((8, 3)).astype(np.float32) > 0).astype(np.float32)
    W1 = (rng.standard_normal((16, 8)) * 0.5).astype(np.float32)
    W2 = (rng.standard_normal((3, 16)) * 0.5).astype(np.float32)
    losses = []
    for _ in range(60):
        dW1 = np.zeros_like(W1)
        dW2 = np.zeros_like(W2)
        loss = 0.0
        for xi, ti in zip(X, T):
            xb = sm.f32_to_bf16(xi)
            h = np.maximum(sm.gemv_bf16a_f32w(xb, W1), 0.0)      # f32 compute
            hb = sm.f32_to_bf16(h)                               # bf16 storage
            y = sm.gemv_bf16a_f32w(hb, W2)
            p = np.exp(y - y.max())
            p /= p.sum()
            loss -= float(np.log(p[np.argmax(ti)] + 1e-12))
            dy = (p - ti).astype(np.float32)
            dh, dW2_ = sm.gemv_bf16a_f32w_backward(dy, hb, W2)
            dW2 += dW2_
            dh = dh * (h > 0)
            _, dW1_ = sm.gemv_bf16a_f32w_backward(dh, xb, W1)
            dW1 += dW1_
        W1 -= 0.1 * dW1 / len(X)
        W2 -= 0.1 * dW2 / len(X)
        losses.append(loss / len(X))
    assert np.isfinite(losses[-1])
    assert losses[-1] < losses[0] * 0.5
