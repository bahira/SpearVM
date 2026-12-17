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
