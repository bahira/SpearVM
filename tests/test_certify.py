"""Exact rational intervals, the erf series enclosure, the Bernstein hull and
the certificate of the shipped erf rational (kernel-forge K3/K4/K5)."""
import math
from fractions import Fraction

import numpy as np

from spur_math.certify import (Iv, bernstein_hull, certify_erf_rational,
                               certify_gelu_erf, erf_series_iv)

# the erf rational shipped in src/spur_kernels.c (spur_k_gelu_erf)
PN = [1.12841751266903279e+00, 1.83482771948230095e-01, 5.73373674730976793e-02,
      2.48430060206610405e-03, 3.72785350475749968e-06]
QD = [1.0, 4.96471589671860558e-01, 1.14910282096263028e-01,
      1.61717422205343367e-02, 1.86656477609649336e-04, -1.74401807407079551e-07]


def test_iv_arithmetic_is_rigorous():
    r = Iv(2).sqrt()
    # r holds the exact sqrt(2); the libm float is an ulp-level rounding of it
    assert r.lo - Fraction(1, 10 ** 16) <= Fraction(math.sqrt(2)) <= r.hi + Fraction(1, 10 ** 16)
    assert r.width < Fraction(1, 10 ** 25)
    assert (Iv(1, 2) * Iv(-3, 4)) == Iv(-6, 8)
    assert (Iv(1, 2) / Iv(2, 4)) == Iv(Fraction(1, 4), 1)


def test_erf_series_encloses_the_true_value():
    for x in (0.5, 1.0, 2.0, 3.5):
        e = erf_series_iv(x)
        # the libm float is an ulp-level rounding of the true erf: the
        # enclosure must agree with it to that scale (the enclosure itself is
        # far tighter - it holds the exact value, not the float)
        assert abs(float((e.lo + e.hi) / 2) - math.erf(x)) <= 2e-16
        assert e.width > 0
    # nesting: more terms never lose the true value, the width shrinks
    e8, e40 = erf_series_iv(1.0, n=8), erf_series_iv(1.0, n=40)
    assert e8.lo <= e40.hi and e40.lo <= e8.hi        # both hold the same value
    assert e40.width <= e8.width


def test_bernstein_hull_bounds_the_polynomial():
    lo, hi = bernstein_hull([0, -1, 1], 0, 1)          # x^2 - x, true min -1/4
    assert lo <= Fraction(-1, 4) <= hi
    lo, hi = bernstein_hull([1, 1, 1], 0, 2)           # 1 + x + x^2, true [1, 7]
    assert (lo, hi) == (1, 7)


def test_certificate_dominates_the_measured_error():
    bound, loose = certify_erf_rational(PN, QD)
    x = np.linspace(0, 3.5, 20001)
    y = x * x
    p = np.zeros_like(y)
    q = np.zeros_like(y)
    for c in reversed(PN):
        p = p * y + c
    for c in reversed(QD):
        q = q * y + c
    err = np.abs(x * p / q - np.vectorize(math.erf)(x))
    measured = float(err.max())
    assert float(bound) >= measured                   # rigorous bound holds
    assert float(bound) < measured * 100             # and is not vacuous
    # the Bernstein hull vs plain interval subdivision: the dependency
    # problem, orders of magnitude (kernel-forge measured 2.7e-10 vs 5.9e-1)
    assert float(loose) > float(bound) * 10 ** 5


def test_gelu_erf_certificate_dominates_measured_error():
    """certify_gelu_erf: rigorous bounds for the shipped formula, inside the
    clamp and in the saturation tail, both tight enough to be useful."""
    inside, tail = certify_gelu_erf(PN, QD)
    c = 0.7071067811865476
    X = 3.5 / c

    def approx(x):
        u = x * c
        y = u * u
        p = np.zeros_like(y)
        q = np.zeros_like(y)
        for a in reversed(PN):
            p = p * y + a
        for a in reversed(QD):
            q = q * y + a
        h = np.where(u > 3.5, 1.0, np.where(u < -3.5, -1.0, u * p / q))
        return 0.5 * x * (1.0 + h)

    erf = np.vectorize(math.erf)
    true = lambda x: 0.5 * x * (1.0 + erf(x / np.sqrt(2)))
    x = np.linspace(-X, X, 40001)
    err_in = float(np.abs(approx(x) - true(x)).max())
    assert float(inside) >= err_in            # rigorous bound holds
    assert float(inside) < err_in * 100       # and is not vacuous
    xs = np.concatenate([np.linspace(X * 1.001, 12, 400),
                         -np.linspace(X * 1.001, 12, 400)])
    err_out = float(np.abs(approx(xs) - true(xs)).max())
    assert float(tail) >= err_out
    assert float(tail) < 1e-5
