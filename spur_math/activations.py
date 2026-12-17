"""Algebraic activations ported from speararchitecture (S1-S4): rational-sqrt
SiLU/GELU/Phi with no exp/erf, Pade softplus (one exp), exact softsign gate,
exact O(n) 1-D Wasserstein-1, the ALU cost table, the fast-slot admission
gate, and centered-interval certificates for the rational-sqrt family.

The constants are the speararchitecture ones (spear_constants.json); the
error bounds below are re-derived in exact rational arithmetic (`Iv`), not
copied from their README.
"""
from fractions import Fraction

import numpy as np

from .certify import Iv, erf_over_x_series_iv

# speararchitecture constants (spear_constants.json)
SILU = (0.5000000000000293, 0.5164449578621886, 0.01000000000000129,
        2.853773007011581)
GELU = (0.4999999999999075, 0.5055899275595345, 0.001,
        0.6821992733146094)                      # "gelu2" rational-sqrt
PHI = (0.7600665253147363, -1.7735791411717945, 7.339064213705662)
SOFTPLUS = (9.172137892890232, 9.182172254585813, 5.489520435647501)
TANH = (0.06381872026634902, 1.0000371162857653, 0.39676795752521077)

# ALU cost model (speararchitecture bench_light.py cost_table), units/elem
ALU = {"mul": 1, "add": 1, "div": 4, "sqrt": 2, "exp": 20, "log": 20}
ALU_COST = {
    "silu_exact": 27, "hardswish": 8, "silu_rational": 12,
    "gelu_exact_erf": 27, "gelu_tanh": 34, "gelu_rational": 12,
    "softplus_exact": 42, "softplus_pade": 32, "sigmoid_exact": 26,
    "softsign": 6,
}

INV_SQRT2 = Iv(Fraction(1, 2)).sqrt()


def _rstep(x, p):
    a, b, c, d = p
    x = np.asarray(x, dtype=np.float64)
    return x * (a + b * x / (c + np.sqrt(d + x * x)))


def silu(x):
    return _rstep(x, SILU)


def gelu(x):
    return _rstep(x, GELU)


def phi(x):
    pb, pc, pd = PHI
    x = np.asarray(x, dtype=np.float64)
    return np.clip(0.5 + 0.5 * (pb * x) / (pc + np.sqrt(pd + x * x)), 0.0, 1.0)


def softplus(x):
    sa, sb, sc = SOFTPLUS
    x = np.asarray(x, dtype=np.float64)
    u = np.exp(-np.abs(x))
    return np.maximum(x, 0.0) + u * (sa + u) / (sb + sc * u)


def tanh_indomain(x):
    ta, tb, tc = TANH
    x = np.asarray(x, dtype=np.float64)
    return np.clip((x + ta * x ** 3) / (tb + tc * x ** 2), -1.0, 1.0)


def softsign(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.abs(x))


def wasserstein1(p, q):
    """Exact 1-D Wasserstein-1 between normalized histograms on a shared
    grid (bin units): sum_i |CDF_p(i) - CDF_q(i)|, one pass, no solver."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(np.abs(np.cumsum(p) - np.cumsum(q)).sum())


def fast_slot_admissible(champion, candidate):
    """superspear's fast-slot rule: a candidate may take the fast slot only if
    it is validated (finite error bound), strictly less accurate than the
    champion and strictly cheaper. Entries are {"err": float, "cost": float}."""
    return (bool(np.isfinite(candidate["err"]))
            and bool(np.isfinite(candidate["cost"]))
            and candidate["err"] > champion["err"]
            and candidate["cost"] < champion["cost"])


# ---- centered-interval certificates ----------------------------------------

def _d_mul(a, b):
    return (a[0] * b[0], a[1] * b[0] + a[0] * b[1])


def _d_div(a, b):
    return (a[0] / b[0], (a[1] * b[0] - a[0] * b[1]) / (b[0] * b[0]))


def _d_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _d_sqrt(a):
    s = a[0].sqrt()
    return (s, a[1] / (Iv(2) * s))


def _rstep_dual(x, p):
    """Dual (value, derivative) intervals of x*(a + b x/(c + sqrt(d + x^2)))."""
    a, b, c, d = (Iv(Fraction(v)) for v in p)
    zero = Iv(0)
    x2 = _d_mul(x, x)
    s = _d_sqrt((x2[0] + d, x2[1]))
    frac = _d_div(_d_mul((b, zero), x), _d_add((c, zero), s))
    return _d_mul(x, _d_add((a, zero), frac))


def _phi_dual(x, p):
    """Dual (value, derivative) intervals of 0.5 + 0.5 (pb x)/(pc + sqrt(pd + x^2))."""
    pb, pc, pd = (Iv(Fraction(v)) for v in p)
    zero = Iv(0)
    x2 = _d_mul(x, x)
    s = _d_sqrt((x2[0] + pd, x2[1]))
    frac = _d_div(_d_mul((pb, zero), x), _d_add((pc, zero), s))
    half = Iv(Fraction(1, 2))
    return _d_add((half, zero), _d_mul((half, zero), frac))


def _erf_iv(m, n_erf):
    """Enclosure of erf(m/sqrt(2)) at the rational point m (odd symmetry).
    The series runs on the exact rational y = m^2/2 (small denominator), so
    its powers do not blow up the way an interval y would."""
    m = Fraction(m)
    y = Iv(m * m / 2)
    return Iv(m) * INV_SQRT2 * erf_over_x_series_iv(y, n=n_erf)


def certify_rational_sqrt(params, kind, lo, hi, nsub=128, n_erf=100):
    """Rigorous sup-norm bound of |approx(x) - ref(x)| on [lo, hi] by
    centered interval subdivision: on each [u, v] the error at the midpoint m
    is enclosed exactly, and the variation is bounded by
    (|approx'|_max + |ref'|_max) * (v - u)/2, with |approx'| from dual
    intervals on [u, v]. `kind`: "gelu" (ref = exact GELU, |ref'| <= 1.243)
    or "phi" (ref = exact Gaussian CDF, |ref'| <= 0.4). The phi clamp is
    1-Lipschitz, so the unclamped derivative bound still covers it."""
    lo, hi = Fraction(lo), Fraction(hi)
    assert lo < hi
    if kind == "gelu":
        dual, ref_d = _rstep_dual, Fraction(1243, 1000)
    else:
        assert kind == "phi"
        dual, ref_d = _phi_dual, Fraction(2, 5)
    worst = Fraction(0)
    step = (hi - lo) / nsub
    for i in range(nsub):
        u = lo + step * i
        v = u + step
        m, h = (u + v) / 2, (v - u) / 2
        val_m = dual((Iv(m), Iv(0)), params)[0]
        e = _erf_iv(m, n_erf)
        ref_m = (Iv(Fraction(1, 2)) * Iv(m) * (Iv(1) + e) if kind == "gelu"
                 else Iv(Fraction(1, 2)) * (Iv(1) + e))
        err = val_m - ref_m
        err_m = max(abs(err.lo), abs(err.hi))
        der = dual((Iv(u, v), Iv(1)), params)[1]
        dmax = max(abs(der.lo), abs(der.hi))
        worst = max(worst, err_m + (dmax + ref_d) * h)
    return worst
