"""Rigorous error certificates for kernel approximations (kernel-forge K3-K5).

Two exact tools, both in pure rational arithmetic (`Fraction`):

- `Iv`: closed intervals with rational endpoints, with provable enclosures of
  the transcendentals that matter here (`erf`, `sqrt`) - partial sums with
  closed-form remainder bounds, never a float value.
- `bernstein_hull`: for a polynomial q of degree <= N on [u, v], the graph of
  q lies in the convex hull of its Bernstein control points, so
  min q >= min b_i and max q <= max b_i exactly. Because q is ONE polynomial
  (not two intervals subtracted), the dependency problem of plain interval
  subdivision disappears; degree elevation makes the hull converge to q.

`certify_erf_rational` applies this to the erf rational actually shipped in
`src/spur_kernels.c` (`SPV2_ERF_N` / `SPV2_ERF_D` inside `spur_k_gelu_erf`):
the error `erf(x) - x P(x^2)/Q(x^2)` is multiplied by the positive denominator
Q, which turns it into a polynomial in y = x^2 plus an interval tail - exactly
the Bernstein setup. The result is a rigorous sup-norm bound over [0, 3.5], to
be compared with (and to dominate) the sampled error.

Outside [0, 3.5] (the clamp) `spur_k_gelu_erf` returns 0 or x; the true error
there is at most 0.5 x erfc(3.5) <= 0.5 x exp(-12.25)/(3.5 sqrt(pi)), i.e.
below 4e-7 per unit of x - asymptotically correct, not certified here.
"""
import math
from fractions import Fraction

# pi to 31 digits as a rational enclosure (digits of an established constant).
PI = (Fraction(3141592653589793238462643383279, 10 ** 30),
      Fraction(3141592653589793238462643383280, 10 ** 30))


def _isqrt_frac_lo(x, scale=10 ** 30):
    return Fraction(math.isqrt(x.numerator * scale * scale // x.denominator), scale)


def _isqrt_frac_hi(x, scale=10 ** 30):
    n = -(-x.numerator * scale * scale // x.denominator)      # ceil
    return Fraction(math.isqrt(n) + 1, scale)


class Iv:
    """Closed interval [lo, hi] with Fraction endpoints."""

    def __init__(self, lo, hi=None):
        self.lo = Fraction(lo)
        self.hi = self.lo if hi is None else Fraction(hi)
        if self.lo > self.hi:
            raise ValueError("empty interval")

    def __repr__(self):
        return f"Iv({float(self.lo):.6e}, {float(self.hi):.6e})"

    def __eq__(self, o):
        return isinstance(o, Iv) and (self.lo, self.hi) == (o.lo, o.hi)

    def __add__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Iv) else Iv(o)))

    def __mul__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Iv(min(p), max(p))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        if o.lo <= 0 <= o.hi:
            raise ZeroDivisionError("interval divisor spans 0")
        return self * Iv(1 / o.hi, 1 / o.lo)

    def contains(self, x):
        return self.lo <= x <= self.hi

    @property
    def width(self):
        return self.hi - self.lo

    def sqrt(self):
        if self.lo < 0:
            raise ValueError("sqrt of an interval crossing 0")
        return Iv(_isqrt_frac_lo(self.lo), _isqrt_frac_hi(self.hi))

    def pow(self, n):
        r = Iv(1)
        for _ in range(n):
            r = r * self
        return r


def poly_iv(coeffs, x):
    """Interval Horner evaluation of sum coeffs[k] x^k."""
    r = Iv(0)
    for c in reversed(coeffs):
        r = r * x + c
    return r


TWO_OVER_SQRT_PI = Iv(2) / Iv(*PI).sqrt()


def erf_over_x_series_iv(y, n=60):
    """Rigorous enclosure of erf(x)/x = 2/sqrt(pi) sum (-1)^k y^k/(k!(2k+1)),
    y = x^2 >= 0. Alternating series with eventually decreasing terms, so the
    tail after n terms is bounded by the next term evaluated at y.hi."""
    y = y if isinstance(y, Iv) else Iv(y)
    if y.lo < 0:
        raise ValueError("y = x^2 must be >= 0")
    s = Iv(0)
    t = Fraction(1)
    for k in range(n):
        s = s + (t / (2 * k + 1)) * (Iv(1) if k % 2 == 0 else Iv(-1))
        t = t * y / (k + 1)
    tail = t.hi / (2 * n + 1)
    return TWO_OVER_SQRT_PI * (s + Iv(-tail, tail))


def erf_series_iv(x, n=60):
    """Rigorous enclosure of erf(x) for x >= 0 (see erf_over_x_series_iv)."""
    x = x if isinstance(x, Iv) else Iv(x)
    if x.lo < 0:
        raise ValueError("erf_series_iv handles x >= 0 (use odd symmetry)")
    return x * erf_over_x_series_iv(x * x, n=n)


def bernstein_hull(coeffs, u, v, nextra=16):
    """Exact hull [min b_i, max b_i] of the Bernstein control points of
    p(x) = sum coeffs[k] x^k over [u, v], degree elevated by `nextra`."""
    a = [Fraction(c) for c in coeffs]
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    n = len(a) - 1
    if n < 0:
        return Fraction(0), Fraction(0)
    N = n + nextra
    u, v = Fraction(u), Fraction(v)
    du = v - u
    binom = [[0] * (N + 1) for _ in range(N + 1)]
    for i in range(N + 1):
        binom[i][0] = binom[i][i] = 1
        for j in range(1, i):
            binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j]
    # p(u + s du) = sum_j c_j s^j with c_j = sum_{k>=j} a_k C(k,j) u^(k-j) du^j
    c = []
    for j in range(n + 1):
        cj = Fraction(0)
        for k in range(j, n + 1):
            cj += a[k] * binom[k][j] * u ** (k - j)
        c.append(cj * du ** j)
    # s^j = sum_{i>=j} C(i,j)/C(N,j) B_{i,N}(s)
    lo = hi = None
    for i in range(N + 1):
        b = Fraction(0)
        for j in range(min(i, n) + 1):
            b += c[j] * binom[i][j] / binom[N][j]
        lo = b if lo is None or b < lo else lo
        hi = b if hi is None or b > hi else hi
    return lo, hi


def hull_bound(coeffs, tail, u, v, nsub=8, nextra=16):
    """Rigorous bound of |p(x) + R| over [u, v] by subdividing and taking the
    worst Bernstein hull; R is an interval tail [tail.lo, tail.hi]."""
    worst = Fraction(0)
    for i in range(nsub):
        a = u + (v - u) * Fraction(i, nsub)
        b = u + (v - u) * Fraction(i + 1, nsub)
        lo, hi = bernstein_hull(coeffs, a, b, nextra)
        worst = max(worst, abs(lo + tail.lo), abs(hi + tail.hi))
    return worst


def certify_erf_rational(pn, qn, x_max=Fraction(7, 2), n=60, nsub=8):
    """Rigorous sup-norm bound of |erf(x) - x P(x^2)/Q(x^2)| on [0, x_max].

    Q > 0 on the range, so |erf - xP/Q| = x |Q (erf/x) - P| / Q: the numerator
    is a polynomial in y = x^2 (D Q s - P, D = 2/sqrt(pi) taken at both
    endpoints since the expression is linear in D) plus the interval tail
    D Q (series remainder). Returns (bound, loose): `loose` is the plain
    interval-subdivision cross-check (kernel-forge K4).
    """
    pn = [Fraction(c) for c in pn]
    qn = [Fraction(c) for c in qn]
    x_max = Fraction(x_max)
    ymax = x_max * x_max

    spoly = []                     # truncated series coefficients in y
    t = Fraction(1)
    for k in range(n):
        spoly.append((1 if k % 2 == 0 else -1) * t / (2 * k + 1))
        t = t / (k + 1)

    qs = [Fraction(0)] * (len(spoly) + len(qn) - 1)
    for i, a in enumerate(spoly):
        for j, q in enumerate(qn):
            qs[i + j] += a * q

    yiv = Iv(0, ymax)
    qiv = poly_iv(qn, yiv)
    if qiv.lo <= 0:
        raise ValueError("Q must stay positive on [0, x_max^2] to divide")

    # tail of the series at the top of the range: |sum_{k>=n}| <= t_n/(2n+1)
    tail_s = t / (2 * n + 1) * yiv.pow(n).hi if n else ymax
    tail_iv = TWO_OVER_SQRT_PI * qiv * Iv(-tail_s, tail_s)

    bound = Fraction(0)
    for dend in (TWO_OVER_SQRT_PI.lo, TWO_OVER_SQRT_PI.hi):
        poly = [dend * c for c in qs]
        for i, p in enumerate(pn):
            poly[i] -= p
        bound = max(bound, hull_bound(poly, tail_iv, 0, ymax, nsub=nsub))

    loose = Fraction(0)
    for i in range(nsub):
        a = ymax * Fraction(i, nsub)
        b = ymax * Fraction(i + 1, nsub)
        y = Iv(a, b)
        e = poly_iv(qn, y) * erf_over_x_series_iv(y, n=n) - poly_iv(pn, y)
        loose = max(loose, abs(e.lo), abs(e.hi))

    return bound * x_max / qiv.lo, loose * x_max / qiv.lo


def certify_gelu_erf(pn, qn, x_max=Fraction(7, 2), n=60, nsub=8):
    """Rigorous error bound of the shipped gelu_erf formula
    g(x) = 0.5 x (1 + r(x c)), c = 0.7071067811865476 (the f64 literal in
    `spur_k_gelu_erf`), r = the erf rational, clamped at |x c| > x_max.

    Returns (inside, tail), both Fractions: `inside` bounds |g - gelu| on
    |x| <= X = x_max / c (rational error B of r, plus the mean-value term
    (2/sqrt(pi)) delta X of the c-vs-1/sqrt(2) rounding, times 0.5 X);
    `tail` bounds the clamp error for |x| > X via the standard inequality
    erfc(t) <= exp(-t^2) / (t sqrt(pi)), so the error is at most
    exp(-X^2/2)/sqrt(2 pi) <= exp(-t0)/sqrt(2 pi) with t0 = 12.24 <= X^2/2,
    and exp(-t0) <= 1 / sum_{k<=24} t0^k/k!.
    """
    c = Fraction(0.7071067811865476)
    x_max = Fraction(x_max)
    X = x_max / c
    b, _ = certify_erf_rational(pn, qn, x_max=x_max, n=n, nsub=nsub)
    sq = Iv(Fraction(1, 2)).sqrt()          # enclosure of 1/sqrt(2)
    delta = max(abs(c - sq.lo), abs(c - sq.hi))
    inside = X / 2 * (b + TWO_OVER_SQRT_PI.hi * delta * X)

    t0 = Fraction(1224, 100)
    s, term = Fraction(1), Fraction(1)
    for k in range(1, 25):
        term = term * t0 / k
        s += term
    tail = Fraction(1) / s / (Iv(2) * Iv(*PI)).sqrt().lo
    return inside, tail
