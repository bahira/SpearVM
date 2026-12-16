"""Exact accumulation and exact verification (kernel-forge K8, xeno ideas).

- `exact_sum` / `exact_dot`: every finite float is an integer mantissa times
  a power of two, so summing grouped by exponent is an integer sum -
  associative, order-free, bit-for-bit reproducible (1 thread == N threads).
  Slow by design (a Python loop per element): a reference/checker, not a hot
  path.
- `freivalds_verify`: check C == A @ B without recomputing it, over the
  Mersenne prime field F_{2^61-1}: test A (B r) == C r for random r. Each
  round has false-accept probability <= 1/P (from the xeno survey).
- `audit_matmul`: exact audit of random entries of a float64 product against
  `exact_dot`, reported in ulps of the exact value.
"""
from fractions import Fraction

import numpy as np

P = 2 ** 61 - 1


def _split(x):
    """Exact (int mantissa, exponent) with x = m * 2^e, for finite float64."""
    x = np.asarray(x, np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("exact accumulation needs finite values")
    m, e = np.frexp(x)                      # x = m * 2^e, 0.5 <= |m| < 1
    return (m * 2.0 ** 53).astype(np.int64), (e - 53).astype(np.int64)


def _bucket_value(buckets):
    total = Fraction(0)
    for e, b in buckets.items():
        total += Fraction(b) * Fraction(2) ** int(e)
    return total


def exact_sum(x):
    """Exact sum of float64 values as a Fraction (order independent)."""
    mi, ex = _split(x)
    buckets = {}
    for m, e in zip(mi.tolist(), ex.tolist()):
        buckets[e] = buckets.get(e, 0) + m
    return _bucket_value(buckets)


def exact_dot(a, b):
    """Exact dot product of float64 vectors as a Fraction."""
    ma, ea = _split(a)
    mb, eb = _split(b)
    if ma.shape != mb.shape:
        raise ValueError("exact_dot needs matching shapes")
    buckets = {}
    for m1, e1, m2, e2 in zip(ma.tolist(), ea.tolist(), mb.tolist(), eb.tolist()):
        e = e1 + e2
        buckets[e] = buckets.get(e, 0) + m1 * m2
    return _bucket_value(buckets)


def _matvec(M, v):
    return [sum(row[j] * v[j] for j in range(len(v))) % P for row in M]


def freivalds_verify(A, B, C, rounds=4, rng=None):
    """Probabilistic check of C == A @ B over F_{2^61-1} (integer matrices).

    Returns True if all rounds pass; false-accept probability <= P^-rounds.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    A = [[int(x) % P for x in row] for row in np.asarray(A)]
    B = [[int(x) % P for x in row] for row in np.asarray(B)]
    C = [[int(x) % P for x in row] for row in np.asarray(C)]
    if len(A[0]) != len(B) or len(C) != len(A) or len(C[0]) != len(B[0]):
        raise ValueError("shape mismatch: expected C = A @ B")
    for _ in range(rounds):
        r = [int(x) for x in rng.integers(0, P, size=len(B[0]))]
        if _matvec(A, _matvec(B, r)) != _matvec(C, r):
            return False
    return True


def audit_matmul(A, B, C, n_checks=8, rng=None, entries=None):
    """Worst deviation over n random entries (or explicit `entries`) of C
    from the exact product, normalized by the worst-case rounding of the dot
    product (eps * sum |a_i b_i|). A correctly rounded product scores O(1)
    regardless of cancellation; a corrupted entry scores astronomically
    higher."""
    rng = np.random.default_rng(0) if rng is None else rng
    A, B, C = np.asarray(A, np.float64), np.asarray(B, np.float64), np.asarray(C, np.float64)
    m, n = C.shape
    if entries is None:
        entries = [(int(rng.integers(m)), int(rng.integers(n))) for _ in range(n_checks)]
    eps = np.finfo(np.float64).eps
    worst = 0.0
    for i, j in entries:
        exact = exact_dot(A[i], B[:, j])
        scale = float(np.abs(A[i] * B[:, j]).sum()) * eps
        if scale == 0:
            continue
        worst = max(worst, float(abs(Fraction(C[i, j]) - exact)) / scale)
    return worst
