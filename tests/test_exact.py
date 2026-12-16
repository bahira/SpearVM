"""Exact accumulation (order-free), Freivalds verification and the exact
matmul audit."""
import math

import numpy as np

from spur_math.exact import (audit_matmul, exact_dot, exact_sum,
                             freivalds_verify)


def test_exact_sum_beats_naive_order():
    x = np.array([1e16, 1.0, -1e16, 1.0])
    assert float(np.sum(x)) == 1.0                     # left to right
    assert float(np.sum(x[::-1])) == 0.0               # reversed
    assert float(math.fsum(x)) == 2.0                  # correctly rounded
    assert exact_sum(x) == 2                           # exact
    assert exact_sum(x[::-1]) == 2                     # order free


def test_exact_sum_is_order_independent_and_correctly_rounded():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200) * 10.0 ** rng.integers(-8, 9, 200)
    ref = exact_sum(x)
    assert float(ref) == math.fsum(x)                  # both correctly rounded
    for _ in range(50):
        assert exact_sum(rng.permutation(x)) == ref


def test_exact_dot_matches_fraction_bruteforce_and_catches_naive_loss():
    rng = np.random.default_rng(1)
    a = rng.standard_normal(50)
    b = rng.standard_normal(50)
    from fractions import Fraction
    brute = sum(Fraction(x) * Fraction(y) for x, y in zip(a, b))
    assert exact_dot(a, b) == brute
    a = np.array([1e16, 1.0, -1e16, 1.0])
    assert float(np.dot(a, np.ones(4))) == 1.0
    assert exact_dot(a, np.ones(4)) == 2


def test_freivalds_accepts_true_and_catches_corruption():
    rng = np.random.default_rng(2)
    A = rng.integers(0, 1000, (12, 20))
    B = rng.integers(0, 1000, (20, 9))
    C = A @ B
    assert freivalds_verify(A, B, C)
    bad = C.copy()
    bad[3, 5] += 1                                     # one wrong entry
    assert not freivalds_verify(A, B, bad, rounds=4, rng=np.random.default_rng(3))


def test_audit_matmul_flags_a_corrupted_entry():
    rng = np.random.default_rng(4)
    A = rng.standard_normal((16, 24))
    B = rng.standard_normal((24, 10))
    C = A @ B
    entries = [(i, j) for i in range(16) for j in range(10)]
    good = audit_matmul(A, B, C, entries=entries)
    assert good <= 4.0                                # O(1) for a correct product
    bad = C.copy()
    bad[2, 3] += 1e-3
    assert audit_matmul(A, B, bad, entries=[(2, 3)]) > 1e6
