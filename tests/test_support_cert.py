"""Exhaustive brute-force cross-check of the exact support / CDF
certificates on small integer boxes."""
from fractions import Fraction
from itertools import combinations, product
import random

from spur_math.support_cert import cdf_cert, support_cert


def _completions(lo, hi):
    return list(product(*(range(a, b + 1) for a, b in zip(lo, hi))))


def _topk(w, k):
    return frozenset(sorted(range(len(w)), key=lambda i: (-w[i], i))[:k])


def _nucleus(w, p):
    n = len(w)
    if p == 1:
        return frozenset(range(n))
    order = sorted(range(n), key=lambda i: (-w[i], i))
    total, cum = sum(w), 0
    for t, i in enumerate(order, 1):
        cum += w[i]
        if cum >= p * total:
            return frozenset(order[:t])
    return frozenset(order)


def _inv_cdf(w, u):
    cum = 0
    for i, x in enumerate(w):
        cum += x
        if u < cum:
            return i
    return None


def test_exhaustive_small_boxes_match_brute_force():
    rng = random.Random(0)
    n, vmax, n_boxes = 4, 3, 250
    for _ in range(n_boxes):
        lo = [rng.randint(0, vmax) for _ in range(n)]
        hi = [rng.randint(x, vmax) for x in lo]
        comps = _completions(lo, hi)
        for k in range(1, n + 1):
            answers = {_topk(w, k) for w in comps}
            for s in combinations(range(n), k):
                want = len(answers) == 1 and frozenset(s) in answers
                assert support_cert(lo, hi, s, k=k) == want, (lo, hi, k, s)
        for p in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)):
            answers = {_nucleus(w, p) for w in comps}
            for r in range(1, n + 1):
                for s in combinations(range(n), r):
                    want = len(answers) == 1 and frozenset(s) in answers
                    assert support_cert(lo, hi, s, p=p) == want, (lo, hi, p, s)
        # u < sum(lo) keeps u < total for every completion
        for u in range(sum(lo)):
            answers = {_inv_cdf(w, u) for w in comps}
            for j in range(n):
                want = len(answers) == 1 and j in answers
                assert cdf_cert(lo, hi, j, u) == want, (lo, hi, j, u)


def test_unresolvable_box_certifies_nothing():
    lo, hi = [0, 0, 0, 0], [3, 3, 3, 3]
    for k in range(1, 4):
        for s in combinations(range(4), k):
            assert not support_cert(lo, hi, s, k=k)
    for p in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
        for r in range(1, 5):
            for s in combinations(range(4), r):
                assert not support_cert(lo, hi, s, p=p)
    for j in range(4):
        assert not cdf_cert(lo, hi, j, 0)


def test_ties_go_to_the_smaller_index():
    # w[0] and w[1] can tie at 2: the tie rule gives index 0 the top spot.
    assert support_cert([2, 1], [2, 2], [0], k=1)
    assert not support_cert([2, 1], [2, 2], [1], k=1)
    fixed = ([1, 1, 1], [1, 1, 1])
    assert support_cert(*fixed, [0], k=1)
    assert not support_cert(*fixed, [1], k=1)
    assert support_cert(*fixed, [0, 1], k=2)
    assert not support_cert(*fixed, [0, 2], k=2)
    # nucleus of equal weights at p = 1/3 is the single smallest index
    assert support_cert(*fixed, [0], p=Fraction(1, 3))
    assert not support_cert(*fixed, [1], p=Fraction(1, 3))


def test_p_one_certifies_the_whole_support():
    lo, hi = [0, 1, 2], [3, 4, 5]
    assert support_cert(lo, hi, range(3), p=1.0)
    assert not support_cert(lo, hi, [0, 1], p=1.0)
