"""envelope_sample: exactness, determinism, laziness, zero weights, cap
fallback, and sampling through an mmap checkpoint row."""
import random

import numpy as np

from spur_math.checkpoint import load, save
from spur_math.sampling import envelope_sample

W = [3, 0, 7, 1, 5]


def _counts(draws, n_items):
    c = [0] * n_items
    for i, _ in draws:
        c[i] += 1
    return c


def _check_freqs(counts, w, n, n_sigma):
    total = sum(w)
    for k, wk in enumerate(w):
        p = wk / total
        if p == 0:
            assert counts[k] == 0
        else:
            sigma = (p * (1 - p) / n) ** 0.5
            assert abs(counts[k] / n - p) <= n_sigma * sigma, \
                (k, counts[k] / n, p, n_sigma * sigma)


def test_exactness_4_sigma():
    lower = [1, 0, 2, 0, 1]
    upper = [8, 4, 12, 5, 9]
    rng = random.Random(1234)
    n = 200000
    draws = [envelope_sample(lower, upper, lambda i: W[i], rng=rng)
             for _ in range(n)]
    for i, weight in draws:
        assert weight is None or weight == W[i]
    _check_freqs(_counts(draws, len(W)), W, n, 4)


def test_determinism():
    def run(seed):
        rng = random.Random(seed)
        return [envelope_sample([0] * 5, [8, 4, 12, 5, 9], lambda i: W[i],
                                rng=rng) for _ in range(1000)]

    assert run(7) == run(7)


def test_laziness():
    calls = [0]

    def ev(i):
        calls[0] += 1
        return W[i]

    n = 200000
    rng = random.Random(99)
    tight_lo = [max(0, x - 2) for x in W]
    tight_hi = [x + 2 for x in W]
    for _ in range(n):
        envelope_sample(tight_lo, tight_hi, ev, rng=rng)
    assert calls[0] / n < 2

    calls[0] = 0
    rng = random.Random(5)
    for _ in range(n):
        i, weight = envelope_sample(W, W, ev, rng=rng)
        assert weight == W[i]
    assert calls[0] == 0          # lower == upper: pure squeeze, no evaluate


def test_zero_weight_never_returned():
    rng = random.Random(3)
    weights = [0, 5, 0]
    upper = [4, 9, 3]
    for _ in range(2000):
        i, _ = envelope_sample([0, 0, 0], upper,
                               lambda i: weights[i], rng=rng)
        assert i == 1


def test_cap_forces_dense():
    calls = [0]

    def ev(i):
        calls[0] += 1
        return W[i]

    n = 20000
    rng = random.Random(21)
    draws = [envelope_sample([0] * 5, [8, 4, 12, 5, 9], ev, rng=rng, cap=1)
             for _ in range(n)]
    assert calls[0] == n * len(W)  # dense path evaluates every item every draw
    _check_freqs(_counts(draws, len(W)), W, n, 5)


def test_mmap_checkpoint_row(tmp_path):
    weights = np.array([3, 0, 7, 1, 5, 9, 2, 4], dtype=np.int32)
    p = tmp_path / "row.spck"
    save(p, {"row": weights})
    arrays, _ = load(p, mmap=True)
    row = arrays["row"]
    assert isinstance(row, np.memmap)

    def ev(i):
        return int(row[i])

    lower = [0] * len(weights)
    upper = [int(x) + 2 for x in weights]
    rng = random.Random(11)
    n = 20000
    counts = [0] * len(weights)
    for _ in range(n):
        i, weight = envelope_sample(lower, upper, ev, rng=rng)
        counts[i] += 1
        assert weight is None or weight == int(weights[i])
    _check_freqs(counts, weights.tolist(), n, 5)
