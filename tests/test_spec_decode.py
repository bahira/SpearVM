"""Speculative decoding: exactness (identical to plain greedy) + acceptance."""
import numpy as np

from spur_math.spec_decode import greedy, greedy_cached, spec_greedy
from spur_math.transformer import MiniGPT


def _pair(dtype=np.float64):
    target = MiniGPT(vocab=7, ctx=24, d=8, heads=2, hidden=12, seed=1, dtype=dtype)
    draft = MiniGPT(vocab=7, ctx=24, d=4, heads=1, hidden=6, seed=2, dtype=dtype)
    chars = list("abcdefg")
    target.chars = draft.chars = chars
    return target, draft


def test_spec_greedy_is_exactly_plain_greedy():
    """The draft may never change the output: only how many target passes it
    takes to get there."""
    target, draft = _pair()
    for K in (1, 3, 5):
        ref = greedy(target, "abc", 18)
        got, stats = spec_greedy(target, draft, "abc", 18, K=K)
        assert got == ref, (K, got, ref)
        assert stats["accepted"] <= stats["drafted"]


def test_spec_greedy_f32():
    target, draft = _pair(np.float32)
    assert spec_greedy(target, draft, "abc", 12, K=3)[0] == greedy(target, "abc", 12)


def test_greedy_cached_is_exact():
    target, _ = _pair()
    assert greedy_cached(target, "abc", 18) == greedy(target, "abc", 18)
