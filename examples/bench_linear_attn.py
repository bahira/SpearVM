"""Linear attention O(N) vs softmax attention O(N^2): the speed crossover.

Same shapes for all arms (B=2, h=4, hd=16, f32), forward only, min of 3:
the numpy linear reference, the fused C scan kernel (`linear_attn_kernel`),
and the quadratic softmax reference. The crossover heuristic is T ~ hd (plus
numpy overhead), so it is measured, not assumed. Exactness is asserted in
tests/test_linear_attn.py.

Caveat: the softmax arm is the numpy reference (einsum + exp on a T x T
matrix), not SpearVM's AVX2 kernel path - fair as a same-stack comparison,
but it flatters linear attention against an optimized softmax.
"""
import time

import numpy as np

from spur_math import linear_attn_kernel
from spur_math.linear_attn import linear_attn


def softmax_attn(q, k, v):
    """The quadratic causal reference (what MiniGPT does, vectorized)."""
    B, T, h, hd = q.shape
    s = np.einsum("bthd,bshd->bhts", q, k) / np.sqrt(hd)
    s = np.where(np.tril(np.ones((T, T), bool)), s, -1e30)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bhts,bshd->bthd", p, v)


def timed(fn, *a, reps=3):
    fn(*a)                                 # warm-up
    return min(_time_once(fn, *a) for _ in range(reps))


def _time_once(fn, *a):
    t0 = time.perf_counter()
    fn(*a)
    return time.perf_counter() - t0


rng = np.random.default_rng(0)
print(f"{'T':>6} {'softmax ms':>11} {'lin np ms':>10} {'lin C ms':>9} "
      f"{'np x':>7} {'C x':>7}")
for T in (128, 256, 512, 1024, 2048):
    q, k, v = (rng.standard_normal((2, T, 4, 16)).astype(np.float32) for _ in range(3))
    ts = timed(softmax_attn, q, k, v)
    tl = timed(linear_attn, q, k, v)
    tc = timed(linear_attn_kernel, q, k, v)
    print(f"{T:6d} {ts * 1e3:11.2f} {tl * 1e3:10.2f} {tc * 1e3:9.2f} "
          f"{ts / tl:6.2f}x {ts / tc:6.2f}x")
