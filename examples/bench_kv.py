"""KV cache: exactness vs full recompute, and decode speedup.

Run on CI (ubuntu, stable) for the timings; the exactness lines must be 0/True
everywhere.
"""
import time

import numpy as np

from spur_math.transformer import MiniGPT


def build(ctx):
    m = MiniGPT(vocab=30, ctx=ctx, d=32, heads=2, hidden=64, seed=0)
    m.chars = list("abcdefghijklmnopqrstuvwxyz    ")[:30]
    return m


def run(m, use_cache):
    t = time.perf_counter()
    m.generate("abc", n_tokens=m.ctx - 8, seed=1, use_cache=use_cache)
    return time.perf_counter() - t


# exactness: incremental logits == full recompute (B=1, no reshape traps)
m = build(24)
idx = np.random.default_rng(0).integers(0, 30, (1, 10))
full = m._forward(idx)[0]
kv = {"pos": 0, "k": None, "v": None}
inc = np.concatenate([m._forward(idx[:, t:t + 1], kv=kv)[0] for t in range(10)], 0)
print("cache vs recompute, max |diff| on logits:", float(np.abs(full - inc).max()))
print("greedy-free check: same seed text with/without cache:",
      m.generate("abc", n_tokens=20, seed=1, use_cache=True)
      == m.generate("abc", n_tokens=20, seed=1, use_cache=False))

# speed: the cached step is O(T) against O(T^2) for the recompute
for ctx in (32, 64, 128, 256):
    m = build(ctx)
    run(m, True)                      # warm-up
    tc = min(run(m, True) for _ in range(3))
    tr = min(run(m, False) for _ in range(3))
    print(f"ctx {ctx:3d}: cached {tc * 1e3:7.1f} ms  recompute {tr * 1e3:7.1f} ms  speedup {tr / tc:.2f}x")
