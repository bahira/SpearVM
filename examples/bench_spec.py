"""Speculative decoding bench: acceptance rate and wall-clock speedup with a
small trained draft against a trained target, both on the repository docs.

Retry after the first negative result: the draft is trained 3x longer (360
steps, loss ~2.81 vs 3.13) and the speedup is reported against both plain
uncached greedy and cached greedy (the fair baseline: spec also uses caches).

Exactness (spec output == plain greedy) is asserted here and in
tests/test_spec_decode.py; this script only measures. Run on CI for stable
timings - a loaded 2-core laptop gives noisy numbers.
"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.spec_decode import greedy, greedy_cached, spec_greedy  # noqa: E402
from spur_math.transformer import Adam, MiniGPT, train_step  # noqa: E402

CTX = 64


def load_text(root):
    files = [os.path.join(root, "README.md"), os.path.join(root, "CHANGELOG.md")]
    files += sorted(glob.glob(os.path.join(root, "docs", "*.md")))
    parts = []
    for f in files:
        if os.path.exists(f):
            with open(f, encoding="utf-8", errors="replace") as fh:
                parts.append(fh.read())
    return "\n\n".join(parts)


def windows(data, ctx):
    seq = np.concatenate([np.zeros(ctx, np.int64), data])
    return (np.stack([seq[i:i + ctx] for i in range(len(data))]),
            np.stack([seq[i + 1:i + 1 + ctx] for i in range(len(data))]))


def train(model, X, y, steps, batch, rng, label):
    opt = Adam(model, lr=3e-3)
    for it in range(steps):
        sel = rng.integers(0, len(X), batch)
        loss = train_step(model, opt, X[sel], y[sel])
        if it % max(1, steps // 5) == steps // 5 - 1:
            print(f"  {label} step {it + 1:4d}  loss {loss:.4f}")


root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = load_text(root)
chars = sorted(set(text))
data = np.array([chars.index(c) for c in text])
X, y = windows(data, CTX)
rng = np.random.default_rng(0)

print(f"corpus {len(text)} chars, vocab {len(chars)}, ctx {CTX}")
target = MiniGPT(vocab=len(chars), ctx=CTX, d=64, heads=4, hidden=128, seed=0)
draft = MiniGPT(vocab=len(chars), ctx=CTX, d=16, heads=2, hidden=32, seed=1)
for m in (target, draft):
    m.chars = chars
print("== training ==")
train(target, X, y, 120, 64, rng, "target")
train(draft, X, y, 360, 64, rng, "draft ")

seed = text[:16]                                # leave room inside ctx
N = 40
assert len(seed) + N < CTX, "the spec prototype only runs inside the window"
ref = greedy(target, seed, N)
assert len(ref) == N, "bench vacuous: no room left in the window"
t0 = time.perf_counter()
greedy(target, seed, N)
t_plain = time.perf_counter() - t0
t0 = time.perf_counter()
got = greedy_cached(target, seed, N)
t_cached = time.perf_counter() - t0
assert got == ref
print(f"plain greedy: {N} tokens in {t_plain * 1e3:.1f} ms")
print(f"cached greedy: {N} tokens in {t_cached * 1e3:.1f} ms")
for K in (2, 4, 8):
    t0 = time.perf_counter()
    got, stats = spec_greedy(target, draft, seed, N, K=K)
    t_spec = time.perf_counter() - t0
    assert got == ref, "the draft changed the output - impossible"
    rate = stats["accepted"] / max(1, stats["drafted"])
    print(f"spec K={K}: {N} tokens in {t_spec * 1e3:.1f} ms  "
          f"vs uncached {t_plain / t_spec:.2f}x  vs cached {t_cached / t_spec:.2f}x"
          f"  acceptance {rate:.2%} ({stats['accepted']}/{stats['drafted']})")
