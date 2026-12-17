"""PHOTON-lite: bounded local attention (the PHOTON local decoder primitive).

Quality: a windowed model vs the full-context one, same corpus/seed/steps.
Decode: with a bounded KV cache (min(pos, window) entries per layer) vs the
full recompute, at ctx 256. Memory: the cache bound is exact by construction.

Not implemented here (documented scope): the chunk encoder, the context
converter and the recursive-reconstruction / next-context losses - the full
PHOTON hierarchy. Run on CI for stable timings.
"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.transformer import Adam, MiniGPT, train_step  # noqa: E402

CTX, D, HEADS, HIDDEN = 24, 64, 4, 128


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


root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = load_text(root)
chars = sorted(set(text))
data = np.array([chars.index(c) for c in text])
X, y = windows(data, CTX)
print(f"corpus {len(text)} chars, vocab {len(chars)}, ctx {CTX}")

STEPS, BATCH = 120, 32
for win in (None, 8):
    losses = []
    for seed in (0, 1):
        m = MiniGPT(vocab=len(chars), ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN,
                    seed=seed, window=win)
        opt = Adam(m, lr=3e-3)
        rng = np.random.default_rng(0)          # same data order for both
        for _ in range(STEPS):
            sel = rng.integers(0, len(X), BATCH)
            loss = train_step(m, opt, X[sel], y[sel])
        losses.append(loss)
    name = "full" if win is None else f"window {win}"
    print(f"{name:10s} final loss: {losses[0]:.4f} / {losses[1]:.4f} "
          f"(seeds 0/1), mean {np.mean(losses):.4f}")

# decode at ctx 256: bounded cache vs full recompute (window 32)
N, WIN = 256, 32
m = MiniGPT(vocab=len(chars), ctx=N, d=D, heads=HEADS, hidden=HIDDEN, seed=0,
            window=WIN)
m.chars = list(chars)
for use_cache in (True, False):
    t0 = time.perf_counter()
    m.generate("SpearVM ", n_tokens=64, seed=0, use_cache=use_cache)
    dt = time.perf_counter() - t0
    print(f"ctx {N}, window {WIN}, use_cache={use_cache!s:5s}: "
          f"64 tokens in {dt * 1e3:6.1f} ms")
print(f"cache bound per layer at ctx {N}: min(pos, window) = {WIN} entries "
      f"({N // WIN}x less than the full context)")
