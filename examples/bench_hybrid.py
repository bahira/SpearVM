"""Linear vs softmax attention in the same MiniGPT block.

Quality: identical corpus, seed, batch order and step count - the only
difference is the attention. Two seeds, mean loss. Speed: one forward at a
long context. Run on CI for stable timings.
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
for attn in ("softmax", "linear"):
    losses = []
    for seed in (0, 1):
        m = MiniGPT(vocab=len(chars), ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN,
                    seed=seed, attn=attn)
        opt = Adam(m, lr=3e-3)
        rng = np.random.default_rng(0)          # same data order for both
        for _ in range(STEPS):
            sel = rng.integers(0, len(X), BATCH)
            loss = train_step(m, opt, X[sel], y[sel])
        losses.append(loss)
    print(f"{attn:8s} final loss over {STEPS} steps: "
          f"{losses[0]:.4f} / {losses[1]:.4f} (seeds 0/1), mean {np.mean(losses):.4f}")

# speed: one forward at a long context (train mode, no cache)
T = 512
for attn in ("softmax", "linear"):
    m = MiniGPT(vocab=len(chars), ctx=T, d=D, heads=HEADS, hidden=HIDDEN,
                seed=0, attn=attn)
    idx = np.random.default_rng(0).integers(0, len(chars), (2, T))
    m._forward(idx)                            # warm-up
    t0 = time.perf_counter()
    for _ in range(2):
        m._forward(idx)
    dt = (time.perf_counter() - t0) / 2
    print(f"{attn:8s} forward B=2 T={T}: {dt * 1e3:.1f} ms")
