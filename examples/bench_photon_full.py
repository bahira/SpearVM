"""PHOTON full hierarchy (single coarse level) vs a one-layer MiniGPT.

Quality: same corpus, windows, data order, seed, step count and optimizer;
the PHOTON model adds the chunk encoder, the converter (R conditioning
vectors) and the local decoder with the reconstruction and next-context MSE
losses. Parameter counts differ (two blocks + chunker) and are reported.
Cache: KV bytes to decode T tokens - PHOTON keeps 2*d per chunk plus a
bounded R+C decoder cache per chunk (O(T/C)), MiniGPT 2*d per token per layer.
Speed: one forward at T=512, B=2. Run on CI for stable timings.
"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.photon import Adam as PhotonAdam  # noqa: E402
from spur_math.photon import PhotonLM, train_step as photon_step  # noqa: E402
from spur_math.transformer import Adam, MiniGPT, train_step  # noqa: E402

CTX, D, HEADS, HIDDEN = 32, 64, 4, 128
CHUNK, COND = 8, 4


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
print(f"corpus {len(text)} chars, vocab {len(chars)}, ctx {CTX}, "
      f"chunk {CHUNK}, cond {COND}")

STEPS, BATCH = 120, 32
for name in ("MiniGPT 1-layer", "PHOTON 1-level"):
    losses = []
    for seed in (0, 1):
        if name.startswith("MiniGPT"):
            m = MiniGPT(vocab=len(chars), ctx=CTX, d=D, heads=HEADS,
                        hidden=HIDDEN, seed=seed)
            opt, step = Adam(m, lr=3e-3), train_step
        else:
            m = PhotonLM(vocab=len(chars), ctx=CTX, d=D, heads=HEADS,
                         hidden=HIDDEN, chunk=CHUNK, cond=COND, seed=seed)
            opt, step = PhotonAdam(m, lr=3e-3), photon_step
        rng = np.random.default_rng(0)          # same data order for both
        for _ in range(STEPS):
            sel = rng.integers(0, len(X), BATCH)
            loss = step(m, opt, X[sel], y[sel])
        losses.append(loss)
    n_params = sum(v.size for v in m.params.values())
    print(f"{name:18s} final loss: {losses[0]:.4f} / {losses[1]:.4f} "
          f"(seeds 0/1), mean {np.mean(losses):.4f}, params {n_params}")

# KV cache bytes at T = 256 (the decoder cache is bounded, the encoder holds
# one pair per chunk; MiniGPT holds one pair per token per layer)
T = 256
base = MiniGPT(vocab=len(chars), ctx=T, d=D, heads=HEADS, hidden=HIDDEN, seed=0)
ph = PhotonLM(vocab=len(chars), ctx=T, d=D, heads=HEADS, hidden=HIDDEN,
              chunk=CHUNK, cond=COND, seed=0)
b_base = 4 * 2 * base.n_layers * D * T
b_ph = ph.cache_bytes(T)
print(f"KV cache at T={T}: MiniGPT {b_base} B, PHOTON {b_ph} B "
      f"({b_base / b_ph:.2f}x smaller)")
assert b_ph < b_base

# forward speed at T = 512, B = 2 (train mode, no cache)
T2 = 512
idx = np.random.default_rng(0).integers(0, len(chars), (2, T2))
for name, m in (
        ("MiniGPT 1-layer", MiniGPT(vocab=len(chars), ctx=T2, d=D, heads=HEADS,
                                    hidden=HIDDEN, seed=0)),
        ("PHOTON 1-level", PhotonLM(vocab=len(chars), ctx=T2, d=D, heads=HEADS,
                                    hidden=HIDDEN, chunk=CHUNK, cond=COND, seed=0))):
    m._forward(idx)                             # warm-up
    t0 = time.perf_counter()
    for _ in range(2):
        m._forward(idx)
    dt = (time.perf_counter() - t0) / 2
    print(f"{name:18s} forward B=2 T={T2}: {dt * 1e3:6.1f} ms")
