"""MLA-style latent KV cache: exactness at full rank, quality vs rank, bytes
and decode speed. The latent cache stores k.Dk and v.Dv (2r values per
position instead of 2.dh) and absorbs the up-projections into the query and
the output, so both the cache and the score cost shrink with the rank.

Quality (f32, same corpus/seed/steps): full attention vs a latent cache at
rank dh/4 with fixed random bases (the destructive lower bound) vs the same
rank with trained bases. Decode: absorbed inference weights vs the explicit
latent path at rank dh/2 and dh/4. Run on CI for stable timings.
"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.transformer import Adam, MiniGPT, train_step  # noqa: E402

CTX, D, HEADS, HIDDEN = 64, 64, 4, 128
DH = D // HEADS


def decode(m, seq):
    """Incremental logits for one sequence, one token at a time."""
    kv = {"pos": 0, "k": None, "v": None}
    return np.stack([m._forward(seq[:, t:t + 1], kv=kv)[0]
                     for t in range(seq.shape[1])], 1)


rng = np.random.default_rng(0)
idx = rng.integers(0, 40, (1, CTX))

# exactness at full rank (f64: the absorbed path only reorders rounding)
base64 = MiniGPT(vocab=40, ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN, seed=0,
                 dtype=np.float64)
full64 = decode(base64, idx)
lat64 = MiniGPT(vocab=40, ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN, seed=0,
                dtype=np.float64, kv_rank=DH)
lat64.params = {k: v.copy() for k, v in base64.params.items()}
print(f"f64 exactness at kv_rank = dh = {DH}: "
      f"max logit diff {np.abs(decode(lat64, idx) - full64).max():.2e}")

# quality vs rank (f32, the same weights)
base = MiniGPT(vocab=40, ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN, seed=0)
full = decode(base, idx)
print(f"cache bytes per position: full = {2 * HEADS * DH * 4} B")
for rank in (DH, DH // 2, DH // 4, DH // 8):
    m = MiniGPT(vocab=40, ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN, seed=0,
                kv_rank=rank)
    m.params = {k: v.copy() for k, v in base.params.items()}
    diff = np.abs(decode(m, idx) - full).max()
    print(f"kv_rank {rank:2d}: max logit diff {diff:.3e}   "
          f"cache {2 * HEADS * rank * 4} B/pos ({DH // rank}x smaller)")

# decode speed at the two ranks that matter (full cache is the baseline)
N = 128
for rank in (None, DH // 2, DH // 4):
    m = MiniGPT(vocab=40, ctx=N, d=D, heads=HEADS, hidden=HIDDEN, seed=0,
                kv_rank=rank)
    seq = np.random.default_rng(0).integers(0, 40, (1, N))
    decode(m, seq[:1, :1])                      # warm-up
    t0 = time.perf_counter()
    decode(m, seq)
    dt = time.perf_counter() - t0
    name = "full" if rank is None else f"latent r={rank}"
    print(f"{name:12s} decode {N} tokens: {dt * 1e3:6.1f} ms")

# absorbed inference weights vs the explicit latent path (r = dh/2 and dh/4)
for rank in (DH // 2, DH // 4):
    m = MiniGPT(vocab=40, ctx=N, d=D, heads=HEADS, hidden=HIDDEN, seed=0,
                kv_rank=rank)
    seq = np.random.default_rng(0).integers(0, 40, (1, N))
    decode(m, seq[:1, :1])
    t0 = time.perf_counter()
    plain = decode(m, seq)
    t_plain = time.perf_counter() - t0
    m.absorb()
    t0 = time.perf_counter()
    absorbed = decode(m, seq)
    t_abs = time.perf_counter() - t0
    diff = float(np.abs(absorbed - plain).max())
    assert diff < 1e-3, f"absorbed decode drifted: {diff}"
    print(f"absorbed r={rank:2d} decode {N} tokens: non-absorbed "
          f"{t_plain * 1e3:6.1f} ms, absorbed {t_abs * 1e3:6.1f} ms "
          f"({t_plain / t_abs:.2f}x), max diff {diff:.1e}")

# ---- quality with trained bases (f32, ctx 24, same corpus/seed/steps) ------
QCTX, STEPS, BATCH = 24, 120, 32


def load_text(root):
    files = [os.path.join(root, "README.md"), os.path.join(root, "CHANGELOG.md")]
    files += sorted(glob.glob(os.path.join(root, "docs", "*.md")))
    parts = []
    for f in files:
        if os.path.exists(f):
            with open(f, encoding="utf-8", errors="replace") as fh:
                parts.append(fh.read())
    return "\n\n".join(parts)


root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = load_text(root)
chars = sorted(set(text))
data = np.array([chars.index(c) for c in text])
seq = np.concatenate([np.zeros(QCTX, np.int64), data])
X = np.stack([seq[i:i + QCTX] for i in range(len(data))])
y = np.stack([seq[i + 1:i + 1 + QCTX] for i in range(len(data))])
RANK = DH // 4
print(f"quality (ctx {QCTX}, {STEPS} steps, batch {BATCH}, rank {RANK}):")
for label, kw in (("full", {}),
                  ("latent fixed", {"kv_rank": RANK}),
                  ("latent trained", {"kv_rank": RANK, "train_bases": True})):
    losses = []
    for seed in (0, 1):
        m = MiniGPT(vocab=len(chars), ctx=QCTX, d=D, heads=HEADS,
                    hidden=HIDDEN, seed=seed, **kw)
        opt = Adam(m, lr=3e-3)
        rng = np.random.default_rng(0)
        for _ in range(STEPS):
            sel = rng.integers(0, len(X), BATCH)
            loss = train_step(m, opt, X[sel], y[sel])
        losses.append(loss)
    print(f"  {label:15s} final loss: {losses[0]:.4f} / {losses[1]:.4f} "
          f"(seeds 0/1), mean {np.mean(losses):.4f}")
