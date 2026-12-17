"""MLA-style latent KV cache: exactness at full rank, quality vs rank, bytes
and decode speed. The latent cache stores k.Dk and v.Dv (2r values per
position instead of 2.dh) and absorbs the up-projections into the query and
the output, so both the cache and the score cost shrink with the rank.

The projections here are fixed random orthonormal bases, not trained: a real
MLA learns them (absorbed into Wk/Wv/Wo), so the lossy curve below is a
lower bound on what a trained model would keep. Run on CI for stable timings.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.transformer import MiniGPT  # noqa: E402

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
