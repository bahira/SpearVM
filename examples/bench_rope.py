"""RoPE sliding-window cache bench.

Learned absolute position embeddings go stale when the context window slides:
the cache must be dropped and the window recomputed (in `generate`, every
step after the slide). With RoPE the positions are rotations of q/k, so the
cache stays exact and bounded (at ctx, or at `window`) beyond ctx - the
limitation C1/C5 had.

Exactness: deterministic generation with the cache and without it must give
the same token stream (asserted for both position types). Speed: 320 tokens
at ctx 256, window 64, 2 layers d 128 (crosses ctx at token 249). Run on CI
for stable timings.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.transformer import MiniGPT  # noqa: E402

CTX, D, HEADS, HIDDEN = 256, 128, 4, 256
LAYERS = 2
N, WIN = 320, 64
CHARS = list("abcdefghijklmnopqrstuvwxyz0123456789ABCD")
SEED_TEXT = "spearvm"


def run(pos, use_cache):
    m = MiniGPT(vocab=len(CHARS), ctx=CTX, d=D, heads=HEADS, hidden=HIDDEN,
                seed=0, pos=pos, window=WIN, attn="s" * LAYERS)
    m.chars = CHARS
    t0 = time.perf_counter()
    out = m.generate(SEED_TEXT, n_tokens=N, temperature=0.8, seed=1,
                     use_cache=use_cache)
    return out, time.perf_counter() - t0


print(f"ctx {CTX}, window {WIN}, {N} tokens generated, {LAYERS} layers d {D}")
times = {}
for pos in ("learned", "rope"):
    out_c, t_c = run(pos, True)
    out_u, t_u = run(pos, False)
    assert out_c == out_u, f"{pos}: cached generation differs from uncached"
    times[pos] = (t_c, t_u)
    print(f"{pos:8s} cached {t_c * 1e3:7.1f} ms   uncached {t_u * 1e3:7.1f} ms   "
          f"speedup {t_u / t_c:.2f}x   cached == uncached (asserted)")
print(f"rope cached vs learned cached (which recomputes after the slide): "
      f"{times['learned'][0] / times['rope'][0]:.2f}x")
