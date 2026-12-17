"""Scale-up: ~1M-parameter MiniGPT at ctx 256.

Trains a few steps on the repo docs, measures cached decode throughput and
prints one JSON line (the CI perf registry entry; pass a path to also write
it to a file).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from spur_math.transformer import Adam, MiniGPT, train_step

text = "".join(Path(p).read_text(errors="ignore")
               for p in sorted(Path("docs").glob("*.md")))
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text], dtype=np.int64)

ctx, bs, steps = 256, 2, 12
m = MiniGPT(vocab=len(chars), ctx=ctx, d=128, heads=4, hidden=640, seed=0,
            attn="ssss")
m.chars = chars
n_params = sum(v.size for v in m.params.values())
rng = np.random.default_rng(0)
starts = rng.integers(0, len(data) - ctx - 2, size=steps * bs)
X = np.stack([data[s:s + ctx] for s in starts]).reshape(steps, bs, ctx)
y = np.stack([data[s + 1:s + 1 + ctx] for s in starts]).reshape(steps, bs, ctx)

opt = Adam(m, lr=3e-3)
l0 = None
t = time.perf_counter()
for step in range(steps):
    loss = train_step(m, opt, X[step], y[step])
    if l0 is None:
        l0 = loss
t_train = time.perf_counter() - t
tok_s_train = steps * bs * ctx / t_train

t = time.perf_counter()
out = m.generate(text[:64], n_tokens=32, seed=1)
t_dec = time.perf_counter() - t
assert len(out) == 64 + 32
tok_s_decode = 32 / t_dec

row = {"sha": os.environ.get("GITHUB_SHA", "local")[:7],
       "params": n_params, "ctx": ctx, "batch": bs, "steps": steps,
       "loss_start": round(float(l0), 4), "loss_end": round(float(loss), 4),
       "train_tok_s": round(tok_s_train, 1),
       "decode_tok_s": round(tok_s_decode, 1)}
print(f"1M-scale MiniGPT: {n_params} params, ctx {ctx}")
print(f"train {steps}x{bs}x{ctx}: loss {l0:.4f} -> {loss:.4f} in {t_train:.1f} s "
      f"({tok_s_train:.0f} tok/s)")
print(f"cached decode 32 tokens: {t_dec * 1e3:.1f} ms ({tok_s_decode:.0f} tok/s)")
print("REGISTRY " + json.dumps(row))
if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as f:
        json.dump(row, f, indent=2)
