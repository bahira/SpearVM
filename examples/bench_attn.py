"""Fused attention kernel, GQA KV memory, int8 KV bound.

Run on CI (ubuntu, stable) for the timings; the parity, bound and
certification lines must hold everywhere (0 disagreements).
"""
import time

import numpy as np

import spur_math as sm
from spur_math.kv8 import attn_int8, quantize
from spur_math.transformer import MiniGPT


def numpy_attn(q, k, v, scale, t_past=0):
    """The pre-kernel Python path: matmul_nt + softmax + matmul_nt per head."""
    B, T, H, dh = q.shape
    T_all = k.shape[1]
    group = H // k.shape[2]
    rows = np.arange(T)[:, None] + t_past
    cols = np.arange(T_all)[None, :]
    mask = cols > rows
    out = np.empty((B, T, H, dh), np.float32)
    for b in range(B):
        for h in range(H):
            s = sm.matmul_nt(q[b, :, h], k[b, :, h // group]) * scale
            s[mask] = -1e30
            p = sm.softmax(s)
            out[b, :, h] = sm.matmul_nt(p, np.ascontiguousarray(v[b, :, h // group].T))
    return out


rng = np.random.default_rng(0)
B, T, H, dh = 4, 128, 4, 32
q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
k = rng.standard_normal((B, T, H, dh)).astype(np.float32)
v = rng.standard_normal((B, T, H, dh)).astype(np.float32)
scale = 1.0 / np.sqrt(dh)
ref = numpy_attn(q, k, v, scale)
out, _ = sm.attn_kernel(q, k, v, scale)
print("fused vs numpy attention, max |diff|:", float(np.abs(out - ref).max()))
assert np.abs(out - ref).max() < 1e-4

def bench(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts)

t_np = bench(lambda: numpy_attn(q, k, v, scale))
t_k = bench(lambda: sm.attn_kernel(q, k, v, scale))
print(f"forward B={B} T={T} H={H} dh={dh}: numpy {t_np * 1e3:.1f} ms  "
      f"kernel {t_k * 1e3:.1f} ms  speedup {t_np / t_k:.2f}x")

# single-token decode against a growing cache: T_all = 256
T_all = 256
qc = rng.standard_normal((1, 1, H, dh)).astype(np.float32)
kc = rng.standard_normal((1, T_all, H, dh)).astype(np.float32)
vc = rng.standard_normal((1, T_all, H, dh)).astype(np.float32)
ref1 = numpy_attn(qc, kc, vc, scale, t_past=T_all - 1)
out1, _ = sm.attn_kernel(qc, kc, vc, scale, t_past=T_all - 1)
assert np.abs(out1 - ref1).max() < 1e-4
t_np1 = bench(lambda: numpy_attn(qc, kc, vc, scale, t_past=T_all - 1), 20)
t_k1 = bench(lambda: sm.attn_kernel(qc, kc, vc, scale, t_past=T_all - 1), 20)
print(f"decode T_all={T_all}: numpy {t_np1 * 1e3:.2f} ms  kernel {t_k1 * 1e3:.2f} ms  "
      f"speedup {t_np1 / t_k1:.2f}x")

# GQA/MQA: same model size, fewer kv heads -> smaller KV cache
for hkv in (4, 2, 1):
    m = MiniGPT(vocab=32, ctx=256, d=64, heads=4, hidden=128, seed=0,
                n_kv_heads=hkv)
    bytes_per_tok = 2 * m.hkv * m.dh * 4
    print(f"n_kv_heads={hkv}: params {sum(x.size for x in m.params.values()):6d}  "
          f"KV cache at ctx {m.ctx}: {bytes_per_tok * m.ctx * m.n_layers} B "
          f"({bytes_per_tok} B/token/layer)")

# int8 KV cache: memory, exact bound, certified argmax
T_all, H, dh, Tq = 256, 4, 32, 8
qq = rng.standard_normal((1, Tq, H, dh)).astype(np.float32)
kk = rng.standard_normal((1, T_all, H, dh)).astype(np.float32)
vv = rng.standard_normal((1, T_all, H, dh)).astype(np.float32)
k8, v8 = quantize(kk), quantize(vv)
scl = 1.0 / np.sqrt(dh)
t_past = T_all - Tq
res = attn_int8(qq, k8, v8, scl, t_past=t_past)
khat = k8[0].astype(np.float32) * k8[1]
exact_s = np.einsum("bthd,bjhd->bthj", qq, kk).transpose(0, 2, 1, 3) * scl
hat_s = np.einsum("bthd,bjhd->bthj", qq, khat).transpose(0, 2, 1, 3) * scl
err = np.abs(exact_s - hat_s)
mask = np.arange(T_all)[None, :] > (np.arange(Tq)[:, None] + t_past)
top = np.argmax(np.where(mask[None, None], -np.inf, exact_s), -1)
cert = res["certified"]
print(f"int8 KV: {kk.shape[-1] * 4} B/value f32 vs {kk.shape[-1] + 4} B "
      f"(codes + f32 scale), cache {kk.nbytes / (k8[0].nbytes + k8[1].nbytes):.2f}x smaller")
print(f"score error max {float(err.max()):.4f}  bound min {float(res['ub'].min()):.4f}  "
      f"bound>=err {bool((err <= res['ub'] + 1e-6).all())}")
print(f"certified argmax {cert.mean() * 100:.1f}%  disagreements "
      f"{int((res['argmax'][cert] != top[cert]).sum())}")

# parity on the real model path (f32 kernel vs f64 numpy)
m32 = MiniGPT(vocab=9, ctx=8, d=16, heads=4, hidden=24, seed=2, n_kv_heads=2)
m64 = MiniGPT(vocab=9, ctx=8, d=16, heads=4, hidden=24, seed=2, n_kv_heads=2,
              dtype=np.float64)
m64.params = {k: x.astype(np.float64) for k, x in m32.params.items()}
idx = rng.integers(0, 9, (2, 8))
print("MiniGPT GQA f32 kernel vs f64 numpy logits, max |diff|:",
      float(np.abs(m32._forward(idx)[0] - m64._forward(idx)[0]).max()))

# pruning bounds vs the exact scores they replace (the honest cost check)
from spur_math.kv8 import block_ub

N, dh = 512, 32
K = rng.standard_normal((N, dh))
q = rng.standard_normal((8, dh))
exact = (q @ K.T).max(-1)
for mode in ("l1", "ball", "ellipsoid"):
    ub = block_ub(q, K, mode)
    tm = bench(lambda: block_ub(q, K, mode), 20)
    print(f"bound {mode:9s}: {tm * 1e3:6.3f} ms  mean slack {float((ub - exact).mean()):8.3f}")
t_ex = bench(lambda: (q @ K.T).max(-1), 20)
print(f"exact scores     : {t_ex * 1e3:6.3f} ms")
