"""BF16 x FP32 AVX2 GEMV: speed and bandwidth against the f32 numpy path.

Run on CI for the timings. Every shape is checked for correctness first
(the kernel must equal w @ bf16_widen(x) within f32 rounding).
"""
import time

import numpy as np

import spur_math as sm


def bench(fn, reps=20):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts)


rng = np.random.default_rng(0)
for m, n in [(1024, 1024), (4096, 1024), (1024, 4096), (8, 65536)]:
    w = rng.standard_normal((m, n)).astype(np.float32)
    x = (rng.standard_normal(n).astype(np.float32).view(np.uint32) >> 16
         ).astype(np.uint16)
    xf = sm.bf16_widen(x)
    y = sm.gemv_bf16a_f32w(x, w)
    assert np.allclose(y, w @ xf, rtol=1e-5, atol=1e-5), (m, n)
    t_np = bench(lambda: w @ xf)
    t_c = bench(lambda: sm.gemv_bf16a_f32w(x, w))
    gb = w.nbytes / 1e9
    print(f"m={m:5d} n={n:6d}: numpy {t_np * 1e3:7.2f} ms  kernel {t_c * 1e3:7.2f} ms"
          f"  speedup {t_np / t_c:5.2f}x  kernel {gb / t_c:5.1f} GB/s weights")
