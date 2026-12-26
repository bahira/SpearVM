"""XL pilot bench: xeno-lang's attention_f32 (compiled to C99 by xlc) against
SpearVM's fused C attention.

    python examples/bench_xl.py

Compiles src/xl/attention_xl.c with gcc, checks parity against a float64 numpy
reference and spur_attn_f32, then times both (median of 15 runs). Skipped with
a message when gcc is absent.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np

from spur_math import attn_kernel

_XL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "src", "xl")
_HEADS, _SEQ, _DH = 4, 128, 64
_SCALE = 0.125


def reference(q, k, v):
    """Causal softmax attention in float64, the mathematical definition."""
    s = np.einsum("hjd,hkd->hjk", q.astype(np.float64),
                  k.astype(np.float64)) * _SCALE
    s = np.where(np.triu(np.ones((_SEQ, _SEQ), bool), 1), -np.inf, s)
    s -= s.max(axis=2, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=2, keepdims=True)
    return (p @ v.astype(np.float64)).astype(np.float32)


def compile_xl(c_file="attention_xl.c", sym="xl_attention_f32"):
    ext = "dll" if platform.system() == "Windows" else "so"
    lib = os.path.join(tempfile.mkdtemp(), f"xl_attention.{ext}")
    subprocess.check_call(
        ["gcc", "-O3", "-mavx2", "-mfma", "-shared", "-I", _XL_DIR,
         "-o", lib, os.path.join(_XL_DIR, c_file), "-lm"])
    dll = ctypes.CDLL(lib)
    fn = getattr(dll, sym)
    vp = ctypes.POINTER(ctypes.c_float)
    fn.argtypes = [vp] * 4
    fn.restype = None

    def run(q, k, v):
        out = np.empty((_HEADS, _SEQ, _DH), np.float32)
        q, k, v = (np.ascontiguousarray(x, np.float32) for x in (q, k, v))
        fn(out.ctypes.data_as(vp), q.ctypes.data_as(vp),
           k.ctypes.data_as(vp), v.ctypes.data_as(vp))
        return out
    return run


def interleaved_median(fa, fb, reps=15):
    """Time fa and fb alternately in the same window so runner noise hits
    both equally; return (median fa ns, median fb ns)."""
    ta, tb = [], []
    for _ in range(reps):
        t = time.perf_counter_ns()
        fa()
        ta.append(time.perf_counter_ns() - t)
        t = time.perf_counter_ns()
        fb()
        tb.append(time.perf_counter_ns() - t)
    return float(np.median(ta)), float(np.median(tb))


def main():
    if shutil.which("gcc") is None:
        print("gcc absent: XL bench skipped")
        return
    rng = np.random.default_rng(0)
    q, k, v = (rng.standard_normal((_HEADS, _SEQ, _DH)).astype(np.float32)
               for _ in range(3))
    xl = compile_xl()
    xl_opt = compile_xl("attention_opt_xl.c", "xl_attention_opt_f32")
    got = xl(q, k, v)
    got_opt = xl_opt(q, k, v)
    print(f"opt vs naive XL: max diff {float(np.abs(got_opt - got).max()):.3e}")
    ref = reference(q, k, v)
    # XL is (H,S,D); our kernel is (B,T,H,dh)
    qt, kt, vt = (x.transpose(1, 0, 2)[None] for x in (q, k, v))
    ours, _ = attn_kernel(qt, kt, vt, scale=_SCALE)
    ours = ours[0].transpose(1, 0, 2)        # (T,H,dh) -> XL's (H,T,dh)
    e_ref = float(np.abs(got - ref).max())
    e_sp = float(np.abs(got - ours).max())
    e_opt = float(np.abs(got_opt - ref).max())
    print(f"parity {_HEADS}x{_SEQ}x{_DH}: max|XL - numpy64| {e_ref:.3e}  "
          f"max|XL - spur_attn_f32| {e_sp:.3e}  max|XL opt - numpy64| {e_opt:.3e}")
    assert e_ref < 1e-5 and e_sp < 1e-5 and e_opt < 1e-5, "XL attention diverges"
    t_opt, t_naive = interleaved_median(lambda: xl_opt(q, k, v),
                                       lambda: xl(q, k, v))
    t_xl, t_sp = interleaved_median(lambda: xl(q, k, v),
                                    lambda: attn_kernel(qt, kt, vt, scale=_SCALE))
    # the same SpearVM call twice in a row: the first pays the OpenMP thread
    # wake-up after XL's 1.6 ms gap, the second runs on a hot pool
    cold, hot = [], []
    for _ in range(15):
        t = time.perf_counter_ns()
        attn_kernel(qt, kt, vt, scale=_SCALE)
        cold.append(time.perf_counter_ns() - t)
        t = time.perf_counter_ns()
        attn_kernel(qt, kt, vt, scale=_SCALE)
        hot.append(time.perf_counter_ns() - t)
    t_cold, t_hot = float(np.median(cold)), float(np.median(hot))
    flops = 2 * _HEADS * _SEQ * _SEQ * _DH
    print(f"timing XL naive {t_xl / 1e6:.3f} ms  XL opt {t_opt / 1e6:.3f} ms "
          f"({flops / t_opt:.1f} GFLOP/s)  SpearVM {t_sp / 1e6:.3f} ms ({flops / t_sp:.1f} GFLOP/s)")
    print(f"(XL opt/naive {t_opt / t_naive:.2f}x)  (XL opt/SpearVM {t_opt / t_sp:.2f}x)  (XL naive/SpearVM {t_xl / t_sp:.2f}x)")
    print(f"SpearVM cold (after XL) {t_cold / 1e6:.3f} ms ({flops / t_cold:.1f} "
          f"GFLOP/s)  hot (back to back) {t_hot / 1e6:.3f} ms "
          f"({flops / t_hot:.1f} GFLOP/s)")
    # control: the same kernel at dh=32 (the shape bench_attn times), in the
    # same window as dh=64, so a uniformly slow runner is distinguishable
    # from a slow dh=64 path
    q2, k2, v2 = (np.ascontiguousarray(x.transpose(1, 0, 2)[None, ..., :32])
                 for x in (q, k, v))
    t32, t64 = interleaved_median(
        lambda: attn_kernel(q2, k2, v2, scale=_SCALE),
        lambda: attn_kernel(qt, kt, vt, scale=_SCALE))
    f32 = 2 * _HEADS * _SEQ * _SEQ * 32
    print(f"control: SpearVM dh=32 {t32 / 1e6:.3f} ms ({f32 / t32:.1f} GFLOP/s)"
          f"  dh=64 {t64 / 1e6:.3f} ms ({flops / t64:.1f} GFLOP/s)")


if __name__ == "__main__":
    main()
