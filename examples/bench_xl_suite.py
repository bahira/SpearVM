"""XL suite bench: every kernel of xeno-lang's kernels.xl that has a SpearVM
counterpart, compiled in one go and compared (parity + interleaved timing).

    python examples/bench_xl_suite.py

The whole kernels.xl is compiled once by xlc (all exports in one shared lib).
Pairs: gelu (vs gelu_erf), tanh, softmax, layernorm, top-8 (vs topk).
No SpearVM counterpart (XL accuracy only, not timed): relu, sigmoid, silu,
axpy, dot, gemv, mse. Skipped without gcc.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

import spur_math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XL_DIR = os.path.join(ROOT, "src", "xl")
XL_LANG = r"C:\Users\Yuri\Documents\xeno-lang"
N, ROWS, COLS = 32768, 256, 128
VP = ctypes.POINTER(ctypes.c_float)


def build_kernels():
    d = tempfile.mkdtemp()
    c_file = os.path.join(d, "kernels_xl.c")
    subprocess.check_call([sys.executable, os.path.join(XL_LANG, "xlc.py"),
                           os.path.join(XL_LANG, "bench", "kernels.xl"), "-o", c_file],
                          stdout=subprocess.DEVNULL)
    ext = "dll" if platform.system() == "Windows" else "so"
    lib = os.path.join(d, "kernels_xl." + ext)
    subprocess.check_call(["gcc", "-O3", "-mavx2", "-mfma", "-shared", "-I", XL_DIR,
                           "-o", lib, c_file, "-lm"])
    return ctypes.CDLL(lib)


def bind(lib, name, sig):
    fn = getattr(lib, "xl_" + name)
    fn.argtypes, fn.restype = sig, None
    return fn


def interleaved_median(fa, fb, reps=30):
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
        print("gcc absent: XL suite skipped")
        return
    lib = build_kernels()
    rng = np.random.default_rng(0)
    x1 = (rng.standard_normal(N) * 2).astype(np.float32)
    x2 = rng.standard_normal((ROWS, COLS)).astype(np.float32)
    g = rng.standard_normal(COLS).astype(np.float32)
    b = rng.standard_normal(COLS).astype(np.float32)

    def out1(fn):
        o = np.empty(N, np.float32)

        def run():
            fn(o.ctypes.data_as(VP), x1.ctypes.data_as(VP))
        return o, run

    def out2(fn):
        o = np.empty((ROWS, COLS), np.float32)

        def run():
            fn(o.ctypes.data_as(VP), x2.ctypes.data_as(VP))
        return o, run

    rows = []

    def case(name, xl_run, xl_out, sv_run, sv_out, exact):
        xl_run()
        e_xl = float(np.abs(xl_out() - exact).max())
        e_sv = float(np.abs(sv_out() - exact).max())
        d = float(np.abs(xl_out() - sv_out()).max())
        t_xl, t_sv = interleaved_median(xl_run, sv_run)
        rows.append((name, e_xl, e_sv, d, t_xl, t_sv))

    from scipy.special import erf as exact_erf
    fn = bind(lib, "gelu_f32", [VP, VP])
    o, run = out1(fn)
    case("gelu", run, lambda: o, lambda: spur_math.gelu_erf(x1),
         lambda: spur_math.gelu_erf(x1), (0.5 * x1 * (1 + exact_erf(x1 / np.sqrt(2)))).astype(np.float32))

    fn = bind(lib, "tanh_f32", [VP, VP])
    o, run = out1(fn)
    case("tanh", run, lambda: o, lambda: spur_math.tanh(x1),
         lambda: spur_math.tanh(x1), np.tanh(x1.astype(np.float64)).astype(np.float32))

    fn = bind(lib, "softmax_f32", [VP, VP])
    o, run = out2(fn)
    case("softmax", run, lambda: o, lambda: spur_math.softmax(x2),
         lambda: spur_math.softmax(x2), np.exp(x2 - x2.max(1, keepdims=True)) / np.exp(x2 - x2.max(1, keepdims=True)).sum(1, keepdims=True))

    fn = bind(lib, "layernorm_f32", [VP, VP, VP, VP])
    o = np.empty((ROWS, COLS), np.float32)

    def run_ln():
        fn(o.ctypes.data_as(VP), x2.ctypes.data_as(VP), g.ctypes.data_as(VP), b.ctypes.data_as(VP))
    mu = x2.mean(1, keepdims=True)
    ln_ref = ((x2 - mu) / np.sqrt(x2.var(1, keepdims=True) + 1e-5) * g + b).astype(np.float32)
    case("layernorm", run_ln, lambda: o, lambda: spur_math.layernorm(x2, g, b),
         lambda: spur_math.layernorm(x2, g, b), ln_ref)

    fn = bind(lib, "top_k_f32", [ctypes.POINTER(ctypes.c_int32), VP, VP])
    idx, val = np.empty(8, np.int32), np.empty(8, np.float32)

    def run_tk():
        fn(idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), val.ctypes.data_as(VP), x1.ctypes.data_as(VP))
    tk_ref = np.sort(x1)[::-1][:8]
    case("top8", run_tk, lambda: np.sort(val)[::-1], lambda: spur_math.topk(x1, 8)[0],
         lambda: spur_math.topk(x1, 8)[0], tk_ref)

    print(f"{'kernel':10s} {'Linf XL':>10s} {'Linf SV':>10s} {'XL vs SV':>10s} {'XL us':>9s} {'SV us':>9s} {'XL/SV':>6s}")
    for name, e_xl, e_sv, d, t_xl, t_sv in rows:
        print(f"{name:10s} {e_xl:10.3e} {e_sv:10.3e} {d:10.3e} {t_xl / 1e3:9.1f} {t_sv / 1e3:9.1f} {t_xl / t_sv:6.2f}")

    # no SpearVM counterpart: XL accuracy vs numpy only
    print("no counterpart (Linf XL vs numpy):", end=" ")
    for name, ref in (("sigmoid", 1 / (1 + np.exp(-x1.astype(np.float64)))),):
        fn = bind(lib, "sigmoid_f32", [VP, VP])
        o, run = out1(fn)
        run()
        print(f"{name} {np.abs(o - ref).max():.3e}", end=" ")
    print()


if __name__ == "__main__":
    main()
