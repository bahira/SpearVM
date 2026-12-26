"""XL pilot bench 3: xeno-lang's gemm_f32 (src/xl/gemm.xl) against SpearVM's tiled GEMM.

    python examples/bench_xl_gemm.py

Regenerate the XL C with:
    python <xeno-lang>/xlc.py src/xl/gemm.xl -o src/xl/gemm_xl.c

Both compute C = A @ B (128x128 f32); SpearVM's kernel is matmul_nt, so B is
pre-transposed once and the timing excludes the copy. Skipped without gcc.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np

import spur_math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XL_DIR = os.path.join(ROOT, "src", "xl")
COLS = 128


def compile_xl():
    d = tempfile.mkdtemp()
    ext = "dll" if platform.system() == "Windows" else "so"
    lib = os.path.join(d, "gemm_xl." + ext)
    subprocess.check_call(["gcc", "-O3", "-mavx2", "-mfma", "-shared", "-I", XL_DIR,
                           "-o", lib, os.path.join(XL_DIR, "gemm_xl.c"), "-lm"])
    dll = ctypes.CDLL(lib)
    fn = dll.xl_gemm_f32
    vp = ctypes.POINTER(ctypes.c_float)
    fn.argtypes, fn.restype = [vp] * 3, None

    def run(A, B):
        C = np.empty((COLS, COLS), np.float32)
        fn(C.ctypes.data_as(vp), A.ctypes.data_as(vp), B.ctypes.data_as(vp))
        return C
    return run


def interleaved_median(fa, fb, reps=50):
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
        print("gcc absent: XL gemm bench skipped")
        return
    rng = np.random.default_rng(0)
    A = rng.standard_normal((COLS, COLS)).astype(np.float32)
    B = rng.standard_normal((COLS, COLS)).astype(np.float32)
    xl = compile_xl()
    Bt = np.ascontiguousarray(B.T)          # matmul_nt(A, Bt) = A @ Bt.T = A @ B
    svm = lambda: spur_math.matmul_nt(A, Bt)
    assert np.allclose(svm(), A @ B, atol=1e-4), "matmul_nt(A, B.T) != A @ B"
    ref = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)
    print(f"parity: max|XL - f64| {np.abs(xl(A, B) - ref).max():.3e}  "
          f"max|SpearVM - f64| {np.abs(svm() - ref).max():.3e}")
    txl, tsv = interleaved_median(lambda: xl(A, B), svm)
    flops = 2 * COLS ** 3
    print(f"timing: XL {txl / 1e3:.1f} us ({flops / txl:.1f} GFLOP/s)  "
          f"SpearVM {tsv / 1e3:.1f} us ({flops / tsv:.1f} GFLOP/s)  (XL/SpearVM {txl / tsv:.2f}x)")


if __name__ == "__main__":
    main()
