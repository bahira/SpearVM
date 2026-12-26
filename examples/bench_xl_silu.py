"""XL pilot bench 2: the vendored superspear usecase kernel `spear_fast_silu_f32`
(scalar path) against its XL port (src/xl/silu.xl -> src/xl/silu_xl.c).

    python examples/bench_xl_silu.py

Regenerate the XL C with:
    python <xeno-lang>/xlc.py src/xl/silu.xl -o src/xl/silu_xl.c

Compiles both with the same flags (gcc -O3, no -mavx2), checks bit parity and
times them interleaved. Also reports the production AVX2+FMA path of the C
header as a reference. Skipped with a message when gcc is absent.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XL_DIR = os.path.join(ROOT, "src", "xl")
N = 65536

C_WRAPPER = """
#include <stddef.h>
#include "usecases/spear_fast_kernels.h"
void c_silu(float *out, const float *x, size_t n) { spear_fast_silu_f32(x, out, n); }
"""


def build(src_text, name, flags):
    d = tempfile.mkdtemp()
    src = os.path.join(d, name + ".c")
    with open(src, "w") as f:
        f.write(src_text)
    ext = "dll" if platform.system() == "Windows" else "so"
    lib = os.path.join(d, name + "." + ext)
    subprocess.check_call(["gcc", "-O3", *flags, "-shared", "-I", XL_DIR,
                           "-I", os.path.join(ROOT, "include"), "-o", lib, src, "-lm"])
    dll = ctypes.CDLL(lib)
    fn = dll.xl_fast_silu_f32 if name == "silu_xl" else dll.c_silu
    vp = ctypes.POINTER(ctypes.c_float)
    if name == "silu_xl":
        fn.argtypes, fn.restype = [vp, vp], None

        def run(x):
            out = np.empty(N, np.float32)
            fn(out.ctypes.data_as(vp), np.ascontiguousarray(x, np.float32).ctypes.data_as(vp))
            return out
    else:
        fn.argtypes, fn.restype = [vp, vp, ctypes.c_size_t], None

        def run(x):
            out = np.empty(N, np.float32)
            fn(out.ctypes.data_as(vp), np.ascontiguousarray(x, np.float32).ctypes.data_as(vp), N)
            return out
    return run


def interleaved_median(fa, fb, reps=200):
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
        print("gcc absent: XL silu bench skipped")
        return
    rng = np.random.default_rng(0)
    x = rng.standard_normal(N).astype(np.float32) * 2

    xl_c = open(os.path.join(XL_DIR, "silu_xl.c")).read()
    xl = build(xl_c, "silu_xl", [])
    cscalar = build(C_WRAPPER, "silu_c", [])
    cavx = build(C_WRAPPER, "silu_cavx", ["-mavx2", "-mfma"])

    ref, c_ref = xl(x), cscalar(x)
    print(f"parity N={N}: max|XL - C scalar| = {np.max(np.abs(ref - c_ref)):.3e}  bit-identical={np.array_equal(ref, c_ref)}")
    print(f"max|XL - C avx2| = {np.max(np.abs(ref - cavx(x))):.3e}")

    txl, tc = interleaved_median(lambda: xl(x), lambda: cscalar(x))
    txa, _ = interleaved_median(lambda: xl(x), lambda: cavx(x))
    print(f"timing (median ns, N={N}): XL {txl:.0f}  C scalar {tc:.0f}  C avx2 {txa:.0f}")
    print(f"XL/C-scalar {txl / tc:.2f}x   XL/C-avx2 {txl / txa:.2f}x")


if __name__ == "__main__":
    main()
