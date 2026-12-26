"""Vendored superspear headers (include/spear_usecases.h, include/spear_fused.h) must compile as C99.

Known upstream collision: spear_fused.h and usecases/spear_common.h both define
spear_f32_to_bf16/spear_bf16_to_f32, so they are compiled in separate translation units.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ROOT / "include"


def _cc():
    for name in ("gcc", "cc", "clang"):
        p = shutil.which(name)
        if p:
            return p
    return None


def _build_and_run(tmp_path, cc, name, code):
    src = tmp_path / f"{name}.c"
    src.write_text(code, encoding="ascii")
    exe = tmp_path / (f"{name}.exe" if os.name == "nt" else name)
    r = subprocess.run([cc, "-std=c99", "-Wall", "-Werror", "-O2", f"-I{INCLUDE}", str(src), "-lm", "-o", str(exe)],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"compile failed:\n{r.stderr}"
    subprocess.run([str(exe)], check=True)


@pytest.mark.skipif(not (INCLUDE / "spear_usecases.h").exists(), reason="usecases header not vendored")
def test_usecases_header(tmp_path):
    cc = _cc()
    if not cc:
        pytest.skip("no C compiler")
    _build_and_run(tmp_path, cc, "usecases", r'''
#include <stdint.h>
#include "spear_usecases.h"

int main(void) {
    float x[4] = {-1.0f, 0.0f, 0.5f, 2.0f}, y[4] = {0};
    uint16_t b_in[4] = {0x3f80, 0xbf80, 0x0000, 0x4000}, b_out[4] = {0};
    spear_fast_silu_f32(x, y, 4);
    spear_bf16_silu_stream(b_in, b_out, 4);
    return (y[3] > y[0] && b_out[0] == b_out[0]) ? 0 : 1;
}
''')


@pytest.mark.skipif(not (INCLUDE / "spear_fused.h").exists(), reason="fused header not vendored")
def test_fused_header(tmp_path):
    cc = _cc()
    if not cc:
        pytest.skip("no C compiler")
    # every `static` (non-inline) function must be called, or -Wunused-function fails under -Werror
    _build_and_run(tmp_path, cc, "fused", r'''
#include <stdint.h>
#include "spear_fused.h"

int main(void) {
    float in[8] = {-2, -1, 0, 1, 2, 3, -3, 0.5f}, out[8] = {0};
    uint16_t g[4] = {0x3f80, 0x4000, 0xbf80, 0x3f00};
    uint16_t u[4] = {0x3f80, 0x3f80, 0x3f80, 0x3f80}, o[4] = {0};
    spear_silu_array(in, out, 8, 0);
    spear_silu_array(in, out, 8, 1);
    (void)spear_silu_ref(1.0f);
    (void)spear_silu_fast(1.0f);
    (void)spear_have_avx2();
    (void)spear_f32_to_bf16(1.0f);
    (void)spear_bf16_to_f32(0x3f80);
    spear_swiglu_scalar(g, u, o, 4, 0);
    spear_swiglu_bf16(g, u, o, 4, 0);
    spear_swiglu_bf16(g, u, o, 4, 1);
    return (out[3] > out[0] && o[0] == o[0]) ? 0 : 1;
}
''')


def test_fused_bf16_conversions_match_spur_math(tmp_path):
    """spear_fused.h's bf16 conversions must agree with SpearVM's C kernel (two independent RNE impls)."""
    cc = _cc()
    if not cc:
        pytest.skip("no C compiler")
    import ctypes
    import numpy as np
    import spur_math

    src = tmp_path / "bf16.c"
    src.write_text(
        '#include <stdint.h>\n#include "spear_fused.h"\n'
        "uint16_t w32(float x) { return spear_f32_to_bf16(x); }\n"
        "float w16(uint16_t b) { return spear_bf16_to_f32(b); }\n",
        encoding="ascii",
    )
    lib_path = tmp_path / ("bf16.dll" if os.name == "nt" else "bf16.so")
    r = subprocess.run([cc, "-std=c99", "-Wall", "-Wno-unused-function", "-O2", "-shared", "-fPIC", f"-I{INCLUDE}",
                        str(src), "-o", str(lib_path)], capture_output=True, text=True)
    assert r.returncode == 0, f"compile failed:\n{r.stderr}"
    lib = ctypes.CDLL(str(lib_path))
    lib.w32.argtypes, lib.w32.restype = [ctypes.c_float], ctypes.c_uint16
    lib.w16.argtypes, lib.w16.restype = [ctypes.c_uint16], ctypes.c_float

    rng = np.random.default_rng(0)
    xs = rng.integers(0, 2**32, 20000, dtype=np.uint64).astype(np.uint32).view(np.float32)
    ours = spur_math.f32_to_bf16(xs)
    theirs = np.array([lib.w32(float(x)) for x in xs], dtype=np.uint16)
    nan = np.isnan(xs)
    # NaN payloads are not standardized: the two impls quiet/truncate differently, and the all-ones NaN
    # (0xFFFFFFFF) wraps to 0x0000 in both under RNE. Only non-NaN values are asserted equal.
    assert np.array_equal(ours[~nan], theirs[~nan])

    bits = np.arange(65536, dtype=np.uint16)
    w_ours = spur_math.bf16_to_f32(bits)
    w_theirs = np.array([lib.w16(int(b)) for b in bits], dtype=np.float32)
    nan = np.isnan(w_theirs)
    assert np.array_equal(w_ours[~nan], w_theirs[~nan])  # exact widening for every finite/inf pattern
    assert np.isnan(w_ours[nan]).all()

