"""Exact-match tests for spur_math.codec4 against the C99 header.

The vendored header ``include/usecases/spear_codec_4bit.h`` is compiled into a
tiny shared library with one exported wrapper per function, loaded through
ctypes, and compared with the Python port:

- float outputs must match BIT FOR BIT (compared as uint32 views, so -0.0 vs
  +0.0 and any last-ulp difference fail; on failure the max abs diff is shown),
- int32 residuals must match exactly.

The library is built with ``gcc -std=c99 -shared -fPIC`` (no FMA contraction in
strict C99 mode, no -ffast-math), so the C side is plain IEEE float32.
"""
import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from spur_math import codec4

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ROOT / "include"

WRAPPER = r"""
#include <stddef.h>
#include <stdint.h>
#include "usecases/spear_codec_4bit.h"

void c_dequant4(const uint8_t *packed, float *out, size_t n, float scale)
{
    spear_dequant4_laplacian_stream(packed, out, n, scale);
}

void c_dpcm8_encode(const float *in, int32_t *q_res, float *seed_out,
                    size_t n, float delta)
{
    spear_dpcm8_encode(in, q_res, seed_out, n, delta);
}

void c_dpcm8_decode(const int32_t *q_res, const float *seed_in, float *out,
                    size_t n, float delta)
{
    spear_dpcm8_decode(q_res, seed_in, out, n, delta);
}
"""


def _cc():
    for name in ("gcc", "cc", "clang"):
        p = shutil.which(name)
        if p:
            return p
    return None


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    cc = _cc()
    if not cc:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("codec4")
    src = d / "wrapper.c"
    src.write_text(WRAPPER, encoding="ascii")
    so = d / ("codec4.dll" if os.name == "nt" else "codec4.so")
    cmd = [cc, "-std=c99", "-shared", "-fPIC", "-O2", f"-I{INCLUDE}",
           str(src), "-lm", "-o", str(so)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"compilation failed:\n{r.stderr}"
    c = ctypes.CDLL(str(so))
    u8p = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    c.c_dequant4.argtypes = [u8p, f32p, ctypes.c_size_t, ctypes.c_float]
    c.c_dequant4.restype = None
    c.c_dpcm8_encode.argtypes = [f32p, i32p, f32p, ctypes.c_size_t,
                                ctypes.c_float]
    c.c_dpcm8_encode.restype = None
    c.c_dpcm8_decode.argtypes = [i32p, f32p, f32p, ctypes.c_size_t,
                                ctypes.c_float]
    c.c_dpcm8_decode.restype = None
    return c


def assert_f32_exact(got, want, what):
    got = np.ascontiguousarray(got, dtype=np.float32).ravel()
    want = np.ascontiguousarray(want, dtype=np.float32).ravel()
    assert got.size == want.size, f"{what}: size {got.size} != {want.size}"
    bad = got.view(np.uint32) != want.view(np.uint32)
    if bad.any():
        diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
        i = int(np.argmax(diff))
        raise AssertionError(
            f"{what}: {int(bad.sum())}/{got.size} mismatched values, "
            f"max |diff| = {diff.max():.3e} at index {i}: "
            f"C={want[i]!r} (0x{want.view(np.uint32)[i]:08x}) vs "
            f"py={got[i]!r} (0x{got.view(np.uint32)[i]:08x})")


def assert_i32_exact(got, want, what):
    got = np.ascontiguousarray(got, dtype=np.int32).ravel()
    want = np.ascontiguousarray(want, dtype=np.int32).ravel()
    assert got.size == want.size, f"{what}: size {got.size} != {want.size}"
    bad = got != want
    if bad.any():
        i = int(np.argmax(np.abs(got.astype(np.int64) - want)))
        raise AssertionError(
            f"{what}: {int(bad.sum())}/{got.size} mismatched, max |diff| = "
            f"{int(np.max(np.abs(got.astype(np.int64) - want)))} at index {i}: "
            f"C={want[i]} vs py={got[i]}")


def c_dequant(lib, packed, n, scale):
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    out = np.full(n, np.nan, dtype=np.float32)
    lib.c_dequant4(packed, out, n, float(np.float32(scale)))
    return out


def c_dpcm8_encode(lib, x, delta):
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = x.size
    q = np.full(n, -12345, dtype=np.int32)
    seed = np.full(n, np.nan, dtype=np.float32)
    lib.c_dpcm8_encode(x, q, seed, n, float(np.float32(delta)))
    return q, seed


def c_dpcm8_decode(lib, q_res, seed_in, delta):
    q_res = np.ascontiguousarray(q_res, dtype=np.int32)
    seed_in = np.ascontiguousarray(seed_in, dtype=np.float32)
    n = seed_in.size
    out = np.full(n, np.nan, dtype=np.float32)
    lib.c_dpcm8_decode(q_res, seed_in, out, n, float(np.float32(delta)))
    return out


# ---------------------------------------------------------------- dequantizer

SIZES = [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 33, 64, 100, 257]
SCALES = [1.0, 0.5, -2.0, 0.008498, 123.456, 1e-20, 1e20, 0.0]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("scale", SCALES)
def test_dequant4_matches_c(lib, n, scale):
    rng = np.random.default_rng(1000 + n)
    packed = rng.integers(0, 256, size=(n + 1) // 2, dtype=np.uint8)
    want = c_dequant(lib, packed, n, scale)
    got = codec4.dequant4_laplacian_stream(packed, n, scale)
    assert_f32_exact(got, want, f"dequant4 n={n} scale={scale!r}")


def test_dequant4_all_nibbles_and_odd_tail(lib):
    # 256 bytes -> every low/high nibble value; odd n exercises the tail read.
    packed = np.arange(256, dtype=np.uint8)
    for n in (512, 511, 1, 3):
        for scale in (1.0, -3.5, 1e-30, 1e30):
            want = c_dequant(lib, packed, n, scale)
            got = codec4.dequant4_laplacian_stream(packed, n, scale)
            assert_f32_exact(got, want, f"dequant4 all-nibbles n={n} scale={scale}")


# ---------------------------------------------------------------------- DPCM

DELTAS = [0.008498, 1.0, 0.25, 2.0, 1e-3, 123.456]


def _signals(n, rng):
    return {
        "zeros": np.zeros(n, np.float32),
        "ones": np.ones(n, np.float32),
        "ramp": np.linspace(-10, 10, n, dtype=np.float32),
        "alt": (np.arange(n) % 2 * 2 - 1).astype(np.float32),
        "huge": (rng.standard_normal(n) * 1e5).astype(np.float32),
        "tiny": (rng.standard_normal(n) * 1e-8).astype(np.float32),
        "subnormal": (rng.standard_normal(n) * 1e-40).astype(np.float32),
        "noise": rng.standard_normal(n).astype(np.float32),
        "uniform": rng.uniform(-1, 1, n).astype(np.float32),
    }


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("delta", DELTAS)
def test_dpcm8_encode_matches_c(lib, n, delta):
    rng = np.random.default_rng(2000 + n)
    for name, x in _signals(n, rng).items():
        want_q, want_seed = c_dpcm8_encode(lib, x, delta)
        got_q, got_seed = codec4.dpcm8_encode(x, delta)
        assert_i32_exact(got_q, want_q, f"encode q n={n} delta={delta} {name}")
        # seed_out is only defined for the first min(n, 3) samples.
        k = min(n, 3)
        assert_f32_exact(got_seed[:k], want_seed[:k],
                         f"encode seed n={n} delta={delta} {name}")


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("delta", DELTAS)
def test_dpcm8_decode_matches_c(lib, n, delta):
    rng = np.random.default_rng(3000 + n)
    # random residuals + seeds, and the residuals/seeds actually produced by
    # the encoder (a realistic closed-loop case).
    q_cases = [rng.integers(-10**6, 10**6, size=n, dtype=np.int32)]
    seed_cases = [rng.uniform(-100, 100, n).astype(np.float32)]
    for name, x in _signals(n, rng).items():
        q, seed = codec4.dpcm8_encode(x, delta)
        q_cases.append(q)
        seed_cases.append(seed)
    for j, (q, seed) in enumerate(zip(q_cases, seed_cases)):
        want = c_dpcm8_decode(lib, q, seed, delta)
        got = codec4.dpcm8_decode(q, seed, delta)
        assert_f32_exact(got, want,
                         f"decode n={n} delta={delta} case={j}")


def test_dpcm8_seed_contract():
    # n <= 3: everything is a seed, no residual. n > 3: first 3 samples raw.
    for n in (0, 1, 2, 3, 4, 8):
        x = np.linspace(-1, 1, n, dtype=np.float32)
        q, seed = codec4.dpcm8_encode(x, 0.008498)
        k = min(n, 3)
        assert np.array_equal(seed[:k], x[:k])
        assert np.all(q[:k] == 0)
        if n <= 3:
            assert np.array_equal(seed, x)
            assert np.all(q == 0)


def test_dpcm8_encode_lrint_tie(lib):
    # With zero warm-up, pred at i=3 is exactly 0.000007f. With delta = 0.5,
    # pick in[3] so that (in[3] - pred) / delta is an exact .5 tie: lrintf must
    # round half to even, like np.rint. The tie is asserted, not assumed.
    pred = np.float32("0.000007")
    delta = np.float32(0.5)
    inv = np.float32(1.0) / delta
    x3 = np.float32(pred + np.float32(0.25))
    for _ in range(16):  # walk ulps until the scaled residual is exactly 0.5
        if np.float32(x3 - pred) * inv == np.float32(0.5):
            break
        x3 = np.nextafter(x3, np.float32(np.inf))
    residual = np.float32(x3 - pred) * inv
    assert residual == np.float32(0.5), f"no exact tie found, got {residual!r}"
    x = np.array([0, 0, 0, x3], dtype=np.float32)
    want_q, _ = c_dpcm8_encode(lib, x, delta)
    got_q, _ = codec4.dpcm8_encode(x, float(delta))
    assert_i32_exact(got_q, want_q, "encode tie case")
    assert got_q[3] % 2 == 0, f"tie must round to even, got {got_q[3]}"
