"""The Python port of the KV draft policy must match the C header it came from.

Compiles ``include/usecases/spear_kv_draft_policy.h`` (vendored byte-identically
from superspear) into a tiny shared library with gcc/cc/clang, then compares
``spur_math.kv_policy`` against the C functions through ctypes on a dense grid
of inputs, including the guarded edge cases (near-zero entropy, non-finite
values, subnormals, exp saturation at +/-50).

``draft_next_k`` is pure float32 arithmetic and must be bit-exact.
``kv_evict_score_2col`` goes through ``expf`` (libm), so its max ULP diff is
measured and asserted to stay within a small bound.
Skips cleanly when no C compiler is available.
"""
import ctypes
import os
import shutil
import subprocess

import numpy as np
import pytest

from spur_math.kv_policy import draft_next_k, kv_evict_score_2col

ROOT = __file__.rsplit(os.sep + "tests" + os.sep, 1)[0]
INCLUDE = os.path.join(ROOT, "include", "usecases")
HEADER = os.path.join(INCLUDE, "spear_kv_draft_policy.h")

C_SOURCE = r"""
#include "spear_kv_draft_policy.h"

float ref_draft_next_k(float accept_ema, float entropy)
{
    return spear_draft_next_k(accept_ema, entropy);
}

void ref_kv_evict_score_2col(const float *attn, const float *recency,
                             float *score, size_t n)
{
    spear_kv_evict_score_2col(attn, recency, score, n);
}
"""


def _cc():
    for name in ("gcc", "cc", "clang"):
        p = shutil.which(name)
        if p:
            return p
    return None


@pytest.fixture(scope="module")
def clib(tmp_path_factory):
    if not os.path.exists(HEADER):
        pytest.skip("kv draft policy header not vendored")
    cc = _cc()
    if not cc:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("kv_policy")
    src = d / "kv_policy_ref.c"
    src.write_text(C_SOURCE, encoding="ascii")
    lib_path = d / ("kv_policy_ref.dll" if os.name == "nt" else "kv_policy_ref.so")
    cmd = [cc, "-std=c99", "-shared", "-fPIC", "-O2", f"-I{INCLUDE}",
           str(src), "-o", str(lib_path)]
    if os.name != "nt":
        cmd.append("-lm")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"C reference failed to build: {r.stderr}")
    lib = ctypes.CDLL(str(lib_path))
    lib.ref_draft_next_k.restype = ctypes.c_float
    lib.ref_draft_next_k.argtypes = [ctypes.c_float, ctypes.c_float]
    lib.ref_kv_evict_score_2col.restype = None
    lib.ref_kv_evict_score_2col.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
    ]
    return lib


def _c_evict(lib, attn, recency):
    n = len(attn)
    a = (ctypes.c_float * n)(*attn.tolist())
    r = (ctypes.c_float * n)(*recency.tolist())
    out = (ctypes.c_float * n)()
    lib.ref_kv_evict_score_2col(a, r, out, n)
    return np.array(out[:], dtype=np.float32)


def _special_floats():
    return [0.0, -0.0, 1e-45, -1e-45, 1e-38, -1e-38, 1e-8, -1e-8, 1e-5, -1e-5,
            9.9e-5, -9.9e-5, 1e-4, -1e-4, 1.0001e-4, 2e-4, -2e-4,
            np.inf, -np.inf, np.nan]


def _draft_grid():
    entropy = np.concatenate([
        _special_floats(),
        np.logspace(-1, 2, 17), -np.logspace(-1, 2, 17),
        np.linspace(-4, 4, 33),
    ]).astype(np.float32)
    accept = np.concatenate([
        [0.5, 0.9, 0.99, 1.0, -1.0, 2.0, 1e4, -1e4, np.inf, -np.inf, np.nan],
        np.linspace(-2, 2, 17),
    ]).astype(np.float32)
    return entropy, accept


def _ulp_diff(got, ref):
    """Return (same_mask, ulp_gap, n_structural).

    same_mask: bit-identical or both NaN.
    ulp_gap: integer ULP distance for finite same-sign pairs, 0 elsewhere.
    n_structural: pairs that differ beyond ULP (NaN vs number, inf vs finite...).
    """
    got = np.asarray(got, dtype=np.float32)
    ref = np.asarray(ref, dtype=np.float32)
    gb, rb = got.view(np.uint32), ref.view(np.uint32)
    both_nan = np.isnan(got) & np.isnan(ref)
    same = (gb == rb) | both_nan
    finite = np.isfinite(got) & np.isfinite(ref)
    same_sign = np.signbit(got) == np.signbit(ref)
    gap = np.zeros(gb.shape, dtype=np.int64)
    gap[finite] = np.abs(gb[finite].astype(np.int64) - rb[finite].astype(np.int64))
    structural = ~same & ~(finite & same_sign)
    return same, gap, int(structural.sum())


def test_draft_next_k_matches_c(clib):
    entropy, accept = _draft_grid()
    got = np.array([draft_next_k(a, e) for e in entropy for a in accept],
                   dtype=np.float32)
    ref = np.array([clib.ref_draft_next_k(float(a), float(e))
                    for e in entropy for a in accept], dtype=np.float32)
    same, gap, structural = _ulp_diff(got, ref)
    assert structural == 0
    assert int((~same).sum()) == 0, (
        f"{(~same).sum()} / {len(got)} differ from C, max {int(gap.max())} ULP")
    assert np.all((got >= 1.0) & (got <= 16.0))


def test_evict_score_matches_c(clib):
    rng = np.random.default_rng(0)
    recency = np.concatenate([
        _special_floats(),
        [2500.0, -2500.0, 1e8, -1e8],
        np.linspace(-60, 60, 41),
        rng.uniform(-50, 50, 64),
    ]).astype(np.float32)
    attn = np.concatenate([
        _special_floats(),
        [1e38, -1e38],
        np.linspace(-8, 8, 41),
        rng.uniform(-10, 10, 64),
    ]).astype(np.float32)
    a = np.repeat(attn, len(recency))
    r = np.tile(recency, len(attn))
    got = kv_evict_score_2col(a, r)
    ref = _c_evict(clib, a, r)
    same, gap, structural = _ulp_diff(got, ref)
    assert structural == 0
    max_ulp = int(gap.max())
    assert max_ulp <= 1, f"{int((~same).sum())} / {len(got)} differ, max {max_ulp} ULP"


def test_empty_and_broadcast():
    assert kv_evict_score_2col([], []).shape == (0,)
    out = kv_evict_score_2col([1.0, 2.0], 0.0)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.array([1.0, 2.0], dtype=np.float32))


def test_policy_edges():
    # non-finite raw -> exactly 1.0; near-zero entropy saturates at 16.
    assert draft_next_k(np.nan, 1.0) == 1.0
    assert draft_next_k(1.0, np.nan) == 1.0
    assert draft_next_k(1.0, np.inf) == 1.0
    assert draft_next_k(0.0, 0.0) == 1.0
    assert draft_next_k(0.0, 1e-5) == 16.0
    assert draft_next_k(0.0, 0.1) == 10.0
