"""XL pilot: xeno-lang's attention_f32, compiled to C99 by xlc and run here.

src/xl/attention.xl is the kernel (verbatim from xeno-lang's bench, MIT);
src/xl/attention_xl.c is its generated C99 (`python xlc.py attention.xl -o
attention_xl.c`). This test compiles the generated C with gcc, loads it, and
checks it against a numpy reference and SpearVM's own fused C attention
(spur_attn_f32), then times both. Skipped without gcc.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import time

import numpy as np
import pytest

from spur_math import attn_kernel

_HERE = os.path.dirname(os.path.abspath(__file__))
_XL_DIR = os.path.join(os.path.dirname(_HERE), "src", "xl")
_HEADS, _SEQ, _DH = 4, 128, 64
_SCALE = 0.125


def _reference(q, k, v):
    """Causal softmax attention in float64, the mathematical definition."""
    s = np.einsum("hjd,hkd->hjk", q.astype(np.float64),
                  k.astype(np.float64)) * _SCALE
    s = np.where(np.triu(np.ones((_SEQ, _SEQ), bool), 1), -np.inf, s)
    s -= s.max(axis=2, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=2, keepdims=True)
    return (p @ v.astype(np.float64)).astype(np.float32)


@pytest.fixture(scope="module")
def xl_attention(tmp_path_factory):
    if shutil.which("gcc") is None:
        pytest.skip("gcc is required to compile the XL-generated C")
    d = tmp_path_factory.mktemp("xl")
    ext = "dll" if platform.system() == "Windows" else "so"
    lib = d / f"xl_attention.{ext}"
    subprocess.check_call(
        ["gcc", "-O3", "-mavx2", "-mfma", "-shared", "-I", _XL_DIR,
         "-o", str(lib), os.path.join(_XL_DIR, "attention_xl.c"), "-lm"])
    dll = ctypes.CDLL(str(lib))
    fn = dll.xl_attention_f32
    vp = ctypes.POINTER(ctypes.c_float)
    fn.argtypes = [vp, vp, vp, vp]
    fn.restype = None

    def run(q, k, v):
        out = np.empty((_HEADS, _SEQ, _DH), np.float32)
        q, k, v = (np.ascontiguousarray(x, np.float32) for x in (q, k, v))
        fn(out.ctypes.data_as(vp), q.ctypes.data_as(vp),
           k.ctypes.data_as(vp), v.ctypes.data_as(vp))
        return out
    return run


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal((_HEADS, _SEQ, _DH)).astype(np.float32)
                 for _ in range(3))


def test_xl_attention_matches_the_reference(xl_attention):
    q, k, v = _inputs()
    got = xl_attention(q, k, v)
    ref = _reference(q, k, v)
    np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-5)   # exp_fast


def test_xl_attention_matches_spear_attention(xl_attention):
    q, k, v = _inputs(1)
    got = xl_attention(q, k, v)
    # XL is (H,S,D); our kernel is (B,T,H,dh)
    qt, kt, vt = (x.transpose(1, 0, 2)[None] for x in (q, k, v))
    ours, _ = attn_kernel(qt, kt, vt, scale=_SCALE)
    ours = ours[0].transpose(1, 0, 2)        # (T,H,dh) -> XL's (H,T,dh)
    np.testing.assert_allclose(got, ours, rtol=1e-3, atol=1e-5)
    # both are causal: a perturbed future key must not change any output row
    k2 = k.copy()
    k2[:, 64:] += 5.0
    np.testing.assert_array_equal(xl_attention(q, k2, v)[:, :64],
                                  xl_attention(q, k, v)[:, :64])


def _median_ns(fn, reps=15):
    ts = []
    for _ in range(reps):
        t = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t)
    return float(np.median(ts))


def test_xl_vs_spear_timing(xl_attention):
    q, k, v = _inputs(2)
    qt, kt, vt = (x.transpose(1, 0, 2)[None] for x in (q, k, v))
    t_xl = _median_ns(lambda: xl_attention(q, k, v))
    t_sp = _median_ns(lambda: attn_kernel(qt, kt, vt, scale=_SCALE))
    print(f"\nattention 4x128x64: XL {t_xl / 1e6:.3f} ms  "
          f"SpearVM {t_sp / 1e6:.3f} ms  (XL/SpearVM {t_xl / t_sp:.2f}x)")
