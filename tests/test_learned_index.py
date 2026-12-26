"""Cross-check spur_math.learned_index against the vendored C99 headers.

Compiles include/usecases/spear_learned_index.h and
include/usecases/spear_certified_filter.h into a tiny shared library
(gcc -std=c99 -shared -fPIC) and compares every ported function via ctypes
on random inputs: keys sorted and unsorted, duplicates, extreme magnitudes,
n = 0 and n = 1. Integer results must match exactly; float results are
compared bit-for-bit on the polynomial branch and the max ulp diff is
reported for the expf branch. Skipped cleanly when no C compiler is found.
"""
import ctypes
import os
import platform
import shutil
import subprocess

import numpy as np
import pytest

from spur_math import learned_index as li

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLUDE = os.path.join(ROOT, "include")

# glibc/msvcrt expf vs numpy's exp differ by a few ulp at most; measured max
# on this repo's test grid is 2 ulp (the polynomial branch is bit-exact).
RBF_EXP_ULP_TOL = 4

WRAPPER_C = r"""
#include <stddef.h>
#include <stdint.h>
#include "usecases/spear_learned_index.h"
#include "usecases/spear_certified_filter.h"

size_t w_predict(float q, float kmin, float kmax, size_t n)
{ return spear_learned_predict_pos_f32(q, kmin, kmax, n); }

size_t w_err(const float *keys, size_t n)
{ return spear_learned_compute_err_f32(keys, n); }

size_t w_lb(const float *keys, size_t n, float q, size_t exact_err)
{ return spear_learned_lower_bound_f32(keys, n, q, exact_err); }

float w_bound(float x)
{ return spear_rbf_upper_bound_f32(x); }

void w_topk(const float *x, size_t n, float threshold,
            uint8_t *keep_mask, size_t *pruned_out)
{ spear_topk_fast_reject_f32(x, n, threshold, keep_mask, pruned_out); }
"""

_FP = ctypes.POINTER(ctypes.c_float)
_U8P = ctypes.POINTER(ctypes.c_uint8)
_SZP = ctypes.POINTER(ctypes.c_size_t)


@pytest.fixture(scope="module")
def clib(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler to build the reference library")
    d = tmp_path_factory.mktemp("learned_index")
    src = d / "wrapper.c"
    src.write_text(WRAPPER_C, encoding="ascii")
    ext = "dll" if platform.system() == "Windows" else "so"
    lib = d / f"learned_index.{ext}"
    subprocess.check_call([cc, "-std=c99", "-O2", "-ffp-contract=off",
                          "-shared", "-fPIC", f"-I{INCLUDE}", str(src),
                          "-lm", "-o", str(lib)])
    dll = ctypes.CDLL(str(lib))
    dll.w_predict.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float,
                             ctypes.c_size_t]
    dll.w_predict.restype = ctypes.c_size_t
    dll.w_err.argtypes = [_FP, ctypes.c_size_t]
    dll.w_err.restype = ctypes.c_size_t
    dll.w_lb.argtypes = [_FP, ctypes.c_size_t, ctypes.c_float, ctypes.c_size_t]
    dll.w_lb.restype = ctypes.c_size_t
    dll.w_bound.argtypes = [ctypes.c_float]
    dll.w_bound.restype = ctypes.c_float
    dll.w_topk.argtypes = [_FP, ctypes.c_size_t, ctypes.c_float, _U8P, _SZP]
    dll.w_topk.restype = None
    return dll


def _ptr(a):
    return np.ascontiguousarray(a, dtype=np.float32).ctypes.data_as(_FP)


def _ulp(a, b):
    """Distance in float32 bit patterns (both must be non-NaN)."""
    return abs(int(np.float32(a).view(np.int32)) - int(np.float32(b).view(np.int32)))


def _make_datasets():
    rng = np.random.default_rng(1234)
    n = 257
    tiny = np.array([1e-30, 2e-30, 3e-30, 5e-30, 9e-30], np.float32)
    near1 = np.sort(np.array([1.0, np.nextafter(1.0, 2.0),
                              np.nextafter(np.nextafter(1.0, 2.0), 2.0),
                              1.5], np.float32))
    ext = np.sort(np.array([-1e38, -1e30, -1.0, -1e-30, -0.0, 0.0,
                           1e-45, 1e-30, 1.0, 1e30, 1e38], np.float32))
    # span of +-FLT_MAX overflows to inf: only predict is compared here, and
    # only for q where the C code does not hit lrintf(NaN) (unspecified).
    flt_max = np.array([-3.4028235e38, -1.0, 0.0, 1.0, 3.4028235e38], np.float32)
    return {
        "n0": np.zeros(0, np.float32),
        "n1": np.array([7.5], np.float32),
        "sorted_random": np.sort(rng.uniform(-100, 100, n).astype(np.float32)),
        "unsorted_random": rng.uniform(-100, 100, n).astype(np.float32),
        "duplicates_sorted": np.sort(rng.integers(-5, 6, n).astype(np.float32)),
        "all_equal": np.full(129, np.float32(3.5)),
        "tiny_span": tiny,
        "near_1_ulp_span": near1,
        "extremes_1e38": ext,
        "flt_max_span": flt_max,
    }


DATASETS = _make_datasets()
# flt_max_span makes q - kmin overflow for positive q, so it is predict-only
FULL_SAFE = [k for k in DATASETS if k != "flt_max_span"]
SORTED = {"n1", "sorted_random", "duplicates_sorted", "all_equal",
          "tiny_span", "near_1_ulp_span", "extremes_1e38"}


def _queries(keys, rng):
    if keys.size == 0:
        return [np.float32(0.0)]
    qs = [keys[i] for i in range(0, keys.size, max(1, keys.size // 16))]
    with np.errstate(over="ignore"):
        qs += [keys[0], keys[-1],
               np.nextafter(keys[0], np.float32(-np.inf)),
               np.nextafter(keys[-1], np.float32(np.inf))]
    lo, hi = float(keys.min()), float(keys.max())
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        qs += list(rng.uniform(lo, hi, 24).astype(np.float32))
    qs += [np.float32(v) for v in (0.0, -0.0, 0.5, -0.5, 1e-45, -1e-45)]
    return qs


def _hits_lrintf_nan(q, keys):
    """True when predict would compute NaN, where C lrintf(NaN) is unspecified."""
    q = np.float32(q)
    if keys.size <= 1 or q <= keys[0] or q >= keys[-1]:
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        inv = np.float32(1.0) / np.fmax(np.float32(1e-12),
                                       np.float32(keys[-1] - keys[0]))
        return not np.isfinite(np.float32(np.float32(q - keys[0]) * inv))


def test_predict_pos_exact(clib):
    rng = np.random.default_rng(7)
    compared = skipped = 0
    for name, keys in DATASETS.items():
        for q in _queries(keys, rng):
            if _hits_lrintf_nan(q, keys):
                skipped += 1
                continue
            c = int(clib.w_predict(float(q), float(keys[0]) if keys.size else 0.0,
                                   float(keys[-1]) if keys.size else 0.0, keys.size))
            p = li.learned_predict_pos(q, keys[0] if keys.size else 0.0,
                                       keys[-1] if keys.size else 0.0, keys.size)
            assert c == p, f"{name}: q={q!r} n={keys.size} C={c} py={p}"
            compared += 1
    print(f"predict: compared={compared} skipped={skipped} mismatches=0")
    assert compared > 300
    assert skipped > 0  # flt_max_span really exercises the unspecified case


def test_compute_err_exact(clib):
    for name in FULL_SAFE:
        keys = DATASETS[name]
        c = int(clib.w_err(_ptr(keys), keys.size))
        p = li.learned_compute_err(keys)
        assert c == p, f"{name}: C={c} py={p}"
    print(f"compute_err: datasets={len(FULL_SAFE)} mismatches=0")


def test_lower_bound_exact(clib):
    rng = np.random.default_rng(11)
    compared = 0
    for name in FULL_SAFE:
        keys = DATASETS[name]
        n = keys.size
        for q in _queries(keys, rng):
            for err in (0, 1, 3, n, n + 1):
                c = int(clib.w_lb(_ptr(keys), n, float(q), err))
                p = li.learned_lower_bound(keys, q, err)
                assert c == p, f"{name}: q={q!r} err={err} C={c} py={p}"
                if name in SORTED:
                    # C lower_bound must agree with a plain left search
                    assert c == int(np.searchsorted(keys, np.float32(q),
                                                    side="left")), \
                        f"{name}: q={q!r} C={c} searchsorted"
                compared += 1
    print(f"lower_bound: compared={compared} mismatches=0")


def test_rbf_upper_bound(clib):
    rng = np.random.default_rng(3)
    xs = np.concatenate([
        np.linspace(-5, 5, 1001).astype(np.float32),
        rng.uniform(-8, 8, 2000).astype(np.float32),
        np.array([-3.0, 3.0, np.nextafter(np.float32(-3), np.float32(-4)),
                  np.nextafter(np.float32(3), np.float32(4)), -0.0, 0.0,
                  1e-45, -1e-45, 1e38, -1e38, 3.4e38, -3.4e38], np.float32),
    ])
    inside = (xs >= -3) & (xs <= 3)
    max_ulp_out = 0
    max_abs_out = 0.0
    for x in xs:
        c = clib.w_bound(float(x))
        p = li.rbf_upper_bound(x)
        if x >= -3 and x <= 3:
            assert int(np.float32(c).view(np.int32)) == int(np.float32(p).view(np.int32)), \
                f"x={x!r}: C={c!r} py={p!r} not bit-identical on [-3, 3]"
        else:
            max_ulp_out = max(max_ulp_out, _ulp(c, p))
            max_abs_out = max(max_abs_out, abs(float(c) - float(p)))
    assert max_ulp_out <= RBF_EXP_ULP_TOL, \
        f"expf branch: max ulp diff {max_ulp_out} > {RBF_EXP_ULP_TOL} (abs {max_abs_out:g})"
    print(f"rbf: n={xs.size} inside={int(inside.sum())} max_ulp_outside={max_ulp_out} "
          f"max_abs_outside={max_abs_out:g}")


def test_topk_fast_reject(clib):
    rng = np.random.default_rng(5)
    x = np.concatenate([
        rng.uniform(-5, 5, 512).astype(np.float32),
        np.array([0.0, -0.0, 3.0, -3.0, 1e38, -1e38, 3.4e38, -3.4e38,
                  1e-45, -1e-45], np.float32),
    ])
    n = x.size
    bounds = np.array([clib.w_bound(float(v)) for v in x], np.float32)
    thresholds = [float(t) for t in np.quantile(bounds, [0.05, 0.25, 0.5, 0.75, 0.95])]
    thresholds += [0.0, 1.0, 2.0]
    flips = 0
    for t in thresholds:
        mask = (ctypes.c_uint8 * n)()
        pruned = ctypes.c_size_t(12345)
        clib.w_topk(_ptr(x), n, t, mask, ctypes.byref(pruned))
        c_mask = np.frombuffer(mask, dtype=np.uint8)
        p_mask, p_pruned = li.topk_fast_reject(x, t)
        mism = np.nonzero(c_mask != p_mask)[0]
        flips += int(mism.size)
        for i in mism:
            # a mask flip is only excusable where expf and numpy exp round
            # differently, i.e. the bound sits within a few ulp of threshold
            assert abs(float(bounds[i]) - t) <= RBF_EXP_ULP_TOL * np.spacing(
                np.float32(max(abs(float(bounds[i])), abs(t)))), \
                f"threshold={t}: unexplained mask mismatch at i={i} " \
                f"x={x[i]!r} bound={bounds[i]!r} C={c_mask[i]} py={p_mask[i]}"
        assert int(pruned.value) == int(n - c_mask.sum()) == p_pruned, \
            f"threshold={t}: pruned C={pruned.value} C-mask={n - c_mask.sum()} py={p_pruned}"
        # pruned_out == NULL is allowed by the C API
        clib.w_topk(_ptr(x), n, t, mask, None)
        assert np.array_equal(np.frombuffer(mask, dtype=np.uint8), c_mask)
    print(f"topk: n={n} thresholds={len(thresholds)} mask_flips={flips} "
          f"pruned_mismatches=0")
