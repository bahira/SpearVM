"""ctypes wrapper and fitting helpers for SpearVM SPUR-KAN vs TEX-KAN baseline."""
from __future__ import annotations

import ctypes
import math
import os
from typing import Optional

import numpy as np


def _load_kernels_lib() -> ctypes.CDLL:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(os.path.dirname(__file__), "libspur_kernels.so"),
        os.path.join(os.path.dirname(__file__), "spur_kernels.dll"),
        os.path.join(root, "bin", "libspur_kernels.so"),
        os.path.join(root, "bin", "spur_kernels.dll"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            lib = ctypes.CDLL(p)
            fp = ctypes.POINTER(ctypes.c_float)
            lib.spur_kan_lut_f32.argtypes = [
                fp, fp, ctypes.c_int, ctypes.c_float, ctypes.c_float, fp, ctypes.c_longlong
            ]
            lib.spur_kan_lut_f32.restype = None
            lib.spur_kan_cubic_f32.argtypes = [
                fp, fp, fp, fp, fp, ctypes.c_int, ctypes.c_float, ctypes.c_float, fp, ctypes.c_longlong
            ]
            lib.spur_kan_cubic_f32.restype = None
            lib.spur_kan_tex3d_ref_f32.argtypes = [
                fp, fp, fp, fp, ctypes.c_int, fp, ctypes.c_longlong
            ]
            lib.spur_kan_tex3d_ref_f32.restype = None
            return lib
    raise FileNotFoundError("Could not find compiled libspur_kernels.so / spur_kernels.dll")


_LIB: Optional[ctypes.CDLL] = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_kernels_lib()
    return _LIB


def kan_lut_f32(x: np.ndarray, lut: np.ndarray, x_lo: float, x_hi: float) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float32)
    la = np.ascontiguousarray(lut, dtype=np.float32)
    out = np.empty_like(xa)
    _lib().spur_kan_lut_f32(
        xa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        la.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(la.size),
        float(x_lo),
        float(x_hi),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(xa.size),
    )
    return out


def kan_cubic_f32(
    x: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    x_lo: float,
    x_hi: float,
) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float32)
    cs = [np.ascontiguousarray(c, dtype=np.float32) for c in (c0, c1, c2, c3)]
    out = np.empty_like(xa)
    fp = ctypes.POINTER(ctypes.c_float)
    _lib().spur_kan_cubic_f32(
        xa.ctypes.data_as(fp),
        cs[0].ctypes.data_as(fp),
        cs[1].ctypes.data_as(fp),
        cs[2].ctypes.data_as(fp),
        cs[3].ctypes.data_as(fp),
        int(cs[0].size),
        float(x_lo),
        float(x_hi),
        out.ctypes.data_as(fp),
        int(xa.size),
    )
    return out


def kan_tex3d_ref_f32(
    qx: np.ndarray, qy: np.ndarray, qz: np.ndarray, vol: np.ndarray
) -> np.ndarray:
    xa = np.ascontiguousarray(qx, dtype=np.float32)
    ya = np.ascontiguousarray(qy, dtype=np.float32)
    za = np.ascontiguousarray(qz, dtype=np.float32)
    va = np.ascontiguousarray(vol, dtype=np.float32)
    dim = int(va.shape[0])
    out = np.empty_like(xa)
    fp = ctypes.POINTER(ctypes.c_float)
    _lib().spur_kan_tex3d_ref_f32(
        xa.ctypes.data_as(fp),
        ya.ctypes.data_as(fp),
        za.ctypes.data_as(fp),
        va.ctypes.data_as(fp),
        dim,
        out.ctypes.data_as(fp),
        int(xa.size),
    )
    return out


def fit_cubic_hermite_1d(fn, x_lo: float, x_hi: float, n_seg: int):
    """Build piecewise cubic Hermite coefficients in local t in [0, 1]."""
    xs = np.linspace(x_lo, x_hi, n_seg + 1, dtype=np.float64)
    h = xs[1] - xs[0]
    y = np.asarray(fn(xs), dtype=np.float64)
    eps = 1e-6 * h
    dy = (np.asarray(fn(xs + eps), dtype=np.float64) - np.asarray(fn(xs - eps), dtype=np.float64)) / (2.0 * eps)
    y0, y1 = y[:-1], y[1:]
    m0, m1 = dy[:-1] * h, dy[1:] * h
    c0 = y0
    c1 = m0
    c2 = -3.0 * y0 + 3.0 * y1 - 2.0 * m0 - m1
    c3 = 2.0 * y0 - 2.0 * y1 + m0 + m1
    return tuple(a.astype(np.float32) for a in (c0, c1, c2, c3))


def psnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    diff = np.asarray(ref, dtype=np.float64) - np.asarray(approx, dtype=np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    peak = float(np.max(np.abs(ref))) or 1.0
    return 20.0 * math.log10(peak / math.sqrt(mse))
