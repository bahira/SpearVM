"""Exact closed-form geometry, spectral, and alignment primitives (J-38 & P8).

Pure NumPy (zero extra dependencies):
- ``e8_roots`` / ``project_e8``: 240-root E8 4-design & Conway-Sloane decoder
- ``eigvalsh_3x3_cardano``: exact sorted eigenvalues for symmetric 3x3 matrices
- ``wasserstein1_1d``: exact 1D Wasserstein-1 distance for any sample sizes
- ``procrustes_align`` / ``adjoint_query``: orthogonal Procrustes (R, scale)
  and zero-rebuild adjoint query transform ``scale * (q_src @ R.T)``
- ``strip_boilerplate_mean_pool``: P8 boilerplate-dilution guard
"""
from __future__ import annotations

import itertools

import numpy as np


def e8_roots() -> np.ndarray:
    """Return the 240 roots of E8 (norm^2 = 2), satisfying R.T @ R = 60 I_8."""
    roots = []
    for i, j in itertools.combinations(range(8), 2):
        for si, sj in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
            r = np.zeros(8, dtype=np.float64)
            r[i], r[j] = si, sj
            roots.append(r)
    for signs in itertools.product((0.5, -0.5), repeat=8):
        if sum(v < 0.0 for v in signs) % 2 == 0:
            roots.append(np.array(signs, dtype=np.float64))
    return np.stack(roots, axis=0)


def _project_d8(x: np.ndarray) -> np.ndarray:
    """Project (..., 8) array onto the even-sum integer lattice D8."""
    y = np.round(x)
    odd = (np.sum(y, axis=-1).astype(np.int64) & 1) != 0
    if np.any(odd):
        d = x[odd] - y[odd]
        idx = np.argmax(np.abs(d), axis=-1)
        rows = np.arange(d.shape[0])
        step = np.where(d[rows, idx] > 0.0, 1.0, -1.0)
        y_odd = y[odd].copy()
        y_odd[rows, idx] += step
        y[odd] = y_odd
    return y


def project_e8(x: np.ndarray) -> np.ndarray:
    """Conway-Sloane fast exact nearest lattice point in E8 = D8 U (D8 + 1/2)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != 8:
        raise ValueError(f"project_e8 expects last dimension 8, got {arr.shape}")
    single = arr.ndim == 1
    pts = arr[None, :] if single else arr
    z0 = _project_d8(pts)
    z1 = _project_d8(pts - 0.5) + 0.5
    d0 = np.sum((pts - z0) ** 2, axis=-1, keepdims=True)
    d1 = np.sum((pts - z1) ** 2, axis=-1, keepdims=True)
    out = np.where(d0 <= d1, z0, z1)
    return out[0] if single else out


def eigvalsh_3x3_cardano(A: np.ndarray) -> np.ndarray:
    """Exact sorted eigenvalues of symmetric (3, 3) or (..., 3, 3) matrices."""
    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"expected shape (..., 3, 3), got {arr.shape}")
    single = arr.ndim == 2
    M = arr[None, ...] if single else arr
    M = 0.5 * (M + np.swapaxes(M, -1, -2))

    q = (M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]) / 3.0
    B = M.copy()
    B[..., 0, 0] -= q
    B[..., 1, 1] -= q
    B[..., 2, 2] -= q

    p2 = np.sum(B * B, axis=(-2, -1)) / 6.0
    p = np.sqrt(np.maximum(p2, 0.0))
    detB = (
        B[..., 0, 0] * (B[..., 1, 1] * B[..., 2, 2] - B[..., 1, 2] * B[..., 2, 1])
        - B[..., 0, 1] * (B[..., 1, 0] * B[..., 2, 2] - B[..., 1, 2] * B[..., 2, 0])
        + B[..., 0, 2] * (B[..., 1, 0] * B[..., 2, 1] - B[..., 1, 1] * B[..., 2, 0])
    )
    safe_denom = np.where(p > 0.0, 2.0 * (p ** 3), 1.0)
    cos3phi = np.where(p > 0.0, np.clip(detB / safe_denom, -1.0, 1.0), 1.0)
    phi = np.arccos(cos3phi) / 3.0

    l1 = q + 2.0 * p * np.cos(phi)
    l3 = q + 2.0 * p * np.cos(phi + (2.0 * np.pi / 3.0))
    l2 = 3.0 * q - l1 - l3
    out = np.sort(np.stack([l1, l2, l3], axis=-1), axis=-1)
    return out[0] if single else out


def wasserstein1_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Exact 1D Wasserstein-1 distance between empirical measures x and y."""
    xa = np.sort(np.asarray(x, dtype=np.float64).ravel())
    ya = np.sort(np.asarray(y, dtype=np.float64).ravel())
    if xa.size == 0 or ya.size == 0:
        raise ValueError("x and y must be non-empty")
    all_pts = np.sort(np.concatenate([xa, ya]))
    deltas = np.diff(all_pts)
    if deltas.size == 0:
        return 0.0
    mids = all_pts[:-1]
    fx = np.searchsorted(xa, mids, side="right") / float(xa.size)
    fy = np.searchsorted(ya, mids, side="right") / float(ya.size)
    return float(np.sum(np.abs(fx - fy) * deltas))


def procrustes_align(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Solve min_{R in O(D), s > 0} ||s * A @ R - B||_F via SVD.

    Returns ``(R, scale, orth_err)`` where ``orth_err = ||R.T @ R - I||_F``.
    """
    Aa = np.asarray(A, dtype=np.float64)
    Ba = np.asarray(B, dtype=np.float64)
    if Aa.ndim != 2 or Ba.ndim != 2 or Aa.shape != Ba.shape:
        raise ValueError("A and B must be 2D arrays with identical shape")
    norm_a2 = float(np.sum(Aa * Aa))
    if norm_a2 <= 1e-30:
        raise ValueError("A must have non-zero Frobenius norm")
    M = Aa.T @ Ba
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    scale = float(np.sum(R * M) / norm_a2)
    orth_err = float(np.linalg.norm(R.T @ R - np.eye(R.shape[0]), ord="fro"))
    return R, scale, orth_err


def adjoint_query(q_src: np.ndarray, R: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Zero-rebuild adjoint cross-model query transform: ``scale * (q_src @ R.T)``."""
    return float(scale) * (np.asarray(q_src, dtype=np.float64) @ np.asarray(R, dtype=np.float64).T)


def strip_boilerplate_mean_pool(
    hidden_seq: np.ndarray,
    boilerplate_suffix_len: int = 0,
) -> np.ndarray:
    """Mean-pool semantic tokens after dropping a fixed trailing template suffix."""
    seq = np.asarray(hidden_seq, dtype=np.float64)
    if seq.ndim != 2 or seq.shape[0] == 0:
        raise ValueError("hidden_seq must be a non-empty 2D array (seq_len, dim)")
    if boilerplate_suffix_len < 0:
        raise ValueError("boilerplate_suffix_len must be >= 0")
    end = seq.shape[0] - int(boilerplate_suffix_len)
    if end <= 0:
        raise ValueError("boilerplate_suffix_len removes all tokens")
    return seq[:end].mean(axis=0)
