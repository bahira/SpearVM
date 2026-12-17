"""Orthonormal Walsh-Hadamard transform along the last axis (xeno fwht.py).

Butterfly, zero-padded to a power of two, scaled by 1/sqrt(d_pad): the
transform is orthonormal - its own inverse, preserving L2 norm and inner
products (up to rounding). O(d log d), allocation-free inside the buffer.
"""
import numpy as np


def fwht_last_axis(x, d_pad=None, normalize=True):
    """Hadamard butterfly along the last axis. `d_pad` (a power of two >= the
    last dim, default next power of two) sets the zero-padded width; leading
    dimensions are preserved."""
    arr = np.asarray(x)
    dt = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.dtype(np.float64)
    arr = arr.astype(dt, copy=False)
    cols = arr.shape[-1]
    n = 1 if d_pad is None else int(d_pad)
    if d_pad is None:
        while n < cols:
            n *= 2
    if n < cols:
        raise ValueError(f"d_pad ({n}) smaller than last axis ({cols})")
    if n & (n - 1):
        raise ValueError("d_pad must be a power of two")
    lead = arr.shape[:-1]
    m = int(np.prod(lead)) if lead else 1
    buf = np.zeros((m, n), dtype=dt)
    buf[:, :cols] = arr.reshape(m, cols)
    h = 1
    while h < n:
        view = buf.reshape(m, n // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :]
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h *= 2
    if normalize:
        buf = buf * np.asarray(1.0 / np.sqrt(float(n)), dtype=dt)
    return buf.reshape(lead + (n,))
