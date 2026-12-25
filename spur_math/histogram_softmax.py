"""J-10 / XENO-HISTOGRAM-SOFTMAX: exact residual-quantized retrieval & softmax.

Stores N vectors as a coarse bucket id ``b_enc`` (int32) plus an 8-bit residual
code ``c_enc`` (uint8) over a shared codebook ``F`` (K <= 256 entries). For any
query ``q``, entry score is ``<q, C[b]> + <q, F[c]>`` so ``F @ q`` needs only
K <= 256 dots per query.

- Stage O1: exact per-bucket max over occupied codes ``mask[b, c]``.
- Stage O2: for every surviving bucket (``beta * m_b >= beta * m_best - delta_cut``),
  a K-bin histogram collapses the softmax sum into ``<= K`` terms
  ``hist2d[b, c] * exp(beta * (s_b + f_c - m_best))`` instead of N ``exp()`` calls.
"""
from __future__ import annotations

import numpy as np


class ResidualQuantIndex:
    """1-byte residual IVF lattice with exact occupancy mask and histogram softmax."""

    def __init__(
        self,
        centroids: np.ndarray,
        codebook: np.ndarray,
        b_enc: np.ndarray,
        c_enc: np.ndarray,
    ) -> None:
        C = np.asarray(centroids, dtype=np.float64)
        F = np.asarray(codebook, dtype=np.float64)
        be = np.asarray(b_enc, dtype=np.int32).ravel()
        ce = np.asarray(c_enc, dtype=np.uint8).ravel()
        if C.ndim != 2 or F.ndim != 2 or C.shape[1] != F.shape[1]:
            raise ValueError("centroids and codebook must be 2D with matching D")
        if F.shape[0] == 0 or F.shape[0] > 256:
            raise ValueError("residual codebook must have 1..256 entries")
        if C.shape[0] == 0:
            raise ValueError("centroids must be non-empty")
        if be.shape != ce.shape or be.size == 0:
            raise ValueError("b_enc and c_enc must be non-empty and match in length")
        if int(be.min()) < 0 or int(be.max()) >= C.shape[0]:
            raise ValueError("b_enc contains out-of-range bucket id")
        if int(ce.max()) >= F.shape[0]:
            raise ValueError("c_enc contains out-of-range residual code")

        self.C = np.ascontiguousarray(C)
        self.F = np.ascontiguousarray(F)
        self.b_enc = np.ascontiguousarray(be)
        self.c_enc = np.ascontiguousarray(ce)
        self.B, self.D = self.C.shape
        self.K = self.F.shape[0]
        self.N = int(self.b_enc.size)

        self.hist2d = np.bincount(
            self.b_enc.astype(np.int64) * self.K + self.c_enc.astype(np.int64),
            minlength=self.B * self.K,
        ).reshape(self.B, self.K)
        self.mask = self.hist2d > 0

    @classmethod
    def from_codes(
        cls,
        centroids: np.ndarray,
        codebook: np.ndarray,
        b_enc: np.ndarray,
        c_enc: np.ndarray,
    ) -> "ResidualQuantIndex":
        return cls(centroids, codebook, b_enc, c_enc)

    @classmethod
    def encode(
        cls,
        X: np.ndarray,
        centroids: np.ndarray,
        codebook: np.ndarray,
        chunk_size: int = 50000,
    ) -> "ResidualQuantIndex":
        X_arr = np.asarray(X, dtype=np.float64)
        C = np.asarray(centroids, dtype=np.float64)
        F = np.asarray(codebook, dtype=np.float64)
        if X_arr.ndim != 2 or C.ndim != 2 or F.ndim != 2:
            raise ValueError("X, centroids, and codebook must be 2D")
        if X_arr.shape[1] != C.shape[1] or C.shape[1] != F.shape[1]:
            raise ValueError("X, centroids, and codebook must share dimension D")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")

        n = X_arr.shape[0]
        cn = np.sum(C * C, axis=1)
        fn = np.sum(F * F, axis=1)
        b_enc = np.empty(n, dtype=np.int32)
        c_enc = np.empty(n, dtype=np.uint8)

        for i in range(0, n, chunk_size):
            xb = X_arr[i : i + chunk_size]
            x2 = np.sum(xb * xb, axis=1, keepdims=True)
            d2_c = x2 - 2.0 * (xb @ C.T) + cn[None, :]
            bi = np.argmin(d2_c, axis=1).astype(np.int32)
            b_enc[i : i + chunk_size] = bi
            rb = xb - C[bi]
            r2 = np.sum(rb * rb, axis=1, keepdims=True)
            d2_f = r2 - 2.0 * (rb @ F.T) + fn[None, :]
            c_enc[i : i + chunk_size] = np.argmin(d2_f, axis=1).astype(np.uint8)

        return cls(C, F, b_enc, c_enc)

    def query_thermo(
        self,
        q: np.ndarray,
        beta: float = 1.0,
        delta_cut: float = 28.0,
    ) -> dict:
        """Exact O1 argmax + O2 histogram softmax over the quantized lattice."""
        if beta <= 0.0 or not np.isfinite(beta):
            raise ValueError("beta must be finite and > 0")
        qv = np.asarray(q, dtype=np.float64).ravel()
        if qv.shape != (self.D,):
            raise ValueError(f"query must have shape ({self.D},), got {qv.shape}")

        s = self.C @ qv
        f = self.F @ qv

        # Stage O1: exact per-bucket max over occupied codes
        masked = np.where(self.mask, f[None, :], -np.inf)
        best_code_per_b = np.argmax(masked, axis=1)
        m_b = s + masked[np.arange(self.B), best_code_per_b]
        best_bucket = int(np.argmax(m_b))
        best_code = int(best_code_per_b[best_bucket])
        m_best = float(m_b[best_bucket])

        if np.isinf(delta_cut) and delta_cut > 0:
            survivors = np.flatnonzero(np.isfinite(m_b))
        else:
            thr = float(beta) * m_best - float(delta_cut)
            survivors = np.flatnonzero((float(beta) * m_b) >= thr)

        # Stage O2: histogram softmax (<= K terms per surviving bucket)
        h = self.hist2d[survivors]
        ds = float(beta) * ((s[survivors, None] + f[None, :]) - m_best)
        active = h > 0
        # Shift already puts max(ds) == 0.0 for occupied pairs; zero inactive entries
        # to avoid exp(-inf) or underflow warnings on unoccupied bins.
        exp_terms = np.zeros_like(ds, dtype=np.float64)
        exp_terms[active] = h[active] * np.exp(ds[active])
        z_shift = float(exp_terms.sum())
        lnZ = float(beta) * m_best + float(np.log(z_shift))

        return {
            "max_score": m_best,
            "lnZ": lnZ,
            "best_bucket": best_bucket,
            "best_code": best_code,
            "survivors": int(survivors.size),
            "exp_evals": int(active.sum()),
            "brute_exp_evals": self.N,
        }
