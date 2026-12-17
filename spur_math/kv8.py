"""int8 KV cache with an exact score bound (xeno's `ub_t` idea).

Each key/value row is quantized to int8 with a per-(batch, position, head)
scale s = max|x| / 127. Round-to-nearest gives |x - x_hat| <= s/2 per
element, so for any query q the attention-score error is bounded exactly:

    |q . k - q . k_hat| <= (s_k / 2) * ||q||_1

(the attention scale folded in). The bound certifies the argmax over keys:
the fp32 argmax is the int8 argmax whenever the best int8 score minus its own
bound still beats every other score plus its bound. Values carry the same
per-element bound, and the attention output is a convex combination of them,
so |O - O_hat| <= max_j s_vj / 2 per channel.

Codes are 1 byte against 4 for float32; with the one f32 scale per row the
cache is ~3.2x smaller at dh=8 and ~3.6x at dh=32. This is the memory path,
not a speed claim: the reference here is numpy.
"""
import numpy as np


def quantize(x, axis=-1):
    """x (..., d) -> (int8 codes, float32 scales (..., 1)). Zero rows get
    scale 1 so the codes stay 0."""
    s = (np.abs(x).max(axis=axis, keepdims=True) / 127.0).astype(np.float32)
    s = np.where(s == 0, np.float32(1.0), s)
    codes = np.clip(np.round(x / s), -127, 127).astype(np.int8)
    return codes, s


def dequantize(codes, scales):
    return codes.astype(np.float32) * scales


def score_bound(q, k_scales, attn_scale=1.0):
    """Exact per-query bound on |score - score_hat|.

    q (B, T, H, dh); k_scales (B, T_all, Hkv, 1) with Hkv a divisor of H ->
    ub (B, H, T, T_all), ub[b,h,t,j] = attn_scale * s_k[b,j,h//g] / 2 * ||q||_1.
    """
    B, T, H, _ = q.shape
    T_all, Hkv = k_scales.shape[1], k_scales.shape[2]
    group = H // Hkv
    l1 = np.abs(q).sum(-1).transpose(0, 2, 1)[:, :, :, None]      # (B,H,T,1)
    s = k_scales[..., 0].transpose(0, 2, 1)                        # (B,Hkv,T_all)
    s = np.repeat(s, group, axis=1)[:, :, None, :]                 # (B,H,1,T_all)
    return (0.5 * attn_scale) * l1 * s


def attn_int8(q, k8, v8, scale=None, t_past=0, start=0, window=None):
    """Attention over an int8 cache, with the exact argmax certificate.

    q (B, T, H, dh) float; k8/v8 = (codes, scales) from quantize(), shapes
    (B, T_all, Hkv, dh). Returns a dict: scores_hat (B,H,T,T_all), ub (same),
    argmax (B,H,T), certified (B,H,T) bool, out (B,T,H,dh), out_bound
    (B,T,H,dh) - |out - out_exact| per element.
    """
    q = np.asarray(q, dtype=np.float32)
    kc, ks = k8
    vc, vs = v8
    B, T, H, dh = q.shape
    T_all = kc.shape[1]
    group = H // kc.shape[2]
    if scale is None:
        scale = 1.0 / np.sqrt(dh)
    kh = dequantize(kc, ks)                                        # (B,T_all,Hkv,dh)
    vh = dequantize(vc, vs)
    scores = np.empty((B, H, T, T_all), np.float32)
    rows = np.arange(T)[:, None] + t_past
    cols = np.arange(T_all)[None, :] + start
    future = cols > rows
    if window is not None:
        future |= cols <= rows - window
    for b in range(B):
        for h in range(H):
            s = q[b, :, h] @ kh[b, :, h // group].T
            s = s * np.float32(scale)
            s[future] = -np.inf
            scores[b, h] = s
    ub = score_bound(q, ks, scale)
    ub = np.where(future[None, None], np.inf, ub)
    top = np.argmax(scores, axis=-1)                               # (B,H,T)
    top_s = np.take_along_axis(scores, top[..., None], -1)[..., 0]
    top_ub = np.take_along_axis(ub, top[..., None], -1)[..., 0]
    other = scores.copy()
    np.put_along_axis(other, top[..., None], -np.inf, -1)
    other_ub = np.where(np.isfinite(other), ub, 0.0)   # masked: -inf + 0 = -inf
    np.put_along_axis(other_ub, top[..., None], -np.inf, -1)
    certified = (top_s - top_ub) > (other + other_ub).max(-1)
    p = np.exp(scores - np.nanmax(scores, axis=-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    out = np.empty((B, T, H, dh), np.float32)
    for b in range(B):
        for h in range(H):
            out[b, :, h] = p[b, h] @ vh[b, :, h // group]
    out_bound = np.broadcast_to(
        (0.5 * vs[..., 0].max(axis=1))[:, None, :, None], (B, T, H, dh))
    return dict(scores_hat=scores, ub=ub, argmax=top, certified=certified,
                out=out, out_bound=out_bound)

def block_ub(q, keys, mode="ellipsoid"):
    """Upper bound on max_t q.k_t over one block of keys (pruning bound).

    q (T, dh) float; keys (N, dh) float (a block, any dtype) -> ub (T,).
    Every mode is a valid upper bound (asserted exhaustively in the tests):
      'l1'        ||q||_1 * max_t ||k_t||_inf      (elementwise worst case)
      'ball'      q.c + ||q||_2 * max_t ||k_t - c||_2, c = mean(keys)
      'ellipsoid' q.c + ||(K - c) q^T||_2           (Cauchy-Schwarz over the
                  block; tighter than L1 when the offsets spread in many
                  directions, but it sums over the block, so a rank-1 block
                  pays up to a sqrt(N) RMS slack that 'ball' avoids). It
                  costs one (N, dh) x (dh, T) product, i.e. about the same
                  as the exact scores it replaces - measured in
                  examples/bench_attn.py, so pruning must save more than it
                  costs (bahira/experiments measured bounds that did not).
    """
    q = np.asarray(q, dtype=np.float64)
    K = np.asarray(keys, dtype=np.float64)
    c = K.mean(axis=0)
    qc = q @ c
    if mode == "l1":
        return np.abs(q).sum(-1) * np.abs(K).max()
    if mode == "ball":
        r = np.linalg.norm(K - c, axis=1).max()
        return qc + np.linalg.norm(q, axis=-1) * r
    if mode == "ellipsoid":
        D = K - c
        return qc + np.linalg.norm(q @ D.T, axis=-1)
    raise ValueError(f"unknown bound mode {mode!r}")
