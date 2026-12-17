"""int8 KV cache: quantization bound, score bound >= measured error, certified
argmax with zero disagreements, output bound, memory ratio."""
import numpy as np

from spur_math.kv8 import attn_int8, block_ub, dequantize, quantize, score_bound


def test_quantize_error_within_half_scale():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 8, 2, 16)).astype(np.float32) * 3
    codes, scales = quantize(x)
    assert codes.dtype == np.int8 and scales.shape == (4, 8, 2, 1)
    err = np.abs(x - dequantize(codes, scales))
    assert (err <= 0.5 * scales + 1e-6).all()
    # all-zero rows stay zero
    z = np.zeros((1, 2, 1, 4), np.float32)
    c0, s0 = quantize(z)
    assert (c0 == 0).all() and np.isfinite(s0).all()


def test_score_bound_dominates_measured_error():
    rng = np.random.default_rng(1)
    q = rng.standard_normal((2, 5, 4, 16)).astype(np.float32)
    k = rng.standard_normal((2, 9, 2, 16)).astype(np.float32)
    kc, ks = quantize(k)
    scale = 1.0 / np.sqrt(16)
    ub = score_bound(q, ks, scale)
    kh = dequantize(kc, ks)
    group = 2
    worst = 0.0
    for b in range(2):
        for h in range(4):
            true = (q[b, :, h] @ k[b, :, h // group].T) * scale
            hat = (q[b, :, h] @ kh[b, :, h // group].T) * scale
            err = np.abs(true - hat)
            assert (err <= ub[b, h] + 1e-6).all()
            worst = max(worst, float((err / (ub[b, h] + 1e-12)).max()))
    assert worst < 1.0 + 1e-5


def test_certified_argmax_never_disagrees():
    rng = np.random.default_rng(2)
    B, T, T_all, H, dh = 2, 6, 32, 4, 16
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T_all, H, dh)).astype(np.float32)
    v = rng.standard_normal((B, T_all, H, dh)).astype(np.float32)
    k8, v8 = quantize(k), quantize(v)
    scale = 1.0 / np.sqrt(dh)
    res = attn_int8(q, k8, v8, scale, t_past=T_all - T)
    # exact fp32 argmax per row
    group = 1
    rows = np.arange(T)[:, None] + (T_all - T)
    cols = np.arange(T_all)[None, :]
    mask = cols > rows
    exact = np.empty((B, H, T), int)
    for b in range(B):
        for h in range(H):
            s = q[b, :, h] @ k[b, :, h // group].T * scale
            s[mask] = -np.inf
            exact[b, h] = np.argmax(s, axis=-1)
    cert = res["certified"]
    assert cert.mean() > 0.5, f"certified fraction {cert.mean():.2f}"
    assert (res["argmax"][cert] == exact[cert]).all()


def test_output_bound_dominates_measured_error():
    rng = np.random.default_rng(3)
    B, T, T_all, H, dh = 1, 5, 12, 2, 8
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T_all, H, dh)).astype(np.float32)
    v = rng.standard_normal((B, T_all, H, dh)).astype(np.float32)
    k8, v8 = quantize(k), quantize(v)
    scale = 1.0 / np.sqrt(dh)
    res = attn_int8(q, k8, v8, scale, t_past=T_all - T)
    # exact fp32 attention over the same causal mask
    rows = np.arange(T)[:, None] + (T_all - T)
    mask = np.arange(T_all)[None, :] > rows
    exact = np.zeros_like(res["out"])
    for b in range(B):
        for h in range(H):
            s = q[b, :, h] @ k[b, :, h].T * scale
            s[mask] = -np.inf
            p = np.exp(s - s.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            exact[b, :, h] = p @ v[b, :, h]
    err = np.abs(exact - res["out"])
    assert (err <= res["out_bound"] + 1e-6).all()


def test_memory_ratio():
    """int8 codes are 4x smaller than float32 before the one f32 scale per
    row: ~3.2x at dh=8 and ~3.6x at dh=32."""
    x = np.zeros((1, 64, 4, 32), np.float32)
    codes, scales = quantize(x)
    assert x.nbytes / (codes.nbytes + scales.nbytes) > 3.5


def test_block_ub_dominates_the_exact_max():
    """Every pruning bound is an upper bound, for every row and block."""
    rng = np.random.default_rng(7)
    for N, dh in [(16, 8), (64, 16), (256, 32)]:
        K = rng.standard_normal((N, dh))
        q = rng.standard_normal((5, dh))
        exact = (q @ K.T).max(-1)
        for mode in ("l1", "ball", "ellipsoid"):
            ub = block_ub(q, K, mode)
            assert (ub >= exact - 1e-9).all(), (mode, N, dh)


def test_ellipsoid_is_tighter_on_anisotropic_blocks():
    """A block spread along one direction: the ellipsoid bound is much
    tighter than the L1 worst case."""
    rng = np.random.default_rng(8)
    N, dh = 64, 16
    K = rng.standard_normal((N, 1)) @ rng.standard_normal((1, dh)) * 3.0
    q = rng.standard_normal((4, dh))
    exact = (q @ K.T).max(-1)
    e = (block_ub(q, K, "ellipsoid") - exact).mean()
    l1 = (block_ub(q, K, "l1") - exact).mean()
    assert e < 0.8 * l1      # measured ~1.6x tighter on this block
    with np.testing.assert_raises(ValueError):
        block_ub(q, K, "nope")
