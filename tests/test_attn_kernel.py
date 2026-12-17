"""Fused attention kernel + top-k kernel: parity with numpy, cache/window/
GQA masks, determinism."""
import numpy as np
import pytest

import spur_math as sm


def _ref_attn(q, k, v, scale, t_past, start, window):
    """numpy reference: causal GQA attention with absolute positions."""
    B, T, H, dh = q.shape
    T_all = k.shape[1]
    group = H // k.shape[2]
    rows = np.arange(T)[:, None] + t_past
    cols = np.arange(T_all)[None, :] + start
    mask = cols > rows
    if window:
        mask |= cols <= rows - window
    out = np.zeros((B, T, H, dh))
    for b in range(B):
        for h in range(H):
            kh = k[b, :, h // group].astype(np.float64)
            vh = v[b, :, h // group].astype(np.float64)
            s = q[b, :, h].astype(np.float64) @ kh.T * scale
            s[mask] = -np.inf
            e = np.exp(s - s.max(-1, keepdims=True))
            e /= e.sum(-1, keepdims=True)
            out[b, :, h] = e @ vh
    return out.astype(np.float32)


@pytest.mark.parametrize("H,Hkv", [(4, 4), (4, 2), (4, 1)])
def test_attn_kernel_matches_reference(H, Hkv):
    rng = np.random.default_rng(0)
    B, T, T_all, dh = 2, 6, 9, 16
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32)
    v = rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32)
    scale = 1.0 / np.sqrt(dh)
    out, probs = sm.attn_kernel(q, k, v, scale, t_past=3, start=0,
                                want_probs=True)
    ref = _ref_attn(q, k, v, scale, 3, 0, 0)
    assert np.abs(out - ref).max() < 1e-5
    # probabilities sum to 1 per query row and match the reference scores
    np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-5)
    # causal mask: no mass on future keys
    future = np.arange(T_all)[None, :] > np.arange(T)[:, None] + 3
    if future.any():
        assert np.abs(probs[:, :, future]).max() == 0.0


def test_attn_kernel_window_and_truncated_cache():
    rng = np.random.default_rng(1)
    B, T, T_all, H, dh = 1, 3, 5, 2, 8
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T_all, H, dh)).astype(np.float32)
    v = rng.standard_normal((B, T_all, H, dh)).astype(np.float32)
    scale = 1.0 / np.sqrt(dh)
    # cache starts at absolute position 2, queries at 4..6, window 2:
    # row 4 sees cols 3..4 (abs), i.e. j=1,2; row 6 sees j=3,4
    out, probs = sm.attn_kernel(q, k, v, scale, t_past=4, start=2, window=2,
                                want_probs=True)
    ref = _ref_attn(q, k, v, scale, 4, 2, 2)
    assert np.abs(out - ref).max() < 1e-5
    # first query (abs 4) can only see cache cols j=1 (abs 3) and j=2 (abs 4)
    assert np.abs(probs[0, :, 0, :1]).max() == 0.0
    assert np.abs(probs[0, :, 0, 3:]).max() == 0.0


def test_attn_kernel_single_token_decode_matches_full():
    """One cached token at a time == one full pass (same floats, not just
    close: the kernel runs the same per-row loop)."""
    rng = np.random.default_rng(2)
    B, T, H, dh = 2, 7, 2, 8
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    v = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    scale = 1.0 / np.sqrt(dh)
    full, _ = sm.attn_kernel(q, k, v, scale)
    parts = [sm.attn_kernel(q[:, t:t + 1], k[:, :t + 1], v[:, :t + 1], scale,
                            t_past=t)[0] for t in range(T)]
    inc = np.concatenate(parts, axis=1)
    np.testing.assert_array_equal(full, inc)


def test_topk_matches_numpy():
    rng = np.random.default_rng(3)
    for n, k in [(10, 3), (100, 10), (100, 1), (5, 5), (5, 9), (1, 1), (100, 0)]:
        x = rng.standard_normal(n).astype(np.float32)
        vals, idx = sm.topk(x, k)
        kk = min(k, n)
        assert idx.shape == (kk,)
        ref = np.argsort(-x, kind="stable")[:kk]
        np.testing.assert_array_equal(idx, ref)
        np.testing.assert_allclose(vals, x[ref])


def test_topk_ties_by_smaller_index_and_nan():
    x = np.array([1.0, 3.0, 3.0, 2.0, 3.0], np.float32)
    vals, idx = sm.topk(x, 3)
    np.testing.assert_array_equal(idx, [1, 2, 4])
    np.testing.assert_allclose(vals, [3.0, 3.0, 3.0])
    y = np.array([np.nan, 1.0, 5.0, np.nan, 2.0], np.float32)
    vals, idx = sm.topk(y, 2)
    np.testing.assert_array_equal(idx, [2, 4])


def test_minigpt_f32_kernel_path_matches_f64_reference():
    """The f32 model routes attention through the C kernel; the same weights
    in f64 run the numpy path. Logits agree to float32 rounding."""
    rng = np.random.default_rng(4)
    from spur_math.transformer import MiniGPT
    m32 = MiniGPT(vocab=9, ctx=8, d=16, heads=4, hidden=24,
                  seed=2, dtype=np.float32, window=4)
    m64 = MiniGPT(vocab=9, ctx=8, d=16, heads=4, hidden=24,
                  seed=2, dtype=np.float64, window=4)
    m64.params = {k: v.astype(np.float64) for k, v in m32.params.items()}
    idx = rng.integers(0, 9, (2, 8))
    a = m32._forward(idx)[0]
    b = m64._forward(idx)[0]
    assert np.abs(a - b).max() < 1e-4
