"""Exact-invariant battery: every SpearVM fast path checked against an
independent reference computed the slow, obvious way (float64 unless the path
is f32). Each test stores its measured max error in ERR; nothing prints.
"""
import numpy as np

import spur_math as sm
from spur_math.kv8 import attn_int8, quantize
from spur_math.linear_attn import linear_attn
from spur_math.transformer import MiniGPT

ERR = {}


def _check(name, err, tol):
    ERR[name] = float(err)
    assert err < tol, (name, float(err), tol)


def test_mla_absorption_equals_explicit_latent_cache():
    """absorb() folds Dk/Dv into Wq/Wk/Wv/Wo: the absorbed decode must
    reproduce the explicit latent-cache decode exactly (f64, rank < dh)."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 9, (2, 6))
    m = MiniGPT(vocab=9, ctx=6, d=8, heads=2, hidden=12, seed=3, dtype=np.float64, kv_rank=2)

    def decode(model):
        kv = {"pos": 0, "k": None, "v": None}
        return np.stack([model._forward(idx[:, t:t + 1], kv=kv)[0]
                         for t in range(idx.shape[1])], 1)

    latent = decode(m)
    m.absorb()
    _check("mla_absorb", np.abs(decode(m) - latent).max(), 1e-10)


def test_cross_entropy_equals_float64_mean_neg_log_p():
    """loss_and_grads' CE must equal the mean -log p recomputed in float64
    from predict_logits (no gradients, no logits involved)."""
    rng = np.random.default_rng(1)
    idx, y = rng.integers(0, 7, (2, 5)), rng.integers(0, 7, (2, 5))
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=2, hidden=12, seed=2, dtype=np.float64)
    loss = m.loss_and_grads(idx, y)[0]
    logits = m.predict_logits(idx).astype(np.float64)
    z = logits - logits.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    ref = -lp.reshape(-1, m.vocab)[np.arange(y.size), y.ravel()].mean()
    _check("cross_entropy", abs(loss - ref), 1e-12)


def test_linear_attention_scan_matches_sequential_recurrence():
    """The O(N) prefix-scan operator vs the definition: one causal step at a
    time in float64 (prefix state S, key sum z, cosine-normalized score)."""
    rng = np.random.default_rng(2)
    q, k, v = (rng.standard_normal((2, 7, 2, 3)) for _ in range(3))
    fast = linear_attn(q, k, v)

    def norm(x):
        return x / (np.sqrt((x * x).sum(-1, keepdims=True)) + 1e-12)

    qn, kn = norm(q), norm(k)
    S = np.zeros((2, 2, 3, 3))
    z = np.zeros((2, 2, 3))
    ref = np.empty_like(v)
    for t in range(7):
        S += kn[:, t, :, :, None] * v[:, t, :, None, :]
        z += kn[:, t]
        ref[:, t] = np.einsum("bhce,bhc->bhe", S, qn[:, t]) / (
            (qn[:, t] * z).sum(-1, keepdims=True) + 1e-6)
    _check("linear_attn_scan", np.abs(fast - ref).max(), 1e-12)


def test_rope_attention_matches_explicit_rotation_matrix():
    """pos='rope': the model's pairwise rotation of q and k must equal an
    explicit block-diagonal rotation matrix R_t before the plain dot product
    (single head, f64)."""
    rng = np.random.default_rng(3)
    m = MiniGPT(vocab=7, ctx=5, d=4, heads=1, hidden=6, seed=1, dtype=np.float64, pos="rope")
    idx = rng.integers(0, 7, (1, 5))
    c = m._forward(idx)[1]["layers"][0]
    p, T, dh = m.params, idx.shape[1], m.dh
    x1 = c["x1"].reshape(-1, m.d)
    q = sm.matmul_nt(x1, p["Wq.0"]).reshape(T, dh)        # pre-rotation
    k = sm.matmul_nt(x1, p["Wk.0"]).reshape(T, dh)

    R = np.array([np.eye(dh) for _ in range(T)])
    for t in range(T):
        for i, a in enumerate(t * m.rope_inv):
            co, si = np.cos(a), np.sin(a)
            R[t, 2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[co, -si], [si, co]]
    qr, kr = np.einsum("tij,tj->ti", R, q), np.einsum("tij,tj->ti", R, k)

    s = qr @ kr.T * m.scale
    s[np.triu(np.ones((T, T), bool), 1)] = -np.inf
    e = np.exp(s - s.max(-1, keepdims=True))
    e /= e.sum(-1, keepdims=True)
    _check("rope", np.abs(c["concat"][0, :, 0] - e @ c["v"][0, :, 0]).max(),
           1e-12)


def test_int8_kv_bound_and_certified_argmax():
    """Exact per-entry score error stays under score_bound; certified argmaxes agree."""
    rng = np.random.default_rng(4)
    B, T, T_all, H, Hkv, dh = 2, 4, 16, 2, 1, 16
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32)
    v = rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32)
    scale = 1.0 / np.sqrt(dh)
    k8, v8 = quantize(k), quantize(v)
    res = attn_int8(q, k8, v8, scale, t_past=T_all - T)

    group = H // Hkv
    kh = k[:, :, np.arange(H) // group]                   # GQA repeat view
    exact = np.einsum("bthd,bshd->bhts", q, kh) * scale
    vis = np.arange(T_all)[None, :] <= np.arange(T)[:, None] + (T_all - T)
    err = np.abs(exact - res["scores_hat"])
    ub = res["ub"]
    assert (err[..., vis] <= ub[..., vis] + 1e-6).all()   # exact bound
    ERR["int8_kv_bound_ratio"] = float(
        (err[..., vis] / (ub[..., vis] + 1e-12)).max())
    exact_arg = np.where(vis, exact, -np.inf).argmax(-1)
    cert = res["certified"]
    assert cert.mean() > 0.5                              # non-vacuous
    assert (res["argmax"][cert] == exact_arg[cert]).all()


def test_fused_attention_kernel_matches_masked_reference():
    """The f32 C kernel (causal + window + truncated cache, GQA) vs a numpy
    reference masking absolute positions by hand."""
    rng = np.random.default_rng(5)
    B, T, T_all, H, Hkv, dh = 1, 4, 7, 2, 1, 8
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32)
    v = rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32)
    scale, t_past, start, window = 1.0 / np.sqrt(dh), 3, 2, 3
    out, _ = sm.attn_kernel(q, k, v, scale, t_past=t_past, start=start, window=window)

    rows = np.arange(T)[:, None] + t_past
    cols = np.arange(T_all)[None, :] + start
    mask = (cols > rows) | (cols <= rows - window)
    ref = np.zeros_like(out, np.float64)
    group = H // Hkv
    for b in range(B):
        for h in range(H):
            kh, vh = k[b, :, h // group], v[b, :, h // group]
            s = q[b, :, h].astype(np.float64) @ kh.astype(np.float64).T * scale
            s[mask] = -np.inf
            e = np.exp(s - s.max(-1, keepdims=True))
            e /= e.sum(-1, keepdims=True)
            ref[b, :, h] = e @ vh.astype(np.float64)
    _check("attn_kernel_f32", np.abs(out - ref).max(), 1e-5)
