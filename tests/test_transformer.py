"""MiniGPT: gradcheck f64, kernel parity with numpy, checkpoint round-trip,
f32 training/generation."""
import numpy as np
import pytest

import spur_math as sm
from spur_math.transformer import Adam, MiniGPT, train_step


def _fd_gradcheck(m, idx, y):
    rng = np.random.default_rng(0)
    _, g = m.loss_and_grads(idx, y)
    eps = 1e-6
    for name, P in m.params.items():
        flat, gflat = P.reshape(-1), g[name].reshape(-1)
        for i in rng.choice(flat.size, size=min(4, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps
            lp = m.loss_and_grads(idx, y)[0]
            flat[i] = old - eps
            lm = m.loss_and_grads(idx, y)[0]
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            # relative tolerance: the FD truncation error scales with |g|
            assert abs(num - gflat[i]) < 1e-6 * max(1.0, abs(gflat[i])), \
                (name, int(i), num, gflat[i])


@pytest.mark.parametrize("attn", ["softmax", "linear", "ls"])
def test_gradcheck_f64(attn):
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=5, d=6, heads=2, hidden=9, seed=1, dtype=np.float64,
                attn=attn)
    _fd_gradcheck(m, rng.integers(0, 7, (3, 5)), rng.integers(0, 7, (3, 5)))


def test_gradcheck_f64_windowed():
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=6, d=6, heads=2, hidden=9, seed=1, dtype=np.float64,
                window=3)
    _fd_gradcheck(m, rng.integers(0, 7, (2, 6)), rng.integers(0, 7, (2, 6)))


def test_gradcheck_f64_rope():
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=2, hidden=9, seed=1, dtype=np.float64,
                pos="rope")
    _fd_gradcheck(m, rng.integers(0, 7, (3, 5)), rng.integers(0, 7, (3, 5)))


def test_rope_sliding_cache_matches_full_recompute():
    """RoPE positions are rotations: the cache survives the ctx slide, stays
    bounded (at ctx, or at window) and matches a full forward on the sliding
    window - the limitation C1/C5 had with learned absolute embeddings."""
    rng = np.random.default_rng(4)
    seq = rng.integers(0, 9, 16)
    for window in (None, 4):
        m = MiniGPT(vocab=9, ctx=8, d=8, heads=2, hidden=12, seed=5,
                    dtype=np.float64, pos="rope", window=window)
        kv = {"pos": 0, "k": None, "v": None}
        m._forward(seq[None, :8], kv=kv)
        hist = seq[:8]
        for t in range(8, 16):
            logits = m._forward(seq[None, t:t + 1], kv=kv)[0][-1]
            hist = np.concatenate([hist[1:], seq[t:t + 1]])
            full = m._forward(hist[None])[0][-1]
            np.testing.assert_allclose(logits, full, atol=1e-10)
        assert kv["k"].shape[1] == (window or 8)    # the cache is bounded
        assert kv["pos"] == 16


def test_gradcheck_f64_mla_trained_bases():
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=2, hidden=9, seed=1, dtype=np.float64,
                kv_rank=2, train_bases=True)
    _fd_gradcheck(m, rng.integers(0, 7, (2, 5)), rng.integers(0, 7, (2, 5)))


def test_mla_fixed_bases_train_step():
    """Fixed bases (train_bases=False) must train without touching Dk/Dv."""
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=2, hidden=9, seed=1, kv_rank=2)
    Dk0 = m.Dk.copy()
    opt = Adam(m, lr=1e-2)
    X = rng.integers(0, 7, (2, 5))
    train_step(m, opt, X, X)
    assert np.array_equal(m.Dk, Dk0)
    assert "Dk" not in m.params


def test_mla_training_forward_matches_latent_inference():
    """With kv_rank the training forward runs the latent path: it must equal
    the incremental latent-cache decode (same weights, same rank)."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 9, (1, 6))
    m = MiniGPT(vocab=9, ctx=6, d=8, heads=2, hidden=12, seed=3,
                dtype=np.float64, kv_rank=2)
    full = m._forward(idx)[0]
    kv = {"pos": 0, "k": None, "v": None}
    inc = np.concatenate([m._forward(idx[:, t:t + 1], kv=kv)[0]
                          for t in range(6)], 0)
    np.testing.assert_allclose(full, inc, atol=1e-12)


def test_mla_absorbed_decode_matches_latent():
    """The absorbed weights (down-projected Wq/Wk/Wv, up-projected Wo) give
    the same logits as the explicit latent path, at full and half rank."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 9, (2, 8))
    for rank in (4, 2):
        m = MiniGPT(vocab=9, ctx=8, d=8, heads=2, hidden=12, seed=3,
                    dtype=np.float64, kv_rank=rank)

        def run(model):
            kv = {"pos": 0, "k": None, "v": None}
            return np.stack([model._forward(idx[:, t:t + 1], kv=kv)[0]
                             for t in range(8)], 1)

        plain = run(m)
        m.absorb()
        np.testing.assert_allclose(run(m), plain, atol=1e-12)


def test_window_one_attends_only_to_itself():
    rng = np.random.default_rng(1)
    m = MiniGPT(vocab=9, ctx=6, d=8, heads=2, hidden=12, seed=0,
                dtype=np.float64, window=1)
    k = rng.standard_normal((2, 6, 2, 4))
    v = rng.standard_normal((2, 6, 2, 4))
    q = rng.standard_normal((2, 6, 2, 4))
    out, probs = m._attn(q, k, v, window=1)
    # every position sees only itself: out == v, probs == identity
    np.testing.assert_allclose(out, v, atol=1e-12)
    np.testing.assert_allclose(probs, np.broadcast_to(np.eye(6), probs.shape),
                               atol=1e-12)


def test_windowed_kv_cache_matches_full_recompute():
    """The truncated cache tracks absolute positions: decoding one token at a
    time with a bounded cache equals a full forward, while the cache stays at
    `window` entries. (After the context window slides, cached keys carry
    stale absolute position embeddings and the cache is dropped - C1's
    limitation, fixed by RoPE, not here.)"""
    rng = np.random.default_rng(2)
    m = MiniGPT(vocab=9, ctx=8, d=8, heads=2, hidden=12, seed=3,
                dtype=np.float64, window=4)
    seq = rng.integers(0, 9, 8)
    kv = [{"pos": 0, "k": None, "v": None, "start": 0}]
    logits = m._forward(seq[None, :4], kv=kv)[0]
    for t in range(4, 8):
        logits = m._forward(seq[None, t:t + 1], kv=kv)[0]
        full = m._forward(seq[None, :t + 1])[0][-1]
        np.testing.assert_allclose(logits[-1], full, atol=1e-12)
    assert kv[0]["k"].shape[1] == 4                    # the cache is bounded
    assert kv[0]["start"] == 4


def test_kv_cache_matches_full_recompute():
    """Incremental decoding with the cache must reproduce the full forward."""
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=9, ctx=8, d=8, heads=2, hidden=12, seed=1, dtype=np.float64)
    idx = rng.integers(0, 9, (1, 8))
    full = m._forward(idx)[0]
    kv = {"pos": 0, "k": None, "v": None}
    inc = np.concatenate([m._forward(idx[:, t:t + 1], kv=kv)[0] for t in range(8)], 0)
    np.testing.assert_allclose(full, inc, atol=1e-12)
    assert kv["pos"] == 8


def test_kv_cache_matches_full_recompute_two_layers():
    """One cache per layer: the stack must also reproduce the full forward."""
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=9, ctx=6, d=8, heads=2, hidden=12, seed=2,
                dtype=np.float64, attn="ss")
    idx = rng.integers(0, 9, (1, 6))
    full = m._forward(idx)[0]
    kv = [{"pos": 0, "k": None, "v": None} for _ in range(2)]
    inc = np.concatenate([m._forward(idx[:, t:t + 1], kv=kv)[0] for t in range(6)], 0)
    np.testing.assert_allclose(full, inc, atol=1e-12)
    assert [c["pos"] for c in kv] == [6, 6]


def test_mla_latent_cache_exact_at_full_rank_and_lossy_below():
    """The latent cache (absorbed projections) is exact at kv_rank == dh with
    orthogonal bases; below it is a documented lossy compression."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 9, (2, 8))

    def run(m):
        kv = {"pos": 0, "k": None, "v": None}
        return np.stack([m._forward(idx[:, t:t + 1], kv=kv)[0] for t in range(8)], 1)

    base = MiniGPT(vocab=9, ctx=8, d=8, heads=2, hidden=12, seed=3,
                   dtype=np.float64)
    full = run(base)
    exact = MiniGPT(vocab=9, ctx=8, d=8, heads=2, hidden=12, seed=3,
                    dtype=np.float64, kv_rank=4)          # dh = 4
    exact.params = {k: v.copy() for k, v in base.params.items()}
    np.testing.assert_allclose(run(exact), full, atol=1e-12)

    lossy = MiniGPT(vocab=9, ctx=8, d=8, heads=2, hidden=12, seed=3,
                    dtype=np.float64, kv_rank=1)
    lossy.params = {k: v.copy() for k, v in base.params.items()}
    assert np.abs(run(lossy) - full).max() > 1e-3


def test_mla_checkpoint_roundtrip():
    m = MiniGPT(vocab=9, ctx=6, d=8, heads=2, hidden=12, seed=5, kv_rank=2)
    m.chars = list("abcdefghi")
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "mla.npz")
    m.save(path)
    m2 = MiniGPT.load(path)
    assert m2.kv_rank == 2
    np.testing.assert_array_equal(m.Dk, m2.Dk)
    np.testing.assert_array_equal(m.Dv, m2.Dv)
    idx = np.zeros((1, 4), np.int64)
    kv = {"pos": 0, "k": None, "v": None}
    np.testing.assert_allclose(m._forward(idx, kv=kv)[0],
                               m2._forward(idx, kv={"pos": 0, "k": None, "v": None})[0],
                               atol=1e-6)


def test_kernels_match_numpy():
    rng = np.random.default_rng(1)
    for dt in (np.float32, np.float64):
        x = (rng.standard_normal((32, 37)) * 5).astype(dt)
        e = np.exp(x.astype(np.float64) - x.max(-1, keepdims=True))
        assert np.abs(sm.softmax(x) - e / e.sum(-1, keepdims=True)).max() < 1e-5

        g = rng.standard_normal(37).astype(dt)
        b = rng.standard_normal(37).astype(dt)
        mu = x.astype(np.float64).mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        ref = (x - mu) / np.sqrt(var + 1e-5) * g + b
        assert np.abs(sm.layernorm(x, g, b, 1e-5) - ref).max() < 1e-4

    # Adam kernel == the numpy formula from nn.Adam
    p = rng.standard_normal(101).astype(np.float32)
    gr = rng.standard_normal(101).astype(np.float32)
    mm, vv = np.zeros_like(p), np.zeros_like(p)
    lr, b1, b2, eps, t = 1e-3, 0.9, 0.999, 1e-8, 1
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    ss, e2 = lr * np.sqrt(c2) / c1, eps * np.sqrt(c2)
    m2, v2, p2 = mm.copy(), vv.copy(), p.copy()
    m2 *= b1; m2 += (1 - b1) * gr
    v2 *= b2; v2 += (1 - b2) * gr * gr
    p2 -= ss * m2 / (np.sqrt(v2) + e2)
    assert sm.adam_update(p, gr, mm, vv, ss, b1, b2, e2)
    assert np.abs(p - p2).max() < 1e-6
    assert np.abs(mm - m2).max() < 1e-6 and np.abs(vv - v2).max() < 1e-6

    # fused GEMM+GELU keeps the exact pre-activation
    A = rng.standard_normal((33, 17)).astype(np.float32)
    B = rng.standard_normal((9, 17)).astype(np.float32)
    bias = rng.standard_normal(9).astype(np.float32)
    H, pre = sm.matmul_nt_gelu_train(A, B, bias)
    # rounding-level, not bit-exact: the fused kernel accumulates with FMA
    # while matmul_nt + bias rounds twice (differs by 1 ulp on some compilers)
    assert np.abs(pre - (sm.matmul_nt(A, B) + bias)).max() < 1e-5
    assert np.abs(H - sm.matmul_nt_gelu(A, B, bias)).max() < 1e-5


def test_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    m = MiniGPT(vocab=6, ctx=4, d=8, heads=2, hidden=12, seed=3)
    m.chars = list("abcdef")
    idx = rng.integers(0, 6, (2, 4))
    y = rng.integers(0, 6, (2, 4))
    opt = Adam(m, lr=1e-2)
    for _ in range(3):
        train_step(m, opt, idx, y)
    path = tmp_path / "lm.npz"
    m.save(path)
    m2 = MiniGPT.load(path)
    assert m2.chars == m.chars
    assert (m2.config() == m.config())
    assert np.array_equal(m.predict_logits(idx), m2.predict_logits(idx))
    assert m.generate("abc", n_tokens=20) == m2.generate("abc", n_tokens=20)


def test_f32_training_generates_and_finetunes():
    text = "les noyaux avx2 accelerent le calcul " * 20
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text])
    ctx = 6
    seq = np.concatenate([np.zeros(ctx, int), data])
    X = np.stack([seq[i:i + ctx] for i in range(len(data))])
    y = np.stack([seq[i + 1:i + 1 + ctx] for i in range(len(data))])
    m = MiniGPT(vocab=len(chars), ctx=ctx, d=16, heads=2, hidden=24, seed=0)
    m.chars = chars
    opt = Adam(m, lr=1e-2)
    l0 = train_step(m, opt, X[:128], y[:128])
    for _ in range(40):
        train_step(m, opt, X[:128], y[:128])
    l1 = train_step(m, opt, X[:128], y[:128])
    assert l1 < 0.8 * l0, (l0, l1)
    gen = m.generate("les ", n_tokens=40)
    assert len(gen) == 44 and set(gen) <= set(chars)
    # finetuning on new data must reduce the loss there
    text2 = "avx2 fma avx2 fma " * 20
    d2 = np.array([stoi[c] for c in text2 if c in stoi])
    seq2 = np.concatenate([np.zeros(ctx, int), d2])
    X2 = np.stack([seq2[i:i + ctx] for i in range(len(d2))])
    y2 = np.stack([seq2[i + 1:i + 1 + ctx] for i in range(len(d2))])
    before = m.loss_and_grads(X2, y2)[0]
    opt2 = Adam(m, lr=1e-2)
    for _ in range(10):
        train_step(m, opt2, X2, y2)
    assert m.loss_and_grads(X2, y2)[0] < before
