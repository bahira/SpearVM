"""MiniGPT: gradcheck f64, kernel parity with numpy, checkpoint round-trip,
f32 training/generation."""
import numpy as np
import pytest

import spur_math as sm
from spur_math.transformer import Adam, MiniGPT, train_step


@pytest.mark.parametrize("attn", ["softmax", "linear"])
def test_gradcheck_f64(attn):
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=5, d=6, heads=2, hidden=9, seed=1, dtype=np.float64,
                attn=attn)
    idx = rng.integers(0, 7, (3, 5))
    y = rng.integers(0, 7, (3, 5))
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
            assert abs(num - gflat[i]) < 1e-6, (name, int(i), num, gflat[i])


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
