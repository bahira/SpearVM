"""GQA/MQA in MiniGPT: gradcheck, cache exactness, memory shapes, checkpoint."""
import numpy as np
import pytest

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
            assert abs(num - gflat[i]) < 1e-6 * max(1.0, abs(gflat[i])), \
                (name, int(i), num, gflat[i])


@pytest.mark.parametrize("hkv", [1, 2])
def test_gradcheck_f64_gqa(hkv):
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=4, hidden=9, seed=1,
                dtype=np.float64, n_kv_heads=hkv)
    _fd_gradcheck(m, rng.integers(0, 7, (3, 5)), rng.integers(0, 7, (3, 5)))


def test_gradcheck_f64_gqa_rope():
    rng = np.random.default_rng(0)
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=4, hidden=9, seed=1,
                dtype=np.float64, n_kv_heads=2, pos="rope")
    _fd_gradcheck(m, rng.integers(0, 7, (2, 5)), rng.integers(0, 7, (2, 5)))


def test_gqa_kv_cache_matches_full_recompute():
    rng = np.random.default_rng(1)
    for dt in (np.float32, np.float64):
        m = MiniGPT(vocab=9, ctx=8, d=8, heads=4, hidden=12, seed=3,
                    dtype=dt, n_kv_heads=2)
        idx = rng.integers(0, 9, (1, 8))
        full = m._forward(idx)[0]
        kv = {"pos": 0, "k": None, "v": None}
        inc = np.concatenate([m._forward(idx[:, t:t + 1], kv=kv)[0]
                              for t in range(8)], 0)
        np.testing.assert_allclose(full, inc, atol=1e-10 if dt == np.float64 else 1e-5)
        assert kv["k"].shape == (1, 8, 2, 2)          # 2 kv heads, dh = 2


def test_gqa_shrinks_kv_projection():
    m = MiniGPT(vocab=9, ctx=8, d=8, heads=4, hidden=12, seed=0, n_kv_heads=1)
    assert m.params["Wk.0"].shape == (2, 8)           # dh * hkv = 2
    assert m.params["Wv.0"].shape == (2, 8)
    base = MiniGPT(vocab=9, ctx=8, d=8, heads=4, hidden=12, seed=0)
    n_params = lambda mod: sum(v.size for v in mod.params.values())
    assert n_params(m) < n_params(base)


def test_gqa_trains_f32():
    rng = np.random.default_rng(2)
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=4, hidden=9, seed=1,
                n_kv_heads=1, pos="rope")
    opt = Adam(m, lr=1e-2)
    X = rng.integers(0, 7, (2, 5))
    l0 = train_step(m, opt, X, X)
    for _ in range(5):
        l1 = train_step(m, opt, X, X)
    assert np.isfinite(l1) and l1 < l0


def test_gqa_checkpoint_roundtrip(tmp_path):
    m = MiniGPT(vocab=9, ctx=6, d=8, heads=4, hidden=12, seed=5, n_kv_heads=2)
    m.chars = list("abcdefghi")
    path = tmp_path / "gqa.npz"
    m.save(path)
    m2 = MiniGPT.load(path)
    assert m2.hkv == 2 and m2.config() == m.config()
    idx = np.zeros((1, 4), np.int64)
    np.testing.assert_allclose(m._forward(idx)[0], m2._forward(idx)[0], atol=1e-6)


def test_gqa_rejects_unsupported_combos():
    with pytest.raises(AssertionError):
        MiniGPT(vocab=7, ctx=5, d=8, heads=4, hidden=9, n_kv_heads=2, attn="linear")
    with pytest.raises(AssertionError):
        MiniGPT(vocab=7, ctx=5, d=8, heads=4, hidden=9, n_kv_heads=2, kv_rank=2)
    with pytest.raises(AssertionError):
        MiniGPT(vocab=7, ctx=5, d=8, heads=4, hidden=9, n_kv_heads=3)
