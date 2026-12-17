"""PHOTON two-level hierarchy: f64 gradcheck of every parameter, causality
(no cross-chunk leakage), bounded cache, and a smoke train step."""
import numpy as np

from spur_math.photon import Adam, PhotonLM, train_step


def _fd_gradcheck(m, idx, y):
    rng = np.random.default_rng(0)
    _, g = m.loss_and_grads(idx, y)
    eps = 1e-7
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


def test_gradcheck_f64_photon():
    rng = np.random.default_rng(0)
    m = PhotonLM(vocab=7, ctx=8, d=8, heads=2, hidden=9, chunk=4, cond=2,
                 seed=1, dtype=np.float64)
    _fd_gradcheck(m, rng.integers(0, 7, (2, 8)), rng.integers(0, 7, (2, 8)))


def test_gradcheck_f64_photon_single_chunk():
    """M = 1: the next-context loss vanishes; gradients stay finite/zero."""
    rng = np.random.default_rng(1)
    m = PhotonLM(vocab=7, ctx=4, d=8, heads=2, hidden=9, chunk=4, cond=2,
                 seed=2, dtype=np.float64)
    _fd_gradcheck(m, rng.integers(0, 7, (2, 4)), rng.integers(0, 7, (2, 4)))


def test_photon_is_causal():
    """Logits at token t must not depend on any token after t (the encoder
    is causal over chunks, the decoder only sees the current chunk + cond)."""
    rng = np.random.default_rng(2)
    m = PhotonLM(vocab=9, ctx=12, d=8, heads=2, hidden=12, chunk=4, cond=2,
                 seed=3, dtype=np.float64)
    a = rng.integers(0, 9, (2, 12))
    b = a.copy()
    b[:, 6:] = rng.integers(0, 9, (2, 6))
    la = m._forward(a)[0].reshape(2, 12, 9)
    lb = m._forward(b)[0].reshape(2, 12, 9)
    np.testing.assert_allclose(la[:, :6], lb[:, :6], atol=1e-12)
    assert np.abs(la[:, 6:] - lb[:, 6:]).max() > 1e-6


def test_photon_cache_bound_and_train_smoke():
    m = PhotonLM(vocab=9, ctx=32, d=16, heads=2, hidden=24, chunk=4, cond=2,
                 seed=0)
    # cache: 2*d*(M + R + C) values vs MiniGPT's 2*d*T
    T = 64
    assert m.cache_bytes(T) == 4 * 2 * 16 * (T // 4 + 2 + 4)
    opt = Adam(m, lr=3e-3)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 9, (4, 32))
    y = rng.integers(0, 9, (4, 32))
    l0 = m.loss_and_grads(idx, y)[0]
    for _ in range(5):
        l1 = train_step(m, opt, idx, y)
    assert np.isfinite(l1)
    # parameters actually moved
    assert l0 != l1
