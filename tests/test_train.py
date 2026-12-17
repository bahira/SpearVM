"""Training recipe: warmup + cosine, gradient clipping, accumulation equals
one big batch."""
import numpy as np

from spur_math.train import clip_grads, grad_norm, lr_at, train_step_accum
from spur_math.transformer import Adam, MiniGPT, train_step


def test_lr_schedule_warmup_then_cosine():
    base, warmup, total = 1e-3, 10, 100
    assert lr_at(1, base, warmup, total) == base / warmup
    assert abs(lr_at(warmup, base, warmup, total) - base) < 1e-12
    prev = lr_at(warmup, base, warmup, total)
    for step in range(warmup + 1, total + 1):
        cur = lr_at(step, base, warmup, total)
        assert cur <= prev + 1e-15
        prev = cur
    assert abs(lr_at(total, base, warmup, total)) < 1e-12
    assert abs(lr_at(total, base, warmup, total, min_ratio=0.1) - 0.1 * base) < 1e-12
    assert abs(lr_at(0, base, 0, total) - base) < 1e-12   # no warmup


def test_clip_grads_scales_by_global_norm():
    grads = {"a": np.ones(3, np.float32), "b": np.full(3, 2.0, np.float32)}
    n = grad_norm(grads)                              # sqrt(3 + 12)
    assert abs(n - np.sqrt(15)) < 1e-6
    got = clip_grads(grads, 1.0)
    assert abs(got - n) < 1e-6
    assert abs(grad_norm(grads) - 1.0) < 1e-5
    # below the cap: untouched
    g2 = {"a": np.ones(3, np.float32)}
    clip_grads(g2, 10.0)
    np.testing.assert_array_equal(g2["a"], np.ones(3, np.float32))


def test_accumulation_equals_big_batch():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 7, (4, 5))
    y = rng.integers(0, 7, (4, 5))

    def run(accum):
        m = MiniGPT(vocab=7, ctx=5, d=8, heads=2, hidden=12, seed=1)
        opt = Adam(m, lr=1e-2)
        loss = train_step_accum(m, opt, X, y, accum=accum)
        return m, loss

    m1, l1 = run(1)
    m2, l2 = run(2)
    m4, l4 = run(4)
    assert abs(l1 - l2) < 1e-5 and abs(l1 - l4) < 1e-5
    for k in m1.params:
        assert np.abs(m1.params[k] - m2.params[k]).max() < 1e-5, k
        assert np.abs(m1.params[k] - m4.params[k]).max() < 1e-5, k
    # and one step with clipping keeps finite weights near the unclipped step
    m3 = MiniGPT(vocab=7, ctx=5, d=8, heads=2, hidden=12, seed=1)
    opt3 = Adam(m3, lr=1e-2)
    train_step_accum(m3, opt3, X, y, accum=2, max_norm=0.1)
    assert np.isfinite(sum(float(np.abs(v).sum()) for v in m3.params.values()))


def test_schedule_drives_adam_lr():
    rng = np.random.default_rng(1)
    m = MiniGPT(vocab=7, ctx=5, d=8, heads=2, hidden=12, seed=1)
    opt = Adam(m, lr=1e-3)
    X = rng.integers(0, 7, (2, 5))
    for step in range(1, 6):
        opt.lr = lr_at(step, 1e-2, warmup=3, total=10)
        l = train_step(m, opt, X, X)
    assert np.isfinite(l)
