"""Quantization quality gates: weight-swap PPL, deciles, killed weights.

The point of the gate is xeno's negative result: weight cosine stays above
0.99 while perplexity can blow up, so cosine is asserted next to a measured
PPL ratio, never instead of it.
"""
import numpy as np
import pytest

from spur_math.quality import ppl_gate, swap_weights, weight_report
from spur_math.transformer import Adam, MiniGPT, train_step

VOCAB, CTX = 9, 8
CYCLE = np.arange(800) % 5


def _model(**kw):
    kw.setdefault("vocab", VOCAB)
    kw.setdefault("ctx", CTX)
    kw.setdefault("d", 16)
    kw.setdefault("heads", 2)
    kw.setdefault("hidden", 24)
    kw.setdefault("seed", 0)
    return MiniGPT(**kw)


def _mant1(p):
    """Sign, exponent and one mantissa bit (truncated) - a 1-bit codec."""
    a = np.abs(p).astype(np.float32)
    b = (a.view(np.uint32) >> 22 << 22).view(np.float32)
    return np.sign(p) * b.astype(np.float64)


def _grid(p):
    """Per-tensor symmetric uniform grid, 16 levels: coarse int5."""
    step = np.max(np.abs(p)) / 16.0
    return np.round(p / step) * step if step > 0 else p.copy()


def _zero_small(p):
    return np.where(np.abs(p) < 0.05, 0.0, p)


@pytest.fixture(scope="module")
def model():
    return _model()


@pytest.fixture(scope="module")
def tokens():
    return np.random.default_rng(0).integers(0, VOCAB, 200)


@pytest.fixture(scope="module")
def trained():
    """Two softmax layers trained briefly on a 5-cycle: sharp enough that a
    1-bit mantissa codec measurably hurts."""
    m = _model(attn="ss")
    opt = Adam(m, lr=3e-3)
    idx = np.stack([CYCLE[i:i + 8] for i in range(0, 96, 8)])
    tgt = np.stack([CYCLE[i + 1:i + 9] for i in range(0, 96, 8)])
    for _ in range(10):
        train_step(m, opt, idx, tgt)
    return m


def test_identity_swap_is_exact(model, tokens):
    gate = ppl_gate(model, tokens, CTX, lambda p: p.copy())
    assert gate["ratio"] == 1.0
    assert gate["killed"] == 0.0


def test_cosine_does_not_bound_quality(trained):
    gate = ppl_gate(trained, CYCLE[400:800], CTX, _mant1)
    assert gate["cosine"] > 0.99
    assert gate["ratio"] > 1.2


def test_deciles(model):
    rep = weight_report(model, _grid)
    assert len(rep["deciles"]) == 10
    assert all(np.isfinite(rep["deciles"]))
    assert np.isfinite(rep["max_rel"])
    # the coarse grid is uniform: relative error shrinks with magnitude
    assert rep["deciles"][0] >= rep["deciles"][-1]


def test_swap_weights_does_not_mutate(model, tokens):
    idx = tokens[:2 * CTX].reshape(2, CTX)
    before = model.predict_logits(idx)

    def qdq(p):
        return np.sign(p) * np.abs(p).astype(np.float16).astype(np.float64)

    swapped = swap_weights(model, qdq)
    assert swapped is not model
    np.testing.assert_array_equal(model.predict_logits(idx), before)
    for k, v in model.params.items():
        np.testing.assert_array_equal(swapped.params[k],
                                      np.asarray(qdq(v), dtype=v.dtype))


def test_killed_fraction(model):
    rep = weight_report(model, _zero_small)
    flat = np.concatenate([p.ravel() for p in model.params.values()]).astype(np.float64)
    hand = np.mean((flat != 0) & (np.abs(flat) < 0.05))
    assert rep["killed"] > 0
    assert rep["killed"] == pytest.approx(hand)
