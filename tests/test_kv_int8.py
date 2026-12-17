"""int8 KV cache inside MiniGPT: smaller cache, bounded logits drift, the
same top-1 token, cached == incremental within the bound, rejects
incompatible options."""
import numpy as np
import pytest

from spur_math.transformer import MiniGPT


def _model(**kw):
    opts = dict(vocab=12, ctx=8, d=32, heads=2, hidden=48, seed=3)
    opts.update(kw)
    m = MiniGPT(**opts)
    m.chars = list("abcdefghijkl")
    return m


def _kv(m):
    return [{"pos": 0, "k": None, "v": None, "start": 0}
            for _ in range(m.n_layers)]


def _nbytes(kv):
    return sum(v.nbytes for e in kv for v in e.values()
               if isinstance(v, np.ndarray))


def test_int8_cache_is_smaller_and_bounded():
    m32 = _model()
    m8 = _model(kv_int8=True)
    m8.params = {k: v.copy() for k, v in m32.params.items()}   # same weights
    ids = np.array([[1, 2, 3]])
    kv32, kv8 = _kv(m32), _kv(m8)
    l32 = m32._forward(ids, kv=kv32)[0]
    l8 = m8._forward(ids, kv=kv8)[0]
    assert np.abs(l32 - l8).max() < 0.5
    np.testing.assert_array_equal(l32.argmax(-1), l8.argmax(-1))
    assert _nbytes(kv8) < _nbytes(kv32) / 3      # int8 codes + one f32 scale


def test_int8_cache_incremental_matches_full():
    m = _model(kv_int8=True)
    ids = np.array([[1, 2, 3, 4]])
    full = m._forward(ids)[0]
    kv = _kv(m)
    out = [m._forward(ids[:, :1], kv=kv)[0]]
    for t in range(1, 4):
        out.append(m._forward(ids[:, t:t + 1], kv=kv)[0])
    assert np.abs(full - np.concatenate(out, axis=0)).max() < 0.5


def test_int8_cache_with_rope_window():
    m = _model(kv_int8=True, pos="rope", window=4)
    ids = np.array([[1, 2, 3, 4, 5, 6]])
    out = [m._forward(ids[:, :3])[0]]
    kv = _kv(m)
    out = [m._forward(ids[:, :3], kv=kv)[0]]
    for t in range(3, 6):
        out.append(m._forward(ids[:, t:t + 1], kv=kv)[0])
    full = m._forward(ids)[0]
    assert np.abs(full - np.concatenate(out, axis=0)).max() < 0.5


def test_int8_cache_generate_runs_and_rejects():
    m = _model(kv_int8=True)
    a = m.generate("abc", n_tokens=8, seed=0, use_cache=True)
    b = m.generate("abc", n_tokens=8, seed=0, use_cache=False)
    assert len(a) == len(b) == 11
    with pytest.raises(AssertionError):
        MiniGPT(vocab=12, ctx=8, d=16, heads=2, hidden=24, kv_rank=2,
                kv_int8=True)
    with pytest.raises(AssertionError):
        MiniGPT(vocab=12, ctx=8, d=16, heads=2, hidden=24, attn="ls",
                kv_int8=True)
