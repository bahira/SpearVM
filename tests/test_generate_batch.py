"""Batched generation and top-k / top-p sampling."""
import numpy as np

from spur_math.transformer import MiniGPT


def _model(seed=0, **kw):
    opts = dict(vocab=30, ctx=8, d=16, heads=2, hidden=24, seed=seed)
    opts.update(kw)
    m = MiniGPT(**opts)
    m.chars = list("abcdefghijklmnopqrstuvwxyz    ")
    return m


def test_batch_equals_individual_equal_length():
    m = _model(1)
    seeds = ["abc", "xyz", "qqq "]
    batch = m.generate_batch(seeds, n_tokens=12, temperature=0.8, seed=7)
    indiv = [m.generate(s, n_tokens=12, temperature=0.8, seed=7 + i)
             for i, s in enumerate(seeds)]
    assert batch == indiv


def test_batch_equals_individual_mixed_length_and_cache():
    m = _model(2)
    seeds = ["abc", "hello", "ab"]
    batch = m.generate_batch(seeds, n_tokens=10, temperature=1.0, seed=3,
                             use_cache=False)
    indiv = [m.generate(s, n_tokens=10, temperature=1.0, seed=3 + i,
                        use_cache=False)
             for i, s in enumerate(seeds)]
    assert batch == indiv


def test_batch_with_rope_and_window():
    m = _model(3, ctx=8, d=16, heads=2, hidden=24, pos="rope", window=4)
    seeds = ["abc", "def"]
    batch = m.generate_batch(seeds, n_tokens=14, temperature=0.9, seed=1)
    indiv = [m.generate(s, n_tokens=14, temperature=0.9, seed=1 + i)
             for i, s in enumerate(seeds)]
    assert batch == indiv


def test_top_k_limits_support():
    m = _model(4)
    # with top_k=1 the output is deterministic greedy, whatever the seed
    a = m.generate("abc", n_tokens=10, temperature=1.0, seed=0, top_k=1)
    b = m.generate("abc", n_tokens=10, temperature=1.0, seed=99, top_k=1)
    assert a == b
    # and it is the argmax path
    idx = {c: i for i, c in enumerate(m.chars)}
    hist = [idx[c] for c in "abc"]
    manual = ["a", "b", "c"]
    for _ in range(10):
        logits = m._forward(np.asarray([hist]))[0][-1]
        t = int(np.argmax(logits))
        manual.append(m.chars[t])
        hist = (hist + [t])[-m.ctx:]
    assert a == "".join(manual)


def test_top_p_truncates_tail():
    m = _model(5)
    # top_p tiny keeps only the most likely token: same as greedy
    a = m.generate("abc", n_tokens=8, temperature=1.0, seed=0, top_p=1e-6)
    b = m.generate("abc", n_tokens=8, temperature=1.0, seed=0, top_k=1)
    assert a == b
    # top_p = 1.0 leaves the distribution unchanged
    c = m.generate("abc", n_tokens=8, temperature=0.8, seed=4, top_p=1.0)
    d = m.generate("abc", n_tokens=8, temperature=0.8, seed=4)
    assert c == d


def test_batch_top_k_equals_individual():
    m = _model(6)
    seeds = ["aaa", "bbb"]
    batch = m.generate_batch(seeds, n_tokens=8, temperature=0.9, seed=2,
                             top_k=4, top_p=0.9)
    indiv = [m.generate(s, n_tokens=8, temperature=0.9, seed=2 + i,
                        top_k=4, top_p=0.9) for i, s in enumerate(seeds)]
    assert batch == indiv
