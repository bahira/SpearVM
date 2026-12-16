"""Smoke end-to-end du LM caractere : entraine, genere des tokens valides,
puis finetune (la loss sur le nouveau texte doit baisser)."""
import importlib.util
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    spec = importlib.util.spec_from_file_location(
        "char_lm", os.path.join(ROOT, "examples", "char_lm.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_char_lm_train_generate_finetune():
    m = _load()
    ctx = 4
    text = ("les noyaux avx2 accelere le calcule " * 20)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    data = [stoi[c] for c in text]
    X, y = m.windows(data, ctx)

    net = m.SpearMLP([ctx * V, 32, V], seed=0)
    opt = m.Adam(net, lr=1e-2)
    m.train(net, opt, X, y, V, 5, batch=64, label="smoke")

    gen = m.generate(net, chars, "les ", n_tokens=50, seed=0, ctx=ctx)
    assert len(gen) == 54
    assert set(gen) <= set(chars), "token genere hors vocabulaire"

    # finetune sur un texte different : la loss sur B doit baisser
    text_b = ("avx2 avx2 fma fma avx2 avx2 fma fma " * 20)
    Xb, yb = m.windows([stoi[c] for c in text_b if c in stoi], ctx)
    before = m.evaluate(net, Xb, yb, V)
    m.train(net, m.Adam(net, lr=1e-3), Xb, yb, V, 5, batch=64, label="smoke-ft")
    after = m.evaluate(net, Xb, yb, V)
    assert after < before, (before, after)
