"""int8 shortlist + exact rescore: certified rows agree with the full exact
argmax, K adapts instead of staying a fixed constant, and Kmax caps stay
honest (never a non-candidate)."""
import numpy as np
import pytest

from spur_math.shortlist import shortlist_argmax


def _exact_scores(q, k, scale, t_past):
    B, T, H, dh = q.shape
    T_all, Hkv = k.shape[1], k.shape[2]
    rows = np.arange(T)[:, None] + t_past
    mask = np.arange(T_all)[None, :] > rows
    out = np.empty((B, H, T, T_all), np.float32)
    for b in range(B):
        for h in range(H):
            s = (q[b, :, h] @ k[b, :, h // Hkv].T) * np.float32(scale)
            s[mask] = -np.inf
            out[b, h] = s
    return out


def test_random_gaussian_certified_exact_and_prunes():
    rng = np.random.default_rng(0)
    B, T, T_all, H, Hkv, dh = 2, 8, 64, 4, 2, 16
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)
    k = rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32)
    scale = 1.0 / np.sqrt(dh)
    t_past = T_all - T
    res = shortlist_argmax(q, k, scale=scale, K0=4, t_past=t_past)
    exact = _exact_scores(q, k, scale, t_past).argmax(-1)
    cert = res["certified"]
    assert cert.mean() > 0.5
    assert (res["argmax"][cert] == exact[cert]).all()
    assert (res["K_used"] >= 4).all() and (res["K_used"] <= T_all).all()
    assert res["K_used"].mean() < T_all


def _adversarial_row():
    """One row (B=T=H=1) where the exact best key A ranks 3rd on int8 scores.

    A = [12, -24.6*s, 0...] has a large quantization scale s = 12/127, so its
    one inexact element rounds away from zero and its int8 score is lower than
    its exact score. B and C are constant rows: exactly representable, with
    exact scores between A's int8 score and A's exact score.
    """
    dh, T_all = 16, 32
    q = np.ones((1, 1, 1, dh), np.float32)
    k = np.full((1, T_all, 1, dh), 0.25, np.float32)          # low filler keys
    s = np.float32(12.0 / 127.0)
    ia, ib, ic = 5, 0, 1
    k[0, ia, 0] = 0.0
    k[0, ia, 0, 0] = 12.0
    k[0, ia, 0, 1] = np.float32(-24.6) * s
    k[0, ib, 0] = 9.66 / dh
    k[0, ic, 0] = 9.65 / dh
    return q, k, ia, ib, ic, dh, T_all


def test_adaptive_growth_certifies_and_stays_exact():
    q, k, ia, ib, ic, dh, T_all = _adversarial_row()
    scale = 1.0 / np.sqrt(dh)
    t_past = T_all - 1
    res = shortlist_argmax(q, k, scale=scale, K0=2, t_past=t_past)
    exact = _exact_scores(q, k, scale, t_past).argmax(-1)[0, 0, 0]
    assert exact == ia
    assert res["certified"][0, 0, 0]
    assert res["K_used"][0, 0, 0] > 2                     # K0 was not enough
    assert res["argmax"][0, 0, 0] == exact


def test_fixed_small_k_without_certificate_misses_the_max():
    """N-06: a fixed K=2 shortlist returns B and never sees the exact best A."""
    q, k, ia, ib, ic, dh, T_all = _adversarial_row()
    scale = 1.0 / np.sqrt(dh)
    t_past = T_all - 1
    fixed = shortlist_argmax(q, k, scale=scale, K0=2, Kmax=2, t_past=t_past)
    exact = _exact_scores(q, k, scale, t_past).argmax(-1)[0, 0, 0]
    assert exact == ia
    assert not fixed["certified"][0, 0, 0]
    assert fixed["argmax"][0, 0, 0] == ib
    assert fixed["argmax"][0, 0, 0] != exact              # the true max was missed


def test_kmax_too_small_is_uncertified_but_never_a_non_candidate():
    q, k, ia, ib, ic, dh, T_all = _adversarial_row()
    scale = 1.0 / np.sqrt(dh)
    t_past = T_all - 1
    fixed = shortlist_argmax(q, k, scale=scale, K0=2, Kmax=2, t_past=t_past)
    exact_row = _exact_scores(q, k, scale, t_past)[0, 0, 0]
    assert not fixed["certified"][0, 0, 0]
    best = fixed["exact_best"][0, 0, 0]
    assert best == pytest.approx(exact_row[ib])           # best of B, C
    assert best < exact_row[ia]                           # A was not rescored
