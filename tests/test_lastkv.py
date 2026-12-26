"""Tests for SpearVM pure-NumPy LastKV primitives and LastKV x HKV-L4 synergy.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from spur_math.hkv_pager import L4ColdPager
from spur_math.lastkv import (
    LastKVCache,
    fused_blend_kv,
    run_lastkv_hkv_synergy_benchmark,
    shared_v_online_attention,
)


def test_fused_blend_kv() -> None:
    rng = np.random.default_rng(1)
    sk = rng.normal(0.0, 1.0, (8, 32)).astype(np.float32)
    sv = rng.normal(0.0, 1.0, (8, 32)).astype(np.float32)
    lk = rng.normal(0.0, 1.0, (8, 32)).astype(np.float32)
    lv = rng.normal(0.0, 1.0, (8, 32)).astype(np.float32)
    ok, ov = fused_blend_kv(sk, sv, lk, lv, 0.7, v_scales=0.25, k_scales=1.3)
    a = 1.0 / (1.0 + math.exp(-0.7))
    assert np.allclose(ok, a * (1.3 * sk) + (1.0 - a) * lk, atol=1e-5)
    assert np.allclose(ov, a * (0.25 * sv) + (1.0 - a) * lv, atol=1e-5)


def test_shared_v_online_attention_parity() -> None:
    rng = np.random.default_rng(3)
    d = 32
    q = rng.normal(0.0, 1.0, (7, d)).astype(np.float32)
    ok = rng.normal(0.0, 1.0, (64, d)).astype(np.float32)
    ov = rng.normal(0.0, 1.0, (64, d)).astype(np.float32)
    pk = rng.normal(0.0, 1.0, (16, d)).astype(np.float32)
    pv = rng.normal(0.0, 1.0, (16, d)).astype(np.float32)
    ck = rng.normal(0.0, 1.0, (15, d)).astype(np.float32)
    cv = rng.normal(0.0, 1.0, (15, d)).astype(np.float32)
    dvs = 0.22
    got = shared_v_online_attention(q, ok, ov, dvs, pk, pv, ck, cv)

    fk = np.concatenate([ok, pk, ck], axis=0).astype(np.float64)
    fv = np.concatenate([ov * dvs, pv, cv], axis=0).astype(np.float64)
    sc = (q.astype(np.float64) @ fk.T) / math.sqrt(float(d))
    qpos = np.arange(7)[:, None] + (fk.shape[0] - 7)
    sc = np.where(np.arange(fk.shape[0])[None, :] <= qpos, sc, -np.inf)
    sc -= sc.max(axis=-1, keepdims=True)
    p = np.exp(sc)
    p /= p.sum(axis=-1, keepdims=True)
    ref = (p @ fv).astype(np.float32)
    assert np.max(np.abs(got - ref)) < 1e-5


def test_lastkv_cache_with_l4_pager(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n_layers, chunk, d = 4, 16, 32
    with L4ColdPager(d, tmp_path / "lkv_l4", block_size=16) as pager:
        cache = LastKVCache(num_layers=n_layers, chunk_size=chunk, l4_pager=pager)
        for _c in range(5):
            for li in range(n_layers):
                cache.append_layer(
                    li,
                    rng.normal(0.0, 1.0, (chunk, d)).astype(np.float32),
                    rng.normal(0.0, 1.0, (chunk, d)).astype(np.float32),
                )
            cache.commit_chunk()
        assert cache.seen_tokens == 80
        assert cache.offloaded_tokens == 64
        assert pager.n_tok == 64


def test_synergy_benchmark() -> None:
    res = run_lastkv_hkv_synergy_benchmark()
    assert res["live_l8_disk_savings_x"] == 8.0
    assert res["shared_v_max_abs_err"] < 1e-5
    r128 = [r for r in res["rows"] if r["ctx_tokens"] == 131072][0]
    assert r128["cold_disk_savings_x"] == 32.0
    assert r128["standard_full_kv_mib"] == 16384.0
