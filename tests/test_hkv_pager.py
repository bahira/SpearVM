"""Tests for SpearVM pure-NumPy XENO-HKV pager and anti-saturation benchmark.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from spur_math.hkv_pager import (
    L4ColdPager,
    TieredAttentionKV,
    allocate_kv_groups,
    layer_by_layer_prefill,
    run_anti_saturation_benchmark,
)
from spur_math.kv8 import dequantize, quantize


def test_l4_pager_exact_bnb_and_span(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n, d, k = 512, 32, 6
    centers = rng.normal(0.0, 1.5, (32, d)).astype(np.float32)
    keys = np.stack([centers[(i * 32) // n] + rng.normal(0.0, 0.1, d).astype(np.float32) for i in range(n)])
    vals = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    pos = np.arange(n, dtype=np.int32)
    kc, ks = quantize(keys, axis=-1)
    k_hat = dequantize(kc, ks)

    with L4ColdPager(d, tmp_path / "pgr", block_size=16) as pager:
        pager.append(keys, vals, pos)
        pruned_sum = 0
        for target in range(0, n, 32):
            q = k_hat[target] + rng.normal(0.0, 0.03, d).astype(np.float32)
            got_p, _s, _k, _v, st = pager.query_exact_topk(q, k=k, exact_fp32_bound=False)
            assert st.exact_cert
            ref_top = np.argsort(-(k_hat.astype(np.float64) @ q.astype(np.float64)), kind="stable")[:k]
            assert np.array_equal(got_p, pos[ref_top])
            pruned_sum += st.blocks_pruned
        assert pruned_sum > 0

        exp_p, _s, _k, _v, _st = pager.query_exact_topk(k_hat[200] * 10.0, k=1, expand_lo=-1, expand_hi=4)
        assert exp_p.size == 6
        assert np.array_equal(exp_p, np.arange(exp_p[0], exp_p[0] + 6, dtype=np.int32))


def test_tiered_disjointness_and_layer_prefill(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    d = 16
    with L4ColdPager(d, tmp_path / "t_pgr", block_size=16) as pager:
        kv = TieredAttentionKV(d, l0_sink=8, l1_hot=24, l2_cap=32, pager=pager)
        keys = rng.normal(0.0, 1.0, (256, d)).astype(np.float32)
        vals = rng.normal(0.0, 1.0, (256, d)).astype(np.float32)
        kv.append(keys, vals)
        assert kv.verify_disjointness()
        assert kv.hot_count() + pager.n_tok == 256
        out, _st = kv.attend(keys[10], l4_top_k=4, expand_lo=-1, expand_hi=4)
        assert out.shape == (d,) and np.all(np.isfinite(out))

    # Layer-by-layer prefill parity vs full retained KV
    t_len, n_layers = 32, 4
    x = rng.normal(0.0, 0.5, (t_len, d)).astype(np.float32)
    layers_w = [
        tuple(rng.normal(0.0, 0.2, (d, d)).astype(np.float32) for _ in range(4))
        for _ in range(n_layers)
    ]
    lbl_out, meta = layer_by_layer_prefill(x, layers_w)
    assert meta["ratio_L"] == n_layers
    assert meta["peak_kv_tokens"] == t_len
    assert meta["full_kv_tokens"] == n_layers * t_len

    # Reference retaining all layers' KV
    h = x.copy()
    tril = np.tril(np.ones((t_len, t_len), dtype=bool))
    for wq, wk, wv, wo in layers_w:
        q, k, v = h @ wq, h @ wk, h @ wv
        sc = np.where(tril, (q @ k.T) / np.sqrt(d), -np.inf)
        sc -= np.max(sc, axis=-1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(axis=-1, keepdims=True)
        h = h + (p @ v) @ wo
    assert np.max(np.abs(lbl_out - h)) < 1e-5


def test_tomography_and_anti_saturation_benchmark() -> None:
    plan = allocate_kv_groups(
        [[0.01, 0.9], [0.8, 0.02]], total_slots=256, min_k=16, max_k=192, granularity=16, top_l4_frac=0.5
    )
    assert plan["total_slots"] == 256
    assert plan["l4_mask"][0][1] and plan["l4_mask"][1][0]

    bench = run_anti_saturation_benchmark(seq_len=2048, n_facts_list=(10, 50), d_h=64, hot_budget=128, seed=42)
    row50 = [r for r in bench["rows"] if r["n_facts"] == 50][0]
    assert row50["hkv_l4_recall_pct"] == 100.0
    assert row50["oracle_recall_pct"] == 100.0
    assert row50["sliding_window_recall_pct"] < 30.0
