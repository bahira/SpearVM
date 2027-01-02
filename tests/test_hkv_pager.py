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


def test_im049_windows_fallback_and_exact_fp32_default(tmp_path: Path, monkeypatch) -> None:
    import inspect
    import os
    import pytest

    sig = inspect.signature(L4ColdPager.query_exact_topk)
    assert sig.parameters["exact_fp32_bound"].default is True
    sig_t = inspect.signature(TieredAttentionKV.attend)
    assert sig_t.parameters["expand_lo"].default == 0
    assert sig_t.parameters["expand_hi"].default == 0

    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "pwrite", raising=False)
    rng = np.random.default_rng(19)
    n, d, k = 128, 16, 4
    keys = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    vals = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    pos = np.arange(n, dtype=np.int32)
    kc, ks = quantize(keys, axis=-1)
    k_hat = dequantize(kc, ks)

    with L4ColdPager(d, tmp_path / "win_pgr", block_size=16) as pager:
        pager.append(keys, vals, pos)
        q = k_hat[50] + rng.normal(0.0, 0.02, d).astype(np.float32)
        got_p, _s, _k, _v, st = pager.query_exact_topk(q, k=k)
        ref = np.argsort(-(k_hat.astype(np.float64) @ q.astype(np.float64)), kind="stable")[:k]
        assert np.array_equal(got_p, ref)
        assert st.pread_calls >= 1

        exp_p, _s, _k, _v, _st = pager.query_exact_topk(k_hat[50] * 10.0, k=1, expand_lo=-1, expand_hi=2)
        assert np.array_equal(exp_p, np.array([49, 50, 51, 52], dtype=np.int32))


def test_im049_best_k_bounded_out_of_order_crc_and_nan(tmp_path: Path) -> None:
    import struct
    import sys
    import pytest
    from spur_math.hkv_pager import _crc32c

    rng = np.random.default_rng(23)
    d = 16
    k_eff = 5
    n = 1000
    # Strictly increasing dot products with q=[1,0,...] maximize evictions inside _push.
    keys = np.zeros((n, d), dtype=np.float32)
    keys[:, 0] = np.linspace(0.01, 10.0, n, dtype=np.float32)
    vals = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    pos = np.arange(n, dtype=np.int32)

    max_bk = 0
    max_bv = 0

    def _trace(frame, event, _arg):
        nonlocal max_bk, max_bv
        if event == "return" and frame.f_code.co_name == "_push" and "best_k" in frame.f_locals:
            max_bk = max(max_bk, len(frame.f_locals["best_k"]))
            max_bv = max(max_bv, len(frame.f_locals["best_v"]))
        return _trace

    with L4ColdPager(d, tmp_path / "leak_pgr", block_size=16) as pager:
        pager.append(keys, vals, pos)
        q = np.zeros(d, dtype=np.float32)
        q[0] = 1.0
        prev_trace = sys.gettrace()
        sys.settrace(_trace)
        try:
            got_p, _s, _k, _v, _st = pager.query_exact_topk(q, k=k_eff)
        finally:
            sys.settrace(prev_trace)
        assert max_bk <= k_eff and max_bv <= k_eff
        assert got_p.shape == (k_eff,)

    # Out-of-order logical positions expand temporally by p + off, not physical g + off.
    with L4ColdPager(d, tmp_path / "ooo_pgr", block_size=8) as pager:
        order_pos = np.array([100, 1, 50, 101, 2, 99, 75, 3, 200, 4, 201, 5, 199, 6, 300, 7], dtype=np.int32)
        ooo_k = rng.normal(0.0, 0.2, (len(order_pos), d)).astype(np.float32)
        ooo_v = rng.normal(0.0, 0.2, (len(order_pos), d)).astype(np.float32)
        ooo_k[0] = np.eye(1, d, 0, dtype=np.float32)[0] * 10.0  # logical p=100 at physical g=0
        pager.append(ooo_k, ooo_v, order_pos)
        q_hit = np.eye(1, d, 0, dtype=np.float32)[0] * 10.0
        exp_p, _s, _k, _v, _st = pager.query_exact_topk(q_hit, k=1, expand_lo=-1, expand_hi=1)
        assert np.array_equal(exp_p, np.array([99, 100, 101], dtype=np.int32))

    # SHK1 CRC32C bit-flip and block_size mismatch detection.
    prefix = tmp_path / "crc_pgr"
    with L4ColdPager(d, prefix, block_size=8, unlink_on_close=False) as pager:
        pager.append(rng.normal(0.0, 1.0, (16, d)).astype(np.float32),
                     rng.normal(0.0, 1.0, (16, d)).astype(np.float32),
                     np.arange(16, dtype=np.int32))
        blk_file = Path(f"{prefix}.blk")
        raw = bytearray(blk_file.read_bytes())
        orig = bytes(raw)
        # Flip one payload bit
        raw[16] ^= 0x01
        blk_file.write_bytes(raw)
        with pytest.raises(ValueError, match="CRC32C"):
            pager.query_exact_topk(np.ones(d, dtype=np.float32), k=1)

        # Bad block_size with valid CRC32C
        rec_len = pager._blk_bytes
        bad = bytearray(orig)
        struct.pack_into("<I", bad, 4, 99)
        bad_crc = _crc32c(bytes(bad[: rec_len - 4]))
        struct.pack_into("<I", bad, rec_len - 4, bad_crc)
        blk_file.write_bytes(bad)
        with pytest.raises(ValueError, match="block_size"):
            pager.query_exact_topk(np.ones(d, dtype=np.float32), k=1)

        # Bad magic
        bad_m = bytearray(orig)
        bad_m[:4] = b"XXXX"
        blk_file.write_bytes(bad_m)
        with pytest.raises(ValueError, match="magic"):
            pager.query_exact_topk(np.ones(d, dtype=np.float32), k=1)
        blk_file.unlink(missing_ok=True)

    # NaN / Inf rejection before flush and on query.
    with L4ColdPager(d, tmp_path / "nan_pgr", block_size=8) as pager:
        bad_k = np.zeros((2, d), dtype=np.float32)
        bad_k[1, 0] = np.nan
        with pytest.raises(ValueError, match="Non-finite"):
            pager.append(bad_k, np.zeros((2, d), dtype=np.float32), [0, 1])
        bad_q = np.zeros(d, dtype=np.float32)
        bad_q[0] = np.inf
        pager.append(np.ones((1, d), dtype=np.float32), np.ones((1, d), dtype=np.float32), [0])
        with pytest.raises(ValueError, match="finite"):
            pager.query_exact_topk(bad_q, k=1)

    with pytest.raises(ValueError, match="empty"):
        TieredAttentionKV(d).attend(np.ones(d, dtype=np.float32))

