"""Tests for pure-NumPy DyadicKVMemory, HKVDyadicHybrid, synergy benchmark,
and lossless long-context speculative verification in SpearVM.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import math
import numpy as np
import pytest

import spur_math
from spur_math.dyadic_kv import (
    GATE_ALWAYS,
    GATE_CERTIFIED,
    GATE_OFF,
    DyadicKVConfig,
    DyadicKVMemory,
    HKVDyadicHybrid,
    apply_rope,
    bench_hkv_dyadic_synergy,
    compute_partition,
    exact_rope_attention,
    make_pi_b_mask,
    make_rope_freqs,
    project_pi_b,
    quantize_uniform,
    run_hybrid_speculative_decode,
    spec_verify_dyadic_greedy,
    spec_verify_dyadic_sample,
)


def test_public_exports() -> None:
    for sym in (
        "GATE_OFF",
        "GATE_ALWAYS",
        "GATE_CERTIFIED",
        "DyadicKVConfig",
        "DyadicKVMemory",
        "HKVDyadicHybrid",
        "bench_hkv_dyadic_synergy",
        "spec_verify_dyadic_greedy",
        "spec_verify_dyadic_sample",
        "run_hybrid_speculative_decode",
    ):
        assert hasattr(spur_math, sym), f"Missing export {sym}"


def test_quantize_constant_safe_and_outer_pi_b() -> None:
    const_vec = np.full(16, 3.25, dtype=np.float64)
    q3 = quantize_uniform(const_vec, 3)
    q4 = quantize_uniform(const_vec, 4)
    assert np.array_equal(q3, const_vec)
    assert np.array_equal(q4, const_vec)

    # Outer Pi_B clears any non-zero quantization grid offset on masked-out coords.
    d, B = 16, 8
    theta = make_rope_freqs(d, 100.0)
    mask = make_pi_b_mask(theta, B)
    assert np.any(~mask) and np.any(mask)
    cfg = DyadicKVConfig(d=d, S=0, B=B, W_B=1, k=1, theta=theta, use_quant=True)
    mem = DyadicKVMemory(cfg)
    rng = np.random.default_rng(1)
    for _ in range(2 * B):
        mem.push(rng.normal(0.0, 1.0, d), rng.normal(0.0, 1.0, d))
    desc = mem.block_descs[(0, B)]
    assert np.allclose(desc, project_pi_b(desc, mask), atol=0.0)
    for m in range(d // 2):
        if not mask[m]:
            assert desc[2 * m] == 0.0 and desc[2 * m + 1] == 0.0


@pytest.mark.parametrize(
    "d,S,B,W_B,k,T",
    [
        (16, 4, 8, 2, 2, 53),    # pow2 B
        (16, 3, 5, 2, 2, 41),    # non-pow2 B
        (16, 0, 4, 2, 1, 31),    # S=0
        (16, 2, 7, 1, 0, 39),    # W_B=1, k=0, non-pow2 B
        (16, 2, 4, 1, 100, 27),  # k > |C_t|
        (16, 0, 6, 1, 3, 25),    # S=0, W_B=1, non-pow2 B
    ],
)
def test_mathematical_invariants_grid(d: int, S: int, B: int, W_B: int, k: int, T: int) -> None:
    rng = np.random.default_rng(100 + S + B * 3 + W_B * 7 + k)
    cfg = DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k, g_b=GATE_CERTIFIED)
    mem = DyadicKVMemory(cfg)
    keys = rng.normal(0.0, 1.0, (T, d))
    vals = rng.normal(0.0, 1.0, (T, d))

    for t in range(T):
        q = rng.normal(0.0, 1.0, (2, d))
        res = mem.step(q, keys[t], vals[t])
        part = res.partition

        # Exact mass conservation
        assert res.mass_total == t + 1
        assert res.bound_violations == 0

        # Binary-carry forest size == popcount(M) <= floor(log2 M) + 1
        M = max(0, part.s_t - S)
        expected_size = M.bit_count()
        assert res.forest_size == expected_size
        if M == 0:
            assert res.forest_size == 0
        else:
            assert res.forest_size <= int(math.floor(math.log2(M))) + 1

        # Disjointness of residual buckets covering [S, s_t) \ U_t
        covered = set(part.hot_indices) | set(res.retrieved_indices)
        assert len(covered) == len(part.hot_indices) + len(res.retrieved_indices)
        assert covered.issubset(set(range(t + 1)))

        # Local RoPE relative distance preservation + compacted position bound
        p_t = res.pos_map[t]
        for j in range(part.s_t, t + 1):
            assert p_t - res.pos_map[j] == t - j
        upper_pos = S + (k + W_B) * B
        for j, pj in res.pos_map.items():
            assert 0 <= pj < upper_pos, f"j={j}, p_tilde={pj} >= {upper_pos}"

        # Exact pre-eviction match against full RoPE oracle
        if part.s_t <= S:
            oracle = exact_rope_attention(q, keys, vals, t, mem.theta)
            for h_idx in range(2):
                assert np.allclose(res.outputs[h_idx], oracle[h_idx], atol=1e-11, rtol=1e-11)

        # When k > |C_t|, all cold blocks are retrieved and residual forest is empty
        if k >= len(part.cold_blocks):
            assert len(res.residual_buckets) == 0


def test_historical_query_preserves_mass() -> None:
    rng = np.random.default_rng(77)
    d, S, B, W_B, k, T = 16, 4, 4, 2, 1, 32
    mem = DyadicKVMemory(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k, g_b=GATE_CERTIFIED))
    keys = rng.normal(0.0, 1.0, (T, d))
    vals = rng.normal(0.0, 1.0, (T, d))
    for t in range(T):
        mem.push(keys[t], vals[t])
    for t_prev in (0, 5, 11, 18, 25, 31):
        res = mem.query(rng.normal(0.0, 1.0, d), t=t_prev)
        assert res.mass_total == t_prev + 1
        assert res.bound_violations == 0


def test_hostile_input_guards() -> None:
    with pytest.raises(ValueError):
        DyadicKVMemory(DyadicKVConfig(d=0, S=0, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVMemory(DyadicKVConfig(d=15, S=0, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVMemory(DyadicKVConfig(d=16, S=0, B=0, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVMemory(DyadicKVConfig(d=16, S=0, B=4, W_B=0, k=1))

    mem = DyadicKVMemory(DyadicKVConfig(d=16, S=2, B=4, W_B=1, k=1))
    bad = np.zeros(16, dtype=np.float64)
    bad[3] = np.nan
    with pytest.raises(ValueError):
        mem.push(bad, np.zeros(16))
    bad_inf = np.zeros(16, dtype=np.float64)
    bad_inf[0] = np.inf
    with pytest.raises(ValueError):
        mem.push(np.zeros(16), bad_inf)


def test_pi_b_block_ub_and_bucket_ub_zero_false_negatives_1200_queries() -> None:
    rng = np.random.default_rng(2026)
    d, S, B, W_B, k = 32, 4, 8, 2, 1
    theta = make_rope_freqs(d, 100.0)
    mask = make_pi_b_mask(theta, B)
    assert np.any(mask) and np.any(~mask), "Need both low-freq and high-freq pairs"

    T = 132
    keys = np.empty((T, d), dtype=np.float64)
    vals = rng.normal(0.0, 1.0, (T, d))
    mem = DyadicKVMemory(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k, theta=theta, g_b=GATE_CERTIFIED))
    for j in range(T):
        k0 = rng.normal(0.0, 1.2, d)
        keys[j] = apply_rope(k0, j, theta)
        mem.push(keys[j], vals[j])

    t = T - 1
    part = compute_partition(t, S, B, W_B)
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    n_queries = 1200
    block_violations = 0
    bucket_violations = 0
    for qi in range(n_queries):
        scale = 0.2 if qi % 3 == 0 else (3.0 if qi % 3 == 1 else 15.0)
        q = rng.normal(0.0, scale, d)
        q0 = apply_rope(q, -t, theta)
        for blk in part.cold_blocks:
            ub = mem.block_upper_bound(q, blk, t=t)
            true_max = float(np.max((keys[blk[0]:blk[1]] @ q) * inv_sqrt_d))
            if ub < true_max:
                block_violations += 1
        for b in mem.forest:
            ub_b = mem.bucket_upper_bound(q0, b.r_pair_max)
            true_b_max = float(np.max((keys[b.start:b.end] @ q) * inv_sqrt_d))
            if ub_b < true_b_max:
                bucket_violations += 1

    assert block_violations == 0
    assert bucket_violations == 0

    # Verify rotated arc/box bound is strictly tighter than SO(2) disk bound
    # on a tightly clustered low-freq block, AND naive carrier-drop fails.
    d_lf, B_lf = 8, 4
    theta_lf = np.full(d_lf // 2, 0.05, dtype=np.float64)  # all low-freq: 0.05 * 3 = 0.15 < pi/2
    mem_lf = DyadicKVMemory(DyadicKVConfig(d=d_lf, S=0, B=B_lf, W_B=1, k=0, theta=theta_lf))
    for j in range(2 * B_lf):
        k0 = np.tile(np.array([2.0, 0.0]), d_lf // 2) + rng.normal(0.0, 0.02, d_lf)
        mem_lf.push(apply_rope(k0, j, theta_lf), np.zeros(d_lf))
    # Rotate query by ~pi/2 so carrier sinusoid puts q orthogonal to k0, then by 0 at b_start=0
    q_orth0 = np.tile(np.array([0.0, 2.0]), d_lf // 2)
    q_at_t = apply_rope(q_orth0, 2 * B_lf - 1, theta_lf)
    ub_sound = mem_lf.block_upper_bound(q_at_t, (0, B_lf), t=2 * B_lf - 1)
    bb = mem_lf.block_bounds[(0, B_lf)]
    ub_disk = mem_lf.bucket_upper_bound(q_at_t, bb.r_pair_max)
    assert ub_sound < ub_disk

    # Negative control: dropping the RoPE carrier sinusoid yields false negatives.
    carrier_drop_fn = 0
    for j in range(B_lf):
        k0 = np.array(mem_lf.k0_exact[j])
        q_rot = apply_rope(np.tile(np.array([2.0, 0.0]), d_lf // 2), 20.0, theta_lf)  # large angle shift
        k_post = apply_rope(k0, j, theta_lf)
        true_logit = float(np.dot(q_rot, k_post)) / math.sqrt(float(d_lf))
        # Unsound bound pretending q_0 faces k_0 without R(t - b_start)
        q0_base = np.tile(np.array([2.0, 0.0]), d_lf // 2)
        q0_neg = -q0_base  # opposite direction in base frame, rotates into alignment!
        q_pos = apply_rope(q0_neg, math.pi / 0.05, theta_lf)
        true_l = float(np.dot(q_pos, k_post)) / math.sqrt(float(d_lf))
        unsound_ub = float(np.dot(q0_neg, k0)) / math.sqrt(float(d_lf))
        if unsound_ub < true_l:
            carrier_drop_fn += 1
    assert carrier_drop_fn > 0


def test_certified_cumulant_gate_blocks_mgf_blowup_and_activates_moderate() -> None:
    d, S, B, W_B, k = 16, 0, 8, 1, 0
    # High RoPE frequency so keys rotate rapidly across the bucket
    theta = np.full(d // 2, 1.5, dtype=np.float64)
    mem = DyadicKVMemory(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k, theta=theta, g_b=GATE_CERTIFIED))

    # Bimodal opposing keys at +-R create huge variance and near-zero mean_k.
    R = 3.0
    for j in range(2 * B):
        sign = 1.0 if (j % 2 == 0) else -1.0
        k0 = np.full(d, sign * R, dtype=np.float64)
        mem.push(apply_rope(k0, j, theta), np.ones(d))
    t = 2 * B - 1

    # High ||q|| triggers MGF overshoot under unguarded GATE_ALWAYS, vetoed by GATE_CERTIFIED.
    q_high = np.full(d, 4.0, dtype=np.float64)
    res_always = mem.query(q_high, t=t, g_b=GATE_ALWAYS)
    res_cert = mem.query(q_high, t=t, g_b=GATE_CERTIFIED)
    assert res_always.bound_violations > 0
    assert any(rb.mean_logit + rb.delta_b > rb.ub_b for rb in res_always.residual_buckets)
    assert res_cert.bound_violations == 0
    assert all(rb.gate == 0 and rb.delta_b == 0.0 for rb in res_cert.residual_buckets)

    # Moderate ||q|| activates certified gate (g_b == 1) with zero violations.
    q_mod = np.full(d, 0.25, dtype=np.float64)
    res_mod = mem.query(q_mod, t=t, g_b=GATE_CERTIFIED)
    assert res_mod.bound_violations == 0
    assert any(rb.gate == 1 and rb.delta_b > 0.0 for rb in res_mod.residual_buckets)
    for rb in res_mod.residual_buckets:
        assert rb.mean_logit + rb.delta_b <= rb.ub_b


def test_hkv_dyadic_hybrid_and_synergy_benchmark() -> None:
    bench = bench_hkv_dyadic_synergy(
        seq_len=512, d=32, S=8, B=16, W_B=4, k_blocks=2, n_queries=32, needle_count=8, seed=42
    )
    assert bench["block_ub_violations"] == 0
    assert bench["block_ub_checks"] > 0

    by_name = {r["method"]: r for r in bench["rows"]}
    streaming = by_name["StreamingLLM"]
    pager_only = by_name["Pager-only Top-k"]
    hyb_g0 = by_name["HKVDyadicHybrid (g_b=0)"]
    hyb_cert = by_name["HKVDyadicHybrid (g_b=certified)"]
    oracle = by_name["Exact oracle"]

    assert oracle["cosine_sim"] == 1.0 and oracle["rel_l2"] == 0.0
    assert not streaming["mass_exact"] and not pager_only["mass_exact"]
    assert hyb_g0["mass_exact"] and hyb_cert["mass_exact"]
    assert hyb_cert["bound_violations"] == 0
    assert hyb_cert["needle_hit_pct"] == 100.0
    assert streaming["needle_hit_pct"] == 0.0
    # HKVDyadicHybrid fixes tail-mass collapse vs pager-only Top-k!
    assert hyb_cert["rel_l2"] < pager_only["rel_l2"]
    assert hyb_cert["cosine_sim"] >= pager_only["cosine_sim"]
    assert hyb_g0["rel_l2"] < pager_only["rel_l2"]
    assert hyb_cert["attended_entries"] < oracle["attended_entries"]

    # Check compact_pos=True disjointness and mass conservation directly.
    rng = np.random.default_rng(99)
    with HKVDyadicHybrid(16, S=4, B=8, W_B=2, k_blocks=1, compact_pos=True) as hyb:
        for j in range(64):
            hyb.push(rng.normal(0.0, 1.0, 16), rng.normal(0.0, 1.0, 16))
        res = hyb.query(rng.normal(0.0, 1.0, 16))
        assert res.mass_total == 64
        assert res.bound_violations == 0
        assert hyb.pager.n_tok == max(0, res.partition.s_t - 4)
        p_t = res.pos_map[63]
        for j in range(res.partition.s_t, 64):
            assert p_t - res.pos_map[j] == 63 - j


def test_lossless_speculative_verification_greedy_and_sample() -> None:
    rng = np.random.default_rng(1234)
    V, d = 24, 16
    emb = rng.normal(0.0, 0.6, (V, d))
    w_q = rng.normal(0.0, 0.35, (d, d))
    w_k = rng.normal(0.0, 0.35, (d, d))
    w_v = rng.normal(0.0, 0.35, (d, d))
    w_o = rng.normal(0.0, 0.5, (d, V))

    # Long seed forces cold eviction + L4ColdPager + DyadicKVMemory forest during drafting.
    seed_ids = rng.integers(0, V, size=48).tolist()
    spec_res = run_hybrid_speculative_decode(
        seed_ids,
        n_tokens=24,
        emb=emb,
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        S=4,
        B=8,
        W_B=2,
        k_blocks=1,
        K=4,
        g_b=GATE_CERTIFIED,
        temp=0.0,
        verify_exact_reference=True,
    )
    assert len(spec_res.tokens) == 24
    assert spec_res.exact_target_mismatches == 0
    assert spec_res.passes > 0
    assert spec_res.drafted > 0

    # Adversarial mismatched drafter under greedy helper: still 0 mismatches vs exact target.
    target_seq = [3, 7, 1, 9, 4, 2, 8, 5, 0, 6]
    def _tgt_verify(committed, drafts):
        start = len(committed) - 1
        out = np.full((len(drafts) + 1, 10), -5.0)
        for i in range(len(drafts) + 1):
            out[i, target_seq[(start + i) % len(target_seq)]] = 5.0
        return out

    def _bad_draft(_ctx, step_pos):
        out = np.full(10, -5.0)
        out[(step_pos + 3) % 10] = 5.0
        return out

    g_res = spec_verify_dyadic_greedy([0], 10, draft_step_fn=_bad_draft, target_verify_fn=_tgt_verify, K=4)
    expected = [target_seq[i % len(target_seq)] for i in range(10)]
    assert g_res.tokens == expected

    # Rejection sampling helper preserves exact target marginal distribution.
    p_true = np.array([0.55, 0.25, 0.15, 0.05])
    q_bad = np.array([0.10, 0.40, 0.30, 0.20])
    lg_p = np.log(p_true)
    lg_q = np.log(q_bad)
    counts = np.zeros(4, dtype=np.int64)
    s_res = spec_verify_dyadic_sample(
        [0],
        4000,
        draft_step_fn=lambda _c, _p: lg_q,
        target_verify_fn=lambda _c, d: np.tile(lg_p, (len(d) + 1, 1)),
        K=3,
        temp=1.0,
        seed=7,
    )
    for tok in s_res.tokens:
        counts[tok] += 1
    emp = counts / counts.sum()
    assert np.max(np.abs(emp - p_true)) < 0.03


def test_im048_qx_zero_never_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    import spur_math.dyadic_kv as dk

    # Force drafted token 0 to have qx == 0.0 and px == 0.0 across 1000 rounds.
    orig_default_rng = dk.np.random.default_rng

    class _ForcedRNG:
        def __init__(self, inner):
            self._inner = inner
            self._calls = 0

        def random(self):
            return self._inner.random()

        def choice(self, a, p=None):
            self._calls += 1
            if self._calls % 2 == 1:
                return 0
            return self._inner.choice(a, p=p)

    monkeypatch.setattr(dk.np.random, "default_rng", lambda seed=None: _ForcedRNG(orig_default_rng(seed)))
    draft_lg = np.array([-np.inf, 0.0, 0.0, 0.0], dtype=np.float64)
    target_lg = np.array([-np.inf, 1.0, 0.5, 0.0], dtype=np.float64)
    res = spec_verify_dyadic_sample(
        [1],
        1000,
        draft_step_fn=lambda _c, _p: draft_lg,
        target_verify_fn=lambda _c, d: np.tile(target_lg, (len(d) + 1, 1)),
        K=1,
        temp=1.0,
        seed=42,
    )
    assert res.drafted == 1000
    assert res.accepted == 0
    assert 0 not in res.tokens


def test_im048_hybrid_bounded_ram_and_exact_residual() -> None:
    rng = np.random.default_rng(2027)
    d, S, B, W_B, k_blocks, T = 16, 8, 16, 4, 2, 4096
    with HKVDyadicHybrid(d, S=S, B=B, W_B=W_B, k_blocks=k_blocks, compact_pos=False) as hyb:
        keys = rng.normal(0.0, 1.0, (T, d))
        vals = rng.normal(0.0, 1.0, (T, d))
        for j in range(T):
            hyb.push(keys[j], vals[j])
        assert len(hyb.dyadic.k0_exact) <= S + W_B * B
        assert len(hyb.dyadic.v_exact) <= S + W_B * B
        assert len(hyb.dyadic.k0_q3) <= S + W_B * B
        assert len(hyb.dyadic.v_q3) <= S + W_B * B
        assert len(hyb.dyadic.k0_exact) == 64
        assert hyb.pager.n_tok == 4032

        res = hyb.query(rng.normal(0.0, 1.0, d))
        assert res.mass_total == T
        assert res.bound_violations == 0

        # Historical query requiring evicted cold vectors fails explicitly.
        with pytest.raises(ValueError, match="evicted"):
            hyb.query(rng.normal(0.0, 1.0, d), t=200)

    # Check exact single-token residual after retrieving 15/16 tokens from one block.
    with HKVDyadicHybrid(16, S=0, B=16, W_B=1, k_blocks=1, l4_top_k=15, compact_pos=False) as hyb_small:
        for j in range(32):
            hyb_small.push(rng.normal(0.0, 1.0, 16), rng.normal(0.0, 1.0, 16))
        r_small = hyb_small.query(rng.normal(0.0, 1.0, 16))
        assert r_small.mass_total == 32
        assert r_small.bound_violations == 0
        assert sum(rb.m for rb in r_small.residual_buckets) == 1
        assert np.all(np.isfinite(r_small.output))


def test_im048_subtract_quantized_mu_no_mixing() -> None:
    rng = np.random.default_rng(314)
    d, S, B, W_B, k = 16, 0, 4, 1, 2
    cfg = DyadicKVConfig(
        d=d, S=S, B=B, W_B=W_B, k=k,
        use_quant=True, subtract_quantized_mu=True, g_b=GATE_OFF,
    )
    mem = DyadicKVMemory(cfg)
    for _ in range(4 * B):  # 3 cold blocks [0,4), [4,8), [8,12) and 1 hot [12,16)
        mem.push(rng.normal(0.0, 1.0, d), rng.normal(0.0, 1.0, d))
    res = mem.query(rng.normal(0.0, 1.0, d), g_b=GATE_OFF)
    cold_set = set(res.partition.cold_blocks)
    remaining = sorted(cold_set - set(res.selected_blocks))
    assert len(remaining) == 1
    b_start, b_end = remaining[0]
    kq = np.stack([mem.k0_q3[j] for j in range(b_start, b_end)], axis=0)
    vq = np.stack([mem.v_q3[j] for j in range(b_start, b_end)], axis=0)
    assert len(res.residual_buckets) == 1
    rb = res.residual_buckets[0]
    assert rb.m == B
    assert np.allclose(rb.k_bar, kq.mean(axis=0), atol=1e-12, rtol=1e-12)
    assert np.allclose(rb.v_bar, vq.mean(axis=0), atol=1e-12, rtol=1e-12)
    assert np.allclose(rb.raw_var, np.var(kq, axis=0), atol=1e-12, rtol=1e-12)

