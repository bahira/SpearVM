"""Tests for SimpleLoop mechanisms in spur_math.loop_spec."""
import numpy as np
import pytest

from spur_math.loop_spec import (
    LFlashModeChooser,
    LoopedMiniLM,
    _zero_safe_gated_add,
    greedy_looped,
    retrofit_dense_to_looped,
    segmented_block_attention,
    spec_lflash_greedy,
    spec_lflash_sample,
)
from spur_math.spec_decode import _logits_to_probs
from spur_math.transformer import MiniGPT


def _make_dense(attn="s", pos="learned", dtype=np.float64, seed=1):
    m = MiniGPT(
        vocab=11, ctx=32, d=8, heads=2, hidden=16, seed=seed,
        dtype=dtype, attn=attn, pos=pos,
    )
    m.chars = list("abcdefghijk")
    return m


def _make_looped(
    kv_policy="per_loop", pos="learned", dtype=np.float64, max_loops=4, seed=7
):
    return LoopedMiniLM(
        vocab=11, ctx=32, d=8, heads=2, hidden=16,
        n_prelude=1, n_loop=2, n_coda=1,
        max_loops=max_loops, kv_policy=kv_policy,
        seed=seed, dtype=dtype, pos=pos,
        chars=list("abcdefghijk"),
    )


@pytest.mark.parametrize("attn", ["s", "ssss"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(topology="residual"),
        dict(topology="residual", token_gates=True),
        dict(topology="residual", lora_rank=4),
        dict(topology="residual", token_gates=True, lora_rank=4),
        dict(topology="restart"),
        dict(topology="restart", message_rank=4),
        dict(topology="restart", message_rank=4, token_gates=True, lora_rank=2),
    ],
)
def test_retrofit_zero_init_bit_identical(attn, dtype, kwargs):
    dense = _make_dense(attn=attn, dtype=dtype, seed=3)
    idx = np.array([[0, 3, 7, 2, 10, 4]], dtype=np.int64)
    ref = dense.predict_logits(idx)

    lm = retrofit_dense_to_looped(dense, max_loops=4, gate_init=0.0, **kwargs)
    for r in range(1, 5):
        got = lm.predict_logits(idx, num_loops=r)
        diff = float(np.max(np.abs(got - ref)))
        assert diff == 0.0, (attn, dtype, kwargs, r, diff)
        assert got.dtype == ref.dtype


def test_retrofit_slicing_rope_and_nonzero_gates():
    # RoPE multi-layer slicing [1, 3) with zero-init identity.
    dense_rope = _make_dense(attn="ssss", pos="rope", dtype=np.float64, seed=5)
    idx = np.array([[1, 2, 4, 8, 5]], dtype=np.int64)
    ref_rope = dense_rope.predict_logits(idx)
    for sl in [(None, None), (0, 4), (1, 2), (2, 4)]:
        lm = retrofit_dense_to_looped(
            dense_rope, loop_start=sl[0], loop_end=sl[1],
            max_loops=3, gate_init=0.0, lora_rank=2, token_gates=True,
        )
        for r in (1, 2, 3):
            assert float(np.max(np.abs(lm.predict_logits(idx, num_loops=r) - ref_rope))) == 0.0

    # Non-zero gate_init leaves r=1 identical to dense and perturbs r>=2.
    dense = _make_dense(attn="ss", dtype=np.float64, seed=9)
    ref = dense.predict_logits(idx)
    for topo in ("residual", "restart"):
        lm = retrofit_dense_to_looped(
            dense, max_loops=3, gate_init=0.25,
            topology=topo, message_rank=4, token_gates=True, lora_rank=2,
        )
        assert float(np.max(np.abs(lm.predict_logits(idx, num_loops=1) - ref))) == 0.0
        assert float(np.max(np.abs(lm.predict_logits(idx, num_loops=2) - ref))) > 1e-6

    # Verify parameter initialization contracts.
    lm_res = retrofit_dense_to_looped(
        dense, max_loops=3, gate_init=0.0, lora_rank=3, token_gates=True, topology="residual"
    )
    bound = 1.0 / np.sqrt(dense.d)
    assert np.all(lm_res.retrofit_params["w_tok.0"] == 0.0)
    assert np.all(lm_res.retrofit_params["lora_B.0.0"] == 0.0)
    assert np.all(np.abs(lm_res.retrofit_params["lora_A.0.0"]) <= bound + 1e-12)
    # Even if lora_B is mutated nonzero, zero gate preserves exact bit identity.
    lm_res.retrofit_params["lora_B.0.0"][:] = 0.5
    assert float(np.max(np.abs(lm_res.predict_logits(idx, num_loops=3) - ref))) == 0.0

    lm_rst = retrofit_dense_to_looped(
        dense, max_loops=3, gate_init=0.0, message_rank=3, topology="restart"
    )
    assert np.all(lm_rst.retrofit_params["forget.0"] == 0.0)
    assert np.all(lm_rst.retrofit_params["gain.0"] == 0.0)

    # Zero-safe gate prevents 0.0 * inf = NaN and -0.0 sign flip.
    base = np.array([1.0, -0.0, 2.5], dtype=np.float32)
    delta = np.array([np.inf, -np.inf, np.nan], dtype=np.float32)
    gate = np.zeros(3, dtype=np.float32)
    out = _zero_safe_gated_add(base, gate, delta)
    assert out.tobytes() == base.tobytes()
    part_gate = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    part_delta = np.array([np.inf, 3.0, np.nan], dtype=np.float32)
    part_out = _zero_safe_gated_add(np.array([1.0, 2.0, 3.0], dtype=np.float32), part_gate, part_delta)
    assert np.array_equal(part_out, np.array([1.0, 5.0, 3.0], dtype=np.float32))


@pytest.mark.parametrize("kv_policy", ["per_loop", "last_loop"])
@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_looped_minilm_split_resume_and_kv_policy(kv_policy, pos):
    m = _make_looped(kv_policy=kv_policy, pos=pos, dtype=np.float64, max_loops=4)
    idx = np.array([[0, 2, 5, 1, 9, 3]], dtype=np.int64)
    s0 = m.prelude(idx)
    R = 4
    full = m.run_loops(s0, 0, R)
    for k in range(R + 1):
        split = m.run_loops(m.run_loops(s0, 0, k), k, R)
        diff = float(np.max(np.abs(split - full)))
        assert diff == 0.0, (kv_policy, pos, k, diff)

    # Loop step does not depend on whether r is the final loop.
    step0_standalone = m.loop_step(s0, 0)
    assert float(np.max(np.abs(step0_standalone - m.run_loops(s0, 0, 1)))) == 0.0

    # KV footprint check.
    kv = m.init_kv(num_loops=R)
    if kv_policy == "per_loop":
        assert len(kv["loop"]) == R
        # Exact incremental KV equivalence.
        lg_full = m.predict_logits(idx, num_loops=R)
        lg_prefill = m.predict_logits(idx[:, :4], num_loops=R, kv=kv)
        lg_step1 = m.predict_logits(idx[:, 4:5], num_loops=R, kv=kv)
        lg_step2 = m.predict_logits(idx[:, 5:6], num_loops=R, kv=kv)
        lg_kv = np.concatenate([lg_prefill, lg_step1, lg_step2], axis=1)
        assert float(np.max(np.abs(lg_kv - lg_full))) < 1e-12
    else:
        assert len(kv["loop"]) == m.n_loop


@pytest.mark.parametrize("topology", ["residual", "restart"])
def test_retrofitted_split_resume_active_gates(topology):
    dense = _make_dense(attn="ssss", dtype=np.float64, seed=12)
    lm = retrofit_dense_to_looped(
        dense, max_loops=4, gate_init=0.3,
        topology=topology, message_rank=4, token_gates=True, lora_rank=2,
    )
    # Activate LoRA B weights to exercise every branch across splits.
    for key in lm.retrofit_params:
        if key.startswith("lora_B."):
            lm.retrofit_params[key][:] = 0.05
    idx = np.array([[1, 4, 2, 7, 3]], dtype=np.int64)
    s0 = lm.prelude(idx)
    full = lm.run_loops(s0, 0, 4)
    for k in range(5):
        split = lm.run_loops(lm.run_loops(s0, 0, k), k, 4)
        diff = float(np.max(np.abs(split - full)))
        assert diff == 0.0, (topology, k, diff)

    # Also verify split-resume with per_loop KV cache.
    kv_full = lm.init_kv(num_loops=4)
    s0_full = lm.prelude(idx, kv=kv_full)
    out_full = lm.run_loops(s0_full, 0, 4, kv=kv_full)

    kv_split = lm.init_kv(num_loops=4)
    s0_split = lm.prelude(idx, kv=kv_split)
    out_split = lm.run_loops(lm.run_loops(s0_split, 0, 2, kv=kv_split), 2, 4, kv=kv_split)
    assert float(np.max(np.abs(out_split - out_full))) == 0.0


def test_lflash_mode_chooser_bandit():
    c = LFlashModeChooser()
    assert c.WINDOW == 32
    assert c.MIN_SAMPLES == 8
    assert c.EXPLORE == 16
    assert c.bucket(0) == 0
    assert c.bucket(1) == 1
    assert c.bucket(2) == 2
    assert c.bucket(4) == 3
    assert c.bucket(15) == 4
    assert c.bucket(16) == 5

    # Invalid observations are ignored cleanly.
    c.record(4, "hierarchy", 10, 0.0)
    c.record(4, "hierarchy", 0, 1.0)
    c.record(4, "hierarchy", float("nan"), 1.0)
    assert c.rate(c.bucket(4), "hierarchy") == 0.0

    # Warmup fills MIN_SAMPLES for both modes.
    for _ in range(8):
        m = c.pick(4)
        c.record(4, m, 10, 1.0 if m == "hierarchy" else 2.0)
    for _ in range(8):
        m = c.pick(4)
        c.record(4, m, 10, 1.0 if m == "hierarchy" else 2.0)

    b = c.bucket(4)
    assert np.isclose(c.rate(b, "hierarchy"), 10.0)
    assert np.isclose(c.rate(b, "single"), 5.0)

    picks = [c.pick(4) for _ in range(32)]
    assert picks.count("hierarchy") == 30
    assert picks.count("single") == 2  # re-explore every 16 calls

    # Sliding window of size 32 adapts when workload flips.
    for _ in range(32):
        c.record(4, "single", 40, 1.0)
    assert np.isclose(c.rate(b, "single"), 40.0)
    post_picks = [c.pick(4) for _ in range(16)]
    assert post_picks.count("single") == 15


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("h,hkv", [(2, 2), (4, 2)])
def test_segmented_block_attention_exact(dtype, h, hkv):
    rng = np.random.default_rng(42)
    B, T_blk, dh = 2, 4, 6
    scale = 1.0 / np.sqrt(dh)
    mem_len, prefix_len = 5, 8

    q = rng.standard_normal((B, T_blk, h, dh)).astype(dtype)
    k = rng.standard_normal((B, T_blk, hkv, dh)).astype(dtype)
    v = rng.standard_normal((B, T_blk, hkv, dh)).astype(dtype)
    mk = rng.standard_normal((B, mem_len, hkv, dh)).astype(dtype)
    mv = rng.standard_normal((B, mem_len, hkv, dh)).astype(dtype)
    sk_full = rng.standard_normal((B, prefix_len, hkv, dh)).astype(dtype)
    sv_full = rng.standard_normal((B, prefix_len, hkv, dh)).astype(dtype)

    tol = 1e-13 if dtype == np.float64 else 1e-6

    for committed_len in (0, 3, 5, 8):
        p_len = max(committed_len, prefix_len) if committed_len <= 5 else committed_len
        mem_kv = (mk, mv) if committed_len <= mem_len and committed_len > 0 else None
        if committed_len > mem_len:
            mk_big = rng.standard_normal((B, committed_len, hkv, dh)).astype(dtype)
            mv_big = rng.standard_normal((B, committed_len, hkv, dh)).astype(dtype)
            mem_kv = (mk_big, mv_big)
        else:
            mk_big, mv_big = mk, mv
        sh_kv = (sk_full, sv_full) if p_len > committed_len else None

        got = segmented_block_attention(
            q, k, v, mem_kv, sh_kv, committed_len, p_len, scale
        )

        # Manual reference over concatenated segments.
        ks = []
        vs = []
        if committed_len > 0:
            ks.append(mk_big[:, :committed_len])
            vs.append(mv_big[:, :committed_len])
        if p_len > committed_len:
            ks.append(sk_full[:, committed_len:p_len])
            vs.append(sv_full[:, committed_len:p_len])
        ks.append(k)
        vs.append(v)
        k_cat = np.concatenate(ks, axis=1).astype(np.float64)
        v_cat = np.concatenate(vs, axis=1).astype(np.float64)
        q64 = q.astype(np.float64)
        ref = np.empty((B, T_blk, h, dh), dtype=np.float64)
        group = h // hkv
        for b in range(B):
            for hh in range(h):
                hk = hh // group
                s = (q64[b, :, hh] @ k_cat[b, :, hk].T) * scale
                for i in range(T_blk):
                    s[i, p_len + i + 1:] = -np.inf
                ex = np.exp(s - s.max(axis=-1, keepdims=True))
                pb = ex / ex.sum(axis=-1, keepdims=True)
                ref[b, :, hh] = pb @ v_cat[b, :, hk]
        assert float(np.max(np.abs(got - ref))) < tol

    # Pre-sliced shallow_kv segment matches full-length shallow_kv.
    got_full = segmented_block_attention(
        q, k, v, (mk, mv), (sk_full, sv_full), 3, 8, scale
    )
    got_seg = segmented_block_attention(
        q, k, v, (mk, mv), (sk_full[:, 3:8], sv_full[:, 3:8]), 3, 8, scale
    )
    assert np.array_equal(got_full, got_seg)

    with pytest.raises(ValueError):
        segmented_block_attention(q, k, v, (mk, mv), (sk_full, sv_full), 5, 3, scale)


@pytest.mark.parametrize("kv_policy", ["per_loop", "last_loop"])
@pytest.mark.parametrize("block_size", [1, 2, 4, 6])
@pytest.mark.parametrize("num_loops", [2, 3, 4])
def test_spec_lflash_greedy_exact_equivalence(kv_policy, block_size, num_loops):
    m = _make_looped(kv_policy=kv_policy, dtype=np.float64, max_loops=4, seed=17)
    seed_ids = [1, 3, 5]
    n_tokens = 16
    ref = greedy_looped(m, seed_ids, n_tokens, num_loops=num_loops)

    got, stats = spec_lflash_greedy(
        m, seed_ids, n_tokens, num_loops=num_loops,
        shallow_loops=1, block_size=block_size,
    )
    assert got == ref, (kv_policy, block_size, num_loops, got, ref)
    assert 0 <= stats["accepted"] <= stats["drafted"]
    assert stats["deep_loop_visits_saved"] >= 0
    assert (
        stats["deep_loop_visits"] + stats["deep_loop_visits_saved"]
        <= stats["drafted"] * (num_loops - 1)
    )
    assert sum(stats["mode_counts"].values()) >= 0


def test_spec_lflash_greedy_saves_deep_visits_and_chooser():
    # Use a retrofitted model with active non-zero gates so shallow vs deep diverge.
    dense = _make_dense(attn="ss", dtype=np.float64, seed=21)
    m = retrofit_dense_to_looped(
        dense, max_loops=4, gate_init=0.8,
        topology="residual", lora_rank=2, token_gates=True, kv_policy="per_loop",
    )
    seed_ids = [0, 2, 4]
    n_tokens = 18
    ref = greedy_looped(m, seed_ids, n_tokens, num_loops=4)

    # Deliberately mismatched drafter exercises both d0 rejection and dead-suffix cut.
    def bad_draft_fn(hist, k):
        return [(hist[-1] + j + 1) % m.vocab for j in range(k)]

    got_bad, stats_bad = spec_lflash_greedy(
        m, seed_ids, n_tokens, num_loops=4, shallow_loops=1,
        block_size=4, draft_fn=bad_draft_fn,
    )
    assert got_bad == ref
    assert stats_bad["deep_loop_visits_saved"] > 0

    # Also test self-drafting with LFlashModeChooser and RoPE float32 model.
    chooser = LFlashModeChooser()
    m_rope = _make_looped(kv_policy="per_loop", pos="rope", dtype=np.float32, max_loops=4, seed=23)
    ref_rope = greedy_looped(m_rope, [2, 4, 6], 18, num_loops=4)
    got_rope, stats_rope = spec_lflash_greedy(
        m_rope, [2, 4, 6], 18, num_loops=4, shallow_loops=1,
        block_size=4, chooser=chooser,
    )
    assert got_rope == ref_rope
    assert stats_rope["mode_counts"]["hierarchy"] + stats_rope["mode_counts"]["single"] > 0


def test_spec_lflash_sample_tvd_and_determinism():
    m = _make_looped(kv_policy="per_loop", dtype=np.float64, max_loops=4, seed=31)
    seed_ids = [0, 2, 5]
    t1, s1 = spec_lflash_sample(
        m, seed_ids, 14, num_loops=4, shallow_loops=1, block_size=4,
        temp=0.9, top_k=6, seed=101,
    )
    t2, s2 = spec_lflash_sample(
        m, seed_ids, 14, num_loops=4, shallow_loops=1, block_size=4,
        temp=0.9, top_k=6, seed=101,
    )
    t3, _ = spec_lflash_sample(
        m, seed_ids, 14, num_loops=4, shallow_loops=1, block_size=4,
        temp=0.9, top_k=6, seed=102,
    )
    assert t1 == t2 and s1 == s2
    assert t1 != t3
    assert len(t1) == 14
    assert 0 <= s1["accepted"] <= s1["drafted"]

    # Exact marginal TVD at position 0 under a skewed/mismatched proposal.
    temp = 0.85
    top_k = 5
    target_logits0 = m.predict_logits(np.asarray([seed_ids], dtype=np.int64), num_loops=4)[0, -1]
    target_p = _logits_to_probs(target_logits0, temp=temp, top_k=top_k)

    skew_q = np.array([0.40, 0.05, 0.30, 0.02, 0.15, 0.01, 0.02, 0.01, 0.02, 0.01, 0.01])
    skew_q /= skew_q.sum()

    trials = 4000
    counts = np.zeros(m.vocab, dtype=np.int64)
    rng_d = np.random.default_rng(777)

    def skewed_draft(hist, k):
        toks = [int(rng_d.choice(m.vocab, p=skew_q)) for _ in range(k)]
        probs = [skew_q for _ in range(k)]
        return toks, probs

    for trial in range(trials):
        toks, _ = spec_lflash_sample(
            m, seed_ids, 2, num_loops=4, shallow_loops=1, block_size=2,
            temp=temp, top_k=top_k, draft_fn=skewed_draft, seed=5000 + trial,
        )
        counts[toks[0]] += 1

    emp_p = counts / float(trials)
    tvd = 0.5 * float(np.abs(emp_p - target_p).sum())
    assert tvd < 0.03, f"TVD too large: {tvd:.5f} (emp={emp_p}, target={target_p})"
    assert np.all(counts[target_p == 0.0] == 0)


def test_im096_last_loop_split_resume_with_active_kv():
    idx_prefill = np.array([[1, 2, 3]], dtype=np.int64)
    idx_next = np.array([[4, 5, 6]], dtype=np.int64)

    # LoopedMiniLM with active last_loop KV (both empty and non-empty prefix).
    m = _make_looped(kv_policy="last_loop", pos="rope", dtype=np.float64, max_loops=3, seed=11)
    for prefill in (False, True):
        kv_full = m.init_kv(num_loops=3)
        kv_split = m.init_kv(num_loops=3)
        if prefill:
            m.predict_logits(idx_prefill, num_loops=3, kv=kv_full)
            m.predict_logits(idx_prefill, num_loops=3, kv=kv_split)
        s0_f = m.prelude(idx_next, kv=kv_full)
        s0_s = m.prelude(idx_next, kv=kv_split)
        out_full = m.run_loops(s0_f, 0, 3, kv=kv_full)
        mid = m.run_loops(s0_s, 0, 1, kv=kv_split)
        # Intermediate split must not mutate kv["loop"] prematurely.
        expected_pos = idx_prefill.shape[1] if prefill else 0
        assert kv_split["loop"][0]["pos"] == expected_pos
        out_split = m.run_loops(mid, 1, 3, kv=kv_split)
        assert float(np.max(np.abs(out_split - out_full))) == 0.0
        assert kv_split["loop"][0]["pos"] == kv_full["loop"][0]["pos"]
        assert np.array_equal(kv_split["loop"][0]["k"], kv_full["loop"][0]["k"])

    # RetrofittedLoopedMiniGPT (both residual and restart) with active last_loop KV.
    dense = _make_dense(attn="ssss", pos="rope", dtype=np.float64, seed=13)
    for topo in ("residual", "restart"):
        lm = retrofit_dense_to_looped(
            dense, max_loops=3, gate_init=0.3,
            topology=topo, message_rank=4, kv_policy="last_loop",
        )
        kv_full = lm.init_kv(num_loops=3)
        kv_split = lm.init_kv(num_loops=3)
        lm.predict_logits(idx_prefill, num_loops=3, kv=kv_full)
        lm.predict_logits(idx_prefill, num_loops=3, kv=kv_split)
        s0_f = lm.prelude(idx_next, kv=kv_full)
        s0_s = lm.prelude(idx_next, kv=kv_split)
        out_full = lm.run_loops(s0_f, 0, 3, kv=kv_full)
        out_split = lm.run_loops(lm.run_loops(s0_s, 0, 1, kv=kv_split), 1, 3, kv=kv_split)
        assert float(np.max(np.abs(out_split - out_full))) == 0.0
        assert np.array_equal(kv_split["loop"][0]["k"], kv_full["loop"][0]["k"])


def test_im096_sliding_window_and_validation_guards():
    from spur_math.loop_spec import _residual_sample

    dense_w = MiniGPT(
        vocab=11, ctx=32, d=8, heads=2, hidden=16, seed=15,
        dtype=np.float64, attn="ss", pos="rope", window=8,
    )
    dense_w.chars = list("abcdefghijk")
    lm_w = retrofit_dense_to_looped(dense_w, max_loops=3, gate_init=0.2, kv_policy="per_loop")
    seed_ids = [1, 2, 3, 4]
    ref = greedy_looped(lm_w, seed_ids, 24, num_loops=3)
    got, stats = spec_lflash_greedy(lm_w, seed_ids, 24, num_loops=3, shallow_loops=1, block_size=4)
    assert got == ref
    assert stats["passes"] > 0

    toks_s, stats_s = spec_lflash_sample(
        lm_w, seed_ids, 24, num_loops=3, shallow_loops=1, block_size=4, temp=0.9, seed=5
    )
    assert len(toks_s) == 24
    assert stats_s["passes"] > 0

    # draft_fn / draft_probs validation failures.
    m = _make_looped(kv_policy="per_loop", dtype=np.float64, max_loops=3, seed=19)
    good_q = np.full(m.vocab, 1.0 / m.vocab, dtype=np.float64)
    with pytest.raises(ValueError, match="out of range"):
        spec_lflash_greedy(m, [0, 1], 4, num_loops=3, draft_fn=lambda _h, k: [-1] * k)
    with pytest.raises(ValueError, match="out of range"):
        spec_lflash_sample(m, [0, 1], 4, num_loops=3, draft_fn=lambda _h, k: ([m.vocab] * k, [good_q] * k))
    with pytest.raises(ValueError, match="draft_probs"):
        spec_lflash_sample(m, [0, 1], 4, num_loops=3, draft_fn=lambda _h, k: ([0] * k, [good_q]))
    with pytest.raises(ValueError, match="sum to 1.0"):
        spec_lflash_sample(
            m, [0, 1], 4, num_loops=3,
            draft_fn=lambda _h, k: ([0] * k, [np.zeros(m.vocab)] * k),
        )
    with pytest.raises(ValueError, match="empty"):
        spec_lflash_sample(m, [0, 1], 4, num_loops=3, draft_fn=lambda _h, k: ([], []))

    # Clean ValueError on zero-sum / all -inf logits instead of NumPy prob-sum error.
    with pytest.raises(ValueError, match="zero-sum"):
        _residual_sample(np.zeros(m.vocab), np.zeros(m.vocab), np.random.default_rng(0))

    m_inf = _make_looped(kv_policy="per_loop", dtype=np.float64, max_loops=3, seed=21)
    m_inf.bout[:] = -np.inf
    with pytest.raises(ValueError, match="zero-sum"):
        spec_lflash_sample(m_inf, [0, 1], 2, num_loops=3, shallow_loops=1, block_size=2)

