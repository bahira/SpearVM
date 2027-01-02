"""Speculative decoding: exactness (identical to plain greedy) + acceptance."""
import numpy as np

from spur_math.spec_decode import greedy, greedy_cached, spec_greedy
from spur_math.transformer import MiniGPT


def _pair(dtype=np.float64):
    target = MiniGPT(vocab=7, ctx=24, d=8, heads=2, hidden=12, seed=1, dtype=dtype)
    draft = MiniGPT(vocab=7, ctx=24, d=4, heads=1, hidden=6, seed=2, dtype=dtype)
    chars = list("abcdefg")
    target.chars = draft.chars = chars
    return target, draft


def test_spec_greedy_is_exactly_plain_greedy():
    """The draft may never change the output: only how many target passes it
    takes to get there."""
    target, draft = _pair()
    for K in (1, 3, 5):
        ref = greedy(target, "abc", 18)
        got, stats = spec_greedy(target, draft, "abc", 18, K=K)
        assert got == ref, (K, got, ref)
        assert stats["accepted"] <= stats["drafted"]


def test_spec_greedy_f32():
    target, draft = _pair(np.float32)
    assert spec_greedy(target, draft, "abc", 12, K=3)[0] == greedy(target, "abc", 12)


def test_greedy_cached_is_exact():
    target, _ = _pair()
    assert greedy_cached(target, "abc", 18) == greedy(target, "abc", 18)


def test_build_draft_tree_invariants():
    from spur_math.spec_decode import build_draft_tree

    # Deterministic toy conditional logits favoring distinct tokens per parent.
    root_logits = np.array([3.0, 2.5, 0.2, -1.0, 1.8], dtype=np.float64)

    def step_fn(path):
        seed = sum((i + 1) * (t + 1) for i, t in enumerate(path))
        return np.random.default_rng(seed).normal(size=5)

    for K, top_b in [(0, 2), (1, 1), (8, 2), (6, 10)]:
        tree = build_draft_tree(root_logits, step_fn, K=K, top_b=top_b)
        ids = tree["ids"]
        parents = tree["parents"]
        draft_probs = tree["draft_probs"]
        path_probs = tree["path_probs"]
        anc_mask = tree["anc_mask"]

        M = len(ids)
        assert M == K + 1
        assert parents[0] == -1
        assert path_probs[0] == 1.0
        assert draft_probs[0] == 1.0
        assert anc_mask.shape == (M, M)

        # Topological order, connectivity, monotone path_probs, exact anc_mask.
        for i in range(1, M):
            assert 0 <= parents[i] < i
            assert 0.0 <= draft_probs[i] <= 1.0
            assert 0.0 <= path_probs[i] <= path_probs[parents[i]] + 1e-15

            expected_anc = np.zeros(M, dtype=bool)
            cur = i
            while cur != -1:
                expected_anc[cur] = True
                cur = int(parents[cur])
            assert expected_anc[0]
            assert np.array_equal(anc_mask[i], expected_anc)

    # Guard against empty/tiny vocab (< top_b) and K=0.
    tiny = build_draft_tree(np.array([0.1, 0.9]), lambda p: np.array([0.2, 0.8]), K=3, top_b=5)
    assert len(tiny["ids"]) == 4
    empty = build_draft_tree(np.array([0.1, 0.9]), lambda p: None, K=0, top_b=2)
    assert len(empty["ids"]) == 1
    assert empty["anc_mask"].tolist() == [[True]]


def test_drafter_vocab_shortlist():
    from spur_math.spec_decode import drafter_vocab_shortlist

    logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    orig = logits.copy()
    hot = [1, 3]
    masked = drafter_vocab_shortlist(logits, hot)

    assert np.array_equal(logits, orig)  # no mutation
    assert masked.dtype == np.float32
    for i in range(logits.size):
        if i in hot:
            assert np.isfinite(masked[i]) and masked[i] == logits[i]
        else:
            assert masked[i] == -np.inf

    # Empty shortlist masks everything cleanly.
    all_masked = drafter_vocab_shortlist(logits, [])
    assert np.all(all_masked == -np.inf)

    # Batched input preserves leading shape.
    batch = np.stack([logits, logits + 1.0])
    bmask = drafter_vocab_shortlist(batch, [0, 4])
    assert bmask.shape == batch.shape
    assert np.all(np.isfinite(bmask[:, [0, 4]]))
    assert np.all(bmask[:, [1, 2, 3]] == -np.inf)


def test_tree_forward_sibling_isolation():
    from spur_math.spec_decode import _init_kv, _tree_forward

    target, _ = _pair(np.float64)
    kv = _init_kv(target)
    target._forward(np.asarray([[0, 1, 2]]), kv=kv)

    def make_tree(sibling_tok):
        # Node 0: root; nodes 1, 2: siblings; node 3: child of 1; node 4: child of 2.
        anc = np.zeros((5, 5), dtype=bool)
        parents = np.array([-1, 0, 0, 1, 2], dtype=np.int64)
        for i in range(5):
            cur = i
            while cur != -1:
                anc[i, cur] = True
                cur = int(parents[cur])
        return {
            "ids": np.array([-1, 3, sibling_tok, 4, 5], dtype=np.int64),
            "parents": parents,
            "draft_probs": np.ones(5, dtype=np.float64),
            "path_probs": np.ones(5, dtype=np.float64),
            "anc_mask": anc,
        }

    lg_a, _, _ = _tree_forward(target, make_tree(0), kv)
    lg_b, _, _ = _tree_forward(target, make_tree(6), kv)
    # Branch 1 (nodes 1 and 3 -> rows 0 and 2) must be bit-identically unaffected by sibling node 2.
    assert np.array_equal(lg_a[0], lg_b[0])
    assert np.array_equal(lg_a[2], lg_b[2])
    # Branch 2 (node 2 -> row 1) must actually change.
    assert not np.array_equal(lg_a[1], lg_b[1])


def test_spec_tree_greedy_is_bit_identical_to_greedy():
    from spur_math.spec_decode import spec_tree_greedy

    for dtype in (np.float64, np.float32):
        target, draft = _pair(dtype)
        ref = greedy(target, "abc", 18)
        for K in (1, 3, 7):
            for top_b in (1, 2):
                for hot in (None, [0, 1, 2, 3], [5, 6], []):
                    got, stats = spec_tree_greedy(
                        target, draft, "abc", 18, K=K, top_b=top_b,
                        draft_hot_ids=hot,
                    )
                    assert got == ref, (dtype, K, top_b, hot, got, ref)
                    assert stats["drafted"] >= 0
                    assert 0 <= stats["accepted"] <= stats["drafted"]
                    assert stats["passes"] >= 1
                    assert np.isclose(
                        stats["mean_accepted_per_pass"],
                        stats["accepted"] / stats["passes"],
                    )


def test_spec_tree_greedy_self_draft_and_rope():
    from spur_math.spec_decode import spec_tree_greedy

    # Self-drafting must accept multiple tokens per pass while staying exact.
    target, _ = _pair(np.float64)
    ref = greedy(target, "abc", 18)
    got, stats = spec_tree_greedy(target, target, "abc", 18, K=8, top_b=2)
    assert got == ref
    assert stats["mean_accepted_per_pass"] >= 1.0

    # RoPE multi-layer model parity check.
    rope_t = MiniGPT(vocab=7, ctx=24, d=8, heads=2, hidden=12, seed=3,
                     dtype=np.float64, attn="ss", pos="rope")
    rope_d = MiniGPT(vocab=7, ctx=24, d=4, heads=1, hidden=6, seed=4,
                     dtype=np.float64, attn="ss", pos="rope")
    rope_t.chars = rope_d.chars = list("abcdefg")
    got_r, stats_r = spec_tree_greedy(rope_t, rope_d, "abc", 16, K=7, top_b=2)
    assert got_r == greedy(rope_t, "abc", 16)
    assert stats_r["passes"] >= 1


def test_spec_tree_sample_exact_tvd():
    from spur_math.spec_decode import (
        _logits_to_probs,
        _verify_tree_sample,
        build_draft_tree,
        drafter_vocab_shortlist,
    )

    vocab = 7
    temp = 0.8
    top_k = 5
    rng_logits = np.random.default_rng(123)
    target_root_logits = rng_logits.normal(scale=1.5, size=vocab)
    # Deliberately skewed/mismatched draft distribution (with shortlist).
    draft_root_logits = drafter_vocab_shortlist(
        np.array([2.5, -0.5, 2.0, 0.1, 1.2, -1.0, 3.0]),
        hot_ids=[0, 2, 4, 6],
    )

    def draft_step(path):
        return np.array([1.0, 0.5, -0.2, 2.0, 0.3, -1.0, 0.8])

    tree = build_draft_tree(draft_root_logits, draft_step, K=6, top_b=3)
    all_logits = rng_logits.normal(scale=1.5, size=(len(tree["ids"]), vocab))
    all_logits[0] = target_root_logits

    target_p = _logits_to_probs(target_root_logits, temp=temp, top_k=top_k)

    trials = 30_000
    counts = np.zeros(vocab, dtype=np.int64)
    rng = np.random.default_rng(999)
    for _ in range(trials):
        acc_nodes, bonus_tok = _verify_tree_sample(
            tree, all_logits, rng, temp=temp, top_k=top_k
        )
        first_tok = int(tree["ids"][acc_nodes[0]]) if acc_nodes else bonus_tok
        counts[first_tok] += 1

    emp_p = counts / float(trials)
    tvd = 0.5 * float(np.abs(emp_p - target_p).sum())
    assert tvd < 0.015, f"TVD too large: {tvd:.5f} (emp={emp_p}, target={target_p})"
    # Support outside top_k must have exact 0 empirical counts.
    assert np.all(counts[target_p == 0.0] == 0)


def test_spec_tree_sample_determinism_and_smoke():
    from spur_math.spec_decode import spec_tree_sample

    target, draft = _pair(np.float64)
    t1, s1 = spec_tree_sample(
        target, draft, "abc", 16, K=7, top_b=2, temp=0.9, top_k=5, seed=7
    )
    t2, s2 = spec_tree_sample(
        target, draft, "abc", 16, K=7, top_b=2, temp=0.9, top_k=5, seed=7
    )
    t3, _ = spec_tree_sample(
        target, draft, "abc", 16, K=7, top_b=2, temp=0.9, top_k=5, seed=8
    )
    assert t1 == t2
    assert s1 == s2
    assert t1 != t3
    assert len(t1) == 16
    assert all(0 <= tok < target.vocab for tok in t1)
    assert 0 <= s1["accepted"] <= s1["drafted"]
    assert s1["passes"] >= 1
    assert np.isclose(s1["mean_accepted_per_pass"], s1["accepted"] / s1["passes"])

    # Smoke test with shortlist and float32 models.
    t32, d32 = _pair(np.float32)
    out32, s32 = spec_tree_sample(
        t32, d32, "abc", 12, K=6, top_b=2, temp=1.1, top_k=0,
        draft_hot_ids=[0, 2, 4], seed=11,
    )
    assert len(out32) == 12
    assert all(0 <= tok < t32.vocab for tok in out32)
    assert 0 <= s32["accepted"] <= s32["drafted"]
    assert s32["passes"] >= 1


def test_im075_shortlist_parity_spec_greedy_and_masks():
    import pytest
    from spur_math.spec_decode import (
        _init_kv,
        _tree_forward,
        _verify_tree_sample,
        build_draft_tree,
        drafter_vocab_shortlist,
        spec_tree_greedy,
        spec_tree_sample,
    )

    logits = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    for bad_ids in ([-1], [4], [1.5], [True]):
        with pytest.raises(ValueError):
            drafter_vocab_shortlist(logits, bad_ids)

    # target/draft vocab and chars mismatch checks.
    target, draft = _pair()
    draft_bad_v = MiniGPT(vocab=8, ctx=24, d=4, heads=1, hidden=6, seed=2)
    draft_bad_v.chars = list("abcdefgh")
    draft_bad_c = MiniGPT(vocab=7, ctx=24, d=4, heads=1, hidden=6, seed=2)
    draft_bad_c.chars = list("abcdefZ")
    for fn in (spec_greedy, spec_tree_greedy, spec_tree_sample):
        with pytest.raises(ValueError, match="vocab"):
            fn(target, draft_bad_v, "abc", 4)
        with pytest.raises(ValueError, match="chars"):
            fn(target, draft_bad_c, "abc", 4)

    # spec_greedy on multi-layer, K=0, K=-1, window, and kv_int8.
    t_ml = MiniGPT(vocab=7, ctx=24, d=8, heads=2, hidden=12, seed=5, attn="ss", pos="rope")
    d_ml = MiniGPT(vocab=7, ctx=24, d=4, heads=1, hidden=6, seed=6, attn="ss", pos="rope")
    t_ml.chars = d_ml.chars = list("abcdefg")
    ref_ml = greedy(t_ml, "abc", 18)
    for K in (-1, 0, 3):
        got_ml, _ = spec_greedy(t_ml, d_ml, "abc", 18, K=K)
        assert got_ml == ref_ml

    t_win = MiniGPT(vocab=7, ctx=24, d=8, heads=2, hidden=12, seed=7, attn="ss", pos="rope", window=6)
    d_win = MiniGPT(vocab=7, ctx=24, d=4, heads=1, hidden=6, seed=8, attn="ss", pos="rope", window=6)
    t_win.chars = d_win.chars = list("abcdefg")
    assert spec_greedy(t_win, d_win, "abc", 18, K=3)[0] == greedy(t_win, "abc", 18)

    # Strict prob == 0.0 on masked positions even when unmasked logits are -1e32.
    for dt in (np.float32, np.float64):
        m, _ = _pair(dt)
        m.params["Wout"][:] = 0.0
        m.params["bout"][:] = 0.0
        kv = _init_kv(m)
        m._forward(np.asarray([[0, 1]]), kv=kv)
        # Build a 9-node tree (N=8 >= AVX2 lane width) with sibling isolation.
        parents = np.array([-1, 0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int64)
        anc = np.zeros((9, 9), dtype=bool)
        for i in range(9):
            cur = i
            while cur != -1:
                anc[i, cur] = True
                cur = int(parents[cur])
        tree = {
            "ids": np.array([-1, 1, 2, 3, 4, 5, 6, 0, 1], dtype=np.int64),
            "parents": parents,
            "draft_probs": np.ones(9, dtype=np.float64),
            "path_probs": np.ones(9, dtype=np.float64),
            "anc_mask": anc,
        }
        # Capture softmax weights by forcing unmasked scores to -1e32.
        import spur_math.spec_decode as sd

        orig_mm = sd.matmul_nt
        captured_pb = []

        def _spy_mm(a, b):
            out = orig_mm(a, b)
            # Score matrix is (N, T_all) = (8, 10)
            if a.ndim == 2 and b.ndim == 2 and a.shape == (8, 4) and b.shape == (10, 4):
                return np.full_like(out, -1e32)
            if a.ndim == 2 and a.shape == (8, 10):
                captured_pb.append(a.copy())
            return out

        sd.matmul_nt = _spy_mm
        try:
            lg, _, _ = _tree_forward(m, tree, kv)
        finally:
            sd.matmul_nt = orig_mm
        assert np.all(np.isfinite(lg))
        assert captured_pb, "Expected captured attention probabilities"
        tree_future = ~anc[1:, 1:]
        prefix_unmasked = np.zeros((8, 2), dtype=bool)
        masked = np.concatenate([prefix_unmasked, tree_future], axis=1)
        for pb in captured_pb:
            assert np.all(pb[masked] == 0.0)
            assert np.all(pb[~masked] > 0.0)

    # Clean ValueError on all -inf target logits instead of NumPy's prob-sum error.
    tree = build_draft_tree(np.array([1.0, 0.0, 0.0]), lambda _p: None, K=1, top_b=1)
    all_neg_inf = np.full((len(tree["ids"]), 3), -np.inf, dtype=np.float64)
    with pytest.raises(ValueError, match="zero-sum"):
        _verify_tree_sample(tree, all_neg_inf, np.random.default_rng(0))

    # spec_tree_sample with all -inf target logits (K=0 fallback path).
    t_inf, d_inf = _pair()
    t_inf.params["bout"][:] = -np.inf
    with pytest.raises(ValueError, match="zero-sum"):
        spec_tree_sample(t_inf, d_inf, "abc", 3, K=0, seed=0)


