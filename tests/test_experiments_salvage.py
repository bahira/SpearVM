"""Tests for salvaged bahira/experiments primitives in SpearVM."""
import numpy as np
import pytest

import spur_math as sm
from spur_math.bf16_codec import compress, compressed_size, predict_top7_ratio
from spur_math.shortlist import shortlist_argmax


def test_histogram_softmax_exact_vs_brute():
    rng = np.random.default_rng(0)
    N, D, B, K = 4096, 16, 32, 64
    scale = 1.0 / np.sqrt(D)
    C = rng.standard_normal((B, D)) * scale
    F = rng.standard_normal((K, D)) * scale
    b_true = rng.integers(0, B, N)
    c_true = rng.integers(0, K, N)
    X = C[b_true] + F[c_true] + 0.01 * scale * rng.standard_normal((N, D))

    idx = sm.ResidualQuantIndex.encode(X, C, F, chunk_size=1024)
    q = rng.standard_normal(D) * scale
    beta = 1.5
    scores = beta * ((C[idx.b_enc] @ q) + (F[idx.c_enc] @ q))
    m_ref = float(scores.max())
    lnz_ref = m_ref + float(np.log(np.exp(scores - m_ref).sum()))

    res_exact = idx.query_thermo(q, beta=beta, delta_cut=np.inf)
    assert res_exact["max_score"] == pytest.approx(m_ref / beta, rel=0.0, abs=1e-13)
    assert res_exact["lnZ"] == pytest.approx(lnz_ref, rel=0.0, abs=1e-12)
    assert res_exact["exp_evals"] < res_exact["brute_exp_evals"]

    res_cut = idx.query_thermo(q, beta=beta, delta_cut=28.0)
    assert abs(res_cut["lnZ"] - lnz_ref) < 1e-9
    assert res_cut["exp_evals"] <= res_exact["exp_evals"]


def test_predict_top7_ratio_exact_byte_match():
    rng = np.random.default_rng(1)
    n = 8192
    f32 = rng.standard_normal(n).astype(np.float32)
    bf16_gauss = (f32.view(np.uint32) >> 16).astype(np.uint16)
    bf16_const = np.full(n, 0x3F80, dtype=np.uint16)
    bf16_rand_exp = rng.integers(0, 65536, size=n, dtype=np.uint16)
    bf16_unif = (rng.uniform(-1.0, 1.0, n).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)

    for arr in (bf16_gauss, bf16_const, bf16_rand_exp, bf16_unif):
        pred = predict_top7_ratio(arr)
        actual = compressed_size(compress(arr))
        assert pred["predicted_bytes"] == actual
        assert pred["predicted_ratio"] == pytest.approx(actual / arr.nbytes, abs=1e-15)

    assert predict_top7_ratio(bf16_const)["exponent_entropy_bits"] == 0.0
    assert predict_top7_ratio(bf16_rand_exp)["would_fallback_raw"] is True


def test_e8_roots_4design_and_conway_sloane_decoder():
    R = sm.e8_roots()
    assert R.shape == (240, 8)
    assert np.allclose(np.sum(R * R, axis=1), 2.0, atol=1e-15)
    assert np.max(np.abs(R.T @ R - 60.0 * np.eye(8))) < 1e-12

    rng = np.random.default_rng(2)
    # Build brute-force E8 lattice inside [-2, 2]^8
    grid = np.indices((5,) * 8).reshape(8, -1).T.astype(np.float64) - 2.0
    even = grid[(np.sum(grid, axis=1).astype(np.int64) & 1) == 0]
    lattice = np.vstack([even, even + 0.5])

    queries = rng.uniform(-1.0, 1.0, size=(5, 8))
    batched = sm.project_e8(queries)
    for i in range(5):
        single = sm.project_e8(queries[i])
        assert np.array_equal(single, batched[i])
        d_fast = float(np.linalg.norm(queries[i] - single))
        d_brute = float(np.linalg.norm(queries[i] - lattice, axis=1).min())
        assert abs(d_fast - d_brute) < 1e-12
        assert float(np.linalg.norm(lattice - single, axis=1).min()) < 1e-12


def test_cardano_3x3_vs_lapack():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((2000, 3, 3))
    A = 0.5 * (A + np.swapaxes(A, -1, -2))
    A[0] = np.eye(3)
    A[1] = np.zeros((3, 3))
    A[2] = np.diag([2.0, 2.0, -1.0])

    got = sm.eigvalsh_3x3_cardano(A)
    ref = np.linalg.eigvalsh(A)
    assert np.all(np.isfinite(got))
    assert float(np.max(np.abs(got - ref))) < 1e-12
    assert np.allclose(sm.eigvalsh_3x3_cardano(A[2]), [-1.0, 2.0, 2.0], atol=1e-12)


def test_wasserstein1_1d_matches_sorted_coupling():
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 1.0, 500)
    y = rng.uniform(0.2, 1.4, 500)
    w_exact = sm.wasserstein1_1d(x, y)
    w_coupled = float(np.mean(np.abs(np.sort(x) - np.sort(y))))
    assert abs(w_exact - w_coupled) < 1e-12
    # Unequal sample sizes: shift by constant c gives W1 == |c|
    assert abs(sm.wasserstein1_1d(np.array([0.0, 1.0]), np.array([3.0, 3.0, 4.0, 4.0])) - 3.0) < 1e-12


def test_procrustes_adjoint_and_boilerplate_strip():
    rng = np.random.default_rng(5)
    D = 32
    Q_mat, _ = np.linalg.qr(rng.standard_normal((D, D)))
    scale_true = 1.85
    A = rng.standard_normal((128, D))
    B = scale_true * (A @ Q_mat)

    R_fit, s_fit, orth_err = sm.procrustes_align(A, B)
    assert orth_err < 1e-12
    assert abs(s_fit - scale_true) < 1e-12
    assert float(np.linalg.norm(R_fit - Q_mat)) < 1e-12

    k_tgt = rng.standard_normal((20, D))
    q_src = scale_true * (rng.standard_normal(D) @ Q_mat)
    q_adj = sm.adjoint_query(q_src, R_fit, scale=1.0 / s_fit)
    # <q_src, scale_true * k_tgt @ Q_mat> == scale_true * <q_adj, k_tgt>
    lhs = (scale_true * (k_tgt @ Q_mat)) @ q_src
    rhs = (scale_true ** 2) * (k_tgt @ q_adj)
    assert float(np.max(np.abs(lhs - rhs))) < 1e-10

    # P8 boilerplate suffix trap vs stripped mean pool
    stem_a = np.r_[np.ones(16), np.zeros(16)]
    stem_b = np.r_[np.zeros(16), np.ones(16)]
    suf = np.full((4, 32), 10.0)
    seq_a = np.vstack([np.tile(stem_a, (8, 1)), suf])
    seq_b = np.vstack([np.tile(stem_b, (8, 1)), suf])
    cos_fn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    assert cos_fn(seq_a[-4:].mean(0), seq_b[-4:].mean(0)) > 0.99
    assert abs(cos_fn(sm.strip_boilerplate_mean_pool(seq_a, 4),
                      sm.strip_boilerplate_mean_pool(seq_b, 4))) < 1e-12
    with pytest.raises(ValueError):
        sm.strip_boilerplate_mean_pool(seq_a, 12)


def test_shortlist_exact_election_winners_curse_and_flat_scores():
    """I-09 / N-06 regression: shortlist_argmax must never elect an int8
    winner's-curse overestimate and must grow K on flat/near-tied scores."""
    rng = np.random.default_rng(7)
    B, T, H, Hkv, dh, T_all = 1, 4, 2, 1, 32, 64
    scale = 1.0 / np.sqrt(dh)
    # Near-flat keys around a shared direction with tiny perturbations
    base = rng.standard_normal((1, 1, 1, dh)).astype(np.float32) * 3.0
    k = base + rng.standard_normal((B, T_all, Hkv, dh)).astype(np.float32) * 0.05
    q = rng.standard_normal((B, T, H, dh)).astype(np.float32)

    res = shortlist_argmax(q, k, scale=scale, K0=4, t_past=T_all - T)
    assert res["certified"].all()
    for h in range(H):
        scores = (q[0, :, h] @ k[0, :, 0].T) * scale
        for t in range(T):
            vis_lim = (T_all - T) + t + 1
            exact_arg = int(np.argmax(scores[t, :vis_lim]))
            assert int(res["argmax"][0, h, t]) == exact_arg
