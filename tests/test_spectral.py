"""Spectral null matching, participation ratio and collapse-vs-erasure."""
import numpy as np

from spur_math.spectral import (mp_eigs, participation_ratio, regime_audit,
                                spectral_report)


def _gaussian(N, d, seed=1):
    return np.random.default_rng(seed).standard_normal((N, d))


def _low_rank(N, d, rank=4, noise=0.05, seed=2):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((N, rank)) @ rng.standard_normal((rank, d))
            + noise * rng.standard_normal((N, d)))


def test_participation_ratio_examples():
    assert participation_ratio([1, 1, 1, 1]) == 4
    assert participation_ratio([2, 0, 0, 0]) == 1
    assert participation_ratio([0, 0]) == 0


def test_isotropic_gaussian_matches_null():
    rep = spectral_report(_gaussian(2000, 64))
    assert 0.8 <= rep["pr_ratio"] <= 1.3
    assert len(mp_eigs(2000, 64)) == 64


def test_low_rank_is_detected_and_survives_zscore_and_ablation():
    X = _low_rank(4000, 64)
    rep = spectral_report(X, k_drop=2)
    assert rep["strict_full_rank"]
    assert rep["pr_ratio"] < 0.2
    # k_drop=2 keeps two signal axes, so the low PR is not a 2-axis artifact
    assert rep["pr_ablated"] / rep["pr_null"] < 0.2
    assert rep["pr_z"] / rep["pr_null"] < 0.2
    # dropping all 8 default axes leaves the MP bulk: the 4 axes explain it
    default = spectral_report(X)
    assert default["pr_ablated"] / default["pr_null"] > 0.5


def test_zero_activations_are_erased_not_collapsed():
    zeros = np.zeros((200, 32))
    assert regime_audit(zeros) == "erased"
    assert regime_audit(zeros, W=np.eye(32)) == "erased"   # norm gate first
    assert regime_audit(1e-6 * _gaussian(200, 32)) == "erased"
    # its PR ratio is 0, which is exactly why PR alone must not be success
    assert spectral_report(zeros)["pr_ratio"] == 0.0


def test_real_thin_shell_is_collapsed_not_erased():
    rng = np.random.default_rng(3)
    N, d = 300, 32
    basis = np.linalg.qr(rng.standard_normal((d, 2)))[0].T      # (2, d)
    y = np.arange(N) % 2
    X = (2.0 * basis[0] + 0.1 * rng.standard_normal((N, 2)) @ basis
         + 0.5 * y[:, None] * basis[0])
    assert regime_audit(X, W=basis.T) == "collapsed"
    assert regime_audit(X) == "no_separation"                  # no probe
    assert regime_audit(_gaussian(500, 32),
                        W=rng.standard_normal((32, 2))) == "no_separation"
    assert spectral_report(X)["pr_ratio"] < 0.5                # really thin


def test_strict_full_rank_needs_more_samples_than_dims():
    assert not spectral_report(_gaussian(16, 32))["strict_full_rank"]
    assert not spectral_report(_gaussian(32, 32))["strict_full_rank"]
    assert spectral_report(_gaussian(64, 32))["strict_full_rank"]
    assert not spectral_report(np.zeros((64, 32)))["strict_full_rank"]
