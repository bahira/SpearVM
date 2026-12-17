"""Statistical core: calibration and reference values for the permutation
test, Haar matrices, Holm, Wilson and exact McNemar."""
import numpy as np
import pytest

from spur_math.stats import (haar_orthogonal, holm_bonferroni, mcnemar_exact,
                             permutation_paired, wilson_ci)


def test_permutation_floor_for_separated_pairs():
    # 20 positive, distinct diffs: only the all-plus sign draw can reach the
    # observed mean, and that draw is very unlikely among 999 permutations.
    a = np.arange(1.0, 21.0)
    b = np.zeros(20)
    for one_sided in (True, False):
        p, obs = permutation_paired(a, b, n_perm=999, one_sided=one_sided)
        assert obs == pytest.approx(10.5)
        assert p == 1 / 1000

    # Identical pairs: every permutation is as extreme as the observation.
    p, obs = permutation_paired([1, 1], [1, 1], n_perm=99)
    assert obs == 0.0 and p == 1.0


def test_permutation_noise_is_calibrated():
    ps = []
    for s in range(20):
        rng = np.random.default_rng(1000 + s)
        a = rng.standard_normal(16)
        b = rng.standard_normal(16)
        ps.append(permutation_paired(a, b, seed=s)[0])
    assert all(0 < p <= 1 for p in ps)
    assert any(p > 0.05 for p in ps)
    assert sum(p < 0.05 for p in ps) / len(ps) <= 0.15   # ~5% expected, +-10%
    assert sum(p < 1e-3 for p in ps) == 0
    # Same seed reproduces, another seed does not.
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal(10), rng.standard_normal(10)
    p = permutation_paired(a, b, seed=3)[0]
    assert permutation_paired(a, b, seed=3)[0] == p
    assert permutation_paired(a, b, seed=4)[0] != p


def test_permutation_two_sided_is_symmetric():
    rng = np.random.default_rng(7)
    a = rng.standard_normal(12)
    b = 0.5 * rng.standard_normal(12)
    p_ab, _ = permutation_paired(a, b, n_perm=2000, seed=11, one_sided=False)
    p_ba, _ = permutation_paired(b, a, n_perm=2000, seed=11, one_sided=False)
    assert p_ab == p_ba
    assert p_ab > 1 / 2001


def test_haar_orthogonal_properties():
    q = haar_orthogonal(5, seed=42)
    assert q.shape == (5, 5)
    assert np.allclose(q.T @ q, np.eye(5), atol=1e-12)
    assert abs(abs(np.linalg.det(q)) - 1) < 1e-12
    assert np.array_equal(q, haar_orthogonal(5, seed=42))
    assert not np.array_equal(q, haar_orthogonal(5, seed=43))
    assert abs(haar_orthogonal(1, seed=0)[0, 0]) == 1.0


def test_haar_det_sign_and_offdiag_mean():
    dets = np.array([np.linalg.det(haar_orthogonal(4, seed=s))
                     for s in range(200)])
    assert np.allclose(np.abs(dets), 1.0, atol=1e-12)
    positive = int(np.sum(dets > 0))
    assert 65 < positive < 135           # both signs, roughly balanced

    draws = np.stack([haar_orthogonal(4, seed=s) for s in range(400)])
    off = draws[:, ~np.eye(4, dtype=bool)]
    assert abs(off.mean()) < 0.05


def test_holm_classic_example():
    reject, adj = holm_bonferroni([0.01, 0.04, 0.03, 0.05])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.09])
    assert reject.tolist() == [True, False, False, False]


def _holm_reference(p):
    """Definition, one hypothesis at a time: max over all ranked p_j <= p_i."""
    p = np.asarray(p, dtype=float)
    m = p.size
    s = np.sort(p)
    return np.array([min(1.0, max((m - j) * sj for j, sj in enumerate(s)
                                 if sj <= pi)) for pi in p])


def test_holm_matches_hand_computation():
    for p in ([0.01, 0.04, 0.03, 0.05], [0.5, 0.001, 0.02, 0.2, 0.9, 0.03]):
        _, adj = holm_bonferroni(p)
        assert np.allclose(adj, _holm_reference(p))


def test_holm_monotone_and_bounded():
    p = np.array([0.5, 0.001, 0.02, 0.2, 0.9, 0.03])
    _, adj = holm_bonferroni(p)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= 0)
    assert np.all(adj >= p) and np.all(adj <= 1)

    assert holm_bonferroni([])[1].size == 0
    assert np.allclose(holm_bonferroni([0.3])[1], [0.3])


def test_holm_matches_statsmodels():
    mt = pytest.importorskip("statsmodels.stats.multitest")
    p = [0.0005, 0.004, 0.011, 0.02, 0.04, 0.06, 0.3, 0.8]
    reject, adj = holm_bonferroni(p)
    reject_ref, adj_ref, _, _ = mt.multipletests(p, alpha=0.05, method="holm")
    assert np.allclose(adj, adj_ref)
    assert (reject == reject_ref).all()


def test_wilson_bounds_and_center():
    lo, hi = wilson_ci(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-15) and 0 < hi < 1
    lo, hi = wilson_ci(10, 10)
    assert hi == pytest.approx(1.0) and 0 < lo < 1
    lo, hi = wilson_ci(5, 10)
    assert lo < 0.5 < hi
    assert (lo + hi) / 2 == pytest.approx(0.5)


@pytest.mark.parametrize("k,n", [(0, 10), (5, 10), (10, 10), (3, 37), (37, 100)])
def test_wilson_matches_scipy(k, n):
    # Same Wilson formula statsmodels exposes as
    # proportion_confint(method="wilson"); scipy spells it this way.
    stats = pytest.importorskip("scipy.stats")
    ref = stats.binomtest(k, n).proportion_ci(confidence_level=0.95,
                                             method="wilson")
    assert np.allclose(wilson_ci(k, n), ref, atol=1e-8)


def test_mcnemar_known_values():
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 ** -4)
    assert mcnemar_exact(0, 1) == 1.0    # 2 * 0.5, clipped
    assert mcnemar_exact(0, 0) == 1.0


@pytest.mark.parametrize("b,c", [(0, 5), (3, 7), (10, 2), (5, 5), (30, 60)])
def test_mcnemar_matches_binomtest(b, c):
    stats = pytest.importorskip("scipy.stats")
    # binomtest's two-sided p is already min(1, 2 * lower tail) for x <= n/2.
    ref = stats.binomtest(min(b, c), b + c, 0.5).pvalue
    assert mcnemar_exact(b, c) == pytest.approx(ref, rel=1e-12, abs=1e-15)
