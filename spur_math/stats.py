"""Small statistical core for evaluating certificates.

Permutation test on paired differences, Haar-distributed orthogonal matrices,
Holm correction, Wilson score intervals and exact McNemar.
"""

import math

import numpy as np


def permutation_paired(a, b, n_perm=20000, seed=202616, one_sided=True):
    """Exact sign-flip randomization test on paired diffs d = a - b.

    H0: d is symmetric around 0. Returns (p, observed_mean_d).
    p = (count(perm_mean >= obs) + 1) / (n_perm + 1) with random signs;
    two-sided counts |perm_mean| >= |obs| instead.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("a and b must be non-empty 1-D sequences of equal length")
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    exceed = 0
    # Chunk the sign matrix so memory stays bounded for long inputs.
    chunk = 4096
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.integers(0, 2, size=(m, d.size)) * 2 - 1
        means = signs @ d / d.size
        if one_sided:
            exceed += int(np.count_nonzero(means >= obs))
        else:
            exceed += int(np.count_nonzero(np.abs(means) >= abs(obs)))
        done += m
    return (exceed + 1) / (n_perm + 1), obs


def haar_orthogonal(k, seed=0):
    """Haar-distributed O(k): QR of a Gaussian matrix, R's diagonal signs
    corrected into Q. Deterministic for a seed."""
    k = int(k)
    if k < 1:
        raise ValueError("k must be positive")
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    signs = np.where(np.diag(r) < 0, -1.0, 1.0)
    return q * signs  # scales columns so R's diagonal becomes positive


def holm_bonferroni(pvals, alpha=0.05):
    """Holm step-down: returns (reject mask, adjusted p-values).

    Adjusted values are capped at 1 and reject is adjusted <= alpha.
    """
    p = np.asarray(pvals, dtype=np.float64)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("pvals must be a 1-D sequence of probabilities")
    m = p.size
    adjusted = np.empty(m)
    if m:
        order = np.argsort(p, kind="stable")
        raw = p[order] * (m - np.arange(m))
        # Enforce monotonicity: a later (larger) p can never adjust lower.
        adjusted[order] = np.minimum(1.0, np.maximum.accumulate(raw))
    return adjusted <= alpha, adjusted


def wilson_ci(k, n, z=1.959963984540054):
    """Wilson score interval for k successes out of n -> (lo, hi)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need n > 0 and 0 <= k <= n")
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p from discordant counts b, c:
    min(1, 2 * P[X <= min(b, c)]), X ~ Binomial(b + c, 0.5)."""
    if b < 0 or c < 0:
        raise ValueError("b and c must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    x = min(b, c)
    tail = sum(math.comb(n, i) for i in range(x + 1))
    return min(1.0, 2 * tail / 2 ** n)
