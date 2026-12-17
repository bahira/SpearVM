"""Spectral nulls for activation geometry.

Shape-matched Marchenko-Pastur null, participation ratio (effective rank) and
a collapse-vs-erasure regime audit. A low participation ratio is never treated
as success on its own: zeroed activations and a few outlier axes produce it
too, so the audit checks the RMS norm and a probe before calling a thin shell
"collapsed".
"""
import numpy as np


def participation_ratio(eigs):
    """PR = (sum l)^2 / sum l^2 over the non-negative eigenvalues (effective rank).

    Equals the number of eigenvalues when they are all equal and 1 when a
    single eigenvalue carries everything; scale-invariant. Negative
    eigenvalues (covariance round-off) count as zero, and an all-zero
    spectrum gives 0.0.
    """
    e = np.clip(np.asarray(eigs, dtype=np.float64).ravel(), 0.0, None)
    s2 = float(e @ e)
    if s2 <= 0.0:
        return 0.0
    s1 = float(e.sum())
    return s1 * s1 / s2


def _cov_eigs(X):
    """Ascending eigenvalues of the float64 sample covariance (columns centered)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] > 1:
        X = X - X.mean(axis=0)
    C = X.T @ X / max(X.shape[0], 1)
    return np.linalg.eigvalsh(C)


def mp_eigs(N, d, seed=0):
    """Eigenvalues of the covariance of an (N, d) isotropic Gaussian sample.

    The Marchenko-Pastur null matched to the shape: same N, d, centering and
    normalization as spectral_report's covariance, so its participation ratio
    is the "no structure" reference.
    """
    rng = np.random.default_rng(seed)
    return _cov_eigs(rng.standard_normal((N, d)))


def _zscore(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    return (X - mu) / np.where(sd > 0.0, sd, 1.0)


def spectral_report(X, k_drop=None, seed=0):
    """Spectral summary of an (N, d) activation matrix.

    Returns a dict with:
      pr           - participation ratio of the float64 covariance eigenvalues
      pr_null      - the same statistic on the shape-matched MP null (seed)
      pr_ratio     - pr / pr_null; 1.0 means no structure beyond the null
      strict_full_rank - N > d and every covariance eigenvalue is positive
      pr_ablated   - PR after dropping the top-k_drop variance axes
                     (k_drop defaults to min(16, max(1, d // 8)))
      pr_z         - PR of the covariance after z-scoring each column

    Read pr_ratio together with pr_ablated and pr_z: a low PR caused by a few
    outlier axes survives neither ablation nor z-scoring.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    N, d = X.shape
    eigs = _cov_eigs(X)
    pr = participation_ratio(eigs)
    pr_null = participation_ratio(mp_eigs(N, d, seed))
    if k_drop is None:
        k_drop = min(16, max(1, d // 8))
    k = min(max(int(k_drop), 0), d)
    return {
        "pr": pr,
        "pr_null": pr_null,
        "pr_ratio": pr / pr_null if pr_null > 0.0 else 0.0,
        "strict_full_rank": bool(N > d and np.all(eigs > 0.0)),
        "pr_ablated": participation_ratio(eigs[:d - k]),
        "pr_z": participation_ratio(_cov_eigs(_zscore(X))),
    }


def regime_audit(X, W=None, min_rms_norm=1e-2, min_fisher_snr=0.05):
    """Classify X as 'collapsed', 'erased' or 'no_separation'.

    Rule, checked in order:
      1. rms = sqrt(mean(X^2)) < min_rms_norm -> 'erased'. This is trivial
         zeroing; any low participation ratio here is an artifact, not success.
      2. W is None -> 'no_separation': without a probe nothing certifies that
         the shell carries signal.
      3. Z = X @ W and the Fisher SNR is ||mean(Z)||^2 / mean_k var(Z_k), the
         projected mean against the projected spread. Below min_fisher_snr ->
         'no_separation'.
      4. otherwise -> 'collapsed': a genuine thin shell, with a healthy norm
         and a probe that reads out the projected data.

    W is a linear probe direction (d,) or projection (d, K). The SNR is not
    offset-invariant, so a probe whose classes are symmetric about zero should
    carry an offset (or a constant column).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    rms = float(np.sqrt(np.mean(X * X))) if X.size else 0.0
    if rms < min_rms_norm:
        return "erased"
    if W is None:
        return "no_separation"
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 1:
        W = W[:, None]
    if W.shape[0] != X.shape[1]:
        raise ValueError(f"W has {W.shape[0]} rows, X has {X.shape[1]} columns")
    Z = X @ W
    mu = Z.mean(axis=0)
    spread = float(Z.var(axis=0).mean())
    if spread > 0.0:
        snr = float(mu @ mu) / spread
    else:
        snr = float("inf") if mu @ mu > 0.0 else 0.0
    if snr < min_fisher_snr:
        return "no_separation"
    return "collapsed"
