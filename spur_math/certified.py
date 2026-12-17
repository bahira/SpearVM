"""Certified tier pruning (xeno cert_tiers): BF16 weights truncated to k of
the 7 mantissa bits, the exact worst-case error bound, and a top-1
certificate that accepts the truncated decision only when no perturbation
within the bound can flip the argmax; otherwise the caller falls back to the
dense path (zero false certifications by construction).

Scope: finite normal f32 weights (|w| >= 2^-126 or 0); NaN/Inf/subnormal
encodings are not handled.
"""
import numpy as np


def bf16_truncate(w, k):
    """Truncate f32 weights to BF16 with k mantissa bits kept (0..7; 7 is
    full BF16 = the champion). Rounding toward zero (low bits masked off)."""
    assert 0 <= k <= 7
    w = np.asarray(w, dtype=np.float32)
    mask = np.uint32((0xFFFFFFFF << (23 - k)) & 0xFFFFFFFF)
    return (w.view(np.uint32) & mask).view(np.float32)


def trunc_error_bound(w, k):
    """Exact worst-case |w - bf16_truncate(w, k)| for a BF16 weight w (its 7
    mantissa bits are the precision; quantize with bf16_truncate(w, 7)):
    (2^(7-k) - 1) * 2^(E - 7), E the unbiased exponent of w; 0 for w == 0 or
    k == 7 (xeno cert_tiers formula)."""
    w = np.asarray(w, dtype=np.float64)
    if k >= 7:
        return np.zeros_like(w)
    _, e = np.frexp(np.abs(w))              # |w| = m * 2^e, m in [0.5, 1)
    E = e.astype(np.int32) - 1
    bound = (2.0 ** (7 - k) - 1) * np.ldexp(1.0, E - 7)
    return np.where(w == 0, 0.0, bound)


def certified_argmax(scores, err):
    """(argmax, certified) from truncated scores and per-class error bounds
    |score - score_trunc| <= err. Certified iff for every competitor j the
    margin beats err_a + err_j; ties go to the lower index, so the strict /
    non-strict split is xeno's: margin > bound vs j < a, >= bound vs j > a.

    The candidate may come from approximate (over-estimated) scores: the
    certificate, never the election, decides - an election seeded with an
    approximate max is only a pitfall when its result is trusted without
    this check (bahira/experiments I-09: the exact winner lost 12/16)."""
    scores = np.asarray(scores, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    a = int(np.argmax(scores))              # first max on ties
    for j in np.argsort(-scores, kind="stable")[1:]:
        j = int(j)
        margin = scores[a] - scores[j] - err[a] - err[j]
        if margin < 0 or (margin == 0 and j < a):
            return a, False
    return a, True
