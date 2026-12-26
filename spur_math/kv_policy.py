"""Exact float32 port of superspear's adaptive KV draft policy (UC9).

Ported from ``superspear/include/usecases/spear_kv_draft_policy.h`` (vendored
byte-identically at ``include/usecases/spear_kv_draft_policy.h``) and the
helpers it uses from ``spear_common.h``: ``spear_pdiv_f32``, ``spear_sq_f32``,
``spear_clamp_f32``, ``spear_sqrt_f32``, ``spear_exp_f32``.

The C source is generated code; the raw formulas it implements are::

    next_k  = clamp( (entropy / entropy) / |entropy| + accept_ema**2, 1, 16 )
    score_i = attn_i * exp( sqrt(|recency_i|) )

with two guards that matter for exactness:
  - ``spear_pdiv_f32`` replaces a denominator in (-1e-4, 1e-4) by +/-1e-4
    (sign of the denominator, +1e-4 for -0.0) and clamps the quotient to
    +/-1e4, so a near-zero entropy saturates next_k at 16 instead of inf;
  - a non-finite raw next_k returns exactly 1.0, and exp's argument is
    clamped to [-50, 50].

All arithmetic is done on numpy float32 scalars/arrays so every operation
rounds exactly like the C ``float`` expressions (SSE on x86-64). The only
operation that is not bit-reproducible in principle is ``expf`` (libm): the
port uses the double-precision exp rounded once to float32. The max diff
against the compiled C reference is measured in tests/test_kv_policy.py.
"""
import numpy as np

_F32 = np.float32
_TINY = _F32(1e-4)
_PDIV_MAX = _F32(1e4)
_EXP_MIN = _F32(-50.0)
_EXP_MAX = _F32(50.0)


def _f32(x):
    return _F32(x)


def _clamp_f32(x, lo, hi):
    """C ``spear_clamp_f32``: NaN falls through both comparisons."""
    return lo if x < lo else (hi if x > hi else x)


def _pdiv_f32(a, b):
    """C ``spear_pdiv_f32``: guarded float32 divide, quotient clamped to +/-1e4."""
    a, b = _f32(a), _f32(b)
    if b > -_TINY and b < _TINY:
        d = _TINY if b >= 0 else -_TINY
    else:
        d = b
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        q = _f32(a / d)
    return _clamp_f32(q, -_PDIV_MAX, _PDIV_MAX)


def _sq_f32(x):
    """C ``spear_sq_f32``."""
    x = _f32(x)
    return _f32(x * x)


def _sqrt_f32(x):
    """C ``spear_sqrt_f32``: sqrtf(fabsf(x)) (IEEE sqrt is correctly rounded)."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.abs(_f32(x)))


def _exp_f32(x):
    """C ``spear_exp_f32``: expf(clamp(x, -50, 50)), via double exp rounded once.

    ``np.clip`` propagates NaN exactly like the C clamp (both comparisons false).
    """
    x = np.clip(np.asarray(x, dtype=np.float32), _EXP_MIN, _EXP_MAX)
    return np.exp(x.astype(np.float64)).astype(np.float32)


def draft_next_k(accept_ema, entropy):
    """Closed-loop speculative draft length, exactly ``spear_draft_next_k``.

    Returns a float32 in [1, 16]. Non-finite inputs/intermediates give 1.0.
    """
    accept_ema, entropy = _f32(accept_ema), _f32(entropy)
    raw = _f32(_pdiv_f32(_pdiv_f32(entropy, entropy), np.abs(entropy))
               + _sq_f32(accept_ema))
    if not np.isfinite(raw):
        return _F32(1.0)
    return _clamp_f32(raw, _F32(1.0), _F32(16.0))


def kv_evict_score_2col(attn, recency):
    """2-column KV eviction score, elementwise ``spear_kv_evict_score_2col``.

    ``score_i = attn_i * expf(sqrtf(|recency_i|))`` in float32. Inputs broadcast;
    returns a float32 array.
    """
    a, r = np.broadcast_arrays(np.asarray(attn, dtype=np.float32),
                              np.asarray(recency, dtype=np.float32))
    with np.errstate(over="ignore", invalid="ignore"):
        return a * _exp_f32(_sqrt_f32(r))
