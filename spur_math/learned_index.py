"""Python ports of superspear's learned-index and certified-filter C99 helpers.

Each function mirrors a ``static inline`` helper from the vendored headers
(``include/usecases/spear_learned_index.h`` and
``include/usecases/spear_certified_filter.h``, byte-identical copies from
``C:\\Users\\Yuri\\Documents\\superspear``):

- ``learned_predict_pos``   <- ``spear_learned_predict_pos_f32``
- ``learned_compute_err``   <- ``spear_learned_compute_err_f32``
- ``learned_lower_bound``   <- ``spear_learned_lower_bound_f32``
- ``rbf_upper_bound``       <- ``spear_rbf_upper_bound_f32``
- ``topk_fast_reject``      <- ``spear_topk_fast_reject_f32``

Every floating-point step is done on ``numpy.float32`` scalars, in the same
order as the C source, so the port reproduces the C single-precision
arithmetic (no float64 promotion). ``tests/test_learned_index.py`` compiles
the C headers into a shared library and checks this port against them via
ctypes.

Noted domain limits (matching the C code's own assumptions):

- ``learned_predict_pos`` can compute NaN when ``kmax - kmin`` overflows to
  inf and ``q - kmin`` also overflows; C's ``lrintf(NaN)`` is unspecified, so
  that case is not reproduced here (Python raises instead).
- ``learned_lower_bound`` assumes ``exact_err`` is a realistic error bound
  (at most a few times ``n``); the C ``size_t`` wraparound for ``exact_err``
  near ``SIZE_MAX`` is not reproduced.
"""
import numpy as np

_F32 = np.float32

# constants from spear_certified_filter.h's certified envelope
_RBF_K = _F32(-0.673499660)
_RBF_C = _F32(2.51041600)
_RBF_B = _F32(1.18451900)


def _sqrt_f32(x):
    """spear_sqrt_f32: sqrtf(x < 0 ? -x : x)."""
    x = _F32(x)
    return _F32(np.sqrt(_F32(-x if x < 0 else x)))


def learned_predict_pos(q, kmin, kmax, n):
    """Predicted position of q in [kmin, kmax]: sqrt(u)-shaped CDF, n slots.

    Port of spear_learned_predict_pos_f32. Returns an int in [0, n-1]
    (0 when n <= 1 or q <= kmin; n-1 when q >= kmax).
    """
    q, kmin, kmax = _F32(q), _F32(kmin), _F32(kmax)
    n = int(n)
    if n <= 1 or q <= kmin:
        return 0
    if q >= kmax:
        return n - 1
    with np.errstate(over="ignore"):   # C overflows kmax - kmin to inf silently
        inv_span = _F32(1.0) / np.fmax(_F32(1.0e-12), _F32(kmax - kmin))
    u = _F32(_F32(q - kmin) * inv_span)
    if u < 0.0:
        u = _F32(0.0)
    if u > 1.0:
        u = _F32(1.0)
    p_norm = _sqrt_f32(u)
    if p_norm < 0.0:
        p_norm = _F32(0.0)
    if p_norm > 1.0:
        p_norm = _F32(1.0)
    # (size_t)lrintf(p_norm * (float)(n - 1)): round half to even, as lrintf
    return int(np.rint(_F32(p_norm * _F32(n - 1))))


def learned_compute_err(keys, n=None):
    """Max |predicted - actual| position over keys (0 when n <= 1).

    Port of spear_learned_compute_err_f32. Uses keys[0] and keys[n-1] as
    kmin/kmax, so the array need not be sorted (the C code doesn't require it).
    """
    keys = np.asarray(keys, dtype=np.float32).reshape(-1)
    n = keys.size if n is None else int(n)
    if n <= 1:
        return 0
    kmin, kmax = keys[0], keys[n - 1]
    max_err = 0
    for i in range(n):
        pred = learned_predict_pos(keys[i], kmin, kmax, n)
        e = pred - i if pred > i else i - pred
        if e > max_err:
            max_err = e
    return max_err


def learned_lower_bound(keys, q, exact_err, n=None):
    """First index i with keys[i] >= q, searched in the learned window.

    Port of spear_learned_lower_bound_f32: run a binary search only inside
    [pred - exact_err, pred + exact_err + 1), widened to 0/n by exactness
    guards. Returns n when q is greater than every key.
    """
    keys = np.asarray(keys, dtype=np.float32).reshape(-1)
    n = keys.size if n is None else int(n)
    q = _F32(q)
    exact_err = int(exact_err)
    if n == 0 or q <= keys[0]:
        return 0
    if q > keys[n - 1]:
        return n
    pred = learned_predict_pos(q, keys[0], keys[n - 1], n)
    lo = pred - exact_err if pred > exact_err else 0
    hi = pred + exact_err + 1
    hi = hi if hi < n else n
    # exactness guard for absent keys or slight non-monotonicity
    if lo > 0 and keys[lo - 1] >= q:
        lo = 0
    if hi < n and keys[hi] < q:
        hi = n
    while lo < hi:
        mid = lo + ((hi - lo) >> 1)
        if keys[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    return lo


def rbf_upper_bound(x):
    """Certified upper bound of exp(-x^2): sqrt-shaped envelope on [-3, 3].

    Port of spear_rbf_upper_bound_f32: the polynomial branch (float32
    sqrtf) is bit-exact; outside [-3, 3] it is expf(-(x*x)), where the Python
    port uses numpy's exp and may differ from the C runtime by a few ulp.
    """
    x = _F32(x)
    if x < _F32(-3.0) or x > _F32(3.0):
        with np.errstate(over="ignore"):   # C overflows x*x to inf silently
            return _F32(np.exp(_F32(-_F32(x * x))))
    return _F32(_F32(_RBF_K * _sqrt_f32(np.fmin(_F32(x * x), _RBF_C))) + _RBF_B)


def topk_fast_reject(x, threshold):
    """Prune top-k candidates whose certified upper bound is below threshold.

    Port of spear_topk_fast_reject_f32. Returns ``(keep_mask, pruned)``:
    a uint8 array (1 = keep, 0 = prune) and the number of pruned entries
    (the C ``pruned_out`` value; the C code allows pruned_out == NULL, here
    the count is always returned).
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    t = _F32(threshold)
    keep = np.empty(x.size, dtype=np.uint8)
    pruned = 0
    for i, v in enumerate(x):
        if rbf_upper_bound(v) < t:
            keep[i] = 0
            pruned += 1
        else:
            keep[i] = 1
    return keep, pruned
