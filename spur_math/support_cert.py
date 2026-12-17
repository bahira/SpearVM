"""Exact integer certificates for top-k / top-p truncation and the inverse
CDF over a box of weight vectors (after omega-inference's `support_cert` /
`cdf_cert`).

The sampler truncates with a floating cumsum; these certificates make the
truncation decision exact and re-checkable: a True answer is a proof for
EVERY weight vector w with lower[i] <= w[i] <= upper[i], using only python
ints and Fractions. Weights are sampling masses (nonnegative).
"""
from fractions import Fraction


def _box(lower, upper):
    lo = [int(x) for x in lower]
    hi = [int(x) for x in upper]
    if len(lo) != len(hi):
        raise ValueError("lower and upper must have the same length")
    for a, b in zip(lo, hi):
        if a > b:
            raise ValueError("need lower[i] <= upper[i]")
    return lo, hi


def _support(support, n):
    s = [int(i) for i in support]
    if len(set(s)) != len(s) or any(not 0 <= i < n for i in s):
        raise ValueError("support must be distinct indices in [0, n)")
    return s


def _topk_exact(lo, hi, s):
    # S is top-k for every completion iff every inside key beats every
    # outside key in the worst case: min (lo[i], -i) > max (hi[j], -j).
    # The rank key (w, -i) puts equal weights in smaller-index-first order.
    n = len(lo)
    if not s or len(s) == n:
        return True
    inside = set(s)
    best_in = min((lo[i], -i) for i in s)
    best_out = max((hi[j], -j) for j in range(n) if j not in inside)
    return best_in > best_out


def _nucleus_exact(lo, hi, s, p):
    # S is the nucleus prefix of size k for every completion iff it is the
    # top-k everywhere and the cut count m == k everywhere:
    #   cum(k) >= p*total  and  cum(k-1) < p*total (k > 1).
    if not 0 < p <= 1:
        raise ValueError("need 0 < p <= 1")
    n = len(lo)
    k = len(s)
    if k == 0 or k > n:
        return False
    if p == 1:                       # no truncation, as in _sample's guard
        return k == n
    if not _topk_exact(lo, hi, s):
        return False
    inside = set(s)
    sum_in_lo = sum(lo[i] for i in s)
    sum_in_hi = sum(hi[i] for i in s)
    sum_out_lo = sum(lo[i] for i in range(n) if i not in inside)
    sum_out_hi = sum(hi[i] for i in range(n) if i not in inside)
    # cum(k) >= p*total, worst case w = upper off S and lower on S.
    if p * sum_out_hi - (1 - p) * sum_in_lo > 0:
        return False
    if k == 1:                       # m >= 1 always
        return True
    # cum(k-1) < p*total: on each region where l in S is the last ranked
    # element, the worst case is upper on S\{l}, lower on l and off S.
    for l in s:
        reachable = all((lo[l] <= hi[i]) if i < l else (lo[l] < hi[i])
                        for i in s if i != l)
        if not reachable:
            continue
        worst = (1 - p) * (sum_in_hi - hi[l]) - p * (lo[l] + sum_out_lo)
        if worst >= 0:
            return False
    return True


def support_cert(lower, upper, support, *, k=None, p=None):
    """Certify the truncated support for EVERY weight vector w with
    lower[i] <= w[i] <= upper[i].

    k: support (a set/sequence of indices, size k) is exactly the top-k
       (descending weight, ties broken by the SMALLER index).
    p: (0 < p <= 1) support is exactly the nucleus prefix: the smallest
       prefix [0..j] (same rank order) whose cumulative mass >= p * total;
       p == 1 is the untruncated support [0..n-1].
    Returns True iff certified for every completion. Exhaustively checkable
    on small domains."""
    lo, hi = _box(lower, upper)
    s = _support(support, len(lo))
    if k is None and p is None:
        raise ValueError("give k (top-k) or p (nucleus)")
    ok = True
    if k is not None:
        if int(k) != len(s):
            raise ValueError("k must equal len(support)")
        ok = _topk_exact(lo, hi, s)
    if p is not None:
        ok = ok and _nucleus_exact(lo, hi, s, Fraction(p))
    return ok


def cdf_cert(lower, upper, j, u):
    """Certify that the inverse CDF at integer u lands on index j for every
    completion: P_j <= u < P_{j+1}, with P_j = w[0] + ... + w[j-1] (P_0 = 0)
    and 0 <= u < total. Returns True iff certified."""
    lo, hi = _box(lower, upper)
    j, u = int(j), int(u)
    if not 0 <= j < len(lo):
        raise ValueError("j out of range")
    return sum(hi[:j]) <= u < sum(lo[:j + 1])
