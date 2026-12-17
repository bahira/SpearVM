"""Exact lazy categorical sampling from integer weights known only through
bounds: squeeze-and-reject on an upper-bound envelope, dense fallback above
`cap` items (after omega-inference's `envelope_sample`)."""
import random


def envelope_sample(lower, upper, evaluate, *, rng=None, cap=128):
    """lower/upper: integer arrays (python ints) with 0 <= lower[i] <= w[i] <= upper[i].
    evaluate(i) -> the exact integer weight of item i (lazy, may be expensive).
    Returns (index, weight): weight is the exact integer weight when it was
    evaluated (or when lower[i] == upper[i] pins it), else None after a pure
    squeeze. Draws exactly proportional to the true weights w, evaluating only
    as many items as the bounds allow; if more than `cap` items remain possible,
    falls back to evaluating them all (dense)."""
    if rng is None:
        rng = random.Random()
    lo = [int(x) for x in lower]
    hi = [int(x) for x in upper]
    if len(lo) != len(hi):
        raise ValueError("lower and upper must have the same length")
    for a, b in zip(lo, hi):
        if not 0 <= a <= b:
            raise ValueError("need 0 <= lower[i] <= upper[i]")
    n = len(hi)

    if n > cap:
        w = [evaluate(i) for i in range(n)]
        total = sum(w)
        if total <= 0:
            raise ValueError("all weights are zero")
        r = rng.randrange(total)
        for i, wi in enumerate(w):
            if r < wi:
                return i, wi
            r -= wi

    while True:
        total = sum(hi)
        if total <= 0:
            raise ValueError("all weights are zero")
        r = rng.randrange(total)
        for i, u in enumerate(hi):
            if r < u:
                break
            r -= u
        t = rng.randrange(hi[i])
        if t < lo[i]:
            return i, lo[i] if lo[i] == hi[i] else None
        wi = evaluate(i)
        if t < wi:
            return i, wi
        # a rejection proves w[i] <= t, so the exact w[i] is a tighter valid bound
        hi[i] = wi
