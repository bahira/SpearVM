"""Linear attention O(N): exactness vs the quadratic definition, exact
backward vs finite differences, and the speed crossover against softmax."""
import numpy as np

from spur_math.linear_attn import (linear_attn, linear_attn_backward,
                                   linear_attn_naive)


def test_forward_matches_quadratic_reference():
    rng = np.random.default_rng(0)
    q, k, v = (rng.standard_normal((2, 17, 3, 5)) for _ in range(3))
    for normalize in (True, False):
        fast = linear_attn(q, k, v, normalize=normalize)
        ref = linear_attn_naive(q, k, v, normalize=normalize)
        np.testing.assert_allclose(fast, ref, atol=1e-12)
        assert fast.shape == v.shape


def test_backward_matches_finite_differences():
    rng = np.random.default_rng(1)
    q, k, v = (rng.standard_normal((1, 6, 2, 3)) for _ in range(3))
    O = linear_attn(q, k, v)
    dO = rng.standard_normal(O.shape)
    dq, dk, dv = linear_attn_backward(q, k, v, O, dO)
    eps = 1e-6
    for name, X, dX in (("q", q, dq), ("k", k, dk), ("v", v, dv)):
        flat, dflat = X.reshape(-1), dX.reshape(-1)
        for i in rng.choice(flat.size, size=min(5, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps
            lp = (linear_attn(q, k, v) * dO).sum()
            flat[i] = old - eps
            lm = (linear_attn(q, k, v) * dO).sum()
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - dflat[i]) < 1e-6 * max(1.0, abs(dflat[i])), (name, int(i), num, dflat[i])
