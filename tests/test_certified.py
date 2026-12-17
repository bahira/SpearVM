"""Certified tier pruning (xeno cert_tiers): the exact BF16 truncation bound
holds, certified decisions never disagree with the dense argmax, and the
certified rate grows with the tier k."""
import numpy as np

from spur_math.certified import (bf16_truncate, certified_argmax,
                                 trunc_error_bound)


def test_truncation_error_bound_is_exact_and_tight():
    rng = np.random.default_rng(0)
    w = bf16_truncate(rng.standard_normal(5000).astype(np.float32), 7)
    for k in range(8):
        wk = bf16_truncate(w, k)
        err = np.abs(w.astype(np.float64) - wk.astype(np.float64))
        bound = trunc_error_bound(w, k)
        assert np.all(err <= bound * (1 + 1e-12) + 1e-45), k
    assert np.all(trunc_error_bound(w, 7) == 0)     # k=7 is the champion
    # and the bound is tight: at k=3 some weight loses almost the full bound
    b3 = trunc_error_bound(w, 3)
    ratio = np.abs(w.astype(np.float64) - bf16_truncate(w, 3)) / np.where(b3 > 0, b3, 1)
    assert ratio.max() > 0.99


def test_certified_argmax_never_disagrees_with_dense():
    rng = np.random.default_rng(1)
    classes, dim, samples = 10, 64, 400
    W = bf16_truncate(rng.standard_normal((classes, dim)).astype(np.float32), 7)
    dense = W.astype(np.float64)
    rates = {}
    for k in range(8):
        Wk = bf16_truncate(W, k).astype(np.float64)
        cert = 0
        for _ in range(samples):
            x = rng.standard_normal(dim)
            s_trunc = Wk @ x
            err = trunc_error_bound(W, k) @ np.abs(x)
            # the exact worst-case bound holds for the true scores
            assert np.all(np.abs(s_trunc - dense @ x) <= err + 1e-9)
            a, ok = certified_argmax(s_trunc, err)
            if ok:
                assert a == int(np.argmax(dense @ x))     # zero disagreement
                cert += 1
        rates[k] = cert / samples
    assert rates[7] == 1.0
    assert rates[3] > rates[0] and rates[5] > rates[3]


def test_overestimated_probe_is_only_safe_because_of_the_certificate():
    """The election may be seeded with an over-estimated probe max (the
    xpv4 I-09 pitfall): a certified result must still equal the exact
    argmax of the true scores, while the bare probe argmax can miss it."""
    rng = np.random.default_rng(2)
    naive_misses = 0
    for _ in range(300):
        exact = rng.standard_normal(16) * 5
        err = np.abs(rng.standard_normal(16)) * 2
        probe = exact + rng.uniform(-1, 1, 16) * err      # within the bounds
        a, ok = certified_argmax(probe, err)
        if ok:
            assert a == int(np.argmax(exact))
        naive_misses += int(np.argmax(probe) != np.argmax(exact))
    assert naive_misses > 0        # the pitfall is real on this data
