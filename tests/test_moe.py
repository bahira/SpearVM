"""MoE layer: routing rule, dense equivalence and exact gradients."""
import numpy as np

from spur_math.moe import MoEMLP


def _expert(net, e, X):
    return np.tanh(X @ net.W1[e].T) @ net.W2[e].T


def test_top1_equals_best_expert():
    net = MoEMLP(4, 6, 5, 1, seed=3)
    X = np.random.default_rng(0).standard_normal((7, 4))
    y, aux = net.forward(X)
    best = np.argmax(X @ net.W_r.T, axis=1)
    ref = np.stack([_expert(net, best[r], X[r]) for r in range(len(X))])
    # one kept score -> softmax is exactly 1, so this is equality up to BLAS rounding
    np.testing.assert_allclose(y, ref, rtol=1e-12, atol=1e-12)
    assert np.array_equal(aux["idx"][:, 0], best)


def test_topk_all_equals_dense_mixture():
    net = MoEMLP(4, 6, 5, 5, seed=4)
    X = np.random.default_rng(1).standard_normal((6, 4))
    y, _ = net.forward(X)
    S = X @ net.W_r.T
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    ref = sum(P[:, e:e + 1] * _expert(net, e, X) for e in range(net.n_experts))
    np.testing.assert_allclose(y, ref, rtol=1e-12, atol=1e-12)


def test_indices_match_stable_argsort():
    for seed in range(3):
        net = MoEMLP(5, 7, 6, 3, seed=seed)
        X = np.random.default_rng(10 + seed).standard_normal((17, 5))
        _, aux = net.forward(X)
        ref = np.argsort(-(X @ net.W_r.T), axis=1, kind="stable")[:, :3]
        assert np.array_equal(aux["idx"], ref)


def _loss(net, X, dy):
    return float((net.forward(X)[0] * dy).sum())


def _gradcheck(net, X, dy, eps=1e-6, tol=1e-6):
    _, aux = net.forward(X)
    dx, grads = net.backward(X, dy, aux)

    def check(arr, g):
        flat, gflat = arr.reshape(-1), np.asarray(g).reshape(-1)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + eps
            lp = _loss(net, X, dy)
            flat[i] = old - eps
            lm = _loss(net, X, dy)
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - gflat[i]) <= tol * max(1.0, abs(gflat[i])), \
                (i, num, gflat[i])

    check(X, dx)
    check(net.W_r, grads["W_r"])
    check(net.W1, grads["W1"])
    check(net.W2, grads["W2"])


def test_gradcheck_all_inputs_and_params():
    net = MoEMLP(4, 5, 3, 2, seed=5)
    rng = np.random.default_rng(6)
    X = rng.standard_normal((3, 4))
    dy = rng.standard_normal((3, 4))
    _gradcheck(net, X, dy)


def test_load_sums_to_one_and_is_deterministic():
    X = np.random.default_rng(7).standard_normal((9, 4))
    a = MoEMLP(4, 6, 5, 2, seed=11)
    b = MoEMLP(4, 6, 5, 2, seed=11)
    _, aux1 = a.forward(X)
    _, aux2 = b.forward(X)
    assert np.isclose(aux1["load"].sum(), 1.0)
    assert np.array_equal(aux1["load"], aux2["load"])
    assert np.array_equal(aux1["idx"], aux2["idx"])
