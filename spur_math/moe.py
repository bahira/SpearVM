"""Sparse mixture-of-experts MLP with a top-k router on the C top-k kernel."""
import numpy as np

from . import topk


class MoEMLP:
    """Top-k routed mixture of tanh MLPs: d -> hidden -> d per expert.

    Router W_r (n_experts, d). The router is differentiable through the gate
    softmax only: the top-k choice is constant in the backward pass (the
    standard MoE recipe). Selection runs on float32 scores in the C kernel;
    the gate softmax uses the float64 scores at the selected indices.
    """

    def __init__(self, d, hidden, n_experts, top_k, seed=0):
        if not 1 <= int(top_k) <= int(n_experts):
            raise ValueError("top_k must be in [1, n_experts]")
        self.d, self.hidden = int(d), int(hidden)
        self.n_experts, self.top_k = int(n_experts), int(top_k)
        rng = np.random.default_rng(seed)
        self.W_r = rng.standard_normal((n_experts, d)) / np.sqrt(d)
        self.W1 = rng.standard_normal((n_experts, hidden, d)) / np.sqrt(d)
        self.W2 = rng.standard_normal((n_experts, d, hidden)) / np.sqrt(hidden)

    def _expert(self, e, x):
        h = np.tanh(self.W1[e] @ x)
        return self.W2[e] @ h, h

    def forward(self, x):
        """x (..., d) float64 -> (y (..., d), aux {idx, gate, load})."""
        x = np.asarray(x, dtype=np.float64)
        X = x.reshape(-1, self.d)
        S = X @ self.W_r.T
        idx = np.empty((X.shape[0], self.top_k), np.int64)
        for r in range(X.shape[0]):
            _, idx[r] = topk(S[r].astype(np.float32), self.top_k)
        Sk = np.take_along_axis(S, idx, axis=1)
        E = np.exp(Sk - Sk.max(axis=1, keepdims=True))
        gate = E / E.sum(axis=1, keepdims=True)
        y = np.zeros_like(X)
        for r in range(X.shape[0]):
            for j in range(self.top_k):
                y[r] += gate[r, j] * self._expert(idx[r, j], X[r])[0]
        load = np.bincount(idx.ravel(), minlength=self.n_experts) / idx.size
        aux = {"idx": idx.reshape(x.shape[:-1] + (self.top_k,)),
               "gate": gate.reshape(x.shape[:-1] + (self.top_k,)),
               "load": load}
        return y.reshape(x.shape), aux

    def backward(self, x, dy, aux):
        """Exact hand-written backward -> (dx, {'W_r': ..., 'W1': ..., 'W2': ...})."""
        x = np.asarray(x, dtype=np.float64)
        X, DY = x.reshape(-1, self.d), np.asarray(dy, np.float64).reshape(-1, self.d)
        idx = aux["idx"].reshape(-1, self.top_k)
        gate = aux["gate"].reshape(-1, self.top_k)
        dx = np.zeros_like(X)
        dW_r = np.zeros_like(self.W_r)
        dW1, dW2 = np.zeros_like(self.W1), np.zeros_like(self.W2)
        for r in range(X.shape[0]):
            xr, dyr = X[r], DY[r]
            dg = np.empty(self.top_k)
            for j in range(self.top_k):
                e = idx[r, j]
                out, h = self._expert(e, xr)
                dg[j] = dyr @ out                       # d gate from the expert output
                dout = gate[r, j] * dyr
                dW2[e] += np.outer(dout, h)
                dz = (self.W2[e].T @ dout) * (1.0 - h * h)
                dW1[e] += np.outer(dz, xr)
                dx[r] += self.W1[e].T @ dz          # dz already holds the gate factor
            ds = gate[r] * (dg - gate[r] @ dg)          # softmax over the kept scores
            dx[r] += ds @ self.W_r[idx[r]]
            np.add.at(dW_r, idx[r], np.outer(ds, xr))
        return dx.reshape(x.shape), {"W_r": dW_r, "W1": dW1, "W2": dW2}
