"""Causal linear attention in O(N) - the "lightning attention" operator.

Per head, with q, k, v of shape (B, T, h, hd):

    S_i = sum_{j<=i} k_j v_j^T      (prefix outer-product state)
    z_i = sum_{j<=i} k_j            (prefix key sum)
    O_i = S_i q_i / (q_i . z_i + eps)

With normalize=True (default) q and k are L2-normalized first, so the score
is a scale-invariant cosine (Cauchy-Schwarz form). The causal prefix sums are
a cumulative sum instead of a T x T score matrix: O(N) in sequence length for
a fixed head dim, hd^2 work per token and head. No softmax, no exp - pure
mul/add/div, so the backward is hand-derivable and gradchecked here.
"""
import numpy as np


def _l2norm(x, eps=1e-12):
    return x / (np.sqrt((x * x).sum(-1, keepdims=True)) + eps)


def _l2norm_backward(x, xn, dxn, eps=1e-12):
    n = np.sqrt((x * x).sum(-1, keepdims=True)) + eps
    return (dxn - (xn * dxn).sum(-1, keepdims=True) * xn) / n


def linear_attn(q, k, v, eps=1e-6, normalize=True):
    """Forward. q, k, v: (B, T, h, hd) -> O: (B, T, h, hd)."""
    if normalize:
        q, k = _l2norm(q), _l2norm(k)
    S = np.cumsum(k[..., :, None] * v[..., None, :], axis=1)   # (B,T,h,hd,hd)
    z = np.cumsum(k, axis=1)                                   # (B,T,h,hd)
    den = (q * z).sum(-1) + eps                                # (B,T,h)
    num = np.einsum("bthce,bthc->bthe", S, q)
    return num / den[..., None]


def linear_attn_backward(q, k, v, O, dO, eps=1e-6, normalize=True):
    """Exact backward. Returns dq, dk, dv with the shapes of q, k, v.

    The prefix sums make the state at step j receive every later gradient:
    the backward of a cumsum is a reverse cumsum.
    """
    qn, kn = (_l2norm(q), _l2norm(k)) if normalize else (q, k)
    S = np.cumsum(kn[..., :, None] * v[..., None, :], axis=1)
    z = np.cumsum(kn, axis=1)
    den = (qn * z).sum(-1) + eps
    dnum = dO / den[..., None]
    dden = -(dO * O).sum(-1) / den
    dqn = np.einsum("bthce,bthe->bthc", S, dnum) + dden[..., None] * z
    dz = dden[..., None] * qn
    dS = qn[..., :, None] * dnum[..., None, :]
    dkv = np.flip(np.cumsum(np.flip(dS, 1), 1), 1)
    dkn = np.flip(np.cumsum(np.flip(dz, 1), 1), 1)
    dkn = dkn + np.einsum("bthce,bthe->bthc", dkv, v)
    dv = np.einsum("bthce,bthc->bthe", dkv, kn)
    if normalize:
        return _l2norm_backward(q, qn, dqn), _l2norm_backward(k, kn, dkn), dv
    return dqn, dkn, dv


def linear_attn_naive(q, k, v, eps=1e-6, normalize=True):
    """Quadratic reference: the definition, one causal step at a time."""
    if normalize:
        q, k = _l2norm(q), _l2norm(k)
    out = np.empty_like(v)
    for i in range(q.shape[1]):
        s = np.einsum("bha,bjha->bhj", q[:, i], k[:, :i + 1])
        num = np.einsum("bhj,bjhd->bhd", s, v[:, :i + 1])
        out[:, i] = num / (s.sum(-1, keepdims=True) + eps)
    return out

