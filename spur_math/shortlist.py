"""Exact argmax over keys from an int8 shortlist plus an exact fp32 rescore.

The shortlist is the int8 top-K from the C top-k kernel, certified with
kv8's exact score bound. K adapts (doubles) per retry until every row is
certified or K reaches Kmax: a fixed K misses the true max whenever its rank
is beyond K (the N-06 lesson, docs/goal/survey-experiments.md).
"""
import numpy as np

from . import topk
from .kv8 import dequantize, quantize, score_bound


def shortlist_argmax(q, k, k8=None, scale=None, K0=8, Kmax=None, t_past=0):
    """Exact argmax over keys via an int8 shortlist + exact rescore.

    q (B,T,H,dh), k (B,T_all,Hkv,dh) float32 (the exact keys); Hkv divides H.
    Query row t sits at absolute position t_past+t (causal mask as in
    kv8.attn_int8). k8 is an optional kv8.quantize(k) to reuse.
    1. approximate scores from the int8 keys (quantize k if k8 is None);
    2. keep the top-K candidates per row (the C top-k kernel);
    3. exact fp32 rescore of the candidates;
    4. certify: the exact best beats every non-candidate by more than its
       bound (score_bound); if not certified, double K and retry.
    Kmax defaults to T_all (always terminates; certified may be False).
    Returns dict(argmax (B,H,T), certified (B,H,T), K_used (B,H,T),
    exact_best (B,H,T) - the best exact score among the rescored candidates).
    """
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    B, T, H, dh = q.shape
    T_all, Hkv = k.shape[1], k.shape[2]
    group = H // Hkv
    if scale is None:
        scale = 1.0 / np.sqrt(dh)
    if k8 is None:
        k8 = quantize(k)
    kc, ks = k8
    kh = dequantize(kc, ks)                                    # (B,T_all,Hkv,dh)

    rows = np.arange(T)[:, None] + t_past
    future = np.arange(T_all)[None, :] > rows                   # (T,T_all)
    ub = score_bound(q, ks, scale)                             # (B,H,T,T_all)
    hat = np.empty((B, H, T, T_all), np.float32)
    upper = np.empty_like(hat)
    for b in range(B):
        for h in range(H):
            s = (q[b, :, h] @ kh[b, :, h // group].T) * np.float32(scale)
            u = s + ub[b, h]              # exact score <= u for visible keys
            s[future] = -np.inf
            u[future] = -np.inf           # masked keys can never be the max
            hat[b, h] = s
            upper[b, h] = u

    if Kmax is None:
        Kmax = T_all
    Kmax = max(1, min(int(Kmax), T_all))
    K = max(1, min(int(K0), Kmax))
    shape = (B, H, T)
    argmax = np.zeros(shape, np.int64)
    certified = np.zeros(shape, bool)
    K_used = np.full(shape, Kmax, np.int64)
    exact_best = np.full(shape, -np.inf, np.float32)
    pending = np.ones(shape, bool)

    while True:
        final = K >= Kmax
        for b in range(B):
            for h in range(H):
                hg = h // group
                for t in range(T):
                    if not pending[b, h, t]:
                        continue
                    _, cand = topk(hat[b, h, t], K)
                    cand = cand[cand >= 0]
                    exact = (q[b, t, h] @ k[b, cand, hg].T).astype(np.float32)
                    exact = exact * np.float32(scale)
                    exact[future[t, cand]] = -np.inf
                    j = int(np.argmax(exact))
                    # ties resolve to the smaller key index, like np.argmax
                    tied = np.flatnonzero(exact == exact[j])
                    j = int(tied[np.argmin(cand[tied])])
                    best = exact[j]
                    rest = np.ones(T_all, bool)
                    rest[cand] = False
                    bound = upper[b, h, t, rest].max() if rest.any() else -np.inf
                    ok = bool(best > bound)
                    exact_best[b, h, t] = best
                    if ok or final:
                        certified[b, h, t] = ok
                        K_used[b, h, t] = K
                        argmax[b, h, t] = cand[j]
                        pending[b, h, t] = False
        if final or not pending.any():
            break
        K = min(2 * K, Kmax)

    return dict(argmax=argmax, certified=certified, K_used=K_used,
                exact_best=exact_best)
