"""Minimal GPT (character level) on SpearVM kernels.

A pre-LN transformer stack: multi-head causal attention (softmax or linear,
per layer), fused-GELU feed-forward, softmax cross-entropy. Every matmul,
softmax, layernorm and the Adam update run in the SpearVM C kernels
(AVX2/FMA, AVX-512 when the CPU has it). float32 by default; float64 is
supported for gradchecks.

    m = MiniGPT(vocab=64, ctx=32, d=64, heads=2, hidden=128, seed=0)
    loss, grads = m.loss_and_grads(idx, targets)   # (B, T) int token ids
    m.save("lm.npz"); m2 = MiniGPT.load("lm.npz")
    text = m.generate("SpearVM ", n_tokens=120, temperature=0.8)

`attn` is either "softmax"/"linear" (every layer) or a per-layer pattern of
'l' and 's', e.g. "llllllls" for the 7:1 hybrid: the pattern's length is the
number of layers. Checkpoints (.npz) hold the weights, the architecture and
the character vocabulary, so load() returns a model ready to finetune or
generate.
"""
import json

import numpy as np

from . import (adam_update, attn_kernel, gelu_backward, gelu_erf, layernorm,
               matmul_nt, matmul_nt_gelu_train, softmax, topk)
from .linear_attn import linear_attn as _linear_attn
from .linear_attn import linear_attn_backward as _linear_attn_backward


def _contig(a):
    return np.ascontiguousarray(a)


def _ln_backward(dy, x, g, eps):
    """LayerNorm backward; the stats are recomputed from x (the forward C
    kernel keeps them in registers). Returns (dx, dg) - g is always used."""
    mean = x.mean(-1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = xc * inv
    n = x.shape[-1]
    dg = (dy * xhat).reshape(-1, n).sum(0)
    dxh = dy * g
    dx = inv / n * (n * dxh - dxh.sum(-1, keepdims=True)
                   - xhat * (dxh * xhat).sum(-1, keepdims=True))
    return dx, dg


def _parse_attn(attn):
    """'softmax'/'linear' -> one layer of that kind; 'lsls...' -> one per char."""
    if attn in ("softmax", "linear"):
        return [attn]
    assert attn and all(c in "ls" for c in attn), \
        "attn must be 'softmax', 'linear' or a pattern of 'l'/'s'"
    return ["linear" if c == "l" else "softmax" for c in attn]


class MiniGPT:
    def __init__(self, vocab, ctx=32, d=64, heads=2, hidden=128, seed=0,
                 dtype=np.float32, attn="softmax", kv_rank=None, window=None,
                 pos="learned", train_bases=False, n_kv_heads=None,
                 kv_int8=False):
        assert d % heads == 0
        assert pos in ("learned", "rope")
        if window is not None:
            assert 1 <= window <= ctx
        self.vocab, self.ctx, self.d = vocab, ctx, d
        self.heads, self.h, self.dh = heads, heads, d // heads
        self.hkv = int(n_kv_heads or heads)
        assert self.h % self.hkv == 0, "n_kv_heads must divide heads"
        if self.hkv != self.h:
            assert all(a == "softmax" for a in _parse_attn(attn)), \
                "GQA/MQA is implemented for softmax layers only"
            assert kv_rank is None, "GQA is not combined with kv_rank"
        self.hidden = hidden
        self.attn_layers = _parse_attn(attn)
        self.n_layers = L = len(self.attn_layers)
        self.kv_int8 = bool(kv_int8)
        if self.kv_int8:
            assert kv_rank is None, "kv_int8 is incompatible with kv_rank"
            assert all(a == "softmax" for a in self.attn_layers), \
                "kv_int8 needs softmax attention in every layer"
        self.kv_rank = kv_rank
        self.window = window
        self.window = window
        self.pos = pos
        self.train_bases = bool(train_bases)
        if pos == "rope":
            # RoPE is a per-query/key rotation: the kernel-trick linear layers
            # have no place for it, and the MLA latent path is not combined.
            assert all(a == "softmax" for a in self.attn_layers), \
                "pos='rope' requires softmax attention layers"
            assert kv_rank is None, "pos='rope' is not combined with kv_rank"
            assert self.dh % 2 == 0, "RoPE needs an even head dim"
            self.rope_inv = 1.0 / (10000.0 ** (np.arange(0, self.dh, 2) / self.dh))
        if train_bases:
            assert kv_rank is not None, "train_bases needs kv_rank"
        self.scale = 1.0 / np.sqrt(self.dh)
        self.dtype = np.dtype(dtype)
        self.eps = 1e-5
        self.chars = None
        rng = np.random.default_rng(seed)
        dt = self.dtype

        def rnd(*shape, scale):
            return (rng.standard_normal(shape) * scale).astype(dt)

        p = {"tok_emb": rnd(vocab, d, scale=0.02)}
        if pos == "learned":
            p["pos_emb"] = rnd(ctx, d, scale=0.02)
        for i in range(L):
            p.update({
                f"ln1_g.{i}": np.ones(d, dt), f"ln1_b.{i}": np.zeros(d, dt),
                f"Wq.{i}": rnd(d, d, scale=1 / np.sqrt(d)),
                f"Wk.{i}": rnd(self.hkv * self.dh, d, scale=1 / np.sqrt(d)),
                f"Wv.{i}": rnd(self.hkv * self.dh, d, scale=1 / np.sqrt(d)),
                f"Wo.{i}": rnd(d, d, scale=1 / np.sqrt(d)),
                f"ln2_g.{i}": np.ones(d, dt), f"ln2_b.{i}": np.zeros(d, dt),
                f"W1.{i}": rnd(hidden, d, scale=np.sqrt(2 / d)),
                f"b1.{i}": np.zeros(hidden, dt),
                f"W2.{i}": rnd(d, hidden, scale=1 / np.sqrt(hidden)),
                f"b2.{i}": np.zeros(d, dt),
            })
        p.update({"lnf_g": np.ones(d, dt), "lnf_b": np.zeros(d, dt),
                  "Wout": rnd(vocab, d, scale=1 / np.sqrt(d)),
                  "bout": np.zeros(vocab, dt)})
        self.params = p
        # MLA-style latent cache projections: per head, an orthonormal basis
        # of rank kv_rank - exact at kv_rank == dh. Fixed by default; with
        # train_bases=True they join the params and get gradients (a trained
        # MLA learns its latent subspace).
        if kv_rank is not None:
            assert 1 <= kv_rank <= self.dh
            self.Dk = np.empty((L, self.h, self.dh, kv_rank), dt)
            self.Dv = np.empty_like(self.Dk)
            for i in range(L):
                for hh in range(self.h):
                    self.Dk[i, hh] = np.linalg.qr(rng.standard_normal((self.dh, self.dh)))[0][:, :kv_rank]
                    self.Dv[i, hh] = np.linalg.qr(rng.standard_normal((self.dh, self.dh)))[0][:, :kv_rank]
            if self.train_bases:
                p["Dk"], p["Dv"] = self.Dk, self.Dv
        self._absorbed = None
        self._mask_cache = {}

    def _bases(self):
        """(Dk, Dv) from params when trained (Adam re-views them), else the
        fixed arrays."""
        if self.train_bases:
            return self.params["Dk"], self.params["Dv"]
        if self.kv_rank is None:
            return None, None
        return self.Dk, self.Dv

    def _rope(self, x, pos_start, inverse=False):
        """Rotate pairs of the last axis by absolute position (RoPE).
        Applied to q and k; the inverse undoes it in the backward."""
        B, T, h, dh = x.shape
        ang = (np.arange(pos_start, pos_start + T, dtype=np.float64)[:, None]
               * self.rope_inv[None, :])
        c = np.cos(ang).astype(self.dtype)[None, :, None, :]
        s = np.sin(ang).astype(self.dtype)[None, :, None, :]
        if inverse:
            s = -s
        xe, xo = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = xe * c - xo * s
        out[..., 1::2] = xe * s + xo * c
        return out

    # ---- forward -----------------------------------------------------------
    def _mask(self, t):
        if t not in self._mask_cache:
            self._mask_cache[t] = np.triu(np.ones((t, t), bool), 1)
        return self._mask_cache[t]

    def _attn(self, q, k, v, t_past=0, keep_probs=True, window=None, start=0):
        """Causal attention of (B, T, h, dh) queries over (B, T_all, hkv, dh)
        keys/values (hkv a divisor of h: GQA/MQA). Query t_past+i may attend
        to key j (absolute) <= t_past+i, and to j > t_past+i-window when
        `window` bounds the context; the keys start at absolute position
        `start` (a truncated cache). float32 runs the fused C kernel.
        Returns (out (B, T, h, dh), probs (B, h, T, T_all) or None)."""
        if self.dtype == np.float32:
            return attn_kernel(q, k, v, self.scale, t_past, start,
                               window or 0, keep_probs)
        B, T, h, dh = q.shape
        T_all = k.shape[1]
        group = h // k.shape[2]
        out = np.empty((B, T, h, dh), self.dtype)
        probs = np.empty((B, h, T, T_all), self.dtype) if keep_probs else None
        rows = np.arange(T)[:, None] + t_past
        cols = np.arange(T_all)[None, :] + start
        future = cols > rows
        if window is not None:
            future |= cols <= rows - window
        for b in range(B):
            for hh in range(h):
                kh = k[b, :, hh // group, :]
                s = matmul_nt(q[b, :, hh], kh) * self.scale  # (T, T_all)
                s[future] = -1e30
                pb = softmax(s)
                if keep_probs:
                    probs[b, hh] = pb
                out[b, :, hh] = matmul_nt(pb, _contig(v[b, :, hh // group, :].T))
        return out, probs

    def _proj(self, x, D):
        """Per-head (B, T, h, dh) @ D -> (B, T, h, r), D (h, dh, r)."""
        B, T, h, dh = x.shape
        r = D.shape[-1]
        out = np.empty((B, T, h, r), self.dtype)
        for hh in range(h):
            out[:, :, hh] = matmul_nt(x[:, :, hh].reshape(-1, dh),
                                     _contig(D[hh].T)).reshape(B, T, r)
        return out

    def _unproj(self, y, D):
        """Per-head (B, T, h, r) @ D^T -> (B, T, h, dh), D (h, dh, r)."""
        B, T, h, r = y.shape
        dh = D.shape[1]
        out = np.empty((B, T, h, dh), self.dtype)
        for hh in range(h):
            out[:, :, hh] = matmul_nt(y[:, :, hh].reshape(-1, r),
                                      _contig(D[hh])).reshape(B, T, dh)
        return out

    def absorb(self):
        """Precompute the MLA-absorbed inference weights: Wq/Wk/Wv down-
        projected by Dk/Dv, Wo up-projected by Dv. A latent-cache decode then
        runs plain r-dim attention with no per-token basis projections (and
        r/d of the projection FLOPs). Cleared by Adam.step() - weights move."""
        assert self.kv_rank is not None, "absorb() needs kv_rank"
        Dk, Dv = self._bases()
        p, r, h, dh, d = self.params, self.kv_rank, self.h, self.dh, self.d
        dt = self.dtype
        out = []
        for i in range(self.n_layers):
            Wq, Wk, Wv, Wo = (p[f"Wq.{i}"], p[f"Wk.{i}"], p[f"Wv.{i}"], p[f"Wo.{i}"])
            Wq_l = np.empty((h * r, d), dt)
            Wk_l = np.empty((h * r, d), dt)
            Wv_l = np.empty((h * r, d), dt)
            Wo_l = np.empty((d, h * r), dt)
            for hh in range(h):
                sl = slice(hh * dh, (hh + 1) * dh)
                Dkh = Dk[i, hh].astype(dt)
                Dvh = Dv[i, hh].astype(dt)
                Wq_l[hh * r:(hh + 1) * r] = Dkh.T @ Wq[sl]
                Wk_l[hh * r:(hh + 1) * r] = Dkh.T @ Wk[sl]
                Wv_l[hh * r:(hh + 1) * r] = Dvh.T @ Wv[sl]
                Wo_l[:, hh * r:(hh + 1) * r] = Wo[:, sl] @ Dvh
            out.append({"Wq": Wq_l, "Wk": Wk_l, "Wv": Wv_l, "Wo": Wo_l})
        self._absorbed = out

    def _attn_latent(self, q, ck, cv, Dk, Dv, t_past=0, window=None, start=0):
        """MLA-style causal attention over a *latent* cache (B, T_all, h, r).

        The down-projections are absorbed: the score q.k^T becomes
        (q Dk).c_k^T and the output (p v) becomes (p c_v) Dv^T, so the cache
        holds 2 r values per position instead of 2 dh and the score cost drops
        from T.dh to T.r. Exact at kv_rank == dh with orthogonal D."""
        B, T, h, _ = q.shape
        T_all = ck.shape[1]
        out = np.empty((B, T, h, self.dh), self.dtype)
        rows = np.arange(T)[:, None] + t_past
        cols = np.arange(T_all)[None, :] + start
        future = cols > rows
        if window is not None:
            future |= cols <= rows - window
        for b in range(B):
            for hh in range(h):
                ql = matmul_nt(q[b, :, hh], _contig(Dk[hh].T))        # (T, r)
                s = matmul_nt(ql, ck[b, :, hh]) * self.scale          # (T, T_all)
                s[future] = -1e30
                pb = softmax(s)
                o = matmul_nt(pb, _contig(cv[b, :, hh].T))             # (T, r)
                out[b, :, hh] = matmul_nt(o, _contig(Dv[hh]))         # (T, dh)
        return out

    def _kv_store(self, e, k, v):
        """Write the (already windowed) keys/values into a cache entry."""
        if self.kv_int8:
            from . import kv8
            e["kc"], e["ks"] = kv8.quantize(k)
            e["vc"], e["vs"] = kv8.quantize(v)
        else:
            e["k"], e["v"] = k, v

    def _kv_load(self, e):
        """Read (k, v) back from a cache entry, dequantizing if int8."""
        if self.kv_int8:
            from . import kv8
            return kv8.dequantize(e["kc"], e["ks"]), kv8.dequantize(e["vc"], e["vs"])
        return e["k"], e["v"]


    def _forward(self, idx, kv=None):
        """kv: per-layer inference caches [{pos, k, v}, ...] - when given,
        only the new tokens are processed and each cache is extended in
        place (no training cache). With kv_rank a cache stores the latent
        (k Dk, v Dv) - or, after absorb(), the absorbed r-dim projections.
        With pos='rope' positions are rotations, not embeddings, so the
        cache survives the sliding window (truncated at ctx or window)."""
        p, B, T = self.params, idx.shape[0], idx.shape[1]
        if isinstance(kv, dict):          # single-layer callers pass one cache
            kv = [kv]
        if kv is not None:
            assert all(a == "softmax" for a in self.attn_layers), \
                "the kv cache path needs every layer to be softmax"
            t_past = kv[0]["pos"]
        else:
            t_past = 0
        if self.pos != "rope":
            assert t_past + T <= self.ctx
        dt = self.dtype
        Dk, Dv = self._bases()
        bound = self.window if self.window is not None else (
            self.ctx if self.pos == "rope" else None)

        if self.pos == "rope":
            x = p["tok_emb"][idx]                              # (B, T, d)
        else:
            x = p["tok_emb"][idx] + p["pos_emb"][t_past:t_past + T]
        layers = []
        for i, kind in enumerate(self.attn_layers):
            xin = x
            x1 = layernorm(x.reshape(-1, self.d), p[f"ln1_g.{i}"],
                           p[f"ln1_b.{i}"], self.eps).reshape(B, T, self.d)

            q = matmul_nt(x1.reshape(-1, self.d), p[f"Wq.{i}"]).reshape(B, T, self.h, self.dh)
            k = matmul_nt(x1.reshape(-1, self.d), p[f"Wk.{i}"]).reshape(B, T, self.hkv, self.dh)
            v = matmul_nt(x1.reshape(-1, self.d), p[f"Wv.{i}"]).reshape(B, T, self.hkv, self.dh)
            if self.pos == "rope":
                q = self._rope(q, t_past)
                k = self._rope(k, t_past)

            mla_train = kv is None and self.kv_rank is not None
            extra = {}
            if kv is not None and self.kv_rank is not None \
                    and self._absorbed is not None:
                A, r = self._absorbed[i], self.kv_rank
                ql = matmul_nt(x1.reshape(-1, self.d), A["Wq"]).reshape(B, T, self.h, r)
                kl = matmul_nt(x1.reshape(-1, self.d), A["Wk"]).reshape(B, T, self.h, r)
                vl = matmul_nt(x1.reshape(-1, self.d), A["Wv"]).reshape(B, T, self.h, r)
                if t_past:
                    kl = np.concatenate([kv[i]["k"], kl], axis=1)
                    vl = np.concatenate([kv[i]["v"], vl], axis=1)
                start = kv[i].get("start", 0)
                if bound is not None and kl.shape[1] > bound:
                    drop = kl.shape[1] - bound
                    kl, vl = kl[:, drop:], vl[:, drop:]
                    start += drop
                kv[i]["k"], kv[i]["v"] = kl, vl
                kv[i]["pos"], kv[i]["start"] = t_past + T, start
                concat, probs = self._attn(ql, kl, vl, t_past, keep_probs=False,
                                           window=self.window, start=start)
                attn = matmul_nt(concat.reshape(-1, self.h * r),
                                 A["Wo"]).reshape(B, T, self.d)
            else:
                if kv is not None and self.kv_rank is not None:
                    ck = self._proj(k, Dk[i])
                    cv = self._proj(v, Dv[i])
                    if t_past:
                        ck = np.concatenate([kv[i]["k"], ck], axis=1)
                        cv = np.concatenate([kv[i]["v"], cv], axis=1)
                    start = kv[i].get("start", 0)
                    if bound is not None and ck.shape[1] > bound:
                        drop = ck.shape[1] - bound
                        ck, cv = ck[:, drop:], cv[:, drop:]
                        start += drop
                    kv[i]["k"], kv[i]["v"] = ck, cv
                    kv[i]["pos"], kv[i]["start"] = t_past + T, start
                    concat, probs = self._attn_latent(q, ck, cv, Dk[i], Dv[i],
                                                      t_past, window=self.window,
                                                      start=start), None
                elif mla_train:
                    ql = self._proj(q, Dk[i])
                    kl = self._proj(k, Dk[i])
                    vl = self._proj(v, Dv[i])
                    out_l, probs = self._attn(ql, kl, vl, keep_probs=True)
                    concat = self._unproj(out_l, Dv[i])
                    extra = dict(mla=True, ql=ql, kl=kl, vl=vl, out_l=out_l)
                else:
                    if kv is not None and t_past:
                        k_old, v_old = self._kv_load(kv[i])
                        k = np.concatenate([k_old, k], axis=1)
                        v = np.concatenate([v_old, v], axis=1)
                    start = kv[i].get("start", 0) if kv is not None else 0
                    if kv is not None and bound is not None \
                            and k.shape[1] > bound:
                        drop = k.shape[1] - bound
                        k, v = k[:, drop:], v[:, drop:]
                        start += drop
                    if kind == "linear":
                        concat, probs = _linear_attn(q, k, v), None
                    else:
                        concat, probs = self._attn(q, k, v, t_past,
                                                  keep_probs=kv is None,
                                                  window=self.window, start=start)
                    if kv is not None:
                        self._kv_store(kv[i], k, v)
                        kv[i]["pos"], kv[i]["start"] = t_past + T, start
                attn = matmul_nt(concat.reshape(-1, self.d),
                                 p[f"Wo.{i}"]).reshape(B, T, self.d)
            x2 = x + attn
            x2n = layernorm(x2.reshape(-1, self.d), p[f"ln2_g.{i}"],
                            p[f"ln2_b.{i}"], self.eps)

            if dt == np.float32:
                ffn, pre = matmul_nt_gelu_train(x2n, p[f"W1.{i}"], p[f"b1.{i}"])
            else:
                pre = matmul_nt(x2n, p[f"W1.{i}"]) + p[f"b1.{i}"]
                ffn = gelu_erf(pre)
            x = x2 + (matmul_nt(ffn, p[f"W2.{i}"]) + p[f"b2.{i}"]).reshape(B, T, self.d)

            layers.append(dict(x=xin, x1=x1, q=q, k=k, v=v, probs=probs,
                               concat=concat, attn=attn, x2=x2, x2n=x2n,
                               ffn=ffn, pre=pre, **extra))

        x3n = layernorm(x.reshape(-1, self.d), p["lnf_g"], p["lnf_b"], self.eps)
        logits = matmul_nt(x3n, p["Wout"]) + p["bout"]   # (B*T, V)
        if kv is not None:
            return logits, None
        return logits, dict(layers=layers, x3=x, x3n=x3n, logits=logits, idx=idx)

    def predict_logits(self, idx):
        return self._forward(np.asarray(idx))[0].reshape(idx.shape[0], idx.shape[1], self.vocab)

    # ---- loss + exact gradients ---------------------------------------------
    def _block_backward(self, i, dout, c, g):
        """Backward of one pre-LN block; returns d(block input)."""
        p, d = self.params, self.d
        B, T = c["x"].shape[:2]
        dx2 = dout
        g[f"W2.{i}"] = matmul_nt(_contig(dout.T), _contig(c["ffn"].T))
        g[f"b2.{i}"] = dout.sum(0)
        dffn = matmul_nt(dout, _contig(p[f"W2.{i}"].T))       # (N, hidden)
        dpre = gelu_backward(dffn, c["pre"])
        g[f"W1.{i}"] = matmul_nt(_contig(dpre.T), _contig(c["x2n"].T))
        g[f"b1.{i}"] = dpre.sum(0)
        dx2n = matmul_nt(dpre, _contig(p[f"W1.{i}"].T))
        dx2ln, g[f"ln2_g.{i}"] = _ln_backward(dx2n, c["x2"].reshape(-1, d),
                                             p[f"ln2_g.{i}"], self.eps)
        g[f"ln2_b.{i}"] = dx2n.sum(0)
        dx2 = dx2 + dx2ln                             # x2 feeds residual and LN2

        dattn = dx2.reshape(-1, d)
        g[f"Wo.{i}"] = matmul_nt(_contig(dattn.T), _contig(c["concat"].reshape(-1, d).T))
        dconcat = matmul_nt(dattn, _contig(p[f"Wo.{i}"].T)).reshape(B, T, self.h, self.dh)

        if c.get("mla"):
            # latent attention during training: gradients through the
            # projections, and the Dk/Dv bases themselves.
            Dk, Dv = self._bases()
            r = self.kv_rank
            dout_l = self._proj(dconcat, Dv[i])               # (B, T, h, r)
            ql, kl, vl = c["ql"], c["kl"], c["vl"]
            dql = np.zeros((B, T, self.h, r), self.dtype)
            dkl = np.zeros_like(dql)
            dvl = np.zeros_like(dql)
            for b in range(B):
                for hh in range(self.h):
                    pb = c["probs"][b, hh]
                    do = dout_l[b, :, hh]
                    dp = matmul_nt(do, vl[b, :, hh])           # dO . V^T
                    ds = pb * (dp - (dp * pb).sum(-1, keepdims=True))
                    ds = ds * self.scale
                    dql[b, :, hh] = matmul_nt(ds, _contig(kl[b, :, hh].T))
                    dkl[b, :, hh] = matmul_nt(_contig(ds.T), _contig(ql[b, :, hh].T))
                    dvl[b, :, hh] = matmul_nt(_contig(pb.T), _contig(do.T))
            gDk = np.zeros_like(Dk[i])
            gDv = np.zeros_like(Dv[i])
            dq = np.zeros((B, T, self.h, self.dh), self.dtype)
            dk = np.zeros_like(dq)
            dv = np.zeros_like(dq)
            for hh in range(self.h):
                Qh = c["q"][:, :, hh].reshape(-1, self.dh)
                Kh = c["k"][:, :, hh].reshape(-1, self.dh)
                Vh = c["v"][:, :, hh].reshape(-1, self.dh)
                Dqh = dql[:, :, hh].reshape(-1, r)
                Dkh_ = dkl[:, :, hh].reshape(-1, r)
                Dvh_ = dvl[:, :, hh].reshape(-1, r)
                gDk[hh] = _contig(Qh.T) @ Dqh + _contig(Kh.T) @ Dkh_
                gDv[hh] = (_contig(Vh.T) @ Dvh_
                           + _contig(dconcat[:, :, hh].reshape(-1, self.dh).T)
                           @ c["out_l"][:, :, hh].reshape(-1, r))
                dq[:, :, hh] = matmul_nt(Dqh, _contig(Dk[i, hh])).reshape(B, T, self.dh)
                dk[:, :, hh] = matmul_nt(Dkh_, _contig(Dk[i, hh])).reshape(B, T, self.dh)
                dv[:, :, hh] = matmul_nt(Dvh_, _contig(Dv[i, hh])).reshape(B, T, self.dh)
            if self.train_bases:
                g.setdefault("Dk", np.zeros_like(self.params["Dk"]))[i] = gDk
                g.setdefault("Dv", np.zeros_like(self.params["Dv"]))[i] = gDv
        elif self.attn_layers[i] == "linear":
            dq, dk, dv = _linear_attn_backward(c["q"], c["k"], c["v"],
                                              c["concat"], dconcat)
        else:
            group = self.h // self.hkv
            dq = np.zeros((B, T, self.h, self.dh), self.dtype)
            dk = np.zeros((B, T, self.hkv, self.dh), self.dtype)
            dv = np.zeros_like(dk)
            for b in range(B):
                for hh in range(self.h):
                    hk = hh // group
                    pb = c["probs"][b, hh]
                    do = dconcat[b, :, hh]
                    dp = matmul_nt(do, c["v"][b, :, hk])           # dO . V^T
                    ds = pb * (dp - (dp * pb).sum(-1, keepdims=True))
                    ds = ds * self.scale
                    dq[b, :, hh] = matmul_nt(ds, _contig(c["k"][b, :, hk].T))
                    dk[b, :, hk] += matmul_nt(_contig(ds.T), _contig(c["q"][b, :, hh].T))
                    dv[b, :, hk] += matmul_nt(_contig(pb.T), _contig(do.T))
            if self.pos == "rope":              # undo the rotation
                dq = self._rope(dq, 0, inverse=True)
                dk = self._rope(dk, 0, inverse=True)
        dqf = dq.reshape(-1, d)
        dkf = dk.reshape(-1, self.hkv * self.dh)
        dvf = dv.reshape(-1, self.hkv * self.dh)
        x1f = _contig(c["x1"].reshape(-1, d).T)
        g[f"Wq.{i}"] = matmul_nt(_contig(dqf.T), x1f)
        g[f"Wk.{i}"] = matmul_nt(_contig(dkf.T), x1f)
        g[f"Wv.{i}"] = matmul_nt(_contig(dvf.T), x1f)
        dx1 = (matmul_nt(dqf, _contig(p[f"Wq.{i}"].T))
               + matmul_nt(dkf, _contig(p[f"Wk.{i}"].T))
               + matmul_nt(dvf, _contig(p[f"Wv.{i}"].T)))

        # first layernorm + residual (dx2 already flows to x through x2 = x + attn)
        dx1_ln, g[f"ln1_g.{i}"] = _ln_backward(dx1, c["x"].reshape(-1, d),
                                              p[f"ln1_g.{i}"], self.eps)
        g[f"ln1_b.{i}"] = dx1.sum(0)
        return dx2.reshape(-1, d) + dx1_ln

    def loss_and_grads(self, idx, targets):
        """Cross-entropy over all positions and exact gradients (matmul_nt
        convention: matmul_nt(A, B) = A . B^T, so d(x.W^T) = dX . W is
        matmul_nt(dX, W.T))."""
        idx = np.asarray(idx, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.int64)
        B, T = idx.shape
        d = self.d
        N = B * T
        p = self.params
        logits, c = self._forward(idx)

        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z.astype(np.float64))
        probs /= probs.sum(axis=1, keepdims=True)
        y = targets.reshape(-1)
        loss = float(-np.mean(np.log(probs[np.arange(N), y] + 1e-30)))

        g = {}
        dlogits = probs.astype(self.dtype)
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        # head + final layernorm
        g["Wout"] = matmul_nt(_contig(dlogits.T), _contig(c["x3n"].T))
        g["bout"] = dlogits.sum(0)
        dx3n = matmul_nt(dlogits, _contig(p["Wout"].T))
        dx, g["lnf_g"] = _ln_backward(dx3n, c["x3"].reshape(-1, d), p["lnf_g"], self.eps)
        g["lnf_b"] = dx3n.sum(0)

        # the stack, last layer first
        for i in reversed(range(self.n_layers)):
            dx = self._block_backward(i, dx, c["layers"][i], g)

        # embeddings
        dtok = np.zeros_like(p["tok_emb"])
        np.add.at(dtok, idx, dx.reshape(B, T, d))
        g["tok_emb"] = dtok
        if "pos_emb" in p:
            g["pos_emb"] = np.zeros_like(p["pos_emb"])
            g["pos_emb"][:T] = dx.reshape(B, T, d).sum(0)
        for kk in p:
            g.setdefault(kk, np.zeros_like(p[kk]))
        return loss, g

    # ---- inference ----------------------------------------------------------
    def _sample(self, logits, temperature, rng, top_k=None, top_p=None):
        logits = logits.astype(np.float64) / temperature
        if top_k is not None and top_k < self.vocab:
            _, idx = topk(logits.astype(np.float32), int(top_k))
            keep = np.zeros(self.vocab, bool)
            keep[idx] = True
            logits = np.where(keep, logits, -np.inf)
        pr = np.exp(logits - logits.max())
        pr /= pr.sum()
        if top_p is not None and top_p < 1.0:
            order = np.argsort(-pr)
            cum = np.cumsum(pr[order])
            cut = int(np.searchsorted(cum, top_p) + 1)
            keep = np.zeros(self.vocab, bool)
            keep[order[:max(1, cut)]] = True
            pr = np.where(keep, pr, 0.0)
            pr /= pr.sum()
        return int(rng.choice(self.vocab, p=pr))

    def generate(self, seed_text, n_tokens=120, temperature=0.8, seed=0,
                 use_cache=True, top_k=None, top_p=None):
        """Sample n_tokens chars over a sliding window of at most ctx tokens.
        With use_cache each step only processes the newest token against the
        cached keys/values. Learned absolute position embeddings go stale
        when the window slides, so the cache is dropped and the prefix
        recomputed; with pos='rope' positions are rotations, so the cache
        survives the slide (bounded at ctx or window) and stays exact.
        top_k / top_p truncate the sampling distribution."""
        assert self.chars is not None, "vocabulary unknown: set model.chars first"
        rng = np.random.default_rng(seed)
        idx = {ch: i for i, ch in enumerate(self.chars)}
        hist = [idx.get(ch, 0) for ch in seed_text[-self.ctx:]] or [0]
        out = list(seed_text)
        use_cache = use_cache and all(a == "softmax" for a in self.attn_layers)
        kv = [{"pos": 0, "k": None, "v": None, "start": 0}
              for _ in self.attn_layers] if use_cache else None
        logits = self._forward(np.asarray([hist]), kv=kv)[0][-1]
        for _ in range(n_tokens):
            tok = self._sample(logits, temperature, rng, top_k, top_p)
            out.append(self.chars[tok])
            hist.append(tok)
            if len(hist) > self.ctx:
                hist.pop(0)
                if self.pos != "rope":
                    # stale absolute position embeddings: recompute instead
                    kv = None
            if kv is not None:
                logits = self._forward(np.asarray([[tok]]), kv=kv)[0][-1]
            else:
                logits = self._forward(np.asarray([hist]))[0][-1]
        return "".join(out)

    def generate_batch(self, seed_texts, n_tokens=120, temperature=0.8,
                       seed=0, use_cache=True, top_k=None, top_p=None):
        """Sample several sequences in one batched forward per step.

        Sequence i draws from rng seed+i, so its output equals
        generate(seed_texts[i], seed=seed+i) whenever the prompts have equal
        length (unequal lengths are run in their own length group, so the
        batched result stays exact)."""
        outs = [None] * len(seed_texts)
        groups = {}
        for i, s in enumerate(seed_texts):
            groups.setdefault(len(s), []).append(i)
        for idxs in groups.values():
            res = self._generate_group([seed_texts[i] for i in idxs], n_tokens,
                                       temperature, seed, idxs, use_cache,
                                       top_k, top_p)
            for i, r in zip(idxs, res):
                outs[i] = r
        return outs

    def _generate_group(self, seeds, n_tokens, temperature, base_seed, idxs,
                        use_cache, top_k, top_p):
        assert self.chars is not None, "vocabulary unknown: set model.chars first"
        rngs = [np.random.default_rng(base_seed + i) for i in idxs]
        tokmap = {ch: i for i, ch in enumerate(self.chars)}
        B = len(seeds)
        hists = [[tokmap.get(ch, 0) for ch in s[-self.ctx:]] or [0]
                 for s in seeds]
        out = [list(s) for s in seeds]
        use_cache = use_cache and all(a == "softmax" for a in self.attn_layers)
        kv = [{"pos": 0, "k": None, "v": None, "start": 0}
              for _ in self.attn_layers] if use_cache else None
        logits = self._forward(np.asarray(hists), kv=kv)[0]
        logits = logits.reshape(B, -1, self.vocab)[:, -1]
        for _ in range(n_tokens):
            toks = [self._sample(logits[b], temperature, rngs[b], top_k, top_p)
                    for b in range(B)]
            for b in range(B):
                out[b].append(self.chars[toks[b]])
                hists[b].append(toks[b])
            if len(hists[0]) > self.ctx:
                for h in hists:
                    h.pop(0)
                if self.pos != "rope":
                    kv = None
            if kv is not None:
                logits = self._forward(np.asarray([[t] for t in toks]),
                                       kv=kv)[0]
            else:
                logits = self._forward(np.asarray(hists))[0]
            logits = logits.reshape(B, -1, self.vocab)[:, -1]
        return ["".join(o) for o in out]

    # ---- checkpoints --------------------------------------------------------
    def config(self):
        return {"vocab": self.vocab, "ctx": self.ctx, "d": self.d,
                "heads": self.heads, "hidden": self.hidden,
                "dtype": self.dtype.name, "n_kv_heads": self.hkv,
                "attn": "".join("s" if a == "softmax" else "l"
                               for a in self.attn_layers),
                "kv_rank": self.kv_rank, "window": self.window,
                "pos": self.pos, "train_bases": self.train_bases}

    def save(self, path):
        extra = ({"Dk": self.Dk, "Dv": self.Dv}
                 if self.kv_rank is not None and not self.train_bases else {})
        np.savez(path, config=np.array(json.dumps(self.config())),
                 vocab=np.array("".join(self.chars) if self.chars else ""),
                 **{"p_" + k: v for k, v in self.params.items()}, **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        cfg = json.loads(str(z["config"]))
        cfg["dtype"] = np.dtype(cfg["dtype"])
        m = cls(**cfg)
        for k in list(m.params):
            m.params[k] = np.array(z["p_" + k], dtype=m.dtype)
        if m.kv_rank is not None:
            if m.train_bases:                 # Dk/Dv came back as params
                m.Dk, m.Dv = m.params["Dk"], m.params["Dv"]
            else:
                m.Dk = np.array(z["Dk"], dtype=m.dtype)
                m.Dv = np.array(z["Dv"], dtype=m.dtype)
        vocab = str(z["vocab"])
        m.chars = list(vocab) if vocab else None
        return m

    def save_mmap(self, path):
        """Checkpoint in the mmap container (`checkpoint.py`): 64-byte header
        with a CRC32, zero-copy `load_mmap()`. Same content as save()."""
        from .checkpoint import save
        extra = ({"Dk": self.Dk, "Dv": self.Dv}
                 if self.kv_rank is not None and not self.train_bases else {})
        arrays = {"p_" + k: v for k, v in self.params.items()}
        arrays.update(extra)
        return save(path, arrays, meta={
            "config": self.config(),
            "vocab": "".join(self.chars) if self.chars else ""})

    @classmethod
    def load_mmap(cls, path, mmap=True):
        """Load a save_mmap() checkpoint; the weights stay memmap views when
        mmap=True (read-only: Adam copies before its first update)."""
        from .checkpoint import load
        arrays, meta = load(path, mmap=mmap)
        cfg = dict(meta["config"])
        cfg["dtype"] = np.dtype(cfg["dtype"])
        m = cls(**cfg)
        for k in list(m.params):
            a = arrays["p_" + k]
            m.params[k] = a if a.dtype == m.dtype else np.asarray(a, dtype=m.dtype)
        if m.kv_rank is not None:
            if m.train_bases:
                m.Dk, m.Dv = m.params["Dk"], m.params["Dv"]
            else:
                m.Dk, m.Dv = arrays["Dk"], arrays["Dv"]
        vocab = meta.get("vocab", "")
        m.chars = list(vocab) if vocab else None
        return m


class Adam:
    """Adam over a single flat buffer (views into the model params).

    The float32 update runs in the SpearVM C kernel; float64 falls back to
    the equivalent numpy formula.
    """

    def __init__(self, model, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.model, self.lr, self.b1, self.b2, self.eps = model, lr, b1, b2, eps
        self.t = 0
        self.keys = sorted(model.params)
        flat = np.concatenate([model.params[k].ravel() for k in self.keys])
        self.flat = flat.astype(model.dtype)
        self.m = np.zeros_like(self.flat)
        self.v = np.zeros_like(self.flat)
        off = 0
        for k in self.keys:
            a = model.params[k]
            model.params[k] = self.flat[off:off + a.size].reshape(a.shape)
            off += a.size
        model._absorbed = None               # params were re-viewed

    def step(self, grads):
        self.model._absorbed = None          # weights move: absorbed stale
        self.t += 1
        g = np.concatenate([np.ravel(grads[k]) for k in self.keys]).astype(self.flat.dtype)
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        step_size = self.lr * np.sqrt(c2) / c1
        eps2 = self.eps * np.sqrt(c2)
        if adam_update(self.flat, g, self.m, self.v, step_size,
                       self.b1, self.b2, eps2):
            return
        m, v = self.m, self.v
        m *= self.b1
        m += (1 - self.b1) * g
        v *= self.b2
        v += (1 - self.b2) * g * g
        self.flat -= step_size * m / (np.sqrt(v) + eps2)


def train_step(model, opt, idx, targets):
    loss, grads = model.loss_and_grads(idx, targets)
    opt.step(grads)
    return loss
