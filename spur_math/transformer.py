"""Minimal GPT (character level) on SpearVM kernels.

One pre-LN block, multi-head causal attention, fused-GELU feed-forward,
softmax cross-entropy. Every matmul, softmax, layernorm and the Adam update
run in the SpearVM C kernels (AVX2/FMA, AVX-512 when the CPU has it).
float32 by default; float64 is supported for gradchecks.

    m = MiniGPT(vocab=64, ctx=32, d=64, heads=2, hidden=128, seed=0)
    loss, grads = m.loss_and_grads(idx, targets)   # (B, T) int token ids
    m.save("lm.npz"); m2 = MiniGPT.load("lm.npz")
    text = m.generate("SpearVM ", n_tokens=120, temperature=0.8)

Checkpoints (.npz) hold the weights, the architecture and the character
vocabulary, so load() returns a model ready to finetune or generate.
"""
import json

import numpy as np

from . import (adam_update, gelu_backward, gelu_erf, layernorm, matmul_nt,
               matmul_nt_gelu_train, softmax)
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


class MiniGPT:
    def __init__(self, vocab, ctx=32, d=64, heads=2, hidden=128, seed=0,
                 dtype=np.float32, attn="softmax"):
        assert d % heads == 0
        assert attn in ("softmax", "linear"), attn
        self.vocab, self.ctx, self.d = vocab, ctx, d
        self.heads, self.h, self.dh = heads, heads, d // heads
        self.hidden = hidden
        self.attn = attn
        self.scale = 1.0 / np.sqrt(self.dh)
        self.dtype = np.dtype(dtype)
        self.eps = 1e-5
        self.chars = None
        rng = np.random.default_rng(seed)
        dt = self.dtype

        def rnd(*shape, scale):
            return (rng.standard_normal(shape) * scale).astype(dt)

        self.params = {
            "tok_emb": rnd(vocab, d, scale=0.02),
            "pos_emb": rnd(ctx, d, scale=0.02),
            "ln1_g": np.ones(d, dt), "ln1_b": np.zeros(d, dt),
            "Wq": rnd(d, d, scale=1 / np.sqrt(d)),
            "Wk": rnd(d, d, scale=1 / np.sqrt(d)),
            "Wv": rnd(d, d, scale=1 / np.sqrt(d)),
            "Wo": rnd(d, d, scale=1 / np.sqrt(d)),
            "ln2_g": np.ones(d, dt), "ln2_b": np.zeros(d, dt),
            "W1": rnd(hidden, d, scale=np.sqrt(2 / d)),
            "b1": np.zeros(hidden, dt),
            "W2": rnd(d, hidden, scale=1 / np.sqrt(hidden)),
            "b2": np.zeros(d, dt),
            "lnf_g": np.ones(d, dt), "lnf_b": np.zeros(d, dt),
            "Wout": rnd(vocab, d, scale=1 / np.sqrt(d)),
            "bout": np.zeros(vocab, dt),
        }
        self._mask_cache = {}

    # ---- forward -----------------------------------------------------------
    def _mask(self, t):
        if t not in self._mask_cache:
            self._mask_cache[t] = np.triu(np.ones((t, t), bool), 1)
        return self._mask_cache[t]

    def _attn(self, q, k, v, t_past=0, keep_probs=True):
        """Causal attention of (B, T, h, dh) queries over (B, T_all, h, dh)
        keys/values. Position t_past+i may attend to j <= t_past+i.
        Returns (out (B, T, h, dh), probs (B, h, T, T_all) or None)."""
        B, T, h, dh = q.shape
        T_all = k.shape[1]
        out = np.empty((B, T, h, dh), self.dtype)
        probs = np.empty((B, h, T, T_all), self.dtype) if keep_probs else None
        rows = np.arange(T)[:, None] + t_past
        cols = np.arange(T_all)[None, :]
        future = cols > rows
        for b in range(B):
            for hh in range(h):
                s = matmul_nt(q[b, :, hh], k[b, :, hh]) * self.scale  # (T, T_all)
                s[future] = -1e30
                pb = softmax(s)
                if keep_probs:
                    probs[b, hh] = pb
                out[b, :, hh] = matmul_nt(pb, _contig(v[b, :, hh].T))
        return out, probs

    def _forward(self, idx, kv=None):
        """kv: inference cache {pos, k, v} - when given, only the new tokens
        are processed and the cache is extended in place (no training cache)."""
        p, B, T = self.params, idx.shape[0], idx.shape[1]
        t_past = 0 if kv is None else kv["pos"]
        assert t_past + T <= self.ctx
        dt = self.dtype

        x = p["tok_emb"][idx] + p["pos_emb"][t_past:t_past + T]   # (B, T, d)
        x1 = layernorm(x.reshape(-1, self.d), p["ln1_g"], p["ln1_b"], self.eps).reshape(B, T, self.d)

        q = matmul_nt(x1.reshape(-1, self.d), p["Wq"]).reshape(B, T, self.h, self.dh)
        k = matmul_nt(x1.reshape(-1, self.d), p["Wk"]).reshape(B, T, self.h, self.dh)
        v = matmul_nt(x1.reshape(-1, self.d), p["Wv"]).reshape(B, T, self.h, self.dh)
        if kv is not None and t_past:
            k = np.concatenate([kv["k"], k], axis=1)
            v = np.concatenate([kv["v"], v], axis=1)

        if self.attn == "linear":
            assert kv is None, ("linear attention has no kv cache here "
                                "(its constant-state cache is not implemented)")
            concat, probs = _linear_attn(q, k, v), None
        else:
            concat, probs = self._attn(q, k, v, t_past, keep_probs=kv is None)
        if kv is not None:
            kv["k"], kv["v"], kv["pos"] = k, v, t_past + T

        attn = matmul_nt(concat.reshape(-1, self.d), p["Wo"]).reshape(B, T, self.d)
        x2 = x + attn
        x2n = layernorm(x2.reshape(-1, self.d), p["ln2_g"], p["ln2_b"], self.eps)

        if dt == np.float32:
            ffn, pre = matmul_nt_gelu_train(x2n, p["W1"], p["b1"])
        else:
            pre = matmul_nt(x2n, p["W1"]) + p["b1"]
            ffn = gelu_erf(pre)
        x3 = x2 + (matmul_nt(ffn, p["W2"]) + p["b2"]).reshape(B, T, self.d)
        x3n = layernorm(x3.reshape(-1, self.d), p["lnf_g"], p["lnf_b"], self.eps)

        logits = matmul_nt(x3n, p["Wout"]) + p["bout"]   # (B*T, V)
        if kv is not None:
            return logits, None
        cache = dict(idx=idx, x=x, x1=x1, q=q, k=k, v=v, probs=probs,
                     concat=concat, attn=attn, x2=x2, x2n=x2n, ffn=ffn,
                     pre=pre, x3=x3, x3n=x3n, logits=logits)
        return logits, cache

    def predict_logits(self, idx):
        return self._forward(np.asarray(idx))[0].reshape(idx.shape[0], idx.shape[1], self.vocab)

    # ---- loss + exact gradients ---------------------------------------------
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
        dx3, g["lnf_g"] = _ln_backward(dx3n, c["x3"].reshape(-1, d), p["lnf_g"], self.eps)
        g["lnf_b"] = dx3n.sum(0)

        # residual + feed-forward
        dx2 = dx3                                     # x3 = x2 + ffn_out
        g["W2"] = matmul_nt(_contig(dx3.T), _contig(c["ffn"].T))
        g["b2"] = dx3.sum(0)
        dffn = matmul_nt(dx3, _contig(p["W2"].T))      # (N, hidden)
        dpre = gelu_backward(dffn, c["pre"])
        g["W1"] = matmul_nt(_contig(dpre.T), _contig(c["x2n"].T))
        g["b1"] = dpre.sum(0)
        dx2n = matmul_nt(dpre, _contig(p["W1"].T))
        dx2ln, g["ln2_g"] = _ln_backward(dx2n, c["x2"].reshape(-1, d), p["ln2_g"], self.eps)
        g["ln2_b"] = dx2n.sum(0)
        dx2 = dx2 + dx2ln                             # x2 feeds residual and LN2

        # attention output projection
        dattn = dx2.reshape(-1, d)
        g["Wo"] = matmul_nt(_contig(dattn.T), _contig(c["concat"].reshape(-1, d).T))
        dconcat = matmul_nt(dattn, _contig(p["Wo"].T)).reshape(B, T, self.h, self.dh)

        # per-head attention
        if self.attn == "linear":
            dq, dk, dv = _linear_attn_backward(c["q"], c["k"], c["v"],
                                              c["concat"], dconcat)
        else:
            dq = np.zeros((B, T, self.h, self.dh), self.dtype)
            dk = np.zeros_like(dq)
            dv = np.zeros_like(dq)
            for b in range(B):
                for hh in range(self.h):
                    pb = c["probs"][b, hh]
                    do = dconcat[b, :, hh]
                    dp = matmul_nt(do, c["v"][b, :, hh])           # dO . V^T
                    ds = pb * (dp - (dp * pb).sum(-1, keepdims=True))
                    ds = ds * self.scale
                    dq[b, :, hh] = matmul_nt(ds, _contig(c["k"][b, :, hh].T))
                    dk[b, :, hh] = matmul_nt(_contig(ds.T), _contig(c["q"][b, :, hh].T))
                    dv[b, :, hh] = matmul_nt(_contig(pb.T), _contig(do.T))
        dqf, dkf, dvf = dq.reshape(-1, d), dk.reshape(-1, d), dv.reshape(-1, d)
        x1f = _contig(c["x1"].reshape(-1, d).T)
        g["Wq"] = matmul_nt(_contig(dqf.T), x1f)
        g["Wk"] = matmul_nt(_contig(dkf.T), x1f)
        g["Wv"] = matmul_nt(_contig(dvf.T), x1f)
        dx1 = (matmul_nt(dqf, _contig(p["Wq"].T)) + matmul_nt(dkf, _contig(p["Wk"].T))
               + matmul_nt(dvf, _contig(p["Wv"].T)))

        # first layernorm + embeddings (LN1 backward applies to dx1 only:
        # dx2 already flows to x through the residual x2 = x + attn)
        dx1_ln, g["ln1_g"] = _ln_backward(dx1, c["x"].reshape(-1, d), p["ln1_g"], self.eps)
        g["ln1_b"] = dx1.sum(0)
        dx = dx2.reshape(-1, d) + dx1_ln
        dtok = np.zeros_like(p["tok_emb"])
        np.add.at(dtok, idx, dx.reshape(B, T, d))
        g["tok_emb"] = dtok
        g["pos_emb"] = np.zeros_like(p["pos_emb"])
        g["pos_emb"][:T] = dx.reshape(B, T, d).sum(0)
        for kk in p:
            g.setdefault(kk, np.zeros_like(p[kk]))
        return loss, g

    # ---- inference ----------------------------------------------------------
    def _sample(self, logits, temperature, rng):
        logits = logits.astype(np.float64) / temperature
        pr = np.exp(logits - logits.max())
        pr /= pr.sum()
        return int(rng.choice(self.vocab, p=pr))

    def generate(self, seed_text, n_tokens=120, temperature=0.8, seed=0, use_cache=True):
        """Sample n_tokens chars over a sliding window of at most ctx tokens.
        With use_cache each step only processes the newest token against the
        cached keys/values while the window still grows; once it slides,
        absolute positions are stale and the prefix is recomputed per step."""
        assert self.chars is not None, "vocabulary unknown: set model.chars first"
        rng = np.random.default_rng(seed)
        idx = {ch: i for i, ch in enumerate(self.chars)}
        hist = [idx.get(ch, 0) for ch in seed_text[-self.ctx:]] or [0]
        out = list(seed_text)
        use_cache = use_cache and self.attn == "softmax"  # linear: no kv cache
        kv = {"pos": 0, "k": None, "v": None} if use_cache else None
        logits = self._forward(np.asarray([hist]), kv=kv)[0][-1]
        for _ in range(n_tokens):
            tok = self._sample(logits, temperature, rng)
            out.append(self.chars[tok])
            hist.append(tok)
            if len(hist) > self.ctx:
                hist.pop(0)
                kv = None      # window slid: cached absolute positions are stale
            if kv is not None:
                logits = self._forward(np.asarray([[tok]]), kv=kv)[0][-1]
            else:
                logits = self._forward(np.asarray([hist]))[0][-1]
        return "".join(out)

    # ---- checkpoints --------------------------------------------------------
    def config(self):
        return {"vocab": self.vocab, "ctx": self.ctx, "d": self.d,
                "heads": self.heads, "hidden": self.hidden,
                "dtype": self.dtype.name, "attn": self.attn}

    def save(self, path):
        np.savez(path, config=np.array(json.dumps(self.config())),
                 vocab=np.array("".join(self.chars) if self.chars else ""),
                 **{"p_" + k: v for k, v in self.params.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        cfg = json.loads(str(z["config"]))
        cfg["dtype"] = np.dtype(cfg["dtype"])
        m = cls(**cfg)
        for k in list(m.params):
            m.params[k] = np.array(z["p_" + k], dtype=m.dtype)
        vocab = str(z["vocab"])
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

    def step(self, grads):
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
