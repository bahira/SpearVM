"""PHOTON-style two-level hierarchy (prototype, one coarse level).

Encoder: token embeddings (+ local pos_emb inside the chunk) are concatenated
per chunk and linearly chunked (W_ch) into M = T / C chunk vectors; a causal
transformer block (+ chunk pos_emb) summarizes the chunks into h (B, M, d).
Heads and losses (PHOTON paper, single coarse level):
  - next-context: h_m predicts the next chunk vector z_{m+1} (MSE),
  - converter: cond_m = W_cv h_{m-1} + b_cv (R conditioning vectors, cond_0
    = b_cv) - a 1x1 conv over the chunk axis, no recurrence,
  - local decoder: one causal transformer block over [cond_m (R); tokens (C)]
    per chunk (batch B*M, length L = R + C, no cross-chunk attention),
  - reconstruction: the decoder token outputs predict the encoder's token
    input x (MSE), forcing the conditioning vectors to carry the context,
  - next-token CE from the same decoder token outputs.

Bounded attention: the decoder sees at most R + C positions, the encoder M
chunk vectors. KV cache per chunk: M encoder pairs + one bounded decoder pair
per position - O(T/C + R + C) instead of O(T).

Scope/omitted vs the paper: one coarse level (no deep hierarchy), one encoder
and one decoder block, no multi-head cross-chunk decoder, no checkpoint I/O.
Hand-written backward, f64 gradchecked (`tests/test_photon.py`).
"""
import numpy as np

from . import (gelu_backward, gelu_erf, layernorm, matmul_nt,
               matmul_nt_gelu_train, softmax)
from .transformer import _contig, _ln_backward


def _blk_fwd(x, p, k, heads, eps, masks):
    """Pre-LN causal transformer block over (N, T, d). Returns (out, cache)."""
    N, T, d = x.shape
    dh = d // heads
    scale = 1.0 / np.sqrt(dh)
    x1 = layernorm(x.reshape(-1, d), p[f"{k}.ln1_g"], p[f"{k}.ln1_b"],
                   eps).reshape(N, T, d)
    q = matmul_nt(x1.reshape(-1, d), p[f"{k}.Wq"]).reshape(N, T, heads, dh)
    kk = matmul_nt(x1.reshape(-1, d), p[f"{k}.Wk"]).reshape(N, T, heads, dh)
    v = matmul_nt(x1.reshape(-1, d), p[f"{k}.Wv"]).reshape(N, T, heads, dh)
    if T not in masks:
        masks[T] = np.triu(np.ones((T, T), bool), 1)
    future = masks[T]
    probs = np.empty((N, heads, T, T), x.dtype)
    out = np.empty((N, T, heads, dh), x.dtype)
    for b in range(N):
        for hh in range(heads):
            s = matmul_nt(q[b, :, hh], kk[b, :, hh]) * scale
            s[future] = -1e30
            pb = softmax(s)
            probs[b, hh] = pb
            out[b, :, hh] = matmul_nt(pb, _contig(v[b, :, hh].T))
    concat = out.reshape(N, T, d)
    attn = matmul_nt(concat.reshape(-1, d), p[f"{k}.Wo"]).reshape(N, T, d)
    x2 = x + attn
    x2n = layernorm(x2.reshape(-1, d), p[f"{k}.ln2_g"], p[f"{k}.ln2_b"], eps)
    if x.dtype == np.float32:
        ffn, pre = matmul_nt_gelu_train(x2n, p[f"{k}.W1"], p[f"{k}.b1"])
    else:
        pre = matmul_nt(x2n, p[f"{k}.W1"]) + p[f"{k}.b1"]
        ffn = gelu_erf(pre)
    y = x2 + (matmul_nt(ffn, p[f"{k}.W2"]) + p[f"{k}.b2"]).reshape(N, T, d)
    return y, dict(x=x, x1=x1, q=q, k=kk, v=v, probs=probs, concat=concat,
                   x2=x2, x2n=x2n, ffn=ffn, pre=pre)


def _blk_bwd(dout, c, p, k, heads, eps, g):
    """Backward of _blk_fwd; dout (N, T, d), returns d(x) (N, T, d)."""
    N, T, d = c["x"].shape
    dh = d // heads
    scale = 1.0 / np.sqrt(dh)
    dout = dout.reshape(N * T, d)
    dx2 = dout
    g[f"{k}.W2"] = matmul_nt(_contig(dout.T), _contig(c["ffn"].T))
    g[f"{k}.b2"] = dout.sum(0)
    dffn = matmul_nt(dout, _contig(p[f"{k}.W2"].T))
    dpre = gelu_backward(dffn, c["pre"])
    g[f"{k}.W1"] = matmul_nt(_contig(dpre.T), _contig(c["x2n"].T))
    g[f"{k}.b1"] = dpre.sum(0)
    dx2n = matmul_nt(dpre, _contig(p[f"{k}.W1"].T))
    dx2ln, g[f"{k}.ln2_g"] = _ln_backward(dx2n, c["x2"].reshape(-1, d),
                                          p[f"{k}.ln2_g"], eps)
    g[f"{k}.ln2_b"] = dx2n.sum(0)
    dx2 = dx2 + dx2ln
    dattn = dx2.reshape(-1, d)
    g[f"{k}.Wo"] = matmul_nt(_contig(dattn.T), _contig(c["concat"].reshape(-1, d).T))
    dconcat = matmul_nt(dattn, _contig(p[f"{k}.Wo"].T)).reshape(N, T, heads, dh)
    dq = np.zeros((N, T, heads, dh), dout.dtype)
    dk = np.zeros_like(dq)
    dv = np.zeros_like(dq)
    for b in range(N):
        for hh in range(heads):
            pb = c["probs"][b, hh]
            do = dconcat[b, :, hh]
            dp = matmul_nt(do, c["v"][b, :, hh])
            ds = pb * (dp - (dp * pb).sum(-1, keepdims=True)) * scale
            dq[b, :, hh] = matmul_nt(ds, _contig(c["k"][b, :, hh].T))
            dk[b, :, hh] = matmul_nt(_contig(ds.T), _contig(c["q"][b, :, hh].T))
            dv[b, :, hh] = matmul_nt(_contig(pb.T), _contig(do.T))
    dqf, dkf, dvf = dq.reshape(-1, d), dk.reshape(-1, d), dv.reshape(-1, d)
    x1f = _contig(c["x1"].reshape(-1, d).T)
    g[f"{k}.Wq"] = matmul_nt(_contig(dqf.T), x1f)
    g[f"{k}.Wk"] = matmul_nt(_contig(dkf.T), x1f)
    g[f"{k}.Wv"] = matmul_nt(_contig(dvf.T), x1f)
    dx1 = (matmul_nt(dqf, _contig(p[f"{k}.Wq"].T))
           + matmul_nt(dkf, _contig(p[f"{k}.Wk"].T))
           + matmul_nt(dvf, _contig(p[f"{k}.Wv"].T)))
    dx1_ln, g[f"{k}.ln1_g"] = _ln_backward(dx1, c["x"].reshape(-1, d),
                                          p[f"{k}.ln1_g"], eps)
    g[f"{k}.ln1_b"] = dx1.sum(0)
    return (dx2.reshape(-1, d) + dx1_ln).reshape(N, T, d)


class PhotonLM:
    def __init__(self, vocab, ctx=32, d=64, heads=2, hidden=128, chunk=4,
                 cond=2, seed=0, dtype=np.float32, w_nc=1.0, w_rec=1.0):
        assert d % heads == 0
        assert ctx % chunk == 0 and chunk >= 1 and cond >= 1
        self.vocab, self.ctx, self.d = vocab, ctx, d
        self.heads, self.h, self.dh = heads, heads, d // heads
        self.hidden, self.chunk, self.cond = hidden, chunk, cond
        self.n_chunks_max = ctx // chunk
        self.w_nc, self.w_rec = float(w_nc), float(w_rec)
        self.dtype = np.dtype(dtype)
        self.eps = 1e-5
        self.chars = None
        rng = np.random.default_rng(seed)
        dt = self.dtype

        def rnd(*shape, scale):
            return (rng.standard_normal(shape) * scale).astype(dt)

        p = {
            "tok_emb": rnd(vocab, d, scale=0.02),
            "pos_emb": rnd(chunk, d, scale=0.02),
            "cpos_emb": rnd(self.n_chunks_max, d, scale=0.02),
            "W_ch": rnd(d, chunk * d, scale=1 / np.sqrt(chunk * d)),
            "b_ch": np.zeros(d, dt),
            "W_nc": rnd(d, d, scale=1 / np.sqrt(d)),
            "b_nc": np.zeros(d, dt),
            "W_cv": rnd(cond * d, d, scale=1 / np.sqrt(d)),
            "b_cv": np.zeros(cond * d, dt),
            "W_rec": rnd(d, d, scale=1 / np.sqrt(d)),
            "b_rec": np.zeros(d, dt),
            "Wout": rnd(vocab, d, scale=1 / np.sqrt(d)),
            "bout": np.zeros(vocab, dt),
        }
        for k in ("enc", "dec"):
            p.update({
                f"{k}.ln1_g": np.ones(d, dt), f"{k}.ln1_b": np.zeros(d, dt),
                f"{k}.Wq": rnd(d, d, scale=1 / np.sqrt(d)),
                f"{k}.Wk": rnd(d, d, scale=1 / np.sqrt(d)),
                f"{k}.Wv": rnd(d, d, scale=1 / np.sqrt(d)),
                f"{k}.Wo": rnd(d, d, scale=1 / np.sqrt(d)),
                f"{k}.ln2_g": np.ones(d, dt), f"{k}.ln2_b": np.zeros(d, dt),
                f"{k}.W1": rnd(hidden, d, scale=np.sqrt(2 / d)),
                f"{k}.b1": np.zeros(hidden, dt),
                f"{k}.W2": rnd(d, hidden, scale=1 / np.sqrt(hidden)),
                f"{k}.b2": np.zeros(d, dt),
            })
        self.params = p
        self._masks = {}

    def _forward(self, idx):
        p = self.params
        idx = np.asarray(idx, dtype=np.int64)
        B, T = idx.shape
        C, R, d = self.chunk, self.cond, self.d
        assert T % C == 0, "T must be a multiple of the chunk size"
        M = T // C
        x = p["tok_emb"][idx].reshape(B, M, C, d) + p["pos_emb"]     # (B,M,C,d)
        z = (matmul_nt(x.reshape(-1, C * d), p["W_ch"]) + p["b_ch"]).reshape(
            B, M, d)                                                 # (B,M,d)
        ze = z + p["cpos_emb"][:M]
        h, enc_c = _blk_fwd(ze, p, "enc", self.heads, self.eps, self._masks)
        cond = np.empty((B, M, R, d), self.dtype)
        cond[:, 0] = p["b_cv"].reshape(R, d)
        nc_pred = None
        if M > 1:
            hp = h[:, :-1].reshape(-1, d)
            cond[:, 1:] = (matmul_nt(hp, p["W_cv"]) + p["b_cv"]).reshape(
                B, M - 1, R, d)
            nc_pred = (matmul_nt(hp, p["W_nc"]) + p["b_nc"]).reshape(B, M - 1, d)
        dec_in = np.concatenate([cond.reshape(B * M, R, d),
                                 x.reshape(B * M, C, d)], axis=1)
        dec_out, dec_c = _blk_fwd(dec_in, p, "dec", self.heads, self.eps,
                                  self._masks)
        out_tok = dec_out[:, R:, :].reshape(B * M, C, d)
        rec_pred = matmul_nt(out_tok.reshape(-1, d), p["W_rec"]) + p["b_rec"]
        logits = matmul_nt(out_tok.reshape(-1, d), p["Wout"]) + p["bout"]
        c = dict(idx=idx, x=x, z=z, h=h, enc_c=enc_c, cond=cond,
                 nc_pred=nc_pred, dec_c=dec_c, out_tok=out_tok,
                 rec_pred=rec_pred, logits=logits)
        return logits, c

    def loss_and_grads(self, idx, targets):
        p, d = self.params, self.d
        idx = np.asarray(idx, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.int64)
        B, T = idx.shape
        C, R = self.chunk, self.cond
        M = T // C
        logits, c = self._forward(idx)
        N = B * T
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z.astype(np.float64))
        probs /= probs.sum(axis=1, keepdims=True)
        y = targets.reshape(-1)
        ce = float(-np.mean(np.log(probs[np.arange(N), y] + 1e-30)))
        dlogits = probs.astype(self.dtype)
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        g = {}
        out_tok_f = _contig(c["out_tok"].reshape(-1, d))
        g["Wout"] = matmul_nt(_contig(dlogits.T), _contig(out_tok_f.T))
        g["bout"] = dlogits.sum(0)
        d_out = matmul_nt(dlogits, _contig(p["Wout"].T))

        # reconstruction MSE: decoder token outputs -> encoder token input x
        rec_err = c["rec_pred"] - c["x"].reshape(-1, d)
        mse_rec = float((rec_err.astype(np.float64) ** 2).mean())
        drec = rec_err * (2.0 * self.w_rec / rec_err.size)
        g["W_rec"] = matmul_nt(_contig(drec.T), _contig(out_tok_f.T))
        g["b_rec"] = drec.sum(0)
        d_out = d_out + matmul_nt(drec, _contig(p["W_rec"].T))
        dx = -drec.reshape(B, M, C, d)

        # decoder block backward: only token positions feed CE and rec
        d_dec = np.zeros((B * M, R + C, d), self.dtype)
        d_dec[:, R:, :] = d_out.reshape(B * M, C, d)
        d_dec_in = _blk_bwd(d_dec, c["dec_c"], p, "dec", self.heads, self.eps, g)
        d_cond = d_dec_in[:, :R, :].reshape(B, M, R, d)
        dx = dx + d_dec_in[:, R:, :].reshape(B, M, C, d)

        # converter: cond[m] = W_cv h[m-1] + b_cv (m >= 1), cond[0] = b_cv
        g["b_cv"] = d_cond.sum(axis=(0, 1)).reshape(R * d)
        dh = np.zeros((B, M, d), self.dtype)
        dz = np.zeros((B, M, d), self.dtype)
        mse_nc = 0.0
        if M > 1:
            hp = _contig(c["h"][:, :-1].reshape(-1, d))
            dflat = d_cond[:, 1:].reshape(B * (M - 1), R * d)
            g["W_cv"] = matmul_nt(_contig(dflat.T), _contig(hp.T))
            dh[:, :-1] = matmul_nt(dflat, _contig(p["W_cv"].T)).reshape(
                B, M - 1, d)
            # next-context MSE: h[m-1] -> z[m]
            nc_err = c["nc_pred"] - c["z"][:, 1:]
            mse_nc = float((nc_err.astype(np.float64) ** 2).mean())
            dnc = nc_err * (2.0 * self.w_nc / nc_err.size)
            dnc_f = _contig(dnc.reshape(-1, d))
            g["W_nc"] = matmul_nt(_contig(dnc_f.T), _contig(hp.T))
            g["b_nc"] = dnc_f.sum(0)
            dh[:, :-1] = dh[:, :-1] + matmul_nt(
                dnc_f, _contig(p["W_nc"].T)).reshape(B, M - 1, d)
            dz[:, 1:] = -dnc
        else:
            g["W_cv"] = np.zeros_like(p["W_cv"])
            g["W_nc"] = np.zeros_like(p["W_nc"])
            g["b_nc"] = np.zeros_like(p["b_nc"])

        # encoder block backward + chunk position embeddings (ze = z + cpos)
        dze = _blk_bwd(dh, c["enc_c"], p, "enc", self.heads, self.eps, g)
        g["cpos_emb"] = np.zeros_like(p["cpos_emb"])
        g["cpos_emb"][:M] = dze.sum(0)
        dz = dz + dze

        # chunker: z = concat(x) W_ch^T + b_ch
        dz_f = _contig(dz.reshape(-1, d))
        xf = _contig(c["x"].reshape(B * M, C * d))
        g["W_ch"] = matmul_nt(_contig(dz_f.T), _contig(xf.T))
        g["b_ch"] = dz_f.sum(0)
        dx = dx + matmul_nt(dz_f, _contig(p["W_ch"].T)).reshape(B, M, C, d)

        # embeddings: x = tok_emb[idx] + pos_emb
        g["pos_emb"] = dx.sum(axis=(0, 1))
        dtok = np.zeros_like(p["tok_emb"])
        np.add.at(dtok, idx, dx.reshape(B, T, d))
        g["tok_emb"] = dtok
        for kk in p:
            g.setdefault(kk, np.zeros_like(p[kk]))
        return ce + self.w_nc * mse_nc + self.w_rec * mse_rec, g

    def cache_bytes(self, T, itemsize=4):
        """KV cache bytes for T tokens: the encoder keeps 2*d per chunk
        (M = T/C) and the decoder is bounded to R+C entries per chunk, so the
        total is 2*d*(M + R + C) values - O(T/C), not O(T)."""
        assert T % self.chunk == 0
        M = T // self.chunk
        return itemsize * 2 * self.d * (M + self.cond + self.chunk)


class Adam:
    """Adam over one flat buffer (same as transformer.Adam)."""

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
        g = np.concatenate([np.ravel(grads[k]) for k in self.keys]).astype(
            self.flat.dtype)
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        step_size = self.lr * np.sqrt(c2) / c1
        eps2 = self.eps * np.sqrt(c2)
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
