"""Cleanroom pure-NumPy looped-LLM retrofit and hierarchical LFlash decoding.

Implements the core mechanisms from SimpleLoop inside SpearVM without
modifying existing transformer or speculative-decoding modules:

1. `LoopedMiniLM`: multi-layer looped LM with the exact contract
   `embed -> prelude -> loop_step(state, r) -> coda -> logits` (final norm
   lives exclusively in `coda`).
2. `RetrofittedLoopedMiniGPT` / `retrofit_dense_to_looped(...)`: zero-init
   identity-preserving dense->looped retrofit supporting layer slicing
   `[loop_start, loop_end)`, vector gates, optional per-token scalar gates,
   per-pass LoRA `(A, B)`, and Inkling-style `restart` topology with gated
   rank-`r` messages (`forget=0, gain=0`). At `gate_init == 0.0`, outputs are
   bit-identical (`max_abs_diff == 0.0`) to the dense base model for every
   `r in 1..max_loops`.
3. `run_loops(state, start, stop, kv=None)` with exact split-resume
   equivalence: `run_loops(run_loops(s0, 0, k), k, R) == run_loops(s0, 0, R)`.
4. `LFlashModeChooser`: sliding-window bandit (`WINDOW=32`, `MIN_SAMPLES=8`,
   `EXPLORE=16`, log2 bucket `n.bit_length()`).
5. `segmented_block_attention`: exact NumPy reference attending over
   `mem_kv[:committed_len] + shallow_kv[committed_len:prefix_len] + block_kv`.
6. `greedy_looped`, `spec_lflash_greedy`, and `spec_lflash_sample`: lossless
   2-stage hierarchical speculative decoding with shallow early-exit dead-suffix
   pruning and exact deep split-resume verification.
"""
from collections import deque
import time

import numpy as np

from . import gelu_erf, layernorm, matmul_nt, matmul_nt_gelu_train, softmax
from .linear_attn import linear_attn as _linear_attn
from .spec_decode import _logits_to_probs


def _argmax(logits):
    return int(np.argmax(logits))


def _sigmoid(x):
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x64)
    pos = x64 >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    ez = np.exp(x64[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _np_layernorm(x, g, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(axis=-1, keepdims=True)
    return (xc / np.sqrt(var + eps)) * g + b


def _np_gelu(x):
    return gelu_erf(np.asarray(x))


def _np_softmax(s):
    m = np.max(s, axis=-1, keepdims=True)
    ex = np.exp(s - m)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _rope_rotate(x, rope_inv, pos_start):
    B, T, h, dh = x.shape
    ang = (
        np.arange(pos_start, pos_start + T, dtype=np.float64)[:, None]
        * rope_inv[None, :]
    )
    c = np.cos(ang).astype(x.dtype)[None, :, None, :]
    s = np.sin(ang).astype(x.dtype)[None, :, None, :]
    xe, xo = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xe * s + xo * c
    return out


def _as_token_ids(model, seed_ids):
    if isinstance(seed_ids, str):
        assert model.chars is not None, "vocabulary unknown: set model.chars first"
        tokmap = {ch: i for i, ch in enumerate(model.chars)}
        return [tokmap.get(ch, 0) for ch in seed_ids[-model.ctx:]] or [0]
    arr = np.asarray(seed_ids, dtype=np.int64).ravel()
    if arr.size == 0:
        return [0]
    return [int(t) for t in arr[-model.ctx:]]


def _new_kv_entry():
    return {"pos": 0, "k": None, "v": None, "start": 0}


def _clone_kv_entry(e):
    c = {"pos": e["pos"], "start": e.get("start", 0)}
    for key in ("k", "v", "kc", "ks", "vc", "vs"):
        if key in e:
            c[key] = None if e[key] is None else e[key].copy()
    return c


def _truncate_kv_entry(e, pos):
    if e["pos"] <= pos:
        return
    if e.get("start", 0) != 0:
        raise ValueError("cannot truncate sliding-window KV entry with start > 0")
    if e.get("k") is not None:
        e["k"] = e["k"][:, :pos].copy()
        e["v"] = e["v"][:, :pos].copy()
    e["pos"] = pos


def _zero_safe_gated_add(base, gate, delta):
    """Exact bit-preserving `base + gate * delta` when `gate == 0`.

    Guards against `0.0 * inf = NaN` and `-0.0` sign flips so zero-init gates
    preserve bit-for-bit identity with `base`.
    """
    if np.all(gate == 0):
        return base
    # Where gate == 0, contribute exact 0 without multiplying by delta.
    prod = np.zeros_like(base)
    mask = np.broadcast_to(gate != 0, base.shape)
    gate_b = np.broadcast_to(gate, base.shape)
    delta_b = np.broadcast_to(delta, base.shape)
    prod[mask] = (gate_b[mask] * delta_b[mask]).astype(base.dtype)
    return base + prod


class LoopState:
    """Carries hidden state plus immutable prelude output and message buffer.

    Used by `RetrofittedLoopedMiniGPT` in `topology="restart"` mode so
    `run_loops(run_loops(s0, 0, k), k, R)` matches `run_loops(s0, 0, R)`
    identically across arbitrary splits.
    """

    def __init__(self, hidden, prelude=None, msg=None):
        self.hidden = hidden
        self.prelude = hidden if prelude is None else prelude
        self.msg = np.zeros_like(self.prelude) if msg is None else msg

    @property
    def shape(self):
        return self.hidden.shape

    @property
    def dtype(self):
        return self.hidden.dtype

    def __array__(self, dtype=None):
        return np.asarray(self.hidden, dtype=dtype) if dtype is not None else np.asarray(self.hidden)

    def __sub__(self, other):
        other_arr = other.hidden if isinstance(other, LoopState) else other
        return self.hidden - other_arr

    def __rsub__(self, other):
        other_arr = other.hidden if isinstance(other, LoopState) else other
        return other_arr - self.hidden


def segmented_block_attention(
    q, k, v, mem_kv, shallow_kv, committed_len, prefix_len, scale
):
    """Exact NumPy reference for segmented block attention.

    Block queries ``q`` (B, T_blk, h, dh) attend over:
      1. ``mem_kv[:committed_len]`` (committed full-depth prefix KV)
      2. ``shallow_kv[committed_len:prefix_len]`` (shallow prefix KV segment)
      3. ``(k, v)`` (intra-block KV, strictly causal within the block)

    Supports MHA, GQA, and MQA (``h % hkv == 0``). Softmax runs in float64
    for numerical stability and the output is returned in ``q.dtype``.
    """
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D arrays (B, T, heads, dh)")
    B, T_blk, h, dh = q.shape
    if k.shape[0] != B or v.shape[0] != B or k.shape[1] != T_blk or v.shape[1] != T_blk:
        raise ValueError("k, v batch/seq dimensions must match q")
    hkv = k.shape[2]
    if v.shape[2] != hkv or k.shape[3] != dh or v.shape[3] != dh:
        raise ValueError("k, v head/dim mismatch")
    if h % hkv != 0:
        raise ValueError("hkv must divide h")
    committed_len = int(committed_len)
    prefix_len = int(prefix_len)
    if committed_len < 0 or prefix_len < committed_len:
        raise ValueError("must satisfy 0 <= committed_len <= prefix_len")

    k_segs = []
    v_segs = []

    if committed_len > 0:
        if mem_kv is None:
            raise ValueError("mem_kv is required when committed_len > 0")
        mk, mv = mem_kv
        if mk.shape[1] < committed_len or mv.shape[1] < committed_len:
            raise ValueError("mem_kv shorter than committed_len")
        k_segs.append(mk[:, :committed_len])
        v_segs.append(mv[:, :committed_len])

    seg_len = prefix_len - committed_len
    if seg_len > 0:
        if shallow_kv is None:
            raise ValueError("shallow_kv is required when prefix_len > committed_len")
        sk, sv = shallow_kv
        if sk.shape[1] >= prefix_len and sv.shape[1] >= prefix_len:
            k_segs.append(sk[:, committed_len:prefix_len])
            v_segs.append(sv[:, committed_len:prefix_len])
        elif sk.shape[1] == seg_len and sv.shape[1] == seg_len:
            k_segs.append(sk)
            v_segs.append(sv)
        else:
            raise ValueError(
                f"shallow_kv length {sk.shape[1]} incompatible with "
                f"[{committed_len}:{prefix_len}]"
            )

    k_segs.append(k)
    v_segs.append(v)

    k_all = np.concatenate(k_segs, axis=1).astype(np.float64, copy=False)
    v_all = np.concatenate(v_segs, axis=1).astype(np.float64, copy=False)
    q64 = q.astype(np.float64, copy=False)
    scale = float(scale)

    T_all = prefix_len + T_blk
    future = np.zeros((T_blk, T_all), dtype=bool)
    if T_blk > 1:
        future[:, prefix_len:] = np.triu(np.ones((T_blk, T_blk), dtype=bool), 1)

    group = h // hkv
    out = np.empty((B, T_blk, h, dh), dtype=np.float64)
    for b in range(B):
        for hh in range(h):
            hk = hh // group
            scores = (q64[b, :, hh] @ k_all[b, :, hk].T) * scale
            scores = np.where(future, -np.inf, scores)
            probs = _np_softmax(scores)
            out[b, :, hh] = probs @ v_all[b, :, hk]
    return out.astype(q.dtype, copy=False)


class LFlashModeChooser:
    """Sliding-window bandit choosing between `'hierarchy'` and `'single'`.

    Tracks per-log2-batch-bucket throughput `(tokens / seconds)` over the last
    `WINDOW=32` observations per mode. Explores until both modes have
    `MIN_SAMPLES=8` observations, then re-probes the alternate mode every
    `EXPLORE=16` picks.
    """

    WINDOW = 32
    MIN_SAMPLES = 8
    EXPLORE = 16
    MODES = ("hierarchy", "single")

    def __init__(self):
        self._obs = {}
        self._calls = {}

    @staticmethod
    def bucket(n):
        n_int = int(n)
        return n_int.bit_length() if n_int > 0 else 0

    def _ensure(self, b):
        if b not in self._obs:
            self._obs[b] = {
                "hierarchy": deque(maxlen=self.WINDOW),
                "single": deque(maxlen=self.WINDOW),
            }
            self._calls[b] = 0
        return self._obs[b]

    def record(self, n, mode, tokens, seconds):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        tok = float(tokens)
        sec = float(seconds)
        if not (np.isfinite(tok) and np.isfinite(sec)) or tok <= 0.0 or sec <= 0.0:
            return
        b = self.bucket(n)
        self._ensure(b)[mode].append((tok, sec))

    def rate(self, b, mode):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        if b not in self._obs:
            return 0.0
        samples = self._obs[b][mode]
        if not samples:
            return 0.0
        total_tok = sum(t for t, _ in samples)
        total_sec = sum(s for _, s in samples)
        return total_tok / total_sec if total_sec > 0.0 else 0.0

    def pick(self, n):
        b = self.bucket(n)
        win = self._ensure(b)
        call_idx = self._calls[b]
        self._calls[b] = call_idx + 1

        nh = len(win["hierarchy"])
        ns = len(win["single"])
        if nh < self.MIN_SAMPLES and ns < self.MIN_SAMPLES:
            return "hierarchy" if nh <= ns else "single"
        if nh < self.MIN_SAMPLES:
            return "hierarchy"
        if ns < self.MIN_SAMPLES:
            return "single"

        rh = self.rate(b, "hierarchy")
        rs = self.rate(b, "single")
        best = "hierarchy" if rh >= rs else "single"
        other = "single" if best == "hierarchy" else "hierarchy"
        if call_idx % self.EXPLORE == 0:
            return other
        return best


def _init_block_params(rng, d, hidden, dt):
    def rnd(*shape, scale):
        return (rng.standard_normal(shape) * scale).astype(dt)

    return {
        "ln1_g": np.ones(d, dt),
        "ln1_b": np.zeros(d, dt),
        "Wq": rnd(d, d, scale=1.0 / np.sqrt(d)),
        "Wk": rnd(d, d, scale=1.0 / np.sqrt(d)),
        "Wv": rnd(d, d, scale=1.0 / np.sqrt(d)),
        "Wo": rnd(d, d, scale=1.0 / np.sqrt(d)),
        "ln2_g": np.ones(d, dt),
        "ln2_b": np.zeros(d, dt),
        "W1": rnd(hidden, d, scale=np.sqrt(2.0 / d)),
        "b1": np.zeros(hidden, dt),
        "W2": rnd(d, hidden, scale=1.0 / np.sqrt(hidden)),
        "b2": np.zeros(d, dt),
    }


def _np_transformer_block(
    x, bp, h, dh, scale, eps=1e-5, kv_entry=None, rope_inv=None, t_past=None,
    write_kv=True,
):
    B, T, d = x.shape
    dt = x.dtype
    if t_past is None:
        t_past = kv_entry["pos"] if kv_entry is not None else 0

    x1 = _np_layernorm(x, bp["ln1_g"], bp["ln1_b"], eps)
    x1f = x1.reshape(-1, d)
    q = (x1f @ bp["Wq"].T).reshape(B, T, h, dh)
    k = (x1f @ bp["Wk"].T).reshape(B, T, h, dh)
    v = (x1f @ bp["Wv"].T).reshape(B, T, h, dh)
    if rope_inv is not None:
        q = _rope_rotate(q, rope_inv, t_past)
        k = _rope_rotate(k, rope_inv, t_past)

    if kv_entry is not None and t_past > 0 and kv_entry["k"] is not None:
        k_prefix = kv_entry["k"][:, :t_past]
        v_prefix = kv_entry["v"][:, :t_past]
        k_all = np.concatenate([k_prefix, k], axis=1)
        v_all = np.concatenate([v_prefix, v], axis=1)
    else:
        k_all, v_all = k, v

    if kv_entry is not None and write_kv:
        kv_entry["k"] = k_all
        kv_entry["v"] = v_all
        kv_entry["pos"] = t_past + T
        kv_entry["start"] = 0

    T_all = k_all.shape[1]
    rows = np.arange(T)[:, None] + t_past
    cols = np.arange(T_all)[None, :]
    future = cols > rows

    concat = np.empty((B, T, h, dh), dtype=dt)
    for b in range(B):
        for hh in range(h):
            s = (
                q[b, :, hh].astype(np.float64)
                @ k_all[b, :, hh].astype(np.float64).T
            ) * scale
            s = np.where(future, -np.inf, s)
            pb = _np_softmax(s)
            concat[b, :, hh] = (pb @ v_all[b, :, hh].astype(np.float64)).astype(dt)

    attn = (concat.reshape(-1, d) @ bp["Wo"].T).reshape(B, T, d)
    x2 = x + attn
    x2n = _np_layernorm(x2, bp["ln2_g"], bp["ln2_b"], eps)
    pre = x2n.reshape(-1, d) @ bp["W1"].T + bp["b1"]
    ffn = _np_gelu(pre)
    out = x2 + (ffn @ bp["W2"].T + bp["b2"]).reshape(B, T, d)
    return out.astype(dt, copy=False)


class LoopedMiniLM:
    """Clean pure-NumPy multi-layer looped language model.

    Exact SimpleLoop contract:
      ``embed -> prelude -> loop_step(state, r) -> coda -> logits``
    Final layer normalization lives exclusively inside ``coda`` so
    ``loop_step`` never depends on whether ``r`` is the final loop.
    """

    def __init__(
        self,
        vocab,
        ctx=32,
        d=32,
        heads=2,
        hidden=64,
        n_prelude=1,
        n_loop=2,
        n_coda=1,
        max_loops=4,
        kv_policy="per_loop",
        seed=0,
        dtype=np.float64,
        pos="learned",
        chars=None,
    ):
        assert d % heads == 0
        assert n_prelude >= 0 and n_loop >= 1 and n_coda >= 0
        assert max_loops >= 1
        assert kv_policy in ("per_loop", "last_loop")
        assert pos in ("learned", "rope")

        self.vocab = int(vocab)
        self.ctx = int(ctx)
        self.d = int(d)
        self.heads = self.h = int(heads)
        self.dh = self.d // self.h
        self.hidden = int(hidden)
        self.n_prelude = int(n_prelude)
        self.n_loop = int(n_loop)
        self.n_coda = int(n_coda)
        self.max_loops = int(max_loops)
        self.kv_policy = kv_policy
        self.pos = pos
        self.dtype = np.dtype(dtype)
        self.scale = 1.0 / np.sqrt(self.dh)
        self.eps = 1e-5
        self.chars = list(chars) if chars is not None else None

        if pos == "rope":
            assert self.dh % 2 == 0, "RoPE requires an even head dim"
            self.rope_inv = 1.0 / (10000.0 ** (np.arange(0, self.dh, 2) / self.dh))
        else:
            self.rope_inv = None

        rng = np.random.default_rng(seed)
        dt = self.dtype
        self.tok_emb = (rng.standard_normal((self.vocab, self.d)) * 0.02).astype(dt)
        self.pos_emb = (
            (rng.standard_normal((self.ctx, self.d)) * 0.02).astype(dt)
            if pos == "learned"
            else None
        )
        self.prelude_blocks = [
            _init_block_params(rng, self.d, self.hidden, dt)
            for _ in range(self.n_prelude)
        ]
        self.loop_blocks = [
            _init_block_params(rng, self.d, self.hidden, dt)
            for _ in range(self.n_loop)
        ]
        self.coda_blocks = [
            _init_block_params(rng, self.d, self.hidden, dt)
            for _ in range(self.n_coda)
        ]
        self.lnf_g = np.ones(self.d, dt)
        self.lnf_b = np.zeros(self.d, dt)
        self.Wout = (
            rng.standard_normal((self.vocab, self.d)) / np.sqrt(self.d)
        ).astype(dt)
        self.bout = np.zeros(self.vocab, dt)

    def init_kv(self, num_loops=None):
        R = self.max_loops if num_loops is None else int(num_loops)
        prelude_kv = [_new_kv_entry() for _ in range(self.n_prelude)]
        coda_kv = [_new_kv_entry() for _ in range(self.n_coda)]
        if self.kv_policy == "per_loop":
            loop_kv = [
                [_new_kv_entry() for _ in range(self.n_loop)] for _ in range(R)
            ]
        else:
            loop_kv = [_new_kv_entry() for _ in range(self.n_loop)]
        return {
            "policy": self.kv_policy,
            "num_loops": R,
            "prelude": prelude_kv,
            "loop": loop_kv,
            "coda": coda_kv,
        }

    def clone_kv(self, kv):
        if kv is None:
            return None
        if kv["policy"] == "per_loop":
            loop_kv = [[_clone_kv_entry(e) for e in grp] for grp in kv["loop"]]
        else:
            loop_kv = [_clone_kv_entry(e) for e in kv["loop"]]
        out = {
            "policy": kv["policy"],
            "prelude": [_clone_kv_entry(e) for e in kv["prelude"]],
            "loop": loop_kv,
            "coda": [_clone_kv_entry(e) for e in kv["coda"]],
        }
        if "num_loops" in kv:
            out["num_loops"] = kv["num_loops"]
        return out

    def kv_pos(self, kv):
        if kv is None:
            return 0
        if kv["prelude"]:
            return kv["prelude"][0]["pos"]
        if kv["policy"] == "per_loop":
            return kv["loop"][0][0]["pos"]
        return kv["loop"][0]["pos"]

    def truncate_kv(self, kv, pos):
        if kv is None:
            return
        for e in kv["prelude"]:
            _truncate_kv_entry(e, pos)
        if kv["policy"] == "per_loop":
            for grp in kv["loop"]:
                for e in grp:
                    _truncate_kv_entry(e, pos)
        else:
            for e in kv["loop"]:
                _truncate_kv_entry(e, pos)
        for e in kv["coda"]:
            _truncate_kv_entry(e, pos)

    def embed(self, idx, t_past=0):
        idx = np.asarray(idx, dtype=np.int64)
        if self.pos == "rope":
            return self.tok_emb[idx].copy()
        T = idx.shape[1]
        assert t_past + T <= self.ctx, "sequence exceeds model ctx"
        return self.tok_emb[idx] + self.pos_emb[t_past:t_past + T]

    def prelude(self, idx, kv=None, t_past=None):
        if t_past is None:
            if kv is not None and kv["prelude"]:
                t_past = kv["prelude"][0]["pos"]
            elif kv is not None:
                t_past = self.kv_pos(kv)
            else:
                t_past = 0
        x = self.embed(idx, t_past=t_past)
        for i, bp in enumerate(self.prelude_blocks):
            entry = kv["prelude"][i] if kv is not None else None
            x = _np_transformer_block(
                x, bp, self.h, self.dh, self.scale, self.eps,
                kv_entry=entry, rope_inv=self.rope_inv, t_past=t_past,
            )
        return x

    def loop_step(self, state, r, kv=None, t_past=None, commit_kv=True):
        x = state
        if kv is None:
            entries = [None] * self.n_loop
            step_t_past = 0 if t_past is None else t_past
            write_kv = False
        elif kv["policy"] == "per_loop":
            entries = kv["loop"][r]
            step_t_past = entries[0]["pos"] if t_past is None else t_past
            write_kv = commit_kv
        else:
            entries = kv["loop"]
            step_t_past = entries[0]["pos"] if t_past is None else t_past
            write_kv = commit_kv

        for i, bp in enumerate(self.loop_blocks):
            x = _np_transformer_block(
                x, bp, self.h, self.dh, self.scale, self.eps,
                kv_entry=entries[i], rope_inv=self.rope_inv,
                t_past=step_t_past, write_kv=write_kv,
            )
        return x

    def run_loops(self, state, start, stop, kv=None, t_past=None, commit_kv=True, num_loops=None):
        if start < 0 or stop < start:
            raise ValueError(f"invalid loop range [{start}, {stop})")
        x = state
        # For last_loop KV policy, only commit at the final loop R == target_loops
        # so split-resume run_loops(run_loops(s0, 0, k, kv), k, R, kv) never
        # mutates kv["loop"] prematurely and matches run_loops(s0, 0, R, kv).
        fixed_t_past = t_past
        is_last_loop = kv is not None and kv["policy"] == "last_loop"
        target_loops = None
        if is_last_loop:
            if fixed_t_past is None:
                fixed_t_past = kv["loop"][0]["pos"]
            target_loops = kv.get("num_loops", self.max_loops) if num_loops is None else int(num_loops)
        for r in range(start, stop):
            write_this = commit_kv
            if is_last_loop:
                write_this = commit_kv and (r == stop - 1) and (stop == target_loops)
            x = self.loop_step(
                x, r, kv=kv,
                t_past=fixed_t_past if is_last_loop else t_past,
                commit_kv=write_this,
            )
        return x

    def coda(self, state, kv=None, t_past=None, commit_kv=True):
        x = state
        if t_past is None:
            t_past = kv["coda"][0]["pos"] if (kv is not None and kv["coda"]) else 0
        for i, bp in enumerate(self.coda_blocks):
            entry = kv["coda"][i] if kv is not None else None
            x = _np_transformer_block(
                x, bp, self.h, self.dh, self.scale, self.eps,
                kv_entry=entry, rope_inv=self.rope_inv,
                t_past=t_past, write_kv=commit_kv,
            )
        x3n = _np_layernorm(x, self.lnf_g, self.lnf_b, self.eps)
        logits = x3n.reshape(-1, self.d) @ self.Wout.T + self.bout
        return logits.reshape(x.shape[0], x.shape[1], self.vocab)

    def predict_logits(self, idx, num_loops=None, kv=None):
        R = self.max_loops if num_loops is None else int(num_loops)
        if R < 1 or R > self.max_loops:
            raise ValueError(f"num_loops must be in [1, {self.max_loops}], got {R}")
        idx = np.asarray(idx, dtype=np.int64)
        s0 = self.prelude(idx, kv=kv)
        sR = self.run_loops(s0, 0, R, kv=kv, num_loops=R)
        return self.coda(sR, kv=kv)


def _minigpt_layer_forward(
    m, i, x, kv_entry=None, t_past=None, write_kv=True, lora_pair=None
):
    """Exact single-layer MiniGPT forward matching `MiniGPT._forward` verbatim."""
    p = m.params
    B, T, d = x.shape
    dt = m.dtype
    kind = m.attn_layers[i]
    if t_past is None:
        t_past = kv_entry["pos"] if kv_entry is not None else 0

    x1 = layernorm(
        x.reshape(-1, d), p[f"ln1_g.{i}"], p[f"ln1_b.{i}"], m.eps
    ).reshape(B, T, d)
    q = matmul_nt(x1.reshape(-1, d), p[f"Wq.{i}"]).reshape(B, T, m.h, m.dh)
    k = matmul_nt(x1.reshape(-1, d), p[f"Wk.{i}"]).reshape(B, T, m.hkv, m.dh)
    v = matmul_nt(x1.reshape(-1, d), p[f"Wv.{i}"]).reshape(B, T, m.hkv, m.dh)
    if m.pos == "rope":
        q = m._rope(q, t_past)
        k = m._rope(k, t_past)

    bound = m.window if m.window is not None else (m.ctx if m.pos == "rope" else None)
    start = kv_entry.get("start", 0) if kv_entry is not None else 0
    if kv_entry is not None and t_past > 0:
        k_old, v_old = m._kv_load(kv_entry)
        k_old = k_old[:, :t_past]
        v_old = v_old[:, :t_past]
        k = np.concatenate([k_old, k], axis=1)
        v = np.concatenate([v_old, v], axis=1)
    if kv_entry is not None and bound is not None and k.shape[1] > bound:
        drop = k.shape[1] - bound
        k, v = k[:, drop:], v[:, drop:]
        start += drop

    if kind == "linear":
        concat, _ = _linear_attn(q, k, v)
    else:
        concat, _ = m._attn(
            q, k, v, t_past, keep_probs=False, window=m.window, start=start
        )
    if kv_entry is not None and write_kv:
        m._kv_store(kv_entry, k, v)
        kv_entry["pos"], kv_entry["start"] = t_past + T, start

    attn = matmul_nt(concat.reshape(-1, d), p[f"Wo.{i}"]).reshape(B, T, d)
    x2 = x + attn
    x2n = layernorm(x2.reshape(-1, d), p[f"ln2_g.{i}"], p[f"ln2_b.{i}"], m.eps)
    if dt == np.float32:
        ffn, _ = matmul_nt_gelu_train(x2n, p[f"W1.{i}"], p[f"b1.{i}"])
    else:
        pre = matmul_nt(x2n, p[f"W1.{i}"]) + p[f"b1.{i}"]
        ffn = gelu_erf(pre)
    ffn_out = (matmul_nt(ffn, p[f"W2.{i}"]) + p[f"b2.{i}"]).reshape(B, T, d)
    if lora_pair is not None:
        A, B_mat = lora_pair
        if np.any(B_mat != 0):
            lora_delta = ((x2n @ A.T) @ B_mat.T).reshape(B, T, d).astype(dt)
            ffn_out = ffn_out + lora_delta
    return x2 + ffn_out


class RetrofittedLoopedMiniGPT:
    """Identity-preserving dense->looped retrofit wrapping a `MiniGPT` model.

    Supports arbitrary `[loop_start, loop_end)` layer slicing, residual or
    Inkling-style restart topologies, vector and per-token scalar gates,
    per-pass LoRA `(A, B)`, and `per_loop` / `last_loop` KV policies.
    """

    def __init__(
        self,
        base_model,
        loop_start,
        loop_end,
        max_loops=3,
        gate_init=0.0,
        lora_rank=0,
        token_gates=False,
        topology="residual",
        message_rank=0,
        kv_policy="per_loop",
        seed=0,
    ):
        assert topology in ("residual", "restart")
        assert kv_policy in ("per_loop", "last_loop")
        assert 0 <= loop_start < loop_end <= base_model.n_layers
        assert max_loops >= 1
        assert lora_rank >= 0
        assert message_rank >= 0

        self.base = base_model
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.n_layers = int(base_model.n_layers)
        self.n_loop = self.loop_end - self.loop_start
        self.max_loops = int(max_loops)
        self.gate_init = float(gate_init)
        self.lora_rank = int(lora_rank)
        self.token_gates = bool(token_gates)
        self.topology = topology
        self.message_rank = int(message_rank)
        self.kv_policy = kv_policy

        self.vocab = int(base_model.vocab)
        self.ctx = int(base_model.ctx)
        self.d = int(base_model.d)
        self.heads = self.h = int(base_model.h)
        self.dh = int(base_model.dh)
        self.dtype = np.dtype(base_model.dtype)
        self.chars = list(base_model.chars) if base_model.chars is not None else None

        rng = np.random.default_rng(seed)
        dt = self.dtype
        rp = {}
        bound = 1.0 / np.sqrt(self.d)
        for p_idx in range(max(0, self.max_loops - 1)):
            if topology == "residual":
                rp[f"g_vec.{p_idx}"] = np.full((self.d,), gate_init, dtype=dt)
            else:
                rp[f"forget.{p_idx}"] = np.full((self.d,), gate_init, dtype=dt)
                rp[f"gain.{p_idx}"] = np.full((self.d,), gate_init, dtype=dt)
                if message_rank > 0:
                    rp[f"msg_down.{p_idx}"] = rng.uniform(
                        -bound, bound, size=(message_rank, self.d)
                    ).astype(dt)
                    m_bound = 1.0 / np.sqrt(message_rank)
                    rp[f"msg_up.{p_idx}"] = rng.uniform(
                        -m_bound, m_bound, size=(self.d, message_rank)
                    ).astype(dt)
            if token_gates:
                rp[f"w_tok.{p_idx}"] = np.zeros((self.d,), dtype=dt)
                rp[f"b_tok.{p_idx}"] = np.zeros((1,), dtype=dt)
            if lora_rank > 0:
                for layer_i in range(self.loop_start, self.loop_end):
                    rp[f"lora_A.{p_idx}.{layer_i}"] = rng.uniform(
                        -bound, bound, size=(lora_rank, self.d)
                    ).astype(dt)
                    rp[f"lora_B.{p_idx}.{layer_i}"] = np.zeros(
                        (self.d, lora_rank), dtype=dt
                    )
        self.retrofit_params = rp

    def init_kv(self, num_loops=None):
        R = self.max_loops if num_loops is None else int(num_loops)
        prelude_kv = [_new_kv_entry() for _ in range(self.loop_start)]
        coda_kv = [_new_kv_entry() for _ in range(self.n_layers - self.loop_end)]
        if self.kv_policy == "per_loop":
            loop_kv = [
                [_new_kv_entry() for _ in range(self.n_loop)] for _ in range(R)
            ]
        else:
            loop_kv = [_new_kv_entry() for _ in range(self.n_loop)]
        return {
            "policy": self.kv_policy,
            "num_loops": R,
            "prelude": prelude_kv,
            "loop": loop_kv,
            "coda": coda_kv,
        }

    def clone_kv(self, kv):
        if kv is None:
            return None
        if kv["policy"] == "per_loop":
            loop_kv = [[_clone_kv_entry(e) for e in grp] for grp in kv["loop"]]
        else:
            loop_kv = [_clone_kv_entry(e) for e in kv["loop"]]
        out = {
            "policy": kv["policy"],
            "prelude": [_clone_kv_entry(e) for e in kv["prelude"]],
            "loop": loop_kv,
            "coda": [_clone_kv_entry(e) for e in kv["coda"]],
        }
        if "num_loops" in kv:
            out["num_loops"] = kv["num_loops"]
        return out

    def kv_pos(self, kv):
        if kv is None:
            return 0
        if kv["prelude"]:
            return kv["prelude"][0]["pos"]
        if kv["policy"] == "per_loop":
            return kv["loop"][0][0]["pos"]
        return kv["loop"][0]["pos"]

    def truncate_kv(self, kv, pos):
        if kv is None:
            return
        for e in kv["prelude"]:
            _truncate_kv_entry(e, pos)
        if kv["policy"] == "per_loop":
            for grp in kv["loop"]:
                for e in grp:
                    _truncate_kv_entry(e, pos)
        else:
            for e in kv["loop"]:
                _truncate_kv_entry(e, pos)
        for e in kv["coda"]:
            _truncate_kv_entry(e, pos)

    def embed(self, idx, t_past=0):
        m = self.base
        idx = np.asarray(idx, dtype=np.int64)
        p = m.params
        if m.pos == "rope":
            return p["tok_emb"][idx]
        T = idx.shape[1]
        assert t_past + T <= m.ctx
        return p["tok_emb"][idx] + p["pos_emb"][t_past:t_past + T]

    def prelude(self, idx, kv=None, t_past=None):
        if t_past is None:
            if kv is not None and kv["prelude"]:
                t_past = kv["prelude"][0]["pos"]
            elif kv is not None:
                t_past = self.kv_pos(kv)
            else:
                t_past = 0
        x = self.embed(idx, t_past=t_past)
        for i in range(self.loop_start):
            entry = kv["prelude"][i] if kv is not None else None
            x = _minigpt_layer_forward(self.base, i, x, kv_entry=entry, t_past=t_past)
        return LoopState(hidden=x, prelude=x) if self.topology == "restart" else x

    def _run_loop_slice(self, x, r, kv=None, t_past=None, commit_kv=True):
        if kv is None:
            entries = [None] * self.n_loop
            step_t_past = 0 if t_past is None else t_past
            write_kv = False
        elif kv["policy"] == "per_loop":
            entries = kv["loop"][r]
            step_t_past = entries[0]["pos"] if t_past is None else t_past
            write_kv = commit_kv
        else:
            entries = kv["loop"]
            step_t_past = entries[0]["pos"] if t_past is None else t_past
            write_kv = commit_kv

        p_idx = r - 1
        rp = self.retrofit_params
        h_cur = x
        for offset, layer_i in enumerate(range(self.loop_start, self.loop_end)):
            lora_pair = None
            if r >= 1 and self.lora_rank > 0:
                lora_pair = (
                    rp[f"lora_A.{p_idx}.{layer_i}"],
                    rp[f"lora_B.{p_idx}.{layer_i}"],
                )
            h_cur = _minigpt_layer_forward(
                self.base, layer_i, h_cur, kv_entry=entries[offset],
                t_past=step_t_past, write_kv=write_kv, lora_pair=lora_pair,
            )
        return h_cur

    def loop_step(self, state, r, kv=None, t_past=None, commit_kv=True):
        if self.topology == "restart":
            if isinstance(state, LoopState):
                h_prev = state.hidden
                s0 = state.prelude
                msg_prev = state.msg
            else:
                h_prev = state
                s0 = state
                msg_prev = np.zeros_like(state)

            if r == 0:
                h_out = self._run_loop_slice(
                    s0, 0, kv=kv, t_past=t_past, commit_kv=commit_kv
                )
                return LoopState(hidden=h_out, prelude=s0, msg=np.zeros_like(s0))

            p_idx = r - 1
            rp = self.retrofit_params
            forget = rp[f"forget.{p_idx}"]
            gain = rp[f"gain.{p_idx}"]
            if self.message_rank > 0:
                raw_msg = (
                    (h_prev @ rp[f"msg_down.{p_idx}"].T)
                    @ rp[f"msg_up.{p_idx}"].T
                ).astype(self.dtype)
            else:
                raw_msg = h_prev
            if self.token_gates:
                tok_g = _sigmoid(
                    h_prev @ rp[f"w_tok.{p_idx}"] + rp[f"b_tok.{p_idx}"]
                ).astype(self.dtype)[..., None]
                eff_gain = gain * tok_g
            else:
                eff_gain = gain

            # Keep exact zero when both forget and gain (or message) are zero.
            msg_new = _zero_safe_gated_add(
                np.zeros_like(s0) if np.all(forget == 0) else forget * msg_prev,
                eff_gain,
                raw_msg,
            )
            x_in = s0 if np.all(msg_new == 0) else (s0 + msg_new)
            h_out = self._run_loop_slice(
                x_in, r, kv=kv, t_past=t_past, commit_kv=commit_kv
            )
            return LoopState(hidden=h_out, prelude=s0, msg=msg_new)

        # Residual topology
        is_wrapped = isinstance(state, LoopState)
        h_in = state.hidden if is_wrapped else state
        if r == 0:
            h_out = self._run_loop_slice(
                h_in, 0, kv=kv, t_past=t_past, commit_kv=commit_kv
            )
            return LoopState(h_out, state.prelude) if is_wrapped else h_out

        p_idx = r - 1
        rp = self.retrofit_params
        g_vec = rp[f"g_vec.{p_idx}"]
        if self.token_gates:
            tok_g = _sigmoid(
                h_in @ rp[f"w_tok.{p_idx}"] + rp[f"b_tok.{p_idx}"]
            ).astype(self.dtype)[..., None]
            eff_g = g_vec * tok_g
        else:
            eff_g = g_vec

        h_cand = self._run_loop_slice(
            h_in, r, kv=kv, t_past=t_past, commit_kv=commit_kv
        )
        h_out = _zero_safe_gated_add(h_in, eff_g, h_cand - h_in)
        return LoopState(h_out, state.prelude) if is_wrapped else h_out

    def run_loops(self, state, start, stop, kv=None, t_past=None, commit_kv=True, num_loops=None):
        if start < 0 or stop < start:
            raise ValueError(f"invalid loop range [{start}, {stop})")
        cur = state
        fixed_t_past = t_past
        is_last_loop = kv is not None and kv["policy"] == "last_loop"
        target_loops = None
        if is_last_loop:
            if fixed_t_past is None:
                fixed_t_past = kv["loop"][0]["pos"]
            target_loops = kv.get("num_loops", self.max_loops) if num_loops is None else int(num_loops)
        for r in range(start, stop):
            write_this = commit_kv
            if is_last_loop:
                write_this = commit_kv and (r == stop - 1) and (stop == target_loops)
            cur = self.loop_step(
                cur, r, kv=kv,
                t_past=fixed_t_past if is_last_loop else t_past,
                commit_kv=write_this,
            )
        return cur

    def coda(self, state, kv=None, t_past=None, commit_kv=True):
        m = self.base
        p = m.params
        x = state.hidden if isinstance(state, LoopState) else state
        if t_past is None:
            t_past = kv["coda"][0]["pos"] if (kv is not None and kv["coda"]) else 0
        for offset, layer_i in enumerate(range(self.loop_end, self.n_layers)):
            entry = kv["coda"][offset] if kv is not None else None
            x = _minigpt_layer_forward(
                m, layer_i, x, kv_entry=entry, t_past=t_past, write_kv=commit_kv
            )
        B, T, d = x.shape
        x3n = layernorm(x.reshape(-1, d), p["lnf_g"], p["lnf_b"], m.eps)
        logits = matmul_nt(x3n, p["Wout"]) + p["bout"]
        return logits.reshape(B, T, m.vocab)

    def predict_logits(self, idx, num_loops=None, kv=None):
        R = self.max_loops if num_loops is None else int(num_loops)
        if R < 1 or R > self.max_loops:
            raise ValueError(f"num_loops must be in [1, {self.max_loops}], got {R}")
        idx = np.asarray(idx, dtype=np.int64)
        s0 = self.prelude(idx, kv=kv)
        sR = self.run_loops(s0, 0, R, kv=kv, num_loops=R)
        return self.coda(sR, kv=kv)


def retrofit_dense_to_looped(
    dense_model,
    loop_start=None,
    loop_end=None,
    max_loops=3,
    gate_init=0.0,
    lora_rank=0,
    token_gates=False,
    topology="residual",
    message_rank=0,
    kv_policy="per_loop",
    seed=0,
):
    """Wrap a dense `MiniGPT` model into a zero-init identity `RetrofittedLoopedMiniGPT`."""
    L = int(dense_model.n_layers)
    if loop_start is None and loop_end is None:
        if L <= 2:
            loop_start, loop_end = 0, L
        else:
            loop_start, loop_end = 1, L - 1
    elif loop_start is None:
        loop_start = 0
    elif loop_end is None:
        loop_end = L
    return RetrofittedLoopedMiniGPT(
        dense_model,
        loop_start=loop_start,
        loop_end=loop_end,
        max_loops=max_loops,
        gate_init=gate_init,
        lora_rank=lora_rank,
        token_gates=token_gates,
        topology=topology,
        message_rank=message_rank,
        kv_policy=kv_policy,
        seed=seed,
    )


def _slice_loop_state(state, end):
    if isinstance(state, LoopState):
        return LoopState(
            hidden=state.hidden[:, :end],
            prelude=state.prelude[:, :end],
            msg=state.msg[:, :end],
        )
    return state[:, :end]


def greedy_looped(model, seed_ids, n_tokens, num_loops=4):
    """Reference uncached greedy decoding on a looped model."""
    hist = _as_token_ids(model, seed_ids)
    out = []
    for _ in range(n_tokens):
        if len(hist) >= model.ctx:
            break
        logits = model.predict_logits(
            np.asarray([hist], dtype=np.int64), num_loops=num_loops
        )[0, -1]
        tok = _argmax(logits)
        out.append(tok)
        hist.append(tok)
    return out


def _can_use_kv_cache(model):
    base = getattr(model, "base", None)
    has_window = base is not None and getattr(base, "window", None) is not None
    return model.kv_policy == "per_loop" and not has_window


def _sample_from_probs(probs, rng, label="target logits"):
    p = np.asarray(probs, dtype=np.float64).ravel()
    if p.size == 0 or not np.all(np.isfinite(p)) or np.any(p < 0.0):
        raise ValueError(f"cannot sample from invalid {label} distribution")
    total = float(p.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"cannot sample from zero-sum {label} distribution")
    return int(rng.choice(p.size, p=p / total))


def _validate_draft_tokens(raw_drafts, vocab, limit):
    drafts = []
    for t in list(raw_drafts)[:limit]:
        if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer)):
            raise ValueError(f"draft token must be an integer, got {t!r}")
        ti = int(t)
        if not (0 <= ti < vocab):
            raise ValueError(f"draft token {ti} out of range [0, {vocab})")
        drafts.append(ti)
    return drafts


def _validate_draft_probs(raw_probs, n_drafts, vocab, limit):
    prob_items = list(raw_probs)[:limit]
    if len(prob_items) != n_drafts:
        raise ValueError(
            f"draft_fn returned {n_drafts} drafts but {len(prob_items)} draft_probs"
        )
    out = []
    for qp in prob_items:
        arr = np.asarray(qp, dtype=np.float64).ravel()
        if arr.shape != (vocab,):
            raise ValueError(
                f"draft_probs entry must have shape ({vocab},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("draft_probs entries must be finite and non-negative")
        qsum = float(arr.sum())
        if not np.isclose(qsum, 1.0, rtol=1e-5, atol=1e-5):
            raise ValueError(f"draft_probs entry must sum to 1.0, got {qsum}")
        out.append(arr)
    return out


def _self_draft_shallow(model, hist, k, shallow_loops, temp=None, top_k=0, rng=None):
    """Generate `k` draft tokens (and optional probs) using shallow early exit."""
    cur = list(hist)
    drafts = []
    probs_list = []
    use_kv = _can_use_kv_cache(model)
    d_kv = model.init_kv(num_loops=shallow_loops) if use_kv else None
    if use_kv:
        lg = model.predict_logits(
            np.asarray([cur], dtype=np.int64), num_loops=shallow_loops, kv=d_kv
        )[0, -1]
    else:
        lg = model.predict_logits(
            np.asarray([cur], dtype=np.int64), num_loops=shallow_loops
        )[0, -1]

    for step in range(k):
        if temp is not None:
            p = _logits_to_probs(lg, temp=temp, top_k=top_k)
            tok = _sample_from_probs(p, rng, label="draft logits")
            probs_list.append(p)
        else:
            tok = _argmax(lg)
        drafts.append(tok)
        cur.append(tok)
        if step + 1 < k:
            if use_kv:
                lg = model.predict_logits(
                    np.asarray([[tok]], dtype=np.int64),
                    num_loops=shallow_loops,
                    kv=d_kv,
                )[0, -1]
            else:
                lg = model.predict_logits(
                    np.asarray([cur], dtype=np.int64), num_loops=shallow_loops
                )[0, -1]
    return drafts, probs_list


def _run_stage1_stage2_per_loop(
    model, kv, drafts, num_loops, shallow_loops, cut_fn
):
    """Execute Stage 1 shallow `[0, s)` -> prune -> Stage 2 deep `[s, R)` using KV cache.

    Does not corrupt `kv` beyond `round_start + cut`; callers truncate to
    `round_start + m` after acceptance.
    """
    blk = np.asarray([drafts], dtype=np.int64)
    k = len(drafts)
    round_start = model.kv_pos(kv)

    # Snapshot coda KV so shallow early-exit scoring leaves committed coda intact.
    coda_kv_snap = [_clone_kv_entry(e) for e in kv["coda"]]

    s0 = model.prelude(blk, kv=kv)
    s_sh = model.run_loops(s0, 0, shallow_loops, kv=kv, num_loops=num_loops)

    # Stage 1 early-exit logits for dead-suffix detection.
    sh_coda_kv = {
        "policy": kv["policy"],
        "prelude": kv["prelude"],
        "loop": kv["loop"],
        "coda": coda_kv_snap,
    }
    sh_logits = model.coda(s_sh, kv=sh_coda_kv)[0]  # (k, vocab)
    cut = int(cut_fn(sh_logits))
    cut = max(1, min(k, cut))

    # Truncate prelude and shallow loop KV entries back to `round_start + cut`
    # so Stage 2 sees strictly the surviving `[0..cut-1]` block.
    if cut < k:
        for e in kv["prelude"]:
            _truncate_kv_entry(e, round_start + cut)
        for r in range(shallow_loops):
            for e in kv["loop"][r]:
                _truncate_kv_entry(e, round_start + cut)

    s_surv = _slice_loop_state(s_sh, cut)
    s_deep = model.run_loops(s_surv, shallow_loops, num_loops, kv=kv, num_loops=num_loops)
    deep_logits = model.coda(s_deep, kv=kv)[0]  # (cut, vocab)
    return deep_logits, cut


def _run_stage1_stage2_uncached(
    model, hist, drafts, num_loops, shallow_loops, cut_fn
):
    """Exact uncached Stage 1 -> prune -> Stage 2 for `last_loop` models.

    Avoids cross-loop KV staleness so outputs match uncached `greedy_looped`
    identically while still exercising real split-resume pruning.
    """
    L = len(hist)
    k = len(drafts)
    seq = np.asarray([hist + drafts], dtype=np.int64)
    s0 = model.prelude(seq, kv=None)
    s_sh = model.run_loops(s0, 0, shallow_loops, kv=None)
    sh_logits = model.coda(s_sh, kv=None)[0, L:L + k]
    cut = int(cut_fn(sh_logits))
    cut = max(1, min(k, cut))

    s_surv = _slice_loop_state(s_sh, L + cut)
    s_deep = model.run_loops(s_surv, shallow_loops, num_loops, kv=None)
    deep_logits = model.coda(s_deep, kv=None)[0, L:L + cut]
    return deep_logits, cut


def spec_lflash_greedy(
    model,
    seed_ids,
    n_tokens,
    num_loops=4,
    shallow_loops=1,
    block_size=4,
    draft_fn=None,
    chooser=None,
):
    """Lossless 2-stage hierarchical speculative greedy decoding.

    Guarantees exact token-for-token equivalence with ``greedy_looped``:
    Stage 1 (``[0, shallow_loops)``) may truncate only the dead suffix *after*
    the first suspect token so Stage 2 (``[shallow_loops, num_loops)``) always
    verifies through the first diverging position at full depth ``num_loops``.

    Returns ``(tokens, stats)``.
    """
    if not (1 <= shallow_loops < num_loops <= model.max_loops):
        raise ValueError(
            f"require 1 <= shallow_loops ({shallow_loops}) < num_loops "
            f"({num_loops}) <= max_loops ({model.max_loops})"
        )
    if block_size < 1:
        raise ValueError("block_size must be >= 1")

    hist = _as_token_ids(model, seed_ids)
    use_kv = _can_use_kv_cache(model)
    kv = model.init_kv(num_loops=num_loops) if use_kv else None
    if use_kv:
        logits_t = model.predict_logits(
            np.asarray([hist], dtype=np.int64), num_loops=num_loops, kv=kv
        )[0, -1]
    else:
        logits_t = model.predict_logits(
            np.asarray([hist], dtype=np.int64), num_loops=num_loops
        )[0, -1]

    out = []
    drafted = 0
    accepted = 0
    passes = 0
    deep_loop_visits = 0
    deep_loop_visits_saved = 0
    deep_depth = num_loops - shallow_loops
    mode_counts = {"hierarchy": 0, "single": 0}

    while len(out) < n_tokens:
        room = model.ctx - len(hist)
        if room <= 0:
            break
        remaining = n_tokens - len(out)
        if room == 1 or remaining == 1:
            tok = _argmax(logits_t)
            out.append(tok)
            hist.append(tok)
            passes += 1
            if len(out) < n_tokens and len(hist) < model.ctx:
                if use_kv:
                    logits_t = model.predict_logits(
                        np.asarray([[tok]], dtype=np.int64),
                        num_loops=num_loops,
                        kv=kv,
                    )[0, -1]
                else:
                    logits_t = model.predict_logits(
                        np.asarray([hist], dtype=np.int64), num_loops=num_loops
                    )[0, -1]
            continue

        k = min(int(block_size), room - 1, remaining - 1)
        t0 = time.perf_counter()
        if draft_fn is not None:
            drafts = _validate_draft_tokens(draft_fn(list(hist), k), model.vocab, k)
            if not drafts:
                drafts, _ = _self_draft_shallow(model, hist, k, shallow_loops)
        else:
            drafts, _ = _self_draft_shallow(model, hist, k, shallow_loops)
        k = len(drafts)

        mode = chooser.pick(k) if chooser is not None else "hierarchy"
        mode_counts[mode] += 1
        round_start = len(hist)
        drafted += k
        passes += 1

        # Exact full-depth check on d_0 before touching Stage 2.
        pred0 = _argmax(logits_t)
        if mode == "hierarchy" and drafts[0] != pred0:
            deep_loop_visits_saved += k * deep_depth
            emitted = [pred0]
            m = 0
            out.extend(emitted)
            hist.extend(emitted)
            if len(out) < n_tokens and len(hist) < model.ctx:
                if use_kv:
                    logits_t = model.predict_logits(
                        np.asarray([[pred0]], dtype=np.int64),
                        num_loops=num_loops,
                        kv=kv,
                    )[0, -1]
                else:
                    logits_t = model.predict_logits(
                        np.asarray([hist], dtype=np.int64), num_loops=num_loops
                    )[0, -1]
            if chooser is not None:
                chooser.record(k, mode, len(emitted), max(1e-9, time.perf_counter() - t0))
            continue

        def _cut_fn(sh_logits):
            if mode == "single":
                return k
            for j in range(k - 1):
                if _argmax(sh_logits[j]) != drafts[j + 1]:
                    # Stop AFTER position j so Stage 2 verifies drafts[j+1] at full depth.
                    return j + 1
            return k

        if mode == "single":
            if use_kv:
                deep_logits = model.predict_logits(
                    np.asarray([drafts], dtype=np.int64),
                    num_loops=num_loops,
                    kv=kv,
                )[0]
            else:
                deep_logits = model.predict_logits(
                    np.asarray([hist + drafts], dtype=np.int64),
                    num_loops=num_loops,
                )[0, round_start:round_start + k]
            cut = k
        elif use_kv:
            deep_logits, cut = _run_stage1_stage2_per_loop(
                model, kv, drafts, num_loops, shallow_loops, _cut_fn
            )
        else:
            deep_logits, cut = _run_stage1_stage2_uncached(
                model, hist, drafts, num_loops, shallow_loops, _cut_fn
            )

        deep_loop_visits += cut * deep_depth
        deep_loop_visits_saved += (k - cut) * deep_depth

        preds = [pred0] + [_argmax(deep_logits[j]) for j in range(cut)]
        m = 0
        while m < cut and drafts[m] == preds[m]:
            m += 1
        bonus = preds[m]
        emitted = drafts[:m] + [bonus]
        out.extend(emitted)
        hist.extend(emitted)
        accepted += m

        if use_kv:
            model.truncate_kv(kv, round_start + m)
        if len(out) < n_tokens and len(hist) < model.ctx:
            if use_kv:
                logits_t = model.predict_logits(
                    np.asarray([[bonus]], dtype=np.int64),
                    num_loops=num_loops,
                    kv=kv,
                )[0, -1]
            else:
                logits_t = model.predict_logits(
                    np.asarray([hist], dtype=np.int64), num_loops=num_loops
                )[0, -1]
        if chooser is not None:
            chooser.record(k, mode, len(emitted), max(1e-9, time.perf_counter() - t0))

    stats = {
        "drafted": drafted,
        "accepted": accepted,
        "passes": passes,
        "mean_accepted_per_pass": (accepted / passes) if passes > 0 else 0.0,
        "deep_loop_visits": deep_loop_visits,
        "deep_loop_visits_saved": deep_loop_visits_saved,
        "mode_counts": mode_counts,
    }
    return out[:n_tokens], stats


def _residual_sample(p_target, q_draft, rng):
    diff = np.maximum(0.0, p_target - q_draft)
    total = float(diff.sum())
    if np.isfinite(total) and total > 0.0:
        p_res = diff / total
    else:
        p_res = p_target
    return _sample_from_probs(p_res, rng, label="residual target logits")


def spec_lflash_sample(
    model,
    seed_ids,
    n_tokens,
    num_loops=4,
    shallow_loops=1,
    block_size=4,
    temp=1.0,
    top_k=0,
    draft_fn=None,
    chooser=None,
    seed=0,
    shallow_prob_thresh=0.1,
):
    """Exact 2-stage hierarchical speculative sampling (Leviathan/Chen residual).

    Marginal output distribution at every position equals the exact full-depth
    target distribution regardless of draft quality or Stage 1 pruning.
    Returns ``(tokens, stats)``.
    """
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError("temp must be finite and > 0")
    if not (1 <= shallow_loops < num_loops <= model.max_loops):
        raise ValueError(
            f"require 1 <= shallow_loops ({shallow_loops}) < num_loops "
            f"({num_loops}) <= max_loops ({model.max_loops})"
        )
    if block_size < 1:
        raise ValueError("block_size must be >= 1")

    rng = np.random.default_rng(seed)
    hist = _as_token_ids(model, seed_ids)
    use_kv = _can_use_kv_cache(model)
    kv = model.init_kv(num_loops=num_loops) if use_kv else None
    if use_kv:
        logits_t = model.predict_logits(
            np.asarray([hist], dtype=np.int64), num_loops=num_loops, kv=kv
        )[0, -1]
    else:
        logits_t = model.predict_logits(
            np.asarray([hist], dtype=np.int64), num_loops=num_loops
        )[0, -1]

    out = []
    drafted = 0
    accepted = 0
    passes = 0
    deep_loop_visits = 0
    deep_loop_visits_saved = 0
    deep_depth = num_loops - shallow_loops
    mode_counts = {"hierarchy": 0, "single": 0}

    while len(out) < n_tokens:
        room = model.ctx - len(hist)
        if room <= 0:
            break
        remaining = n_tokens - len(out)
        if room == 1 or remaining == 1:
            p = _logits_to_probs(logits_t, temp=temp, top_k=top_k)
            tok = _sample_from_probs(p, rng, label="target logits")
            out.append(tok)
            hist.append(tok)
            passes += 1
            if len(out) < n_tokens and len(hist) < model.ctx:
                if use_kv:
                    logits_t = model.predict_logits(
                        np.asarray([[tok]], dtype=np.int64),
                        num_loops=num_loops,
                        kv=kv,
                    )[0, -1]
                else:
                    logits_t = model.predict_logits(
                        np.asarray([hist], dtype=np.int64), num_loops=num_loops
                    )[0, -1]
            continue

        k = min(int(block_size), room - 1, remaining - 1)
        t0 = time.perf_counter()
        if draft_fn is not None:
            res = draft_fn(list(hist), k)
            if isinstance(res, tuple) and len(res) == 2:
                drafts = _validate_draft_tokens(res[0], model.vocab, k)
                if not drafts:
                    raise ValueError("draft_fn returned empty drafts")
                draft_probs = _validate_draft_probs(res[1], len(drafts), model.vocab, k)
            else:
                drafts = _validate_draft_tokens(res, model.vocab, k)
                if not drafts:
                    raise ValueError("draft_fn returned empty drafts")
                draft_probs = []
                for t in drafts:
                    oh = np.zeros(model.vocab, dtype=np.float64)
                    oh[t] = 1.0
                    draft_probs.append(oh)
        else:
            drafts, draft_probs = _self_draft_shallow(
                model, hist, k, shallow_loops, temp=temp, top_k=top_k, rng=rng
            )
        k = len(drafts)

        mode = chooser.pick(k) if chooser is not None else "hierarchy"
        mode_counts[mode] += 1
        round_start = len(hist)
        drafted += k
        passes += 1

        # Exact rejection test on position 0 before launching Stage 2.
        p0 = _logits_to_probs(logits_t, temp=temp, top_k=top_k)
        q0 = draft_probs[0]
        d0 = drafts[0]
        accept0 = q0[d0] > 0.0 and rng.random() < min(1.0, float(p0[d0] / q0[d0]))
        if not accept0:
            bonus = _residual_sample(p0, q0, rng)
            emitted = [bonus]
            out.extend(emitted)
            hist.extend(emitted)
            if mode == "hierarchy":
                deep_loop_visits_saved += k * deep_depth
            if len(out) < n_tokens and len(hist) < model.ctx:
                if use_kv:
                    logits_t = model.predict_logits(
                        np.asarray([[bonus]], dtype=np.int64),
                        num_loops=num_loops,
                        kv=kv,
                    )[0, -1]
                else:
                    logits_t = model.predict_logits(
                        np.asarray([hist], dtype=np.int64), num_loops=num_loops
                    )[0, -1]
            if chooser is not None:
                chooser.record(k, mode, len(emitted), max(1e-9, time.perf_counter() - t0))
            continue

        def _cut_fn(sh_logits):
            if mode == "single":
                return k
            for j in range(k - 1):
                p_sh = _logits_to_probs(sh_logits[j], temp=temp, top_k=top_k)
                if p_sh[drafts[j + 1]] < shallow_prob_thresh:
                    return j + 1
            return k

        if mode == "single":
            if use_kv:
                deep_logits = model.predict_logits(
                    np.asarray([drafts], dtype=np.int64),
                    num_loops=num_loops,
                    kv=kv,
                )[0]
            else:
                deep_logits = model.predict_logits(
                    np.asarray([hist + drafts], dtype=np.int64),
                    num_loops=num_loops,
                )[0, round_start:round_start + k]
            cut = k
        elif use_kv:
            deep_logits, cut = _run_stage1_stage2_per_loop(
                model, kv, drafts, num_loops, shallow_loops, _cut_fn
            )
        else:
            deep_logits, cut = _run_stage1_stage2_uncached(
                model, hist, drafts, num_loops, shallow_loops, _cut_fn
            )

        deep_loop_visits += cut * deep_depth
        deep_loop_visits_saved += (k - cut) * deep_depth

        m = 1  # d0 already accepted
        bonus = None
        while m < cut:
            pj = _logits_to_probs(deep_logits[m - 1], temp=temp, top_k=top_k)
            qj = draft_probs[m]
            dj = drafts[m]
            if qj[dj] > 0.0 and rng.random() < min(1.0, float(pj[dj] / qj[dj])):
                m += 1
            else:
                bonus = _residual_sample(pj, qj, rng)
                break
        if bonus is None:
            p_last = _logits_to_probs(deep_logits[cut - 1], temp=temp, top_k=top_k)
            bonus = _sample_from_probs(p_last, rng, label="target logits")

        emitted = drafts[:m] + [bonus]
        out.extend(emitted)
        hist.extend(emitted)
        accepted += m

        if use_kv:
            model.truncate_kv(kv, round_start + m)
        if len(out) < n_tokens and len(hist) < model.ctx:
            if use_kv:
                logits_t = model.predict_logits(
                    np.asarray([[bonus]], dtype=np.int64),
                    num_loops=num_loops,
                    kv=kv,
                )[0, -1]
            else:
                logits_t = model.predict_logits(
                    np.asarray([hist], dtype=np.int64), num_loops=num_loops
                )[0, -1]
        if chooser is not None:
            chooser.record(k, mode, len(emitted), max(1e-9, time.perf_counter() - t0))

    stats = {
        "drafted": drafted,
        "accepted": accepted,
        "passes": passes,
        "mean_accepted_per_pass": (accepted / passes) if passes > 0 else 0.0,
        "deep_loop_visits": deep_loop_visits,
        "deep_loop_visits_saved": deep_loop_visits_saved,
        "mode_counts": mode_counts,
    }
    return out[:n_tokens], stats
