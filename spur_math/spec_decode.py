"""Greedy speculative decoding: a small draft proposes K tokens, the target
verifies them all in ONE forward pass (that is what the KV cache buys).

Exactness: with greedy acceptance the output is *identical* to plain greedy
decoding on the target - the draft only saves target forwards, it never
changes the result. Asserted in tests/test_spec_decode.py.

Prototype scope: the sequence must fit in the models' ctx (no sliding-window
speculation); decoding stops at the window edge.
"""
import heapq

import numpy as np

from . import gelu_erf, layernorm, matmul_nt, matmul_nt_gelu_train


def _argmax(logits):
    return int(np.argmax(logits))


def _check_model_pair(target, draft):
    if target.vocab != draft.vocab:
        raise ValueError(f"target/draft vocab mismatch: {target.vocab} != {draft.vocab}")
    if getattr(target, "chars", None) != getattr(draft, "chars", None):
        raise ValueError("target/draft chars mismatch")


def _sample_from_probs(probs, rng, label="target logits"):
    p = np.asarray(probs, dtype=np.float64).ravel()
    if p.size == 0 or not np.all(np.isfinite(p)) or np.any(p < 0.0):
        raise ValueError(f"cannot sample from invalid {label} distribution")
    total = float(p.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"cannot sample from zero-sum {label} distribution")
    return int(rng.choice(p.size, p=p / total))


def greedy(model, seed_text, n_tokens):
    """Reference: plain greedy decoding, no cache, no draft."""
    idx = {ch: i for i, ch in enumerate(model.chars)}
    hist = [idx.get(ch, 0) for ch in seed_text[-model.ctx:]] or [0]
    out = []
    for _ in range(n_tokens):
        if len(hist) >= model.ctx:
            break
        tok = _argmax(model._forward(np.asarray([hist]))[0][-1])
        out.append(tok)
        hist.append(tok)
    return out


def greedy_cached(model, seed_text, n_tokens):
    """Plain greedy decoding WITH the KV cache (the fair baseline for
    speculative decoding, which also uses the cache). Learned absolute
    embeddings go stale when the window slides; this prototype stays inside
    ctx (the caller's assert)."""
    idx = {ch: i for i, ch in enumerate(model.chars)}
    hist = [idx.get(ch, 0) for ch in seed_text[-model.ctx:]] or [0]
    kv = [{"pos": 0, "k": None, "v": None, "start": 0}
          for _ in model.attn_layers]
    logits = model._forward(np.asarray([hist]), kv=kv)[0][-1]
    out = []
    for _ in range(n_tokens):
        if len(hist) >= model.ctx:
            break
        tok = _argmax(logits)
        out.append(tok)
        hist.append(tok)
        logits = model._forward(np.asarray([[tok]]), kv=kv)[0][-1]
    return out


def spec_greedy(target, draft, seed_text, n_tokens, K=4):
    """Greedy speculative decoding. Returns (tokens, stats).

    Uses per-layer ``list[dict]`` KV caches matching ``greedy_cached`` and
    ``spec_tree_greedy`` (multi-layer, ``window``, ``kv_int8``, and ``K <= 0`` safe).
    stats: drafted / accepted counts (acceptance rate = accepted / drafted).
    """
    _check_model_pair(target, draft)
    idx = {ch: i for i, ch in enumerate(target.chars)}
    hist = [idx.get(ch, 0) for ch in seed_text[-target.ctx:]] or [0]
    t_kv = _init_kv(target)
    d_kv = _init_kv(draft)
    logits_t = target._forward(np.asarray([hist]), kv=t_kv)[0][-1]
    logits_d = draft._forward(np.asarray([hist]), kv=d_kv)[0][-1]
    out, drafted, accepted = [], 0, 0
    while len(out) < n_tokens:
        room = target.ctx - (len(hist) + len(out))
        if room <= 0:
            break
        remaining = n_tokens - len(out)
        if room == 1 or remaining == 1 or K <= 0:
            tok = _argmax(logits_t)
            out.append(tok)
            if len(out) < n_tokens and (len(hist) + len(out)) < target.ctx:
                nxt = np.asarray([[tok]])
                logits_t = target._forward(nxt, kv=t_kv)[0][-1]
                logits_d = draft._forward(nxt, kv=d_kv)[0][-1]
            continue
        round_start = t_kv[0]["pos"]            # == len(hist) + len(out)
        t_kv_snap = _clone_kv(t_kv)
        d_kv_snap = _clone_kv(d_kv)
        k = min(int(K), room - 1, remaining - 1)
        drafts = []
        for _ in range(k):                       # the draft proposes k tokens
            tok = _argmax(logits_d)
            drafts.append(tok)
            logits_d = draft._forward(np.asarray([[tok]]), kv=d_kv)[0][-1]
        lg = target._forward(np.asarray([drafts]), kv=t_kv)[0]   # one target pass
        pred = [_argmax(logits_t)] + [_argmax(lg[j]) for j in range(k)]
        m = 0
        while m < k and drafts[m] == pred[m]:
            m += 1
        out.extend(drafts[:m] + [pred[m]])       # accepted prefix + target's own
        drafted += k
        accepted += m
        # invariant: both caches hold exactly hist + out, so pos = round_start
        # + m; one forward of the target's own token restores it to + m + 1
        if len(out) < n_tokens and (len(hist) + len(out)) < target.ctx:
            target_pos = round_start + m
            for model, kv, snap in ((target, t_kv, t_kv_snap), (draft, d_kv, d_kv_snap)):
                if any(e.get("start", 0) != 0 for e in kv) or model.window is not None or model.kv_int8 or model.kv_rank is not None:
                    kv[:] = snap
                    if m > 0:
                        model._forward(np.asarray([drafts[:m]]), kv=kv)
                else:
                    for e in kv:
                        drop = e["pos"] - target_pos
                        if drop:
                            e["k"] = e["k"][:, :e["pos"] - drop]
                            e["v"] = e["v"][:, :e["pos"] - drop]
                            e["pos"] -= drop
            nxt = np.asarray([[pred[m]]])
            logits_t = target._forward(nxt, kv=t_kv)[0][-1]
            logits_d = draft._forward(nxt, kv=d_kv)[0][-1]
    return out[:n_tokens], {"drafted": drafted, "accepted": accepted}


# ---------------------------------------------------------------------------
# Tree speculative decoding (ancestor-masked single-pass verification)
# ---------------------------------------------------------------------------

def _logits_to_probs(logits, temp=1.0, top_k=0):
    """Numerically stable float64 softmax with temperature and optional top_k.

    Masked (-inf) entries receive exact probability 0.0. If no entries are
    finite, returns an all-zero vector.
    """
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError("temp must be finite and > 0")
    z = np.asarray(logits, dtype=np.float64).ravel() / float(temp)
    if top_k is not None and top_k > 0 and top_k < z.size:
        order = np.argsort(-z, kind="stable")
        keep = order[: int(top_k)]
        masked = np.full(z.shape, -np.inf, dtype=np.float64)
        masked[keep] = z[keep]
        z = masked
    finite = np.isfinite(z)
    if not np.any(finite):
        return np.zeros(z.shape, dtype=np.float64)
    m = np.max(z[finite])
    ex = np.zeros(z.shape, dtype=np.float64)
    ex[finite] = np.exp(z[finite] - m)
    total = ex.sum()
    if not np.isfinite(total) or total <= 0.0:
        return np.zeros(z.shape, dtype=np.float64)
    return ex / total


def drafter_vocab_shortlist(logits, hot_ids):
    """Return a copy of `logits` keeping only `hot_ids` finite (-inf elsewhere).

    Target verification always runs on the full vocabulary; this helper only
    restricts the drafter's candidate set without mutating `logits`.
    """
    arr = np.asarray(logits)
    if arr.ndim == 0:
        raise ValueError("logits must have at least 1 dimension")
    dt = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    out = np.full(arr.shape, -np.inf, dtype=dt)
    raw_ids = np.asarray(hot_ids).ravel()
    if raw_ids.size > 0:
        if raw_ids.dtype == np.bool_ or not np.issubdtype(raw_ids.dtype, np.integer):
            raise ValueError("hot_ids must contain integer token indices")
        ids = raw_ids.astype(np.int64, copy=False)
        vocab = arr.shape[-1]
        if np.any((ids < 0) | (ids >= vocab)):
            raise ValueError(
                f"hot_ids out of range [0, {vocab}): min={int(ids.min())}, max={int(ids.max())}"
            )
        out[..., ids] = arr[..., ids]
    return out


def build_draft_tree(root_logits, step_logits_fn, K=8, top_b=2):
    """Build a monotone cumulative path-probability draft tree.

    Node 0 is the root sentinel (representing the last committed token):
    ``parents[0] == -1``, ``draft_probs[0] == 1.0``, ``path_probs[0] == 1.0``.
    Up to ``K`` drafted child nodes are expanded greedily by highest cumulative
    path probability via a priority queue, branching up to ``top_b`` finite
    candidates per node.

    ``step_logits_fn(path_ids)`` receives the tuple of drafted token IDs along
    the root-to-node path (excluding node 0) and returns next-token logits of
    shape ``(vocab,)``, or ``None`` to stop expanding that branch.

    Returns a dict with NumPy arrays:
      - ``ids`` (M,) int64 (``ids[0] == -1``)
      - ``parents`` (M,) int64 (``parents[0] == -1``, ``parents[i] < i``)
      - ``draft_probs`` (M,) float64
      - ``path_probs`` (M,) float64
      - ``anc_mask`` (M, M) bool (``anc_mask[i, j]`` iff j is an ancestor of i)
    """
    K = max(0, int(K))
    top_b = max(0, int(top_b))

    ids = [-1]
    parents = [-1]
    draft_probs = [1.0]
    path_probs = [1.0]

    def _top_candidates(logits):
        if logits is None or top_b <= 0:
            return []
        z = np.asarray(logits, dtype=np.float64).ravel()
        if z.size == 0:
            return []
        probs = _logits_to_probs(z, temp=1.0, top_k=0)
        finite_idx = np.flatnonzero(np.isfinite(z) & (probs > 0.0))
        if finite_idx.size == 0:
            return []
        # Deterministic descending order by prob, ties broken by smaller token id.
        order = np.argsort(-probs[finite_idx], kind="stable")
        b = min(top_b, order.size)
        chosen = finite_idx[order[:b]]
        return [(int(t), float(probs[t])) for t in chosen]

    heap = []
    counter = 0

    def _push_children(parent_idx, parent_prob, parent_path, logits):
        nonlocal counter
        for tok_id, cond_p in _top_candidates(logits):
            pp = float(min(parent_prob, parent_prob * cond_p))
            heapq.heappush(
                heap,
                (-pp, counter, parent_idx, tok_id, cond_p, parent_path + (tok_id,)),
            )
            counter += 1

    if K > 0 and top_b > 0:
        _push_children(0, 1.0, (), root_logits)

    while heap and (len(ids) - 1) < K:
        neg_pp, _, parent_idx, tok_id, cond_p, path_ids = heapq.heappop(heap)
        pp = -neg_pp
        node_idx = len(ids)
        ids.append(tok_id)
        parents.append(parent_idx)
        draft_probs.append(cond_p)
        path_probs.append(pp)
        if (len(ids) - 1) < K and top_b > 0:
            child_logits = step_logits_fn(path_ids)
            if child_logits is not None:
                _push_children(node_idx, pp, path_ids, child_logits)

    M = len(ids)
    anc_mask = np.zeros((M, M), dtype=bool)
    anc_mask[0, 0] = True
    for i in range(1, M):
        anc_mask[i] = anc_mask[parents[i]]
        anc_mask[i, i] = True

    return {
        "ids": np.asarray(ids, dtype=np.int64),
        "parents": np.asarray(parents, dtype=np.int64),
        "draft_probs": np.asarray(draft_probs, dtype=np.float64),
        "path_probs": np.asarray(path_probs, dtype=np.float64),
        "anc_mask": anc_mask,
    }


def _init_kv(model):
    return [{"pos": 0, "k": None, "v": None, "start": 0}
            for _ in model.attn_layers]


def _clone_kv(kv_list):
    cloned = []
    for e in kv_list:
        c = {"pos": e["pos"], "start": e.get("start", 0)}
        for key in ("k", "v", "kc", "ks", "vc", "vs"):
            if key in e:
                c[key] = None if e[key] is None else e[key].copy()
        cloned.append(c)
    return cloned


def _rope_at_positions(model, x, pos_ids):
    """Apply MiniGPT RoPE rotation to (1, T, h, dh) using per-node positions."""
    ang = pos_ids.astype(np.float64)[:, None] * model.rope_inv[None, :]
    c = np.cos(ang).astype(model.dtype)[None, :, None, :]
    s = np.sin(ang).astype(model.dtype)[None, :, None, :]
    xe, xo = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xe * s + xo * c
    return out


def _tree_forward(model, tree, kv):
    """Single-pass ancestor-masked forward over drafted nodes 1..M-1 of `tree`.

    Does NOT mutate `kv`. Returns ``(logits, tree_k, tree_v)`` where:
      - ``logits`` has shape ``(N, vocab)`` for nodes ``1..M-1`` (``N = M - 1``)
      - ``tree_k[i]`` / ``tree_v[i]`` have shape ``(1, N, hkv, dh)`` for layer ``i``
    """
    if not all(a == "softmax" for a in model.attn_layers):
        raise ValueError("tree verification requires softmax attention in every layer")
    if model.kv_rank is not None:
        raise NotImplementedError("tree verification does not support kv_rank/MLA caches")

    ids = tree["ids"]
    parents = tree["parents"]
    anc_mask = tree["anc_mask"]
    M = len(ids)
    N = M - 1
    if N == 0:
        return np.empty((0, model.vocab), dtype=model.dtype), [], []

    p = model.params
    dt = model.dtype
    t_past = kv[0]["pos"]
    depths = np.zeros(M, dtype=np.int64)
    for i in range(1, M):
        depths[i] = depths[parents[i]] + 1
    pos_ids = t_past + depths[1:] - 1
    if model.pos != "rope":
        assert int(pos_ids.max()) < model.ctx, "draft tree exceeds model ctx"

    node_ids = ids[1:]
    if model.pos == "rope":
        x = p["tok_emb"][node_ids][None, :, :]
    else:
        x = (p["tok_emb"][node_ids] + p["pos_emb"][pos_ids])[None, :, :]

    group = model.h // model.hkv
    tree_k, tree_v = [], []
    # Precompute ancestor mask among drafted nodes (N, N): True means masked out.
    tree_future = ~anc_mask[1:, 1:]
    if model.window is not None:
        tree_future = tree_future | (pos_ids[None, :] <= pos_ids[:, None] - model.window)

    for i in range(model.n_layers):
        x1 = layernorm(x.reshape(-1, model.d), p[f"ln1_g.{i}"],
                       p[f"ln1_b.{i}"], model.eps).reshape(1, N, model.d)
        q = matmul_nt(x1.reshape(-1, model.d), p[f"Wq.{i}"]).reshape(1, N, model.h, model.dh)
        k_new = matmul_nt(x1.reshape(-1, model.d), p[f"Wk.{i}"]).reshape(1, N, model.hkv, model.dh)
        v_new = matmul_nt(x1.reshape(-1, model.d), p[f"Wv.{i}"]).reshape(1, N, model.hkv, model.dh)
        if model.pos == "rope":
            q = _rope_at_positions(model, q, pos_ids)
            k_new = _rope_at_positions(model, k_new, pos_ids)

        tree_k.append(k_new)
        tree_v.append(v_new)

        if t_past > 0:
            k_old, v_old = model._kv_load(kv[i])
            t_prefix = k_old.shape[1]
            start = kv[i].get("start", 0)
            k_all = np.concatenate([k_old, k_new], axis=1)
            v_all = np.concatenate([v_old, v_new], axis=1)
            if model.window is not None:
                cols = np.arange(t_prefix, dtype=np.int64)[None, :] + start
                prefix_mask = cols <= pos_ids[:, None] - model.window
            else:
                prefix_mask = np.zeros((N, t_prefix), dtype=bool)
            masked = np.concatenate([prefix_mask, tree_future], axis=1)
        else:
            k_all, v_all = k_new, v_new
            masked = tree_future

        concat = np.empty((1, N, model.h, model.dh), dtype=dt)
        for hh in range(model.h):
            hk = hh // group
            s = matmul_nt(q[0, :, hh], k_all[0, :, hk]) * model.scale
            s64 = s.astype(np.float64, copy=True)
            s64[masked] = -np.inf
            row_max = np.max(s64, axis=-1, keepdims=True)
            finite_rows = np.isfinite(row_max)
            ex = np.where(masked, 0.0, np.exp(s64 - np.where(finite_rows, row_max, 0.0)))
            denom = np.sum(ex, axis=-1, keepdims=True)
            pb = np.where(denom > 0.0, ex / np.where(denom > 0.0, denom, 1.0), 0.0).astype(dt)
            concat[0, :, hh] = matmul_nt(
                pb, np.ascontiguousarray(v_all[0, :, hk].T)
            )
        attn = matmul_nt(concat.reshape(-1, model.d),
                         p[f"Wo.{i}"]).reshape(1, N, model.d)
        x2 = x + attn
        x2n = layernorm(x2.reshape(-1, model.d), p[f"ln2_g.{i}"],
                        p[f"ln2_b.{i}"], model.eps)
        if dt == np.float32:
            ffn, _ = matmul_nt_gelu_train(x2n, p[f"W1.{i}"], p[f"b1.{i}"])
        else:
            pre = matmul_nt(x2n, p[f"W1.{i}"]) + p[f"b1.{i}"]
            ffn = gelu_erf(pre)
        x = x2 + (matmul_nt(ffn, p[f"W2.{i}"]) + p[f"b2.{i}"]).reshape(1, N, model.d)

    x3n = layernorm(x.reshape(-1, model.d), p["lnf_g"], p["lnf_b"], model.eps)
    logits = matmul_nt(x3n, p["Wout"]) + p["bout"]
    return logits, tree_k, tree_v


def _commit_tree_branch_kv(model, kv, accepted_nodes, tree_k, tree_v):
    """Commit ONLY the accepted root-to-leaf branch KV into `kv` in place."""
    if not accepted_nodes:
        return
    t_past = kv[0]["pos"]
    rel = [u - 1 for u in accepted_nodes]
    bound = model.window if model.window is not None else (
        model.ctx if model.pos == "rope" else None)
    for i in range(model.n_layers):
        kb = tree_k[i][:, rel]
        vb = tree_v[i][:, rel]
        start = kv[i].get("start", 0)
        if t_past > 0:
            k_old, v_old = model._kv_load(kv[i])
            kb = np.concatenate([k_old, kb], axis=1)
            vb = np.concatenate([v_old, vb], axis=1)
        if bound is not None and kb.shape[1] > bound:
            drop = kb.shape[1] - bound
            kb, vb = kb[:, drop:], vb[:, drop:]
            start += drop
        model._kv_store(kv[i], kb, vb)
        kv[i]["pos"] = t_past + len(rel)
        kv[i]["start"] = start


def _tree_children_map(parents):
    children = [[] for _ in range(len(parents))]
    for i in range(1, len(parents)):
        children[int(parents[i])].append(i)
    return children


def _draft_tree_from_cache(draft, d_kv, logits_d, K, top_b, max_depth,
                           draft_hot_ids=None, temp=1.0, top_k=0):
    """Build a draft tree without mutating `d_kv`, caching per-branch KV copies."""
    branch_kv = {(): _clone_kv(d_kv)}

    def _prepare_logits(lg):
        out = drafter_vocab_shortlist(lg, draft_hot_ids) if draft_hot_ids is not None else lg
        if temp != 1.0 or (top_k is not None and top_k > 0):
            z = np.asarray(out, dtype=np.float64) / float(temp)
            if top_k is not None and top_k > 0 and top_k < z.size:
                order = np.argsort(-z, kind="stable")
                keep = order[: int(top_k)]
                masked = np.full(z.shape, -np.inf, dtype=np.float64)
                masked[keep] = z[keep]
                z = masked
            return z
        return out

    def step_logits_fn(path_ids):
        if len(path_ids) >= max_depth:
            return None
        parent_kv = _clone_kv(branch_kv[path_ids[:-1]])
        lg = draft._forward(np.asarray([[path_ids[-1]]]), kv=parent_kv)[0][-1]
        branch_kv[path_ids] = parent_kv
        return _prepare_logits(lg)

    tree = build_draft_tree(_prepare_logits(logits_d), step_logits_fn, K=K, top_b=top_b)
    return tree, branch_kv


def _verify_tree_sample(tree, all_logits, rng, temp=1.0, top_k=0):
    """Exact tree modified rejection sampling (sequential sibling residual).

    Given a deterministic draft tree whose node ``c`` has proposal mass
    ``q = draft_probs[c]``, at each visited node ``u`` with target distribution
    ``p`` (full vocab):
      - initialize ``p_rem = p.copy()``
      - for each sibling child ``c`` (token ``x``, mass ``q``):
          - ``Z = p_rem.sum()``
          - ``m = min(p_rem[x], q)``
          - accept ``c`` with conditional probability ``m / Z``;
            if accepted, advance ``u = c`` and repeat from ``c``'s children.
          - else update residual ``p_rem[x] = max(0.0, p_rem[x] - q)``
      - if no child is accepted, sample the bonus token from ``p_rem / p_rem.sum()``.

    Marginal output at every node equals ``p`` identically regardless of the
    draft tree shape, proposal distribution, or shortlist mask.
    """
    ids = tree["ids"]
    draft_probs = tree["draft_probs"]
    children = _tree_children_map(tree["parents"])
    accepted_nodes = []
    u = 0
    while True:
        p = _logits_to_probs(all_logits[u], temp=temp, top_k=top_k)
        p_sum = float(p.sum())
        if not np.isfinite(p_sum) or p_sum <= 0.0:
            raise ValueError("cannot sample from zero-sum or non-finite target logits")
        p_rem = p.copy()
        accepted_child = None
        for c in children[u]:
            z = p_rem.sum()
            if z <= 0.0:
                break
            x = int(ids[c])
            q = float(draft_probs[c])
            m = min(float(p_rem[x]), q)
            if m > 0.0 and rng.random() < (m / z):
                accepted_child = c
                break
            p_rem[x] = max(0.0, p_rem[x] - q)
        if accepted_child is not None:
            accepted_nodes.append(accepted_child)
            u = accepted_child
        else:
            rem_sum = float(p_rem.sum())
            if np.isfinite(rem_sum) and rem_sum > 0.0:
                p_res = p_rem / rem_sum
            else:
                p_res = p / p_sum
            bonus_tok = _sample_from_probs(p_res, rng, label="residual target logits")
            return accepted_nodes, bonus_tok


def spec_tree_greedy(target, draft, seed_text, n_tokens, K=8, top_b=2,
                     draft_hot_ids=None):
    """Greedy tree speculative decoding with single-pass ancestor-masked verification.

    Returns ``(tokens, stats)`` where ``stats`` contains ``drafted``,
    ``accepted``, ``passes``, and ``mean_accepted_per_pass``.
    """
    _check_model_pair(target, draft)
    idx = {ch: i for i, ch in enumerate(target.chars)}
    hist = [idx.get(ch, 0) for ch in seed_text[-target.ctx:]] or [0]
    t_kv = _init_kv(target)
    d_kv = _init_kv(draft)
    logits_t = target._forward(np.asarray([hist]), kv=t_kv)[0][-1]
    logits_d = draft._forward(np.asarray([hist]), kv=d_kv)[0][-1]

    out = []
    drafted = 0
    accepted = 0
    passes = 0

    while len(out) < n_tokens:
        room = target.ctx - (len(hist) + len(out))
        if room <= 0:
            break
        remaining = n_tokens - len(out)
        if room == 1 or remaining == 1 or K <= 0 or top_b <= 0:
            tok = _argmax(logits_t)
            out.append(tok)
            passes += 1
            if len(out) < n_tokens and (len(hist) + len(out)) < target.ctx:
                nxt = np.asarray([[tok]])
                logits_t = target._forward(nxt, kv=t_kv)[0][-1]
                logits_d = draft._forward(nxt, kv=d_kv)[0][-1]
            continue

        max_depth = min(room - 1, remaining - 1)
        tree, branch_kv = _draft_tree_from_cache(
            draft, d_kv, logits_d, K=K, top_b=top_b, max_depth=max_depth,
            draft_hot_ids=draft_hot_ids,
        )
        n_draft = len(tree["ids"]) - 1
        children = _tree_children_map(tree["parents"])
        tree_logits, tree_k, tree_v = _tree_forward(target, tree, t_kv)
        all_logits = np.empty((n_draft + 1, target.vocab), dtype=target.dtype)
        all_logits[0] = logits_t
        if n_draft > 0:
            all_logits[1:] = tree_logits

        accepted_nodes = []
        u = 0
        while True:
            pred = _argmax(all_logits[u])
            matched = None
            for c in children[u]:
                if int(tree["ids"][c]) == pred:
                    matched = c
                    break
            if matched is None:
                bonus_tok = pred
                break
            accepted_nodes.append(matched)
            u = matched

        accepted_toks = [int(tree["ids"][node]) for node in accepted_nodes]
        out.extend(accepted_toks)
        out.append(bonus_tok)
        drafted += n_draft
        accepted += len(accepted_nodes)
        passes += 1

        # Commit ONLY the accepted root-to-leaf KV branch; siblings are discarded.
        _commit_tree_branch_kv(target, t_kv, accepted_nodes, tree_k, tree_v)

        accepted_path = tuple(accepted_toks)
        if len(out) < n_tokens and (len(hist) + len(out)) < target.ctx:
            nxt = np.asarray([[bonus_tok]])
            logits_t = target._forward(nxt, kv=t_kv)[0][-1]
            if accepted_path in branch_kv:
                d_kv = _clone_kv(branch_kv[accepted_path])
                logits_d = draft._forward(nxt, kv=d_kv)[0][-1]
            else:
                logits_d = draft._forward(
                    np.asarray([accepted_toks + [bonus_tok]]), kv=d_kv
                )[0][-1]

    stats = {
        "drafted": drafted,
        "accepted": accepted,
        "passes": passes,
        "mean_accepted_per_pass": (accepted / passes) if passes > 0 else 0.0,
    }
    return out[:n_tokens], stats


def spec_tree_sample(target, draft, seed_text, n_tokens, K=8, top_b=2,
                     temp=1.0, top_k=0, draft_hot_ids=None, seed=0):
    """Exact tree speculative sampling (Leviathan 2022 / Chen 2023 residual).

    Target verification always runs on the full vocabulary with temperature
    ``temp`` (> 0) and optional ``top_k``. Returns ``(tokens, stats)``.
    """
    _check_model_pair(target, draft)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError("temp must be finite and > 0")
    rng = np.random.default_rng(seed)
    idx = {ch: i for i, ch in enumerate(target.chars)}
    hist = [idx.get(ch, 0) for ch in seed_text[-target.ctx:]] or [0]
    t_kv = _init_kv(target)
    d_kv = _init_kv(draft)
    logits_t = target._forward(np.asarray([hist]), kv=t_kv)[0][-1]
    logits_d = draft._forward(np.asarray([hist]), kv=d_kv)[0][-1]

    out = []
    drafted = 0
    accepted = 0
    passes = 0

    while len(out) < n_tokens:
        room = target.ctx - (len(hist) + len(out))
        if room <= 0:
            break
        remaining = n_tokens - len(out)
        if room == 1 or remaining == 1 or K <= 0 or top_b <= 0:
            p = _logits_to_probs(logits_t, temp=temp, top_k=top_k)
            tok = _sample_from_probs(p, rng, label="target logits")
            out.append(tok)
            passes += 1
            if len(out) < n_tokens and (len(hist) + len(out)) < target.ctx:
                nxt = np.asarray([[tok]])
                logits_t = target._forward(nxt, kv=t_kv)[0][-1]
                logits_d = draft._forward(nxt, kv=d_kv)[0][-1]
            continue

        max_depth = min(room - 1, remaining - 1)
        tree, branch_kv = _draft_tree_from_cache(
            draft, d_kv, logits_d, K=K, top_b=top_b, max_depth=max_depth,
            draft_hot_ids=draft_hot_ids, temp=temp, top_k=top_k,
        )
        n_draft = len(tree["ids"]) - 1
        tree_logits, tree_k, tree_v = _tree_forward(target, tree, t_kv)
        all_logits = np.empty((n_draft + 1, target.vocab), dtype=target.dtype)
        all_logits[0] = logits_t
        if n_draft > 0:
            all_logits[1:] = tree_logits

        accepted_nodes, bonus_tok = _verify_tree_sample(
            tree, all_logits, rng, temp=temp, top_k=top_k
        )
        accepted_toks = [int(tree["ids"][node]) for node in accepted_nodes]
        out.extend(accepted_toks)
        out.append(bonus_tok)
        drafted += n_draft
        accepted += len(accepted_nodes)
        passes += 1

        _commit_tree_branch_kv(target, t_kv, accepted_nodes, tree_k, tree_v)

        accepted_path = tuple(accepted_toks)
        if len(out) < n_tokens and (len(hist) + len(out)) < target.ctx:
            nxt = np.asarray([[bonus_tok]])
            logits_t = target._forward(nxt, kv=t_kv)[0][-1]
            if accepted_path in branch_kv:
                d_kv = _clone_kv(branch_kv[accepted_path])
                logits_d = draft._forward(nxt, kv=d_kv)[0][-1]
            else:
                logits_d = draft._forward(
                    np.asarray([accepted_toks + [bonus_tok]]), kv=d_kv
                )[0][-1]

    stats = {
        "drafted": drafted,
        "accepted": accepted,
        "passes": passes,
        "mean_accepted_per_pass": (accepted / passes) if passes > 0 else 0.0,
    }
    return out[:n_tokens], stats

