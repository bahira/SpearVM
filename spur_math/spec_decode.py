"""Greedy speculative decoding: a small draft proposes K tokens, the target
verifies them all in ONE forward pass (that is what the KV cache buys).

Exactness: with greedy acceptance the output is *identical* to plain greedy
decoding on the target - the draft only saves target forwards, it never
changes the result. Asserted in tests/test_spec_decode.py.

Prototype scope: the sequence must fit in the models' ctx (no sliding-window
speculation); decoding stops at the window edge.
"""
import numpy as np


def _argmax(logits):
    return int(np.argmax(logits))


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

    stats: drafted / accepted counts (acceptance rate = accepted / drafted).
    """
    idx = {ch: i for i, ch in enumerate(target.chars)}
    hist = [idx.get(ch, 0) for ch in seed_text[-target.ctx:]] or [0]
    t_kv = {"pos": 0, "k": None, "v": None}
    d_kv = {"pos": 0, "k": None, "v": None}
    logits_t = target._forward(np.asarray([hist]), kv=t_kv)[0][-1]
    logits_d = draft._forward(np.asarray([hist]), kv=d_kv)[0][-1]
    out, drafted, accepted = [], 0, 0
    while len(out) < n_tokens:
        room = target.ctx - (len(hist) + len(out))
        if room <= 1:
            break
        round_start = t_kv["pos"]               # == len(hist) + len(out)
        k = min(K, room - 1)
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
        for kv in (t_kv, d_kv):
            drop = kv["pos"] - (round_start + m)
            if drop:
                kv["k"] = kv["k"][:, :kv["pos"] - drop]
                kv["v"] = kv["v"][:, :kv["pos"] - drop]
                kv["pos"] -= drop
        nxt = np.asarray([[pred[m]]])
        logits_t = target._forward(nxt, kv=t_kv)[0][-1]
        logits_d = draft._forward(nxt, kv=d_kv)[0][-1]
    return out[:n_tokens], {"drafted": drafted, "accepted": accepted}
