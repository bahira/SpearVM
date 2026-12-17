"""Quality gates for weight quantization.

A weight-swap perplexity gate and a weight-error diagnostic: quantize the
weights, dequantize them back, run the model, and compare perplexity against
the original. The lesson from xeno-llamacpp is that weight cosine stays above
0.999 while PPL can blow up 15x - only the end-to-end gate shows it, so the
diagnostics are reported next to the ratio, never instead of it.

    gate = ppl_gate(model, tokens, ctx, qdq)
    gate["ratio"], gate["cosine"], gate["killed"], gate["deciles"]
"""
import copy

import numpy as np


def _log_softmax(logits):
    """Stable log-softmax in float64 (the model's logits may be float32)."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def perplexity(model, data, ctx, batch=8):
    """exp(mean cross-entropy) over non-overlapping ctx-token windows.

    data is 1-D int token ids; window i is data[i*ctx:(i+1)*ctx] predicting
    data[i*ctx+1:(i+1)*ctx+1], so every token but the first is scored once.
    The trailing partial window is dropped. Math runs in float64.
    """
    data = np.asarray(data, dtype=np.int64).ravel()
    assert ctx <= model.ctx, "ctx exceeds the model's context"
    n = (len(data) - 1) // ctx
    assert n > 0, "need at least ctx+1 tokens"
    total, count = 0.0, 0
    for start in range(0, n, batch):
        b = min(batch, n - start)
        idx = np.stack([data[(start + j) * ctx:(start + j + 1) * ctx]
                        for j in range(b)])
        tgt = np.stack([data[(start + j) * ctx + 1:(start + j + 1) * ctx + 1]
                        for j in range(b)])
        logp = _log_softmax(model.predict_logits(idx))          # (b, ctx, V)
        total -= float(np.take_along_axis(logp, tgt[..., None], -1).sum())
        count += tgt.size
    return float(np.exp(total / count))


def swap_weights(model, qdq):
    """Return a copy of the model whose params are qdq(p) for every parameter.

    qdq maps an ndarray to an ndarray of the same shape; the result is cast
    back to each parameter's dtype (the model keeps running in its own dtype,
    like a dequantized weight stored as f32). The original is untouched.
    """
    out = copy.deepcopy(model)
    out.params = {k: np.asarray(qdq(v), dtype=v.dtype).reshape(v.shape)
                  for k, v in out.params.items()}
    out._absorbed = None
    return out


def weight_report(model, qdq):
    """Weight-space diagnostic of a quantizer.

    Returns a dict with:
      deciles   - mean relative error per magnitude decile (10 bins over the
                  nonzero weights, smallest magnitude first)
      killed    - fraction of ALL weights that were nonzero and are zero now
      max_rel   - largest relative error over the nonzero weights
      cosine    - cosine similarity between the original and quantized weights
    """
    orig = np.concatenate([p.ravel() for p in model.params.values()]).astype(np.float64)
    dq = np.concatenate([np.asarray(qdq(p)).ravel()
                        for p in model.params.values()]).astype(np.float64)
    assert orig.shape == dq.shape, "qdq changed the parameter layout"
    mag = np.abs(orig)
    nz = orig != 0
    rel = np.zeros_like(orig)
    rel[nz] = np.abs(dq[nz] - orig[nz]) / mag[nz]

    m, r = mag[nz], rel[nz]
    # equal-count magnitude deciles: a rank split keeps every bin non-empty
    deciles = [float(r[b].mean())
               for b in np.array_split(np.argsort(m, kind="stable"), 10)]

    dot = float(orig @ dq)
    den = float(np.linalg.norm(orig) * np.linalg.norm(dq))
    return {
        "deciles": deciles,
        "killed": float(np.mean((orig != 0) & (dq == 0))),
        "max_rel": float(rel[nz].max()) if nz.any() else 0.0,
        "cosine": dot / den if den else 0.0,
    }


def ppl_gate(model, data, ctx, qdq, batch=8):
    """End-to-end gate: base vs swapped-weight perplexity plus the diagnostic.

    Returns dict(ppl_base, ppl_q, ratio, cosine, killed, deciles). ratio is
    ppl_q / ppl_base; a >1 ratio is quality lost. cosine alone does not bound
    it - read them together.
    """
    base = perplexity(model, data, ctx, batch)
    q = perplexity(swap_weights(model, qdq), data, ctx, batch)
    rep = weight_report(model, qdq)
    return {"ppl_base": base, "ppl_q": q, "ratio": q / base,
            "cosine": rep["cosine"], "killed": rep["killed"],
            "deciles": rep["deciles"]}
