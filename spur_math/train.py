"""Training recipe helpers: warmup + cosine schedule, gradient clipping,
gradient accumulation.

    opt = Adam(model, lr=3e-3)
    for step in range(1, total + 1):
        opt.lr = lr_at(step, 3e-3, warmup=10, total=total)
        loss = train_step_accum(model, opt, idx, targets, accum=4, max_norm=1.0)
"""
import math

import numpy as np


def lr_at(step, base_lr, warmup, total, min_ratio=0.0):
    """1-based step -> learning rate: linear warmup to base_lr over `warmup`
    steps, then cosine decay to min_ratio*base_lr at `total` steps."""
    if warmup > 0 and step <= warmup:
        return base_lr * step / warmup
    if total <= warmup:
        return base_lr
    t = min(max(step - warmup, 0), total - warmup) / (total - warmup)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))


def grad_norm(grads):
    """Global L2 norm over a dict of gradient arrays."""
    return float(np.sqrt(sum(float(np.sum(np.asarray(g, dtype=np.float64) ** 2))
                             for g in grads.values())))


def clip_grads(grads, max_norm):
    """Clip in place by global norm; returns the pre-clip norm."""
    n = grad_norm(grads)
    if max_norm is not None and n > max_norm:
        s = max_norm / (n + 1e-12)
        for g in grads.values():
            g *= s
    return n


def train_step_accum(model, opt, idx, targets, accum=1, max_norm=None):
    """One optimizer step from `accum` micro-batches along the batch axis.
    Micro-batch losses are size-weighted and gradients averaged, so the step
    equals one big batch of the same data."""
    idx = np.asarray(idx)
    targets = np.asarray(targets)
    B = idx.shape[0]
    accum = max(1, min(int(accum), B))
    bounds = np.linspace(0, B, accum + 1).astype(int)
    loss, total = 0.0, None
    for a, b in zip(bounds[:-1], bounds[1:]):
        l, g = model.loss_and_grads(idx[a:b], targets[a:b])
        w = (b - a) / B
        loss += l * w
        if total is None:
            total = {k: v * w for k, v in g.items()}
        else:
            for k in total:
                total[k] += g[k] * w
    if max_norm is not None:
        clip_grads(total, max_norm)
    opt.step(total)
    return loss
