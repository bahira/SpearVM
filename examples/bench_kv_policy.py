"""Simulation bench: adaptive draft length (spur_math.kv_policy) vs fixed K.

This is NOT a real-model measurement and makes no wall-clock claim. It
simulates a draft-acceptance process: each round the draft proposes K tokens
and ONE target pass verifies the chain, emitting the accepted tokens plus one
bonus token. The token at depth d is accepted with probability
``p_t * decay**d`` (deeper draft tokens are harder to accept).

``p_t`` follows a slow sinusoidal quality phase plus AR(1) noise, clipped to
[0.05, 0.98]. The policy sees only ``accept_ema`` (EMA of accepted/drafted)
and an entropy proxy ``0.05 + 2*(1-p_t) + noise`` in nats; it never sees p_t.

Reported per policy (pooled over seeds):
  acceptance = accepted / drafted            fraction of draft work that was useful
  tok/pass   = (accepted + passes) / passes   tokens emitted per target pass

Both assume a target pass over K+1 candidates costs about the same as one
over a single token (reasonable for memory-bound decoding, false for
compute-bound). Raw numbers only - see docs/goal/M4-kv-draft-policy.md.

Run: python examples/bench_kv_policy.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.kv_policy import draft_next_k  # noqa: E402

ROUNDS = 2000
WARMUP = 50
MAX_K = 16
DECAY = 0.85
EMA_ALPHA = 0.2
SEEDS = range(8)


def trace(seed):
    """Per-round draft quality p_t and the shared accept uniforms u[t, d]."""
    rng = np.random.default_rng(seed)
    p = np.empty(ROUNDS)
    x = 0.7
    for t in range(ROUNDS):
        phase = 0.70 + 0.22 * np.sin(2 * np.pi * t / 400.0 + 1.3)
        x += 0.15 * (phase - x) + rng.normal(0.0, 0.03)
        x = min(max(x, 0.05), 0.98)
        p[t] = x
    entropy = np.clip(0.05 + 2.0 * (1.0 - p) + rng.normal(0.0, 0.05, ROUNDS),
                      0.02, None)
    u = rng.random((ROUNDS, MAX_K))
    return p, entropy, u


def run(p, entropy, u, choose_k):
    """Replay the trace under one draft-length policy; returns pooled counts."""
    accept_ema = 0.6
    drafted = accepted = passes = 0
    for t in range(ROUNDS):
        k = choose_k(accept_ema, entropy[t])
        m = 0
        while m < k and u[t, m] < p[t] * DECAY ** m:
            m += 1
        accept_ema = (1 - EMA_ALPHA) * accept_ema + EMA_ALPHA * (m / k)
        if t >= WARMUP:
            drafted += k
            accepted += m
            passes += 1
    return drafted, accepted, passes


def summarize(drafted, accepted, passes):
    return accepted / drafted, (accepted + passes) / passes


def adaptive_k(accept_ema, entropy):
    # The C policy returns a float in [1, 16]; a draft length truncates it.
    return int(min(max(draft_next_k(accept_ema, entropy), 1.0), MAX_K))


def main():
    traces = [trace(s) for s in SEEDS]
    policies = [("adaptive (port of C policy)", adaptive_k)]
    policies += [(f"fixed K={k}", (lambda k: lambda a, e: k)(k))
                 for k in (1, 2, 4, 8, 16)]

    print(f"simulated draft-acceptance process (NOT a real model): "
          f"{len(list(SEEDS))} seeds x {ROUNDS} rounds, decay={DECAY}, "
          f"warmup={WARMUP}")
    print(f"{'policy':>28}  {'acceptance':>10}  {'tok/pass':>8}  {'drafted':>7}")
    results = {}
    for name, choose_k in policies:
        tot = np.zeros(3, dtype=np.int64)
        for p, entropy, u in traces:
            tot += run(p, entropy, u, choose_k)
        acc, tpp = summarize(*tot)
        results[name] = (acc, tpp)
        print(f"{name:>28}  {acc:>10.4f}  {tpp:>8.3f}  {tot[0]:>7d}")

    k_sweep = {k: results[f"fixed K={k}"][1] for k in (1, 2, 4, 8, 16)}
    best_k = max(k_sweep, key=k_sweep.get)
    a4, t4 = results["fixed K=4"]
    aa, ta = results["adaptive (port of C policy)"]
    print(f"\nfixed K=4 -> adaptive: acceptance {a4:.4f} -> {aa:.4f}, "
          f"tok/pass {t4:.3f} -> {ta:.3f}")
    print(f"best fixed K in the sweep: K={best_k} (tok/pass {k_sweep[best_k]:.3f})")
    print("simulation only - no real-model speedup is claimed")


if __name__ == "__main__":
    main()
