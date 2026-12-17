"""Certified tier pruning bench (xeno cert_tiers): BF16 weights truncated to
k of the 7 mantissa bits, exact worst-case score error, certified fraction
of top-1 decisions and disagreement with the dense argmax (must be 0)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spur_math.certified import (bf16_truncate, certified_argmax,  # noqa: E402
                                 trunc_error_bound)

rng = np.random.default_rng(0)
CLASSES, DIM, SAMPLES = 10, 64, 2000
W = bf16_truncate(rng.standard_normal((CLASSES, DIM)).astype(np.float32), 7)
dense = W.astype(np.float64)
xs = rng.standard_normal((SAMPLES, DIM))
ref = (dense @ xs.T).argmax(0)
print(f"{CLASSES} classes x {DIM} dims, {SAMPLES} samples, BF16 weights")
print(f"{'k':>2} {'certified':>10} {'disagree':>9}")
for k in range(8):
    Wk = bf16_truncate(W, k).astype(np.float64)
    scores = Wk @ xs.T                               # (classes, samples)
    errs = trunc_error_bound(W, k) @ np.abs(xs.T)    # (classes, samples)
    cert = bad = 0
    for s in range(SAMPLES):
        a, ok = certified_argmax(scores[:, s], errs[:, s])
        if ok:
            cert += 1
            bad += int(a != ref[s])
    print(f"{k:2d} {cert / SAMPLES:9.1%} {bad:9d}")
    assert bad == 0, "a certified decision disagreed with the dense argmax"
