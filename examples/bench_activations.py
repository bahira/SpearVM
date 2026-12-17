"""Activation bench: the algebraic (rational-sqrt) family vs the shipped C
kernels, with a measured wall-clock resolution floor (superspear 6.2: rows
within 2.5x of the floor or under 3 sigma of noise are unresolvable) and the
fast-slot admission gate (validated, strictly less accurate, strictly
cheaper). Run on CI for stable timings.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import spur_math as sm  # noqa: E402
from spur_math import activations as act  # noqa: E402

N = 65536
rng = np.random.default_rng(0)
x = rng.standard_normal(N) * 2.0
erf = np.vectorize(__import__("math").erf)
true_gelu = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
true_silu = x / (1.0 + np.exp(-x))


def time_fn(fn, reps=9):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return float(np.median(ts)), float(np.std(ts))


floor_med, _ = time_fn(sm._dll.spur_cpu_ok)      # empty C call through ctypes
print(f"N={N}, call floor (empty C call): {floor_med * 1e6:.2f} us "
      f"= {floor_med / N * 1e9:.3f} ns/elem")
rows = [
    ("gelu_erf (C, champion)", lambda: sm.gelu_erf(x), true_gelu, "gelu_exact_erf"),
    ("gelu_quintic (C)", lambda: sm.gelu_quintic(x), true_gelu, None),
    ("gelu_rational (np)", lambda: act.gelu(x), true_gelu, "gelu_rational"),
    ("silu_rational (np)", lambda: act.silu(x), true_silu, "silu_rational"),
]
print(f"{'kernel':26s} {'median us':>10s} {'ns/elem':>8s} {'Linf':>10s} "
      f"{'ALU':>5s} {'fast-slot':>9s}")
champ, champ_sd = None, 0.0
for name, fn, ref, alu in rows:
    med, sd = time_fn(fn)
    err = float(np.abs(fn() - ref).max())
    entry = {"err": err, "cost": med}
    if champ is None:
        gate = "champion"
        champ, champ_sd = entry, sd
    else:
        gate = "ADMIT" if act.fast_slot_admissible(champ, entry) else "reject"
    note = ""
    if med < 2.5 * floor_med:
        note = " unresolvable (floor)"
    elif gate != "champion" and abs(med - champ["cost"]) < 3 * np.hypot(sd, champ_sd):
        note = " unresolvable (noise < 3 sigma)"
    print(f"{name:26s} {med * 1e6:10.1f} {med / N * 1e9:8.3f} {err:10.2e} "
          f"{str(act.ALU_COST.get(alu, '-')):>5s} {gate:>9s}{note}")

print("ALU cost model (units/elem): "
      + ", ".join(f"{k}={v}" for k, v in act.ALU_COST.items()))
