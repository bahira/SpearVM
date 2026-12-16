"""Bench A/B des chemins f32 du training - tourne sur master ET sur une branche.

Sortie stable et diffable : chaque ligne est une metrique min-of-N.
Aucune dependance hors numpy. Utilisation : PYTHONPATH=. python examples/bench_audit.py
"""
import time

import numpy as np

import spur_math as sm
from spur_math.nn import Adam, SpearMLP, train_step


def best(fn, n=50, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def row(name, dt, n_elts=None):
    if n_elts:
        print("%-32s %9.1f us  (%6.2f ns/elt)" % (name, dt * 1e6, dt / n_elts * 1e9))
    else:
        print("%-32s %9.2f ms" % (name, dt * 1e3))


rng = np.random.default_rng(0)

net = SpearMLP([64, 128, 10], seed=0)
opt = Adam(net, lr=3e-3)
X = rng.standard_normal((64, 64)).astype(np.float32)
y = rng.integers(0, 10, 64)
X2 = rng.standard_normal((256, 64)).astype(np.float32)
y2 = rng.integers(0, 10, 256)

_, acts, _ = net._forward(X)
print("dtype activations MLP f32 :", [a.dtype.name for a in acts])
row("train_step [64,128,10] b=64", best(lambda: train_step(net, opt, X, y)))
row("train_step [64,128,10] b=256", best(lambda: train_step(net, opt, X2, y2)))

x32 = rng.standard_normal(64 * 128).astype(np.float32)
dy32 = rng.standard_normal(64 * 128).astype(np.float32)
x64, dy64 = x32.astype(np.float64), dy32.astype(np.float64)
row("gelu_backward f32 n=8192", best(lambda: sm.gelu_backward(dy32, x32), 200), 8192)
row("gelu_backward f64 n=8192", best(lambda: sm.gelu_backward(dy64, x64), 200), 8192)
for n in (256, 1024, 4096, 16384, 65536):
    xx = rng.standard_normal(n).astype(np.float32)
    yy = rng.standard_normal(n).astype(np.float32)
    row("gelu_backward f32 n=%d" % n, best(lambda: sm.gelu_backward(yy, xx), 200), n)

for n in (1024, 4096, 8192, 16384, 65536):
    xx = rng.standard_normal(n).astype(np.float32)
    row("gelu_erf n=%d" % n, best(lambda: sm.gelu_erf(xx), 200), n)

W = rng.standard_normal((128, 64)).astype(np.float32)
A = rng.standard_normal((64, 64)).astype(np.float32)
row("matmul_nt f32 64x64x128", best(lambda: sm.matmul_nt(A, W), 200))
row("matmul_nt f64 64x64x128", best(lambda: sm.matmul_nt(A.astype(np.float64), W.astype(np.float64)), 200))
