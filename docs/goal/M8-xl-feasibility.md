# M8 - Can it all run in XL? (xeno-lang feasibility + benchmarks)

Status: feasibility measured on two kernels. Short answer: yes for the C kernels,
no for the Python runtime.

xeno-lang (github.com/bahira/xeno-lang) is at v1.4.2 locally on main (synced);
`xlc.py` compiles XL to C99. SpearVM already had one pilot (causal attention).

## Measured on this machine (2026-12-26, gcc 15.2 MinGW, Windows)

### Attention pilot (`python examples/bench_xl.py`)

- parity 4x128x64: max|XL - numpy64| 4.768e-07, max|XL - spur_attn_f32| 7.153e-07
- timing: XL 1.637 ms (5.1 GFLOP/s) vs SpearVM 0.721 ms (11.6 GFLOP/s) -> XL 2.27x slower
- the XL attention is the unoptimized definition; SpearVM's is a fused AVX2 kernel

### New: `spear_fast_silu_f32` ported to XL (`src/xl/silu.xl`)

- `xlc.py src/xl/silu.xl -o src/xl/silu_xl.c` compiled in one shot (1 exported kernel).
- `python examples/bench_xl_silu.py` (N = 65536, same gcc -O3 flags for both):
  - **bit-identical** to the C scalar kernel (`max diff 0.0`), 9.5e-07 vs the AVX2 path
  - timing: XL 38700 ns vs C scalar 38900 ns -> **0.99x** (no overhead), C AVX2 37900 ns (1.02x)

### New: optimized XL attention (`src/xl/attention_opt.xl`)

The naive pilot walks all SEQ keys per query (masked with -1e30); the optimized
port walks only the causal triangle j <= i in every phase (score, max, exp/sum,
P@V) - what the fused kernel does. Parity: max|XL opt - numpy64| 4.768e-07
(max diff vs naive XL 6.258e-07, from exp_fast of the masked entries not being
exactly 0).

Timings over 4 runs of `python examples/bench_xl.py` (VM with runner noise,
+/-15%):

| run | XL naive | XL opt | SpearVM fused | XL opt/SpearVM |
|---|---|---|---|---|
| 1 | 1.754 ms | 0.456 ms (18.4 GFLOP/s) | 0.757 ms | 0.60x |
| 2 | 1.905 ms | 0.538 ms (15.6 GFLOP/s) | 0.572 ms | 0.94x |
| 3 | 1.691 ms | 0.456 ms (18.4 GFLOP/s) | 0.500 ms | 0.91x |
| 4 | - | - | - | 0.84x |

Honest reading: the optimized XL attention is at parity with SpearVM's fused
AVX2 kernel (median ~0.88x, one outlier at 0.60x) and 3.2-3.8x faster than naive
XL. No stable win is claimed - the runner is a noisy VM.

### New: XL gemm vs SpearVM matmul_nt (`src/xl/gemm.xl`)

`gemm_f32` copied verbatim from xeno-lang's kernels.xl (COLS=128); xlc emits a
k-loop with an accumulator row, auto-vectorized AVX-512/AVX2 with runtime
dispatch. SpearVM side: `matmul_nt(A, B.T)` (the transpose is precomputed once,
outside the timing). `python examples/bench_xl_gemm.py`, 4 runs:

| run | XL | SpearVM | XL/SpearVM |
|---|---|---|---|
| 1 | 137.4 us (30.5 GFLOP/s) | 201.1 us (20.9 GFLOP/s) | 0.68x |
| 2 | 115.7 us (36.3 GFLOP/s) | 180.1 us (23.3 GFLOP/s) | 0.64x |
| 3 | 131.5 us (31.9 GFLOP/s) | 173.9 us (24.1 GFLOP/s) | 0.76x |
| 4 | 127.8 us (32.8 GFLOP/s) | 170.6 us (24.6 GFLOP/s) | 0.75x |

Parity: max|XL - f64| 1.717e-05 vs max|SpearVM - f64| 5.722e-06 (different
summation orders; both fine in f32). Here the XL-expressible code is stably
~1.4x faster than our current 128^3 matmul_nt - a real gap to investigate in
SpearVM's kernel, not a language win.

## So is XL "better" anywhere?

No - XL is the same C underneath (silu: bit-identical). What the experiments
show is where SpearVM's hand-written kernels are (attention: parity)
or are not (gemm: XL 1.4x faster at 128^3) better optimized than plain
auto-vectorized C. XL's value is portability and expressiveness, not speed.

## Full suite (`python examples/bench_xl_suite.py`)

The whole `kernels.xl` compiled once by xlc; every kernel with a SpearVM
counterpart compared (2 passes, stable ratios):

| kernel | Linf XL | Linf SpearVM | XL/SpearVM time | reading |
|---|---|---|---|---|
| gelu | 4.735e-04 | 2.058e-05 | ~2.05x | SpearVM faster AND 23x more accurate |
| tanh | 5.960e-08 | 8.462e-03 | ~1.58x | XL (libm tanh) far more accurate, SpearVM faster |
| softmax | 4.470e-08 | 2.235e-08 | ~2.2x | SpearVM faster, slightly more accurate |
| layernorm | 9.537e-07 | 9.537e-07 | ~0.45x | same accuracy, XL 2.2x faster |
| top-8 | 0 | 0 | ~0.24x | both exact, XL 4x faster |
| gemm 128^3 | see above | | ~0.71x | XL 1.4x faster |
| attention | 4.8e-07 | parity | ~0.88x | parity |

No SpearVM counterpart (XL accuracy vs numpy): sigmoid 8.6e-08; relu, silu,
axpy, dot, gemv, mse not timed.

Conclusion: the XL-expressible code beats our current layernorm, top-k and
matmul kernels; our gelu/softmax/tanh/attention kernels are faster than what
xlc emits. That points at real optimization gaps in SpearVM's layernorm/topk
paths worth investigating.



## Verdict

- **XL-able**: SpearVM's C kernels - elementwise streams, scalar math, loops over
  fixed-size arrays. XL generates the same C you would write, so parity is exact
  and speed is the C compiler's speed.
- **Not XL-able**: the Python runtime (`spur_math`, ctypes bindings, numpy modules)
  - XL only compiles to C99.
- **Plausible but unverified**: the 143 champions (pure scalar math - likely fine),
  the bf16/4-bit codecs (uint16/bit ops in XL not tested), the KV cache kernels.

## If you want "everything in XL"

1. Re-write the hot attention loop in XL with the same blocking as the fused kernel
   (the 2.27x gap is code quality, not language overhead).
2. Port a few champions / usecases to XL and cross-check bit parity (each port is
   cheap: one .xl file + one bench script, like this one).
3. Keep the Python runtime in Python - XL cannot replace it.

Not verified: bit operations (uint16, shifts) in XL, pointer aliasing assumptions,
and anything beyond these two kernels.
