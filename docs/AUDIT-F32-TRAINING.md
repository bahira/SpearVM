# f32 training audit: f64 leak, scalar backward, OpenMP threshold

Date: 2026-12-16. Branch: `audit/f32-training`. Author: automated audit (agent)
on a Windows x86-64 workstation (i7-7660U, AVX2 without AVX-512).

## Method

1. Read the kernels (`src/spur_kernels.c`, `spur_math/`), the tests and the CI.
2. Fuzz the kernels against numpy on arbitrary shapes (SIMD tails):
   `tests/test_fuzz_shapes.py` (matmul f32/f64, fused GEMM+GELU, pre-packed
   weights, `gelu_backward` against finite differences).
3. A/B measurements before/after on the same machine, plus a reproducible
   bench (`examples/bench_audit.py`) run by CI on `master` and on the branch,
   same runner, same job (`bench-ab` in `.github/workflows/audit.yml`).

## Finding 1: the "f32" MLP was computing in f64

`SpearMLP(dtype=float32)` documents "everything in float32", but `gelu_erf`
is an f64 kernel: after the first hidden layer every activation and
pre-activation switched to float64, doubling memory and halving the SIMD
width of every following GEMM.

Evidence (before): `activation dtypes = [float32, float64]`, logits float64.
Fix: one line in `spur_math/nn.py` (`gelu_erf(T).astype(self.dtype)`).
Evidence (after): `activation dtypes = [float32, float32]`, printed by the
bench and covered by the existing tests (`test_nn_mlp.py`; the f64 gradcheck
is unchanged because the cast is a no-op there).

## Finding 2: `gelu_backward` was scalar

Both variants called `gelu_erf_grad_d` element by element (scalar branches and
division), and the f32 variant converted every element to double. This is the
hot kernel of the training backward pass.

Fix: vectorized AVX2 loops (vector Horner and Horner derivative, clamp
|u|<=3.5, saturation identical to the scalar version), scalar tail kept. The
f32 variant now computes in native float.

Verification: relative error against finite differences of `gelu_erf`
= 4.4e-10 (f64) and 1.7e-7 (f32); permanent test
`test_gelu_backward_matches_finite_differences` in the fuzz file.

## Finding 3: OpenMP fork/join on arrays that are too small

Measured on f32 `gelu_backward` (local bench, loaded machine): ~176 us at
n=256 and ~230 us at n=1024, while the steady-state rate is 4.75 ns/elt at
n=65536. The fixed cost of the parallel region dominates up to n~16k.

Fix: `if(n>SPUR_OMP_MIN)` clause (`SPUR_OMP_MIN = 16384`) on the three measured
hot kernels (`spur_batch_gelu_backward`, `_f32`, `spur_batch_gelu_erf`). Below
the threshold the same code runs sequentially.

## Finding 4: the AVX-512 tests killed the process instead of skipping

`test_matmul_f32_tail.py` forces `SPUR_FORCE_AVX512` in a child process without
checking that the CPU supports AVX-512: SIGILL on any hardware without it
(GitHub runners included - the repository CI avoids them by running only a
subset of the tests; my full-suite `suite` job exposed them).

Fix: C export `spur_cpu_has_avx512()` (hardware capability, independent of the
environment override), Python binding `_cpu_has_avx512`, and
`pytest.mark.skipif` on the two tests. On AVX-512 hardware they still run;
elsewhere they are reported as skipped, not as a crash.

## Measurements

CI (`bench-ab`, same shared ubuntu runner, same job, min-of-N):

| Measurement | master | branch |
|---|---|---|
| MLP f32 activation dtypes | [f32, f64] | [f32, f32] |
| `train_step` [64,128,10] b=64 | 0.31 ms | 0.27 ms |
| `train_step` [64,128,10] b=256 | 1.01 ms | 0.99 ms |
| `gelu_backward` f32 n=8192 | 37.2 us | 20.4 us |
| `gelu_backward` f64 n=8192 | 37.0 us | 21.8 us |
| `gelu_backward` f32 n=256 | 12.6 us | 7.8 us |
| `gelu_backward` f32 n=16384 | 61.9 us | 21.4 us |
| `gelu_backward` f32 n=65536 | 210.4 us | 43.7 us |
| `gelu_erf` n=8192 | 21.4 us | 16.0 us |
| `gelu_erf` n=65536 | 102.3 us | 102.4 us |

Honest reading: the `train_step` gain on this small MLP is modest (13% at
b=64, 2% at b=256) because the step is dominated by the GEMMs and Python
overhead; the f32 fix matters most at larger widths/batches (f64 means half
the SIMD width and double bandwidth). The vectorized backward gains 38-52%
at every n, and ~79% at n=65536. At n=65536 `gelu_erf` gains nothing (both
sides already in the parallel regime): the threshold only removes the
overhead below 16k.

## Residual risks

- The AVX-512 tests are skipped on this machine and on current CI runners
  (CPUs without AVX-512); they only run on compatible hardware.
- The f32 backward variant differs from the old one (which computed in
  double) by ~2e-7 relative: negligible for training, covered by the tests.
- GitHub runners are shared: the A/B numbers hold as a relative comparison
  master/branch measured in the same job, not as absolutes.
- `SPUR_OMP_MIN` is a single constant: if a kernel's per-element cost
  changes, re-measure with `examples/bench_audit.py`.
- Related defect observed out of scope: on Windows, `python build_package.py`
  does not copy the MinGW runtimes (libgomp, libgcc, libwinpthread) next to
  the DLL, while the CI does it by hand; on a machine without the MinGW bin
  directory visible to the loader, the import fails. Suggested fix: copy them
  in `compile_native()`.
