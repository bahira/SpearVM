# M9 - Why XL wins some kernels and SpearVM others (best of both)

Status: analyzed, one fix applied (OpenMP threshold), one idea documented.

## Measured split (docs/goal/M8-xl-feasibility.md)

XL faster: layernorm (0.45x), top-8 (0.24x), gemm 128^3 (0.71x).
SpearVM faster: gelu (2.05x, and 23x more accurate), softmax (2.2x), tanh (1.58x).
Parity: attention (0.88x), silu (0.99x, bit-identical).

## Why - three causes, in order of importance

### 1. OpenMP threshold (explains layernorm, gemm, part of gelu/softmax/tanh)

SpearVM kernels use `#pragma omp parallel for if(n > SPUR_OMP_MIN)` with
SPUR_OMP_MIN = 16384. On this 2-core shared VM, thread wake-up costs more than
it saves below a few hundred thousand elements. Measured (median of 20):

| workload | OMP on (default) | OMP_NUM_THREADS=1 |
|---|---|---|
| layernorm 256x128 (32k) | 84 us | **32.5 us** |
| softmax 256x128 (32k) | 126.7 us | **100.5 us** |
| matmul_nt 128^3 | 204.6 us | **113.1 us** |
| layernorm 1024x128 (131k) | **270 us** | 408.9 us |
| matmul_nt 512^3 | **3551 us** | 5103 us |

Fix applied: SPUR_OMP_MIN 16384 -> 262144 (src/spur_kernels.dll rebuilt).
Provisional: the VM noise is +/-2-3x at small sizes, so the exact threshold
needs a quiet machine to certify; the direction (small = serial) is consistent
across every kernel measured.

### 2. Data structure constant factors (explains top-8, 0.24x)

XL's top_k is a fixed 8-slot insertion over a const shape; SpearVM's
spur_topk_f32 mallocs a heap per call and does binary-heap sift operations.
For tiny k the heap's constant factor dominates the O(log k) asymptotics.
Done: spur_topk_f32 now special-cases k <= 16 with a sorted insertion (no malloc, same contract - descending, ties by smaller index, NaN skipped; 17 tests pass). Measured effect: none certifiable - the interleaved XL/SpearVM ratio stays 0.22-0.23, the Python wrapper dominates at k=8 on this noisy VM. Kept because it is algorithmically better (no heap, no malloc) and verified, not for a speed claim.

### 3. Kernel quality (explains the activation kernels)

xlc's exp_fast/gelu_fast are accurate but op-heavy (range reduction +
degree-9 poly), while SpearVM's exp256_ps and erf rational are tuned minimax
ALU forms - same reason the superspear "fast slots" were rejected earlier.
tanh is the mirror case: XL emits a libm-accurate tanh (6e-8) while SpearVM's
Pade[3/4] trades accuracy (8.5e-3) for ALU-only speed.

## MCP spear-kernels: tried, nothing better

`discover("tanh(x)")` returned `tanhf(x)` (cost 20, trivially exact) and with
`transcendentals: false` a linear clip
`min(max(-1.355, x), 1.348) * 0.7255` (cost 4, R2 0.9976 but L-inf ~0.27 -
far worse than our 8.5e-3 Pade). The tool fits closed-form discovery; the wins
found here are scheduling and data structures, which it does not target.

## Best of both worlds, concretely

- Keep SpearVM's tuned activation math (it wins where the work is arithmetic).
- Do not thread small array work (applied).
- For tiny-k selections, prefer insertion over heap (next step).
