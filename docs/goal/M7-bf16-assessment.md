# M7 - BF16 assessment (superspear vs SpearVM)

Status: assessed, decision documented.

## What SpearVM has today (verified in this repo)

- `spur_math/__init__.py`: `bf16_widen`, `bf16_to_f32`, `f32_to_bf16` (C kernels `spur_bf16_to_f32`
  / `spur_f32_to_bf16`), `gemv_bf16a_f32w` (+ backward).
- `spur_math/bf16_codec.py`: lossless Top7-3Bit storage codec (compression, not a dtype).
- bf16 interop: `gguf.py`, `safetensors.py` (raw bits), `xnt.py` (via xeno_py when installed).
- README "honest limits": no bf16 storage/GEMM/backward path - there is one bf16 kernel
  (activations in the AVX2 GEMV), the GEMV is slower than numpy BLAS (weight-bound).

## What superspear adds (vendored in M1)

- `include/spear_fused.h`: `spear_f32_to_bf16` / `spear_bf16_to_f32` (RNE), `spear_swiglu_scalar`,
  `spear_swiglu_bf16` (bf16 in/out, f32 accumulation), AVX2 variants under `__AVX2__`.
- `include/usecases/spear_fast_kernels.h`: `spear_bf16_silu_stream`.

## Cross-check (measured, `tests/test_superspear_headers.py`)

- 20000 random f32 bit patterns: `spear_fused.h` narrowing == SpearVM `f32_to_bf16`, except NaNs
  (payloads are not standardized).
- all 65536 bf16 patterns: widening == SpearVM `bf16_to_f32`, except NaN payloads.
- NaN edge found: the all-ones NaN (0xFFFFFFFF) wraps to 0x0000 under RNE in BOTH implementations,
  and a NaN with payload below the 7 kept bits truncates to Inf.

## Decision

Do NOT build a full bf16 dtype path now:

1. superspear's bf16 kernels are fused activations (silu/swiglu) - there is no bf16 tensor/storage
   path in SpearVM to plug them into; adding one means storage, GEMM and backward, a large change.
2. No measured win exists to justify it: SpearVM's bf16 GEMV is already slower than BLAS, and no
   avx512_bf16 hardware is available here to verify faster kernels.
3. What is cheap and verified is already done: headers vendored, compile-tested, conversions
   cross-checked against the existing C kernels.

Revisit when bf16 storage is needed by a concrete workload (e.g. loading bf16 checkpoints for
training) - the vendored kernels would then be the reference.
