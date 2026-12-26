# M1 - Vendor superspear usecases + fused C99

Status: done.

Vendored from `C:\Users\Yuri\Documents\superspear` (byte-identical copies):

- `include/spear_usecases.h` (umbrella)
- `include/usecases/*.h` (9 headers: autograd_h1, certified_filter, codec_4bit, common, fast_kernels, kv_draft_policy, learned_index, mcu_solvers, se3_fused)
- `include/spear_fused.h` (from `c99/spear_fused.h`)

Verified by `tests/test_superspear_headers.py` (2 passed, gcc 15.2 MinGW):

- `spear_usecases.h` compiles C99 `-Wall -Werror` and `spear_fast_silu_f32` / `spear_bf16_silu_stream` run.
- `spear_fused.h` compiles and every `static` function is called (else `-Wunused-function` fails): silu ref/fast/array, bf16 conversions, swiglu scalar/bf16.

Known upstream issue (found while testing): `spear_fused.h` and `usecases/spear_common.h` both define
`spear_f32_to_bf16` / `spear_bf16_to_f32`, so the two headers cannot be included in the same translation unit.
The test compiles them separately.

Not checked: AVX2 paths of `spear_fused.h` (built without `-mavx2`), behaviour of every usecase function.
