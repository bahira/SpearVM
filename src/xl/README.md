# XL pilot

- `attention.xl`: the causal attention kernel copied verbatim from
  `xeno-lang/bench/kernels.xl` (MIT License, (c) 2026 Romain Abdel-Aal) with its
  compile-time constants (HEADS=4, SEQ=128, HDIM=64).
- `attention_xl.c`: generated from it, do not edit -
  `python xeno-lang/xlc.py attention.xl -o attention_xl.c`
- `xl_runtime.h`: copied from `xeno-lang/runtime/xl_runtime.h`.

`tests/test_xl_pilot.py` compiles the generated C with gcc, checks parity
against a float64 numpy reference and SpearVM's own fused attention
(`spur_attn_f32`), verifies causality, and prints the timing of both.

- `silu.xl` / `silu_xl.c`: XL port of the vendored usecase kernel
  `spear_fast_silu_f32`; `examples/bench_xl_silu.py` checks bit parity against
  the C scalar path and times both (result: bit-identical, 0.99x).
- `attention_opt.xl` / `attention_opt_xl.c`: causal-triangle-only attention
  (same math, half the work); `examples/bench_xl.py` now times naive XL,
  optimized XL and SpearVM's fused kernel together. Median XL opt/SpearVM
  ~0.88x across 4 runs (noisy VM) - parity, no stable win claimed.
