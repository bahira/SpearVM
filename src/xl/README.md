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
