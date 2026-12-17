# MiniGPT: transformer training on SpearVM kernels

Status: new in this branch (`feat/mini-gpt`). Everything below runs on CPU,
in the SpearVM C kernels, with no GPU and no framework dependency.

## What it is

`spur_math/transformer.py` adds `MiniGPT`, a character-level GPT:

- learned token + position embeddings,
- one pre-LN block: multi-head causal self-attention (softmax over scores),
  residual, LayerNorm, fused-GELU feed-forward, residual,
- final LayerNorm and a linear head,
- softmax cross-entropy loss and a hand-written exact backward pass,
- `Adam` over a flat parameter buffer (the update itself runs in the
  SpearVM C kernel for float32),
- `.npz` checkpoints: weights, architecture and character vocabulary in one
  file (`save` / `MiniGPT.load`), ready to finetune or generate.

`examples/mini_gpt.py` is the end-to-end loop: train on this repository's
documentation, generate tokens, save, reload, finetune on one document,
generate again. `examples/char_lm.py` is the smaller MLP version of the same
loop (train / generate / finetune) built on `spur_math.nn`.

## Variants on the technique-synthesis branches

- `attn="linear"` or a per-layer pattern of `l`/`s` (e.g. `"llllllls"`):
  O(N) linear attention layers with an exact backward, or a hybrid stack.
- `window=W`: bounded local attention; the causal mask drops keys older than
  W and a truncated KV cache tracks the absolute offset (`start`).
- KV cache: `_forward(idx, kv=...)` processes only new tokens and extends the
  cache in place (exact vs full recompute, bit-exact in f64).
- `kv_rank=r` (MLA-style latent cache): the cache holds k.Dk and v.Dv
  (2r values per position) and the up-projections are absorbed into the
  query and output; `train_bases=True` makes Dk/Dv trainable and
  `absorb()` precomputes the absorbed inference weights.
- `pos="rope"`: rotary positions on q/k instead of learned absolute
  embeddings, so the cache stays exact beyond ctx while bounded at ctx or
  `window` (learned absolute embeddings go stale when the window slides).
- `spur_math/photon.py`: `PhotonLM`, the PHOTON two-level hierarchy
  prototype (chunk encoder, converter, local decoder, next-context and
  reconstruction losses).

## New C kernels (`src/spur_kernels.c`)

| Kernel | f32 | f64 | Notes |
|---|---|---|---|
| `spur_softmax_f32/f64` | AVX2+FMA | scalar | max-shifted, in place; exp via range split + Cephes polynomial, max rel err ~1e-7 |
| `spur_layernorm_f32/f64` | AVX2+FMA | scalar | optional affine; variance from E[x^2]-mean^2 |
| `spur_adam_f32` | AVX2+FMA | - | same math as `spur_math.nn.Adam`, bias corrections folded into two scalars |
| `spur_matmul_nt_gelu_f32_train` | AVX2+FMA | - | GEMM+GELU that also stores the pre-activation, so the backward pass never recomputes the GEMM |
| `spur_linear_attn_f32` | AVX2+FMA | - | O(N) linear-attention scan (`linear_attn_kernel`), hd <= 64, optional normalization |

Parity with numpy (checked in `tests/test_transformer.py`): softmax 2.7e-7
(f32) / 8.9e-16 (f64), layernorm 5.7e-7 / 1.8e-15, Adam 3e-8 against the
numpy formula, training GEMM+GELU pre-activation bit-identical to
`matmul_nt` + bias.

## Verification

- **Gradcheck** (f64, finite differences on every parameter group):
  worst absolute error 1.8e-7 across three architecture configurations
  (`test_gradcheck_f64`).
- **Checkpoint round-trip**: reloaded model gives bit-identical logits and
  identical generation (`test_checkpoint_roundtrip`).
- **f32 training**: loss decreases, generated tokens stay inside the
  vocabulary, finetuning lowers the loss on the new text
  (`test_f32_training_generates_and_finetunes`).
- The fused training GEMM is exactly the GELU that `gelu_backward`
  differentiates (`gelu_f32_scalar` == `spur_k_gelu_erf`).
- **Variants**: `test_rope_sliding_cache_matches_full_recompute`,
  `test_gradcheck_f64_mla_trained_bases`,
  `test_mla_absorbed_decode_matches_latent`,
  `test_mla_fixed_bases_train_step`, `test_windowed_kv_cache_matches_full_recompute`,
  and the C scan kernel vs numpy in `tests/test_linear_attn.py`.
- **PHOTON hierarchy**: `tests/test_photon.py` (f64 gradcheck, single-chunk
  gradcheck, causality, cache bound + training smoke).
- **Certificates and certified pruning**: `tests/test_certify.py`,
  `tests/test_activations.py`, `tests/test_fwht.py`, `tests/test_certified.py`.

## Benches (all wired in the Audit workflow, ubuntu CI)

`bench_kv`, `bench_rope`, `bench_activations`, `bench_certified`,
`bench_linear_attn`, `bench_spec`, `bench_hybrid`, `bench_mla`,
`bench_photon`, `bench_photon_full` - results in
[`docs/goal/findings.md`](goal/findings.md).

## Measured run

`examples/mini_gpt.py` (default settings: 200 steps, batch 64, context 24,
d=64, 4 heads, hidden 128) on the repository docs (33.7k characters, vocab
122), measured on a loaded 2-core laptop - relative numbers only:

- training loss 3.05 -> 2.21 in 200 steps,
- generation produces recognizable French/English markdown-like text,
- `save()` then `MiniGPT.load()`: logits bit-identical (`True`),
- finetune on `docs/USECASES.md`: loss 2.13 -> 1.71 (-20%).

The quick defaults in the script (100 steps, batch 32) are CI friendly; run
with `--long` for the numbers above. Timings on shared runners are noisy; the
asserted quantities (checkpoint identity, loss decrease) are checked by
`tests/test_transformer.py` on every CI run.

## Limits and deferred items

- No dropout, no weight tying: this is the smallest complete GPT, not a
  fast large one. (KV cache, sliding window, MLA latent cache, RoPE and
  linear-attention layers are the variants above.)
- bf16/fp16 is **not implemented**: it needs `avx512_bf16` hardware that is
  not available on the test machine, so it could not be verified - shipping an
  unverifiable kernel would violate the repository's "every number measured"
  rule. Deferred until such hardware is available.
- Attention is composed from GEMM + softmax kernels in Python (per head);
  a fused attention kernel would remove the per-head overhead.
- `windows()` in the examples materialises every context window; for larger
  corpora use an index sampler instead.
