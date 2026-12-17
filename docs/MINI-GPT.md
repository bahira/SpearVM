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
- `n_kv_heads=h` (GQA/MQA): Wk/Wv have `h` heads instead of `heads`, the
  backward accumulates into the shared kv head; softmax-only, no `kv_rank`.
  Params and KV cache shrink with h (measured below).
- Fused f32 attention: `_attn` routes float32 through the C kernel
  `attn_kernel` (causal mask, KV cache offset `t_past`, window, GQA);
  float64 stays on the numpy reference.
- Sampling and batching: `generate(..., top_k=None, top_p=None)` and
  `generate_batch(seeds, n_tokens, ...)` - sequence i uses `rng seed+i`, so
  the batch equals one `generate` call per seed exactly (grouped by prompt
  length: exact groups run as a batch, others individually).
- Checkpoints: `.npz` `save`/`load`, plus `save_mmap`/`load_mmap` on the
  CRC32 mmap container (`spur_math/checkpoint.py`, zero-copy views when the
  dtype matches; Adam still updates a memmap-loaded model).
- Tokenizer: `spur_math.tokenizer.ByteBPE` (greedy byte-level BPE,
  deterministic tie-break, JSON save/load) produces ids MiniGPT trains on.
- Training recipe (`spur_math/train.py`): `lr_at` (linear warmup + cosine,
  optional min ratio), `grad_norm`, `clip_grads` (global norm, in place),
  `train_step_accum` (gradient accumulation; micro-batches are size
  weighted so the step equals one big batch).
- int8 KV cache (`spur_math/kv8.py`): `quantize`/`dequantize`,
  `score_bound` (xeno's `ub_t` idea: `(scale/2) * ||q||_1 * s_k` per row),
  `attn_int8` returning the approximate output plus exact score and output
  bounds and a certified argmax flag. Reference numpy code, not wired into
  the model loop.

## New C kernels (`src/spur_kernels.c`)

| Kernel | f32 | f64 | Notes |
|---|---|---|---|
| `spur_softmax_f32/f64` | AVX2+FMA | scalar | max-shifted, in place; exp via range split + Cephes polynomial, max rel err ~1e-7 |
| `spur_layernorm_f32/f64` | AVX2+FMA | scalar | optional affine; variance from E[x^2]-mean^2 |
| `spur_adam_f32` | AVX2+FMA | - | same math as `spur_math.nn.Adam`, bias corrections folded into two scalars |
| `spur_matmul_nt_gelu_f32_train` | AVX2+FMA | - | GEMM+GELU that also stores the pre-activation, so the backward pass never recomputes the GEMM |
| `spur_linear_attn_f32` | AVX2+FMA | - | O(N) linear-attention scan (`linear_attn_kernel`), hd <= 64, optional normalization |
| `spur_attn_f32` | AVX2+FMA | - | fused causal QK^T + softmax + PV (`attn_kernel`), dh <= 64, GQA, `t_past`/`start`/`window`, optional probs, OpenMP over B*H |
| `spur_topk_f32` | scalar | - | top-k values/indices via a k-heap (`topk`), O(n log k), deterministic ties by smaller index, NaN skipped |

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
- **Fused attention kernel**: `tests/test_attn_kernel.py` (parity vs numpy
  with cache window and GQA, decode == full recompute, top-k ties/NaN,
  MiniGPT f32 kernel path vs f64 reference) and `tests/test_gqa.py`
  (gradcheck f64 per config, cache exactness, save/load/mmap roundtrip,
  rejects heads % hkv != 0 and GQA + `kv_rank`).
- **Infra round**: `tests/test_generate_batch.py` (batch == individual,
  top-k/top-p behaviour), `tests/test_kv8.py` (quantization error bound,
  score bound >= measured, zero certified-argmax disagreements, output
  bound), `tests/test_tokenizer.py` (roundtrip, determinism, save/load,
  MiniGPT on BPE ids), `tests/test_train.py` (schedule, clipping,
  accumulation == big batch), `tests/test_checkpoint.py` (roundtrip,
  CRC/header/truncation errors, mmap laziness, MiniGPT mmap checkpoint).

## Benches (all wired in the Audit workflow, ubuntu CI)

`bench_kv`, `bench_rope`, `bench_activations`, `bench_certified`,
`bench_linear_attn`, `bench_spec`, `bench_hybrid`, `bench_mla`,
`bench_photon`, `bench_photon_full`, `bench_attn`, `bench_tokenizer`,
`bench_scale` (prints one JSON line, uploaded as the `perf-registry`
artifact) - results in [`docs/goal/findings.md`](goal/findings.md).

Infra-round CI numbers (ubuntu, run 50142808480 on `2fa898c`): fused
attention 6.59x vs numpy at B=4 T=128 H=4 dh=32 (0.8 vs 5.6 ms) and 12.94x
on single-token decode with T_all=256 (0.02 vs 0.26 ms), max diff 6.6e-7;
GQA hkv=4/2/1 shrinks the KV cache 131/65.5/32.8 kB at ctx 256; int8 KV is
3.56x smaller with bound >= error and 75% certified argmax, 0
disagreements; BPE 512 tokens gives 1.85 B/token on the docs corpus
(train 1.5 s, heap encode 1486 kB/s - identical ids to the naive scan);
1M-scale bench (986,745 params, ctx 256) 1.0 s for 12x2x256 (6262 tok/s),
cached decode 903 tok/s. (`2fa898c` also adds `spur_math/xnt.py`, the
`.xnt` XNT1 reader/writer; the timings above except BPE are from
`691f4f7`, the run that first measured them.)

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
- Attention: float32 runs in the fused C kernel (causal, GQA, window,
  cache offset); float64 keeps the numpy reference path, which is the
  one used by the gradchecks.
- GQA is softmax-only and cannot be combined with `kv_rank` (asserted).
- The int8 KV cache is not wired into MiniGPT inference and is a numpy
  reference (memory + certificate path, no speed claim); ~25% of argmax
  rows at dh=32 are not certified and must fall back to fp32.
- ByteBPE encoding is pure Python but no longer quadratic: a lazy heap over
  adjacent pairs, O(n log n), with output identical to the naive scan
  (asserted in `tests/test_tokenizer.py`).
- The `.xnt` interop (`spur_math/xnt.py`) handles raw entries only; XENO
  bf16-compressed entries need xeno_py's codec and are refused by name.
- `windows()` in the examples materialises every context window; for larger
  corpora use an index sampler instead.
