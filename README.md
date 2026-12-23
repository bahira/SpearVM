<div align="center">

# SpearVM

**CPU SIMD math and neural network kernels — no GPU required**

[![CI](https://github.com/bahira/SpearVM/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/SpearVM/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/spur-math?color=3fb950&label=PyPI%20spur-math)](https://pypi.org/project/spur-math/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![C99 / AVX2 / AVX-512](https://img.shields.io/badge/C99-AVX2%20%2F%20AVX--512-6366f1.svg)](#)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Site-1f6feb?logo=github)](https://bahira.github.io/SpearVM/)
[![SPUR-TERNLOG](https://img.shields.io/badge/SPUR--TERNLOG-299.38%20GG%2Fs%20(11.57x)-3fb950.svg)](#clean-room-milestones-2026-12-21)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Quickstart](#quickstart)** · **[Verified results](#verified-results)** · **[What's inside](#whats-inside)** · **[Honest limits](#honest-limits)** · **[Documentation](#documentation)**

Canonical repository: **`https://github.com/bahira/SpearVM`**

</div>

SpearVM is a small numerical runtime in C and Python: vectorized transcendental kernels, tiled matrix multiplication, a fused GELU feed-forward layer, a minimal MLP training loop with Adam, a fused C attention kernel (causal, GQA/MQA, sliding window, KV cache), a top-k heap kernel, a character/token MiniGPT with cached decoding (plus RoPE, linear-attention, MLA latent-cache, sliding-window and PHOTON-hierarchy variants, batched generation and top-k/top-p sampling), a byte-level BPE tokenizer, a training recipe (warmup + cosine LR, gradient clipping, accumulation), a CRC32-protected mmap checkpoint container with zero-copy views, and a portable x64 JIT. It targets x86-64 with AVX2 + FMA and selects AVX-512 automatically when available.

The interesting part is not raw speed. It is that a full training and serving path fits in one small library you can read end to end.

---

## Quickstart

### 1. Install

```sh
pip install spur-math
```

Current repository version is **`0.5.7`** (with **143** vendored `superspear` champions + restored `M9` KAN kernels). PyPI 0.5.3 may fail to import on Linux due to missing native sources; build from this repository instead:

```sh
python build_package.py --install
```

### 2. Train a tiny net

```python
from spur_math.nn import SpearMLP, Adam, train_step

net = SpearMLP([64, 128, 10], seed=0)
opt = Adam(net, lr=3e-3)
for xb, yb in batches:
    loss = train_step(net, opt, xb, yb)
```

### 3. A character LM with cached decoding

```python
from spur_math.transformer import MiniGPT

m = MiniGPT.load("lm.npz")      # checkpoint: weights + architecture + vocabulary
text = m.generate("SpearVM ", n_tokens=120, temperature=0.8)

# variants: MiniGPT(..., attn="llllllls") for a 7:1 hybrid stack,
# attn="linear", window=32 for bounded local attention, pos="rope" for a
# sliding cache beyond ctx, kv_rank=8 for the MLA latent cache (add
# train_bases=True to learn the bases), n_kv_heads=2 for GQA/MQA - see
# docs/MINI-GPT.md.
# sampling: m.generate(text, n_tokens=64, top_k=50, top_p=0.9)
# batches: m.generate_batch(["a", "b"], n_tokens=32) == one generate per seed
# mmap checkpoints: m.save_mmap("lm.spck"); MiniGPT.load_mmap("lm.spck")
# tokens and training: spur_math.tokenizer.ByteBPE, spur_math.train.lr_at
```

### 4. Build and test from source

```sh
make
make test
python -m pytest tests/ -q
```

---

## Verified results

### Documented benchmarks (as originally measured)

| Workload | SpearVM | Baseline |
|---|---:|---:|
| Digits MLP training | 0.41 s | PyTorch 0.71 s |
| Digits batch serving (1024) | 2.8M samples/s | PyTorch 2.3M/s |
| f32 matmul 512³ (AVX-512) | 1.8 ms | OpenBLAS 1.3 ms |
| Transformer encoder, batch 1 | 45.9 ms | PyTorch 36.4 ms; ONNX 31.5 ms |

These are historical documented measurements, not freshly reproduced. Plain GEMM and the transformer encoder tested here are slower than the baselines. See [`docs/USECASES.md`](docs/USECASES.md), [`docs/BENCH_ENCODER_E2E.md`](docs/BENCH_ENCODER_E2E.md) and the [original technical notes](docs/README-technical-original.md) for method and precision tables.

### Cross-ecosystem prototypes (CI-verified on `ubuntu-latest`)

From the technique-synthesis track ([`docs/goal/findings.md`](docs/goal/findings.md)): each row is a measured prototype with its test, not a claim.

| Prototype | Measured result | Status |
|---|---|---|
| KV cache + sliding-window fallback | bit-exact vs full recompute (logit diff 0.0); decode 1.10x / 1.26x / 1.69x / 2.86x at ctx 32/64/128/256 | wins |
| RoPE sliding-window cache | cached == uncached asserted for learned and RoPE; at ctx 256/window 64, 320 tokens: 6.55x vs uncached, 2.90x faster than learned-position cached (which recomputes after the slide) | wins |
| Linear attention O(N) + exact backward | exact vs the quadratic definition; 25.53x vs numpy softmax at T=2048, fused C scan kernel 1432x (1.14 ms) | wins |
| Speculative decoding (MTP-style draft) | output identical to greedy; 360-step draft: acceptance 30.0/15.0/7.5%, speedup 0.57x/0.43x/0.24x vs uncached and 0.37x/0.28x/0.16x vs cached greedy (K=2/4/8) | loses with this draft |
| Exact accumulation + Freivalds audit | order-free exact sums (`[1e16, 1, -1e16, 1] -> 2`), false accept `<= P^-rounds` | exact |
| MLA-style latent KV cache | exact at full rank in f64 (4.11e-15); cache 1-8x smaller; absorbed decode 1.56x/1.51x faster than the latent path (r=8/4) but still behind the full cache (51.0 vs 55.4/56.7 ms); trained bases do not beat fixed at this budget | exact, no net speed win |
| PHOTON-lite bounded window | quality parity at short context (2.7164 vs 2.7308); 8x cache bound; decode 28.8 vs 43.2 ms | wins |
| PHOTON full hierarchy (1 level) | loss 2.7957 vs 2.7857 MiniGPT (2 seeds); KV cache at T=256 5.82x smaller (22.5 vs 131.1 kB); forward B=2 T=512 28.4 vs 18.6 ms | quality parity, memory win, slower forward |
| Hybrid linear/softmax stack | 2 layers: `ss` 2.7540 vs `ls` 3.5776 vs `ll` 3.6080; 4 layers: `ssss` 3.2468 vs >= 3.6014 for any pattern with a linear layer (60 steps, 1 seed) | linear layers dominate quality |
| Certified tier pruning (BF16 truncation) | 0 disagreements (10 classes x 64 dims x 2000 samples); certified fraction 0/0/1.0/18.8/49.5/76.6/92.2/100.0% at k=0..7 | proved |
| Activation fast-slot (ns/elem) | gelu_erf 0.963 (champion, Linf 2.05e-5); gelu_quintic 0.656 ADMIT unresolvable (<3 sigma); rationals reject (9.21/8.17, Linf 5.10e-2/7.53e-2); call floor 0.004 | measured |
| Algebraic activation certificates | gelu rational <= 0.20082; phi rational <= 0.014237; shipped gelu_erf formula <= 3.6425e-4 inside the clamp + 1.93e-6 tail | proved |
| Bernstein certificate of the erf rational | sup error on [0, 3.5] **proved <= 1.472e-4** (measured 2.337e-5; plain subdivision 7.7e5) | proved |
| Fused C attention kernel | max diff 6.6e-7 vs numpy (f32, causal + GQA); B=4 T=128 H=4 dh=32: 6.59x (0.8 vs 5.6 ms); cached decode T_all=256: 12.94x (0.02 vs 0.26 ms) | wins |
| GQA / MQA (`n_kv_heads`) | hkv=4/2/1: params 53856/49760/47712, KV cache 131/65.5/32.8 kB at ctx 256; gradchecked f64, cache matches recompute | memory win |
| int8 KV cache + certified argmax (xeno bound) | 36 B/value vs 128 at dh=32 (3.56x smaller); score bound >= measured error (max 0.0289); 75.0% argmax certified, 0 disagreements | bound proved; 25% fall back |
| Top-k C heap kernel | O(n log k), deterministic ties by smaller index, NaN skipped; matches stable argsort; drives `top_k` sampling | measured |
| Batched generation + top-k/top-p sampling | `generate_batch` equals per-sequence `generate` exactly (equal and mixed lengths, cached and uncached, RoPE + window); `top_k=1` == greedy; `top_p` tiny == greedy; `top_p=1` == plain | exact |
| Byte-level BPE tokenizer | 512 tokens on 30.3 kB docs: 1.85 B/token, train 1.5 s, heap encode 1486 kB/s (84x the naive scan, identical ids); exact roundtrip incl. invalid UTF-8; MiniGPT trains on its ids | works |
| `.xnt` interop (xeno container) | `spur_math/xnt.py` reads/writes XNT1 (`magic | u32 hlen | JSON | blobs`), zero-copy mmap; `bf16` entries go through xeno_py's v7 codec when it is installed (roundtrip verified locally), else refused by name; xeno's own `qwen4_xnt` reader reads our shard | raw entries on CI; bf16 needs xeno_py |
| Real-model sidecar + llama.cpp | Qwen2.5-0.5B-Instruct q4_k_m (491 MB) on CI: sidecar ratio 1.0001 (a quantized model has no bf16 tensors), rebuild sha256 exact; llama.cpp generates **identical text** from the rebuilt file, 28.61 vs 29.13 tok/s | validated end to end |
| Real-model container round-trip | all 291 tensors of the same Qwen (630M elements) round-trip exactly through safetensors (4.07 GB f32 expansion) and through `.xnt` with per-entry sha256 | containers, not an inference engine |
| BF16 dtype kernels | widening exact on all 65536 bit patterns, RNE narrowing matches xeno_py's formula, GEMV backward vs finite differences, a bf16-storage MLP trains; the GEMV is 0.53-0.96x numpy BLAS (slower - honest, weight-bound) | correct, not faster |
| GGUF quantized decoders | Q4_0/Q5_0/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/MXFP4 dequantized against independent per-element references; a real Qwen q4_k_m model is fully read in CI | layouts ported from ggml-quants.c |
| XL pilot (xeno-lang) | xeno-lang's attention kernel compiled to C99 by its own compiler: max abs 4.8e-07 vs a float64 reference, 7.2e-07 vs `spur_attn_f32`; 9.0 GFLOP/s on CI vs 23-26 for our kernel (XL is ~2.5-4x slower) | one kernel, one shape |
| Statistics | `spur_math/stats.py`: paired sign-flip permutation, Haar orthogonal null, Holm-Bonferroni, Wilson CI, exact McNemar - cross-checked against scipy |
| Spectral audit | `spur_math/spectral.py`: matched Marchenko-Pastur null, participation-ratio ratio, collapse-vs-erasure regime audit (a low PR from zeroing is NOT reported as success) |
| Counter gate | `spur_math/counters.py`: CI gate on deterministic counters (reads/evals/pages), never timings |
| Support certificates | `spur_math/support_cert.py`: exact integer certificates for top-k / top-p / inverse-CDF truncation |
| int8 KV cache in MiniGPT | `kv_int8=True`: >3x smaller cache, bounded logit drift, same top-1, RoPE+window supported | approximate, bounded not exact |
| MoE top-k router | top-1 == best expert, top-n == dense mixture, f64 gradcheck, deterministic load | standard gate-only router gradient |
| int8 shortlist + adaptive K | certified rows never miss the exact argmax, K grows on adversarial rows, a fixed K fails (N-06) | global K doubling costs extra work |
| Training recipe | linear warmup + cosine `lr_at`, global-norm `clip_grads`, `train_step_accum`: accumulation equals one big batch (loss and params within 1e-5) | tested |
| mmap checkpoint container (xeno shape) | 64-byte header + JSON index + CRC32 on header and payload; zero-copy `np.memmap` views; corruption/truncation raises; MiniGPT `save_mmap`/`load_mmap` bit-identical logits | verified |
| Scale-up (~1M params, ctx 256) | 986,745 params (d=128, 4 heads, hidden 640, 4 layers): 12x2x256 train 1.0 s (6262 tok/s), loss 5.4304 -> 3.6629; cached decode 903 tok/s; perf registry JSON uploaded as CI artifact | 12 steps, smoke speed |
| Packaging | sdist + wheel built; clean-venv wheel install imports and runs C kernels on Linux (compiles the bundled `spur_math/src/spur_kernels.c` with gcc) | `package` CI job |

Quality numbers are final loss on the repo-docs corpus (44,290 chars, vocab 121), 120 steps, 2 seeds unless noted - a 0.1M-parameter char LM, not a scale claim. Measured rows are from the CI runs on `6befcee` (follow-up round) and `691f4f7` (infra round), both `ubuntu-latest`; the exact rational certificates are platform-independent and asserted by the test suite on CI.

---

## What's inside

| Component | Path | Role |
|---|---|---|
| C kernels | [`src/spur_kernels.c`](src/spur_kernels.c) | AVX2/AVX-512 GELU, erf, tanh, sigmoid, softmax, layernorm, f32/f64 tiled GEMM, fused GEMM+GELU, Adam, fused linear-attention scan, fused causal/GQA attention, top-k heap |
| Portable JIT | [`src/spur_posix.c`](src/spur_posix.c), [`spur_math/_jit.py`](spur_math/_jit.py) | x64 encoder/executor, per-kernel slots, thread-safe builds |
| Python API | [`spur_math/__init__.py`](spur_math/__init__.py) | ctypes bindings and numpy-friendly wrappers |
| NN + optimizer | [`spur_math/nn.py`](spur_math/nn.py) | `SpearMLP`, `Adam`, `train_step` |
| Graph runtime | [`spur_math/graph.py`](spur_math/graph.py) | small op graph with a fusion pass (`matmul_nt` + `gelu`) |
| MiniGPT | [`spur_math/transformer.py`](spur_math/transformer.py) | token LM: n-layer stack, per-layer softmax/linear attention, fused f32 attention kernel, GQA/MQA (`n_kv_heads`), KV cache, MLA latent cache + trained bases + absorbed decode, bounded window, RoPE, top-k/top-p sampling, batched generation, `npz` + mmap checkpoints |
| Tokenizer | [`spur_math/tokenizer.py`](spur_math/tokenizer.py) | byte-level BPE: greedy train, encode, decode, JSON save/load |
| Training recipe | [`spur_math/train.py`](spur_math/train.py) | warmup + cosine LR, global-norm gradient clipping, gradient accumulation |
| int8 KV bound | [`spur_math/kv8.py`](spur_math/kv8.py) | int8 key/value quantization, exact score bound, certified argmax, output bound |
| Checkpoints | [`spur_math/checkpoint.py`](spur_math/checkpoint.py) | mmap container: 64-byte header, JSON index, CRC32, zero-copy views |
| `.xnt` interop | [`spur_math/xnt.py`](spur_math/xnt.py) | read/write xeno's XNT1 shard container (raw entries, zero-copy mmap) |
| GGUF | [`spur_math/gguf.py`](spur_math/gguf.py), [`spur_math/gguf_sidecar.py`](spur_math/gguf_sidecar.py) | mmap tensor-table reader (F32/F16/BF16), lossless sidecar pack/unpack with sha256 rebuild |
| Safetensors | [`spur_math/safetensors.py`](spur_math/safetensors.py) | HF safetensors read/write (BF16/FP8 exposed as raw bits), header layout validated against the spec, cross-checked with the official library |
| Sampling | [`spur_math/sampling.py`](spur_math/sampling.py) | exact lazy categorical sampler from bounded integer weights (envelope + squeeze) |
| Decision certificates | [`spur_math/margins.py`](spur_math/margins.py) | exact integer margin table, re-checkable `verify()`, box certification, adaptive acquisition (`acquire`) |
| BF16 codec | [`spur_math/bf16_codec.py`](spur_math/bf16_codec.py) | lossless Top7-3Bit (exponent LUT + escape stream), raw fallback |
| Quality gates | [`spur_math/quality.py`](spur_math/quality.py) | weight-swap PPL gate, magnitude-decile error, killed weights, cosine |
| Linear attention | [`spur_math/linear_attn.py`](spur_math/linear_attn.py) | O(N) prefix-scan operator with exact backward (numpy) + fused C scan kernel |
| Speculative decoding | [`spur_math/spec_decode.py`](spur_math/spec_decode.py) | greedy draft/verify, cached greedy baseline, exact output |
| Exact numerics | [`spur_math/exact.py`](spur_math/exact.py) | exponent-bucket exact sums/dots, Freivalds check, exact matmul audit |
| Certificates | [`spur_math/certify.py`](spur_math/certify.py) | exact rational intervals, erf series enclosure, Bernstein-hull certificate, GELU certificate |
| Activations | [`spur_math/activations.py`](spur_math/activations.py) | rational-sqrt silu/gelu/phi, softplus Pade, ALU cost table, fast-slot gate, interval certificates |
| Certified pruning | [`spur_math/certified.py`](spur_math/certified.py) | BF16 truncation with error bounds, certified argmax |
| FWHT | [`spur_math/fwht.py`](spur_math/fwht.py) | orthonormal fast Walsh-Hadamard transform |
| PHOTON | [`spur_math/photon.py`](spur_math/photon.py) | full two-level hierarchy: chunk encoder, converter, local decoder, 3 losses |
| Examples | [`examples/`](examples/) | training, serving, benches (`bench_kv`, `bench_rope`, `bench_linear_attn`, `bench_spec`, `bench_hybrid`, `bench_mla`, `bench_photon`, `bench_photon_full`, `bench_activations`, `bench_certified`, `bench_attn`, `bench_tokenizer`, `bench_scale`, `bench_xl`) |

---

---

## Clean-Room Milestones (2026-12-21)

Merged in [PR #11](https://github.com/bahira/SpearVM/pull/11) (`4fd6ec3`, all CI workflows green including `test_jit_bounds`, Windows `test_ternlog_jit`, and `arm64-neon`).

```mermaid
flowchart LR
  Imm["3-input imm8 (0..255)"] --> C99["C99 Scalar (25.87 GG/s)"]
  Imm --> SWAR["64-bit SWAR JIT (38.46 GG/s, 1.49x)"]
  Imm --> EVEX["EVEX vpternlogd W^X JIT<br/>299.38 GG/s (11.57x, 0 B weights)"]
```

| Milestone | Measured Performance | Details |
| :--- | :--- | :--- |
| **`M4` `SPUR-TERNLOG` W^X JIT** | **`10.95 ms / 299.38 GG/s`** (`11.57×` vs C99 `126.67 ms`, `7.78×` vs SWAR `85.19 ms`) | 32-gate DAG, `200k` iters, `0 B` weights, `256/256 imm8` bit-exact, SysV + Win64 ABI-safe (Phase 3 run: `13.21 ms / 248.10 GG/s`; `MLP 32×32 f32` control: `132.39 ms / 1.51 MInf/s`) |
| **`M9` `SPUR-KAN` (`N=1 048 576 f32`)** | **`LUT-KAN 256` AVX2: `3.67 ms` (`285.9 Mpts/s`, `59.0 dB`)** · **`Cubic-KAN 64`: `8.36 ms` (`125.5 Mpts/s`, `121.3 dB`)** | Compared against `TEX-KAN 8×8×8` CPU ref (`10.17 ms / 103.1 Mpts/s`) |
| **`M10` `XPv4-ADAPTIVE`** | Needles **`20.5×–43.0×`** (`SOA3`) · Gaussian/uniform **`0.84×–0.96×`** (`FLAT`) | ABI `0x00040101u`, MD5 `10b5527a...` identical with `xeno` & `xeno-lang` |
| **DFlash2 Speculative Tree** (`1ecfd46`, 2026-12-22) | Exact greedy/rejection tree verification | `spur_math/spec_decode.py` — dynamic draft trees, vocab shortlist, rollback-safe KV commit |
| **`SimpleLoop` & Lossless LFlash** (`5c5c8ba`, 2026-12-22) | **`max_abs_diff = 0.0`** zero-init & split-resume · **`deep_loop_visits_saved = 186`** (`bad_draft`) · **`76/76`** pytest | `spur_math/loop_spec.py` — `LoopedMiniLM`, `RetrofittedLoopedMiniGPT` (`residual`/`token_gates`/`lora_rank`/`restart`), `LFlashModeChooser`, `segmented_block_attention`, 2-stage `spec_lflash_{greedy,sample}` (CI `50974688088` `4/4 PASS`) |

## XENO Ecosystem

| Repository | Role | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Ecosystem Observatory Hub & Top 10 `M1`–`M10` Portal | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16` codec, `XPv4-ADAPTIVE`, `XENO-PTE`, `XENO-LAZARUS`, CUDA `sm_75+`, Lean 4 | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v1.4.2 AI-native language → C99 / AVX-512 `vpternlogd` / CUDA `lop3` / WGSL | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT), `XENO-PTE`, `XENO-LAZARUS`, `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-64` & `SPUR-TERNLOG` W^X JIT, `SPUR-KAN`, `XPv4` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-BIPRED-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Certified minimax kernels (Bernstein + exact rational) & `KILO-PDF` `/FunctionType 4` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel decoding `XENO` containers (`xeno_core.h`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |

---

## Honest limits

- CPU only. There is no universal performance advantage, and the benchmark table above shows where SpearVM loses.
- The fused GELU approximation has a documented maximum error around 2e-5 (the erf rational is certified `<= 1.472e-4` on [0, 3.5]; the full shipped GELU formula is certified `<= 3.6425e-4` inside the clamp plus a `1.93e-6` tail).
- Published Linux packaging needs a new release (PyPI 0.5.3 predates the bundled C source; the repo wheel now builds and runs in a clean-venv CI job).
- The transformer prototypes are measured on a 0.1M-parameter char LM at short context - the qualitative findings (linear-attention quality wall, spec-decode overhead) reproduce published results, but the absolute numbers do not transfer to scale. The 1M-parameter bench is 12 training steps: a plumbing and speed smoke, not a quality claim.
- The int8 KV cache (`kv8`) is a numpy reference with a proved score bound (75% certified argmax on random Gaussian data at dh=32, zero disagreements); it is not wired into MiniGPT inference and is not faster than fp32 - it is the memory path with an exactness certificate, the remaining rows must fall back to fp32.
- The BPE tokenizer is pure Python: encode is a lazy heap over adjacent pairs (O(n log n), exact same output as the naive scan, tested), 1486 kB/s at 512 merges on CI.
- bf16/fp16 is still not a full dtype path: there is one bf16 kernel (activations in the AVX2 GEMV, exact widening), verified against a scalar oracle - no bf16 storage, GEMM or backward pass, because there is no `avx512_bf16` hardware here to verify them against, and every number in this repo is measured.
- In the `SPUR-64` register VM/JIT (`src/spur_posix.c`, `examples/bench_native_vs_jit_posix.c`), `lse2` (`spur_k_lse2`) is implemented as `fmax(a, b)` rather than exact `logaddexp(a, b)` (max error `ln 2 ≈ 0.69315`). In the VM turbo benchmark, this shifts the cumulative checksum by roughly `-43%` compared with native `libm` (`+2.06M` vs `+3.63M`), so turbo speedups are NOT drop-in IEEE-equivalent to `logaddexp`.

---

## Documentation

- [`docs/MINI-GPT.md`](docs/MINI-GPT.md): the character LM, its training and generation.
- [`docs/AUDIT-F32-TRAINING.md`](docs/AUDIT-F32-TRAINING.md): f32 training precision audit.
- [`docs/USECASES.md`](docs/USECASES.md), [`docs/BENCH_ENCODER_E2E.md`](docs/BENCH_ENCODER_E2E.md): use cases and end-to-end encoder benchmarks.
- [`docs/CHAMPIONS_SUPERSPEAR.md`](docs/CHAMPIONS_SUPERSPEAR.md): comparison against superspear's audited kernels.
- [`docs/goal/findings.md`](docs/goal/findings.md): the cross-ecosystem synthesis report (surveys, mapping, ranked combos, measured prototypes); [`combos.md`](docs/goal/combos.md), [`mapping.md`](docs/goal/mapping.md) and [`PLAN.md`](docs/goal/PLAN.md) are its ledger; the source surveys are [`survey-xeno-family.md`](docs/goal/survey-xeno-family.md), [`survey-experiments.md`](docs/goal/survey-experiments.md) and [`survey-cortex.md`](docs/goal/survey-cortex.md).
- [`docs/README-technical-original.md`](docs/README-technical-original.md): the original technical notes.

---

## License

MIT. Support development on [Ko-fi](https://ko-fi.com/bahira).

## Ecosystem

Part of a four-repo pipeline (superspear -> SpearVM -> brainlab -> experiments). See [SYNERGIES.md](SYNERGIES.md); siblings: [SpearVM](https://github.com/bahira/SpearVM), [brainlab](https://github.com/bahira/brainlab), [experiments](https://github.com/bahira/experiments), [superspear](https://github.com/bahira/superspear).
