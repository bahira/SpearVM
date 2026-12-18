# Findings - cross-ecosystem technique synthesis

Milestone M5. Everything below was measured or read in a cited source; the
provenance of every number is stated. Companion files: `survey.md`,
`survey-forge-arch.md`, `survey-xeno.md`, `survey-superspear.md`,
`mapping.md`, `combos.md`, `PLAN.md`.

## What was delivered

Measured prototypes in the repo, each on its own CI-verified branch, plus
the analysis (survey -> mapping -> ranked combos): KV cache, linear
attention, speculative decoding, exact accumulation + Freivalds, linear
attention inside MiniGPT, the MLA latent cache, bounded local attention
(PHOTON-lite decoder) and a Bernstein certificate of the shipped erf
rational. The follow-up round added RoPE (sliding-window cache), trained
MLA bases + absorbed decode, a fused linear-attention C kernel, the
algebraic activation family with certificates, the GELU certificate,
orthonormal FWHT, certified BF16 tier pruning and the full PHOTON hierarchy
(one coarse level). A third round (infra) added the 10 must-have items: a
fused C attention kernel, GQA/MQA, an int8 KV cache with an exact score
bound and certified argmax, a top-k heap kernel, batched generation with
top-k/top-p sampling, a byte-level BPE tokenizer, a training recipe
(warmup/cosine, clipping, accumulation), a CRC32 mmap checkpoint container,
wheel packaging verified in a clean venv, and a ~1M-parameter scale bench
with a JSON perf registry.

| Deliverable | Status | What was verified | Residual risk |
|---|---|---|---|
| M1 Survey DeepSeek / MiniMax / Photon | done | mechanisms from the papers + web sources | paper-level, not reproduced here |
| M1 Survey kernel-forge / speararchitecture | done | numbers quoted with provenance; 3 sampled values re-checked by hand against the stored files | subagent timing figures may differ from this machine |
| M1 Survey xeno | done | FOULEK/Parseval absence re-grepped (0 hits), 66.29% ratio and the 5-lane bound comment re-checked in the repo | CUDA numbers are README claims of T4 runs |
| M1 Survey superspear | done | 92 ledger files, OP_COST pdiv=4, the "79 of 89" audit line and the 1.198 ns floor re-checked in the repo | the repo's own docs contradict each other on registry size (§8 of the survey) |
| M2 Mapping onto SpearVM bricks | done | every technique -> has/partial/missing with the file, for all 7 sources | the mapping is judgment; no code depends on it |
| M3 Ranked combos | done | 8 combos ranked with verification plans | ranking is judgment, not measurement |
| M4 KV cache (C1) | done | bit-exact vs full recompute (test atol 1e-12; CI logits diff 0.0); speedup 1.06-1.11x / 1.24-1.29x / 1.65-1.76x / 3.00-3.32x at ctx 32/64/128/256 | ctx > window falls back to recompute (documented) |
| M4 Linear attention (C2) | done | exact vs the quadratic definition (1e-12), finite-difference gradcheck of dq/dk/dv; speedup 1.75x / 3.44x / 6.97x / 14.61x / 26.76x at T=128..2048 | softmax arm is numpy, not the AVX2 kernel; quality not measured (C4) |
| M4 Speculative decoding (C3) | done | output identical to plain greedy (f64 K=1,3,5; f32 K=3; f32 K=2,4,8 within the window); acceptance 24.1/12.0/6.0%, speedup 0.59x/0.44x/0.29x (K=2/4/8) | negative speed result with this draft; exactness holds only inside ctx (follow-up retry below: still negative) |
| M4 Exact accumulation + Freivalds (C7) | done | order-free exact sums (50 permutations), P^-rounds false accept, audit O(1) on a correct product and >1e6 on a corrupted entry | exact path is a Python loop: a checker, not a hot path |
| M4 Linear attention in MiniGPT (C4) | done | gradcheck f64 at the same 1e-6 as softmax; quality A/B on CI: softmax 2.8056 vs linear 3.6037 mean loss (2 seeds) - the published short-T wall reproduced; 2-layer stack on CI: ss 2.7979 vs ls 3.6047 vs ll 3.6868 - one softmax out of two does not recover quality | the 8-layer 7:1 layout is expressible but beyond the bench budget; no fused scan kernel in this round (follow-up adds one) |
| M4 MLA latent cache (C6) | done | CI: f64 exact at full rank (4.11e-15 vs the full cache), absorbed projections (score cost T.r), per-rank error curve (1.67e-6 at dh, lossy below), cache 1-8x smaller | random untrained projections are destructive below full rank; no CPU speed win at this size (follow-up: trained bases + absorbed decode below) |
| M4 PHOTON-lite window (C5) | done (decoder primitive) | gradcheck f64, window=1 is the identity mask, truncated cache exact at 1e-12 and bounded; CI: quality full 2.8056 vs window 8 2.7514, decode at ctx 256 18.8 vs 28.2 ms | chunk encoder, converter and the two extra losses not implemented in this round; cache dropped once the window slides (follow-up implements PHOTON full + RoPE) |
| M4 Bernstein certificate (C8) | done | certified 1.472e-4 >= measured 2.337e-5 on [0, 3.5] (exact rational arithmetic, platform-independent); plain subdivision 7.7e5 (10 orders looser) | only [0, 3.5] certified; beyond the clamp the error is bounded analytically but not certified |

## Follow-up round (CI run on `6befcee`)

The follow-up implemented the items the first round left out or scoped out.
All numbers below are from the ubuntu CI run 50086711276 on commit `6befcee`.

| Deliverable | What was verified | Residual risk |
|---|---|---|
| RoPE sliding-window cache | `cached == uncached` asserted for learned and RoPE; ctx 256 / window 64 / 320 tokens / 2 layers d 128: learned cached 872.5 ms vs uncached 1682.0 ms (1.93x), RoPE cached 301.3 ms vs uncached 1974.3 ms (6.55x); RoPE cached is 2.90x faster than learned cached, which must recompute after the slide | RoPE is softmax-only and not combined with `kv_rank` (asserted in `__init__`) |
| Trained MLA bases + absorbed decode | absorbed decode 1.56x (r=8) / 1.51x (r=4) faster than the explicit latent path (max diff 2.1e-6 / 1.9e-6), but still slower than the full cache (51.0 ms vs 55.4 / 56.7 ms); quality at rank 4 (ctx 24, 120 steps, 2 seeds): full 2.7308, latent fixed 2.8156, latent trained 2.8235 | trained bases do NOT beat fixed random bases at this budget; the latent cache is a memory win, not a CPU speed win |
| Fused linear-attention C kernel | `spur_linear_attn_f32` matches the f64 reference to 1e-4 relative; CI: 0.09 / 0.16 / 0.30 / 0.58 / 1.14 ms at T=128..2048 = 87x / 183x / 351x / 714x / 1432x vs the numpy softmax arm (numpy linear: 1.84x..25.53x) | the softmax arm is still the numpy reference, not an AVX2 softmax kernel |
| 4-layer hybrid ratio curve | 60 steps, 1 seed, batch 16: `ssss` 3.2468, `lsss` 3.6037, `llss` 3.6014, `llls` 3.6047, `llll` 3.6345 - one linear layer anywhere in the stack dominates the loss; forward B=2 T=512: `ssss` 87.4 ms vs `llll` 70.9 ms | coarse budget (1 seed, 60 steps); the 8-layer 7:1 layout is still not run |
| Spec-decode retry | draft 360 steps (loss 2.7578) vs target 120 steps (2.6006); plain greedy 24.5 ms, cached greedy 15.8 ms; spec K=2/4/8: 42.9 / 56.6 / 100.7 ms = 0.57x / 0.43x / 0.24x uncached and 0.37x / 0.28x / 0.16x cached; acceptance 30.0 / 15.0 / 7.5% | still a loss: a better draft did not change the verdict; cached greedy is the baseline to beat |
| PHOTON full hierarchy (1 coarse level) | CI: PHOTON 2.7957 vs MiniGPT 2.7857 mean loss (2 seeds, 120 steps), 140601 vs 51001 params; KV cache at T=256: 22528 vs 131072 B (5.82x smaller); forward B=2 T=512: 28.4 vs 18.6 ms | one coarse level only; reconstruction / next-context loss weights fixed at 1.0 |
| Certified tier pruning (xeno) | 0 disagreements (10 classes x 64 dims x 2000 samples); certified fraction at k=0..7: 0 / 0 / 1.0 / 18.8 / 49.5 / 76.6 / 92.2 / 100.0% | synthetic Gaussian weights; real model weights may certify less |
| Activation fast-slot + algebraic certificates | call floor 0.29 us (0.004 ns/elem); `gelu_erf` champion 0.963 ns/elem (Linf 2.05e-5, ALU 27); `gelu_quintic` 0.656 ns/elem, Linf 1.74e-2, ADMIT unresolvable (<3 sigma); rational gelu/silu reject (9.21 / 8.17 ns/elem, Linf 5.10e-2 / 7.53e-2); certificates: gelu rational <= 0.20082, phi rational <= 0.014237, shipped gelu_erf formula <= 3.6425e-4 inside the clamp + 1.93e-6 tail | rational activations are numpy, not C; the gate is a measured heuristic (medians, <3 sigma unresolvable) |
| Orthonormal FWHT | self-inverse, preserves L2 norm and inner products, zero-pads to a power of two, dtype preserved | not wired into a model yet |

## Infra round: the 10 must-have items (CI run on `691f4f7`)

All numbers from the ubuntu CI run on `691f4f7` (`suite`, `bench-ab`,
`package` jobs). Asserts run in `tests/` (7 new test files).

| Item | What was verified | Residual risk |
|---|---|---|
| 1. Fused C attention kernel | `spur_attn_f32` (causal, `t_past`, `start`, window, GQA, optional probs, OpenMP over B*H): max diff 6.6e-7 vs numpy; forward B=4 T=128 H=4 dh=32 0.8 vs 5.6 ms (6.59x); cached single-token decode T_all=256 0.02 vs 0.26 ms (12.94x); MiniGPT f32 kernel vs f64 numpy logits max diff 7.1e-7 | dh <= 64; f64 stays numpy; probs buffer allocated only when `want_probs=True` |
| 2. GQA/MQA | `MiniGPT(n_kv_heads=h)`; hkv=4/2/1: params 53856/49760/47712, KV cache at ctx 256 131072/65536/32768 B (2x/4x smaller); f64 gradcheck per config, cache == recompute, npz + mmap roundtrip; rejects `heads % hkv != 0` and GQA + `kv_rank` | softmax-only; no quality-vs-hkv curve measured at scale |
| 3. int8 KV + certified argmax (xeno `ub_t`) | `spur_math/kv8.py`: 36 B/value vs 128 at dh=32 (3.56x smaller); score bound >= measured error (max 0.0289); certified argmax 75.0% of rows, 0 disagreements; output bound >= error | numpy reference, not wired into MiniGPT inference, no speed claim; 25% of rows not certified (fall back to fp32) |
| 4. Top-k heap kernel | `spur_topk_f32`: O(n log k) k-heap, deterministic ties by smaller index (matches stable argsort), NaN skipped, pads missing slots with (-inf, -1); drives `top_k` sampling | scalar C, no SIMD; k clamped to [0, n] |
| 5. Batched generation + top-k/top-p | `generate_batch` equals one `generate` per seed exactly (equal lengths batched, mixed lengths individually, cached/uncached, RoPE+window); `top_k=1` == greedy argmax verified by hand replay; `top_p` tiny == greedy, `top_p=1` == plain | top_p top-k exist only for sampling; no beam search |
| 6. Byte-level BPE | 512 tokens on 30.3 kB docs -> 16358 ids, 1.85 B/token; train 1.5 s; heap encode 1486.2 kB/s (1.3 ms for 2 kB, 84x the naive scan with identical ids - asserted against the reference on random and real data); exact roundtrip incl. invalid UTF-8; deterministic; JSON save/load; MiniGPT trains on its ids | pure Python, no C kernel |
| 6b. `.xnt` interop (xeno container) | `spur_math/xnt.py`: writes/reads XNT1 exactly as `qwen4_xnt.py` does (magic, u32 LE header len, JSON `shard`/`entries`, raw blobs with `offset`/`stored_len`/`sha256`); zero-copy `np.memmap`; unknown magic refused by name, bf16 entries refused by name, truncation detected. Verified locally against xeno's own reader (`_open_shard` + `iter_xnt_tensors` on `XENO-2765` + xeno_py); the CI copy of the test skips it (repo not on the runner) but covers the format-level roundtrip | only `method == "raw"` entries: the XENO-compressed bf16 codec is not ported |
| 7. Training recipe | `lr_at` (linear warmup + cosine, min_ratio), `grad_norm`/`clip_grads` (global norm, in place), `train_step_accum`: accumulation=1/2/4 gives the same loss and params within 1e-5 | no LR-schedule A/B quality run at scale |
| 8. mmap checkpoint container | 64-byte header magic `SPURCKPT` + header CRC32 + JSON index + payload CRC32; zero-copy `np.memmap` views; bad header/CRC/truncation raises ValueError; `check=False` fast path; MiniGPT `save_mmap`/`load_mmap` bit-identical logits, still trainable | single-file container, no compression; header little-endian, array dtypes stored in their own byte order (no conversion) |
| 9. Packaging | `package` job: `python -m build --sdist --wheel`, wheel installed in a fresh venv, imported from `/tmp` (not the checkout), compiled `spur_math/src/spur_kernels.c` with gcc, ran gelu/attn_kernel/topk/MiniGPT | Windows wheel still ships the local MinGW DLL; PyPI publish is a separate manual step |
| 10. Scale-up + perf registry | `bench_scale.py`: 986,745 params (d=128, 4 heads, hidden 640, 4 layers), ctx 256: 12x2x256 train 1.0 s (6262 tok/s), loss 5.4304 -> 3.6629; cached decode 32 tokens 35.4 ms (903 tok/s); JSON line uploaded as `perf-registry` artifact | 12 steps on a char LM: plumbing/speed smoke, not a quality claim |

## Infra round 2: the xeno-family top picks (CI runs 50159726342 on `b224905` and 50166317243 on `77108c6`)

From `survey-xeno-family.md`. Both runs are green (381 passed / 2 skipped, then 379 passed / 10 skipped - the extra skips are the xeno-repo-only tests). The
numbers below are either copied from a run's log or asserted by a test that
runs in it; figures that are only asserted are written as what the test proves.

| Item | What was verified | Residual risk |
|---|---|---|
| BF16 x FP32 AVX2 GEMV (`spur_gemv_bf16a_f32w`, `gemv_bf16a_f32w`) | the widening matches an independent scalar formula on 2000 random bit patterns (incl. +/-0, inf, NaN); the GEMV matches a float64 matvec at 1e-5 for shapes with and without a non-multiple-of-8 tail; wrong x length raises | no speed claim measured yet |
| Exact lazy sampler (`spur_math/sampling.py`) | exact integer law (200k draws within 4 sigma), 0 evaluations when bounds are tight (squeeze), ~1 evaluation/draw otherwise, works on a memmap checkpoint; cap forces the dense path | zero-weight items never drawn but their upper bound is still probed |
| Kulisch exact f32 sum (`spur_kulisch_sum_f32`, `kulisch_sum`) | exact flag is a proof (two-sum invariant): when True the double equals the Fraction sum (and fsum); `[1e16, 1, -1e16, 1] -> 2.0` exact; `2^60 + 2^-60` flagged inexact; NaN/Inf explicit | a non-finite residual is reported as not exact, never wrong-exact |
| Quality gate (`spur_math/quality.py`) | identity quantizer gives ratio exactly 1.0; a 1-bit-mantissa quantizer keeps cosine > 0.99 while PPL ratio > 1.2 (the xeno lesson: cosine does not bound quality); deciles decrease with magnitude; killed fraction equals the hand count; swap does not mutate the model | ratio margin depends on the short deterministic training run |
| Margin certificate (`spur_math/margins.py`) | 375 exhaustive configurations cross-checked against brute force (a cert exists exactly when one class wins every completion); tampered certs rejected; ties never certified | O(C^2 d) certify, fine for small C |
| Top7-3Bit codec (`spur_math/bf16_codec.py`) | bit-exact roundtrip (random, skewed, all-zero, non-multiple-of-8, NaN/Inf patterns); LUT ascending and truly the 7 most frequent exponents; raw fallback when not smaller; truncated payload raises | shape is metadata, not counted in the size |
| GGUF reader (`spur_math/gguf.py`) | hand-built v3 file roundtrip (metadata scalars/arrays/strings, F32/F16/BF16 tensors, memmap views, non-default alignment); bad magic/version, quantized type by name, truncation all raise | a hand-built file only verifies our reading of the spec |
| GGUF sidecar (`spur_math/gguf_sidecar.py`) | CI: `GGUF 147584 B -> sidecar 126054 B (ratio 0.854)`, one bf16 tensor compressed, `rebuild sha256 ok: True`, pack/unpack 3.7 ms; quantized tensors and a no-tensor file roundtrip raw; a corrupted sidecar byte is rejected by the CRC | BF16 entries only; no real llama.cpp model on the runner |
| Content-addressed JIT cache (`spur_math/_jit.py`) | the digest tracks source and header bytes (unit test on a temp tree); the cached build is reused; the shipped wheel library is the fallback without a compiler | SPUR_CACHE_DIR shares one directory between concurrent builds (atomic rename) |
| BF16 dtype (`spur_f32_to_bf16`, `spur_bf16_to_f32`, `spur_gemv_bf16a_f32w_backward`) | widening exact on all 65536 patterns; RNE narrowing equals xeno_py's `(u + 0x7FFF + ((u >> 16) & 1)) >> 16`, ties to even; backward matches the analytic gradient and finite differences; a bf16-storage MLP (activations and weight copies bf16, master weights f32) halves its loss in 60 steps; GEMV speed 0.53x / 0.96x / 0.95x / 0.12x vs numpy BLAS for 1024x1024 / 4096x1024 / 1024x4096 / 8x65536 (slower, weight-bandwidth bound at 20-68 GB/s) | bf16 is storage, not a compute dtype: no bf16 backward through a whole model |
| `.xnt` bf16 entries | read and write through xeno_py's v7 codec when installed (roundtrip verified locally on the user's machine), injected codec tested on CI, refused by name without either | the codec itself is xeno's C library, not ported |
| Real model end to end (`model-e2e` job) | Qwen2.5-0.5B-Instruct q4_k_m (491,400,032 B) downloaded on CI: sidecar 491,441,600 B (ratio 1.0001 - nothing to compress in a quantized model), rebuild sha256 exact; llama.cpp b13368 runs the rebuilt file with identical generated text; 28.61 vs 29.13 tok/s (32 tokens, 1 thread) | one model, one prompt, 32 tokens: throughput is indicative, not a benchmark of llama.cpp |
| Safetensors + `.xnt` on the real model (`model-e2e` job) | every one of the 291 dequantized tensors (630,167,424 elements) round-trips exactly through `spur_math/safetensors.py` (4,072,657,840 B, the f32 expansion of a q4 model) and through `.xnt` with per-entry sha256 verification (4,072,700,623 B) | the containers are validated against our own writer/reader plus the official safetensors library in unit tests; the real-model leg proves exactness, not HF interop of every dtype |

## Infra round 3: the must-have top 10 (branch `audit/combo-exact-attn`)

Ranked by (value x verifiability) / effort. Each row is asserted by a test in
the suite; the CI run on the pushed commit re-verifies them on ubuntu.

| Item | What was verified | Residual risk |
|---|---|---|
| GGUF quantized decoders (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K) | Q8_0 at d=1 equals the int8 payload; Q4_0 and Q5_0 against independent per-element formulas; Q4_K/Q6_K against an elementwise reference written from llama.cpp's `dequantize_row_*`; a non-block-multiple tensor raises; the real Qwen q4_k_m is fully read in `model-e2e` (291 tensors, 630167424 elements - the exact total the Hugging Face metadata announces) | the bit layouts are a port of ggml-quants.c, not cross-checked against llama.cpp's binary output |
| int8 KV inside MiniGPT (`kv_int8=True`) | the cache is >3x smaller (int8 codes + one f32 scale per row), logits drift < 0.5 vs the f32 cache with the same top-1, incremental decode equals the full forward within the bound, works with RoPE + window, rejects `kv_rank` and mixed attention | approximate: bounded, not bit-exact; per-row certification is not done inside the model |
| Ellipsoid block bound (`kv8.block_ub`) | every mode (l1/ball/ellipsoid) dominates the exact max exhaustively; the ellipsoid is ~1.6x tighter than L1 on an anisotropic block; an unknown mode raises | the ellipsoid costs about the scores it replaces (printed by `bench_attn`); the ball wins on rank-1 blocks |
| Exact election rule | `certified_argmax` with a deliberately over-estimated probe never certifies a wrong winner, while the bare probe argmax misses the exact winner on the same data (the I-09 pitfall) | documented: an election without the certificate is still unsafe |
| VNNI i16 x i8 exact dot (`spur_dot_i16_i8`) | exact int64 vs the numpy reference over 13 lengths (tails, 8192 and 8193) and 200 random protocol cases; extreme values at the int16/int8 limits | the VNNI path is compiled but not executed on a non-VNNI machine (`has_vnni()` False here) |
| MoE MLP with a top-k router (`spur_math/moe.py`) | top-1 equals the best expert, top-n equals the dense mixture, indices equal stable argsort, f64 gradcheck (which caught a gate double count in dx), load sums to 1 and is deterministic | the router is differentiable through the gates only (standard MoE) |
| Exact-invariant battery (`tests/test_invariants.py`) | MLA absorbed vs latent 1.33e-15, chunked CE vs f64 4.44e-16, scan vs sequential 0.0, RoPE vs rotation matrix 1.11e-16, int8 err/bound 0.516 with 0 argmax disagreements, fused kernel vs numpy 1.09e-7 | fixed seeds: margins are measured, not proofs |
| HF BPE vocabulary loader (`ByteBPE.from_hf`) | equals a hand-built ByteBPE on a synthetic GPT-2-style vocab, exact roundtrip on text and all 256 bytes, a merge at a wrong id raises, special tokens documented as ignored | not exercised on a real GPT-2 vocab.json |
| int8 shortlist + adaptive-K exact rescore (`spur_math/shortlist.py`) | certified rows never disagree with the full exact argmax, K doubles on an adversarial row and still finds the exact max, a fixed K fails that row (the N-06 lesson pinned), with `Kmax` capped it says certified=False honestly | doubling is global: one hard row over-allocates K for the other pending rows (cost, not correctness) |
| Cross-ISA invariant protocol (`tests/test_isa_invariant.py`) | the same property test runs against whichever path the CPU dispatches to; exact equality with the int64 reference is the pass criterion for any ISA |

## Infra round 4: the omega-inference leftovers + CORTEX transfers (branch `audit/combo-exact-attn`)

| Item | What was verified | Residual risk |
|---|---|---|
| Support/CDF certificates (`spur_math/support_cert.py`) | 250 exhaustive boxes (n=4, weights 0..3) cross-checked against brute force for every top-k subset, nucleus subset at p in {1/4, 1/2, 3/4, 1} and every (j, u) inverse-CDF pair, both directions (no false certificate, complete when brute force agrees); a one-off 2000-box run passed | nucleus math assumes nonnegative masses; `p == 1` means the untruncated support |
| Deterministic counter gate (`spur_math/counters.py`) | a regressed counter raises naming it; equal/improved passes; tol absorbs a small increase; missing counters are ignored; `--update` rewrites the baseline; the CLI exits 1 then 0 | counters must be numbers; the gate is only as good as the counters fed to it |
| Adaptive acquisition (`MarginModel.acquire`) | correctness vs the dense argmax and `verify()`; retained values never re-read, invalidated ones exactly once; deterministic. Measured (300 seeds, 4 classes x 6 features): fixed 6.0000 vs greedy 5.9933 mean reads | the ~18x from omega-inference does NOT transfer: on dense random integer models almost every feature must be read, greedy saves ~0.1-1% (never worse); larger only on sparse weights (~11%, scratch probe) |
| Missing GGML decoders (`gguf.py`: Q2_K, Q3_K, Q5_K, IQ4_NL, MXFP4) | each against a per-element reference written from llama.cpp's `dequantize_row_*` (Q2_K/Q3_K/Q5_K) or the ggml LUTs (IQ4_NL/MXFP4) - 10 formats total | layouts are a port, not cross-checked against llama.cpp's binary output |
| Statistical core (`spur_math/stats.py`) | permutation floor 1/(n_perm+1), ~5% of noise tests below 0.05 over 20 seeds; Haar Q^T Q = I at 1e-12; Holm classic example matched by hand; Wilson vs scipy at 1e-8; McNemar vs `scipy.stats.binomtest` | permutation is Monte Carlo (seed-deterministic); Holm rejects on `<= alpha` |
| XL pilot (`src/xl/`, `examples/bench_xl.py`) | xeno-lang's `attention_f32` compiled to C99 by its own `xlc`, run via ctypes: parity max abs **4.8e-07** vs a float64 numpy reference and **7.2e-07** vs `spur_attn_f32`, causality holds (perturbed future keys change nothing); on the CI runner XL does **9.0 GFLOP/s** vs our kernel **23-26 GFLOP/s** hot (17 locally) - XL is ~2.5-4x slower, not faster; the alternating A/B first reported 1.6 GFLOP/s for our kernel, traced to OpenMP pool sleep after the ~1 ms XL gap on an oversubscribed runner (`OMP_WAIT_POLICY=ACTIVE` restores 23.1) | one kernel, one shape (4x128x64); a microbench, not a language benchmark |
| Spectral audit (`spur_math/spectral.py`) | isotropic pr_ratio 1.001; rank-4 data 0.057 (0.060 z-scored, 0.032 ablated); all-zero activations -> 'erased', NOT 'collapsed'; a thin shell -> 'collapsed'; `strict_full_rank` False when N <= d | Fisher SNR is mean-to-dispersion; `mp_eigs` is a draw, not the analytic density |

## The honest lessons

1. **The KV cache is the foundation.** Every technique surveyed (MLA,
   lightning attention, PHOTON hierarchy) attacks KV-cache memory traffic;
   SpearVM had none. The cache is bit-exact against full recompute and pays
   off increasingly with context (3x at ctx 256, growing).
2. **Linear attention wins on pure speed, and the win is structural.** O(N)
   against O(N^2) on the same numpy stack: already faster at T=128 and
   25.5x at T=2048, and the fused C scan kernel reaches 1432x (1.14 ms).
   The published caveat (quality degrades at short T, hybrid recovers) is
   not contradicted by anything measured here: 1:1 did not recover it, and
   a 4-layer curve showed one linear layer anywhere dominates the loss
   (>= 3.60 vs 3.25 for `ssss` at 60 steps) - the hybrid ratio needed is
   higher than 3:1.
3. **Speculative decoding is exact but not automatically faster.** The
   draft can never change the output (proved by the tests), yet even with a
   3x longer-trained draft and against the fair cached-greedy baseline the
   overhead dominates: 0.37x at best (K=2). A negative result worth
   keeping: the recipe needs a good draft and an expensive target, not just
   the algorithm.
4. **Mixing linear and softmax is not a free lunch either.** One softmax
   layer out of two does not recover softmax quality (CI: 3.58 vs 2.75),
   and the PHOTON window costs nothing at short context (2.72 vs 2.73)
   while bounding the cache 8x. The full PHOTON hierarchy keeps quality
   parity (2.7957 vs 2.7857) and cuts the cache 5.82x at T=256, at the cost
   of a slower forward (28.4 vs 18.6 ms) and more parameters. RoPE closes
   the stale-cache limitation: cached RoPE generation is 6.55x faster than
   uncached and 2.90x faster than learned positions, which must recompute
   once the window slides.
5. **Rigor pays, and the gate is honest about noise.** The shipped erf
   rational's error is *proved* <= 1.472e-4 (measured 2.337e-5), where
   plain interval arithmetic could only say 7.7e5; the GELU formula is
   certified <= 3.6425e-4 inside the clamp plus a 1.93e-6 tail. On the
   fast-slot bench the floor is 0.004 ns/elem, `gelu_erf` is the champion
   at 0.963 ns/elem, the quintic is within noise of it (<3 sigma: ADMIT
   unresolvable), and the rational activations lose on both error and
   speed. Certified BF16 tier pruning certified up to 100% of samples at
   k=7 with zero disagreements - a proof-backed pruning rule, not a
   threshold guess.
6. **Infrastructure is where the wins are cheap.** The fused C attention
   kernel removes the per-head Python overhead: 6.59x forward vs numpy and
   12.94x on cached decode (single token, T_all=256), at 6.6e-7 max diff.
   GQA shrinks the KV cache 2x/4x with exact shadows of the softmax path.
   The xeno bound idea transfers as-is: an int8 KV cache 3.56x smaller
   whose score error is provably under the bound, certifying 75% of argmax
   rows with zero disagreements - and honestly leaving 25% to an fp32
   fallback. The negatives are kept too: int8 KV is numpy-only with no
   speed claim, BPE encode is pure Python (~17.7 kB/s), and the 1M-param
   bench is 12 steps - a speed smoke, not a quality claim.
7. **The xeno family is a transfer kit, not a runner.** No repo of the
   family executes a real pretrained model without llama.cpp or PyTorch, so
   there is nothing to port for a model runner - but the small exact
   machinery transfers: a bf16 activation path that works on plain AVX2,
   envelope sampling over mmap, Kulisch exactness in C, integer decision
   certificates, and a lossless GGUF sidecar (ratio 0.854, sha256-exact
   rebuild on CI).

## What was NOT done (and why)

- bf16/fp16 kernels: no avx512_bf16 hardware to verify them (repo rule:
  every number measured).
- The 8-layer 7:1 hybrid layout (C4): expressible (`attn` patterns) but
  beyond the bench budget; the 4-layer curve is the small-scale stand-in.
- A trained MLA at scale: `train_bases=True` works and is gradchecked, but
  at the 120-step budget trained bases did not beat fixed random bases
  (2.8235 vs 2.8156, both above full 2.7308). Real MLA training needs a
  longer schedule.
- Nested multi-level PHOTON hierarchy: the prototype implements one coarse
  level (chunker, converter, local decoder, 3 losses); deeper levels and
  the paper's throughput optimizations are not implemented.
- Rational activations in C: they are numpy-only and already rejected by
  the fast-slot gate (worse error, slower) - not worth a C port.
- FWHT in a model: the orthonormal transform is tested but not wired into
  any layer.
- MoE and DSA sparse attention: still out of scope - the top-k heap kernel
  they need now exists (`spur_topk_f32`), but neither is implemented.
- int8 KV inside the model loop: the bound and certified argmax are a
  reference implementation in `spur_math/kv8.py`; wiring it into MiniGPT
  inference (with fp32 fallback on uncertified rows) is the next step.

## Reproduce

    python -m pytest tests/test_transformer.py tests/test_linear_attn.py tests/test_spec_decode.py tests/test_exact.py tests/test_certify.py tests/test_activations.py tests/test_fwht.py tests/test_certified.py tests/test_photon.py tests/test_attn_kernel.py tests/test_gqa.py tests/test_kv8.py tests/test_tokenizer.py tests/test_train.py tests/test_checkpoint.py tests/test_generate_batch.py -q
    python examples/bench_kv.py
    python examples/bench_rope.py
    python examples/bench_activations.py
    python examples/bench_certified.py
    python examples/bench_linear_attn.py
    python examples/bench_spec.py
    python examples/bench_hybrid.py
    python examples/bench_mla.py
    python examples/bench_photon.py
    python examples/bench_photon_full.py
    python examples/bench_attn.py
    python examples/bench_tokenizer.py
    python examples/bench_scale.py perf_registry.json

Branches: `audit/kv-cache`, `audit/combo-linear-attn`, `audit/combo-specdecode`,
`audit/combo-exact-attn` (each stacked on the previous one; CI green on each).
The follow-up round is on `audit/combo-exact-attn` at `6befcee`; the infra
round (10 items) is on the same branch at `691f4f7`.
