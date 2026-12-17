# Survey - xeno family repos: what SpearVM can reuse

Inputs: `omega-inference`, `experiments`, `xeno-u`, `xeno-llamacpp`, `xeno-jepa`,
`xeno-audit-cli` (bahira). Method: local checkouts read in full by four parallel
surveys (xeno-u, xeno-llamacpp, xeno-jepa, omega-inference), each cross-checked
against SpearVM's tree; findings spot-checked afterwards against the sources.
Status is has / partial / missing **in SpearVM**.

Provenance of every number: it is the source repo's own claim (README, docs or
test output) unless marked **[reproduced here]**. Reproduced in this pass:
`gcc -O2 -mavx2 -mfma xeno_verify.c && ./xv` ->
`[XENO-VERIFY] N=1048581 | Parity=TRUE | Top7-3Bit=74.60% | Shannon=65.78% | exc=20461 | Freivalds=(1,0)`
`[VERDICT] PASS` (matches docs/VERIFIED.md; throughputs differ as xeno's docs warn).

## xeno-u (C99/AVX2 CPU-inference toolkit: exact pruning, BF16 codecs, algebraic verification)

| Technique | Status | Mechanism + evidence | Number (source) |
|---|---|---|---|
| Kulisch exponent-bucket exact sum in C | partial (SpearVM has only the Python `Fraction` version) | 256 int64 buckets by f32 exponent, folded once with `ldexp` (`xeno_omega_complete.c:388-408`); the fold loop is `e < 255` (`:401`) so NaN/Inf are silently dropped - must be handled explicitly | `[ALGEBRA] Kulisch=3.141593 (err=0.0e+00)` (docs/VERIFIED.md:166) |
| Freivalds over F(2^61-1) on BF16 matvec | partial (Python `freivalds_verify` on ints only) | exact BF16 embedding, `r^T(Wx) == (r^T W)x`, one-bit forgery test (`xeno_verify.c:128-183`) | false accept `1/p = 4.34e-19`; 1000/1000 honest accepted, 0/1000 forged (docs/VERIFIED.md:75,79) |
| Top7-3Bit BF16 codec + Shannon audit | missing (`.xnt` is raw-only) | top-7 exponent LUT + 3-bit codes, raw sign/mantissa plane, CSR exceptions; AVX2 decode via `pshufb`/`mullo` (`xeno_verify.c:34-126`) | `Top7-3Bit=74.60%` vs `Shannon=65.78%` **[reproduced here]**; worst tensor 106.54% (VERIFIED.md:55); decode is a size win, not a speed win (1.35 GB/s, VERIFIED.md:151-156) |
| Certified pruning: Parseval-16D prefix + box/ball + batched triangle | partial (one bound family in Python) | orthogonal FWHT-64, 16D Hadamard prefix, int8 centroid/radius bounds with query-quantization error, batch triangle (`xeno_omega.c:420-583`) | `Att_open=0.786%`, `FFN_open=1.588%` (VERIFIED.md:106); negative: real lm_head `0.91x` (VERIFIED.md:120) |
| Windowed softmax logZ / Neff with fp64 parity gate | missing | second pass around `cutoff = m_best - 28`, `logZ`, `Neff`, gated vs dense fp64 (`xeno_macro_dinkelbach_1m.c:425-470,614`) | header claims 1e-6, code enforces 1e-4 (`:8` vs `:614`) |
| Deterministic metrics separated from timing; paired sign test + bootstrap CI | partial (median benches only) | workflow greps parity/ratio lines; paired runs, exact binomial sign test, 95% bootstrap CI (`docs/goal/paired-stats.md:4-18`) | median `1.79x` CI `[1.21, 2.80]` (paired-stats.md:10-11) |
| Horizon-Jump honesty check | has (equivalently) | `docs/goal/horizon_check.c` shows an exact verifier costs one exact step per accepted token; xeno counts `HORIZON_L` tokens when `Neff < 512` (`xeno_omega.c:799`) | verdict line in `horizon_check.c:126-128`; keep horizon-counted throughput out of SpearVM metrics |

Top 3: Kulisch bucket sum in C (makes "exact accumulation" true in the C kernels);
Freivalds certificate in C on real GEMM output; Top7-3Bit codec for `.xnt` (size win,
verified by memcmp parity).

## xeno-llamacpp (6/8-bit exponent-LUT weight types for ggml + sidecar + PPL harness)

| Technique | Status | Mechanism + evidence | Number (source) |
|---|---|---|---|
| Weight-swap PPL gate | missing | dump f32 weights, quantize->dequantize in C, copy back, `exp(cross_entropy(logits[:-1], ids[1:]))` (`ppl_xeno_q6q8.py:44-83`) | PPL 31.387 -> q8 466.387 (14.86x) / q6 706.148 (22.50x) (README.md:63-66) |
| Error diagnostic: magnitude deciles, killed weights, LUT coverage | missing | per-decile relative error, `(orig!=0)&(dq==0)`, LUT dump (`diag_xeno_q6q8.py:32-42`) | rel. err ~2-3% (Q8), ~8-11% (Q6); LUT covers only exponents 112-126 (README.md:68-71) |
| GGUF tensor-table reader without llama.cpp | missing | magic/version/ntensors/nkv parse, alignment (default 32), `data_start=align_up(infos_end)`, spans (`xeno_sidecar.c:226-269`) | 144.6 MB Q4_K_M tensor roundtrips (README.md:25) |
| Sidecar container: foreign base untouched, 4 KiB alignment, sha256 on reuse | partial (`.xnt` has per-entry sha256 but no alignment) | `magic "XENOSC1\n" | u64 JSON len | JSON | pad 4 KiB | data` (`xeno_sidecar.c:1-21`), unpack verifies every entry (`:151-201`) | 2-entry roundtrip bit-exact, corruption rejected (`:314-331`) |
| Exponent-LUT 6/8-bit weight codec | missing | top-15 exponent LUT, code 15 = escape, `[code:4|sign:1|mant]` per group (`xeno_q6q8.h:24-87`) | Q6 6.0 b/w, Q8 8.0 b/w (README.md:32-35, asserted in `test_xeno_types.c:27`) |
| Negative: weight cosine does not bound quality | partial | 0.9997 cosine with 14.86x PPL blow-up - only the end-to-end test saw it (README.md:68-73) | cos 0.9997 -> 14.86x |
| AVX2 LUT decode in registers | missing | broadcast LUT, `pshufb` nibble->exponent, rebuild float bits, FMA (`xeno_ggml_types.h:106-128`) | Q8 dot vs scalar 9.0e-7; Q6 has no AVX2 kernel (README.md:48,86) |

Top 3: the PPL gate (a measured quality gate SpearVM can run in numpy on MiniGPT);
the decile/killed-weight diagnostic; the GGUF reader. The implementation is
prototype-grade: dead alignment loop (`:130-134`), leak on the unpack error path
(`:195-197`); copy the ideas, not the code.

## xeno-jepa (inference JEPA + SIGReg regularizer)

| Technique | Status | Mechanism + evidence | Number (source) |
|---|---|---|---|
| BF16-activation x FP32-weight GEMV on plain AVX2 | missing (bf16 documented as not implemented) | load u16 -> `cvtepu16_epi32` -> `slli 16` -> cast to f32 -> FMA with f32 weights (`core/xeno_jepa.c:16-40`, shift at `:26-29`) - BF16 activations without `avx512_bf16` | tolerance `2e-5*(1+|ref|)` (`tests/test_jepa_native.c:20`) |
| SIGReg covariance-isotropy loss | missing | `||Cov(Z)-I||_F^2 / d`; native double accumulation over the upper triangle, 2x off-diagonal (`core/xeno_jepa.c:83-112`); oracle via raw moments (`tests/test_jepa_native.c:30-45`) | parity tol `1e-3*(1+|ref|)` (`tests/test_native_dispatch.py:102`) |
| Two-level exact search: int8 box bound U centroid-ball bound, 16-key chunks in 256-key superpages | partial (`kv8` has the int8 bound, no hierarchy) | per-chunk AABB int8, query int16, `madd_epi16`; `UB = min(box+margin, c.q + ||q|| r 1.0001 + margins)` (`core/xeno_xpv4_world.h:99-189`), prune + exact re-rank (`:236-274`) | 99.61% clustered vs 0% uniform pruning (`docs/NEXT-STEPS.md:24-28`) |
| Gibbs / softmax-expectation pruning with error-derived log tolerance | missing | prune when `beta*(ub - s_max) < log(1e-11/n_states)` (`core/xeno_xpv4_world.h:276-316`) | max err `< 1e-5` asserted (`tests/test_xpv4_world.c:155`) |
| BF16 top-15 exponent codec | missing (refused by name in `xnt.py`) | ascending top-15 LUT + 4-bit code, escape code 15 (`xeno_jepa/__init__.py:12-53`) | bit-exact roundtrip asserted (`tests/test_native_dispatch.py:31-38`) |
| Content-hash cached, compiler-optional native build | partial (`_jit.py` has no content hash, raises without compiler) | SHA-256 over platform + compiler + flags + sources; `None` fallback without compiler (`xeno_jepa/_native.py:54-103`) | digest key `_native.py:84` |
| Negative: no EMA / target encoder / predictor loss | n/a | not found anywhere in `core/`, `xeno_jepa/`, `tests/`; doc drift: header `core/xeno_jepa.h:15` contradicts `core/xeno_jepa.c:83` | trust code + tests over comments |

Top 3: the BF16xFP32 AVX2 GEMV (the one bf16 path that works on SpearVM's hardware);
SIGReg as an anti-collapse regularizer; the two-level bound search (composes
`kv8` + certified argmax + top-k, but pruning is data-dependent - measure per
distribution before any speed claim).

## omega-inference (pure-Python exact integer decision certificates)

`src/omega_inference/core.py` is the whole library (300 lines).

| Technique | Status | Mechanism + evidence | Number (source) |
|---|---|---|---|
| Integer margin-table decision certificate with re-checkable `verify()` over an input box | partial (error-bound argmax exists, no certificate object) | pairwise margins updated per feature from `[lo,hi]`, fixed tie rule, `certify`/`verify` recompute (`core.py:21-25,82-108`) | d=64 C=32: 79.7 ms pure / 9.50 ms numpy / 0.194 ms XL (docs/goal/xl-benchmarks.md:12) |
| Envelope-based lazy categorical sampler + two-level page envelope over mmap weights | missing | proposal/accept/squeeze without evaluating, capped dense fallback (`core.py:259-283`); page table in RAM, one mmap page per draw (`examples/on_device_exact_sampling.py:70-95`) | p50 613.9 ms dense -> 2.8 ms lazy, ~220x (docs/goal/experiments.md:130-133) |
| Top-k / top-p support certificate + inverse-CDF certificate | missing | rank-separation key `(n+1)*v+n-i` + box inequalities; grid membership (`core.py:253-257,285-300`) | all 49152 truncated comparisons agree with dense (papers/Certified_Stochastic_Inference.tex:49) |
| Adaptive acquisition: incremental margins, greedy order, retained/invalidated reads, erasure resistance | missing | O(C^2) margin update (`core.py:133-138`), greedy (`:110-156`), erasure-resistant cert (`:167-176`) | 59,696 ms -> 3,316 ms at 614 reads, ~18x (experiments.md:38); greedy -19.4% reads (experiments.md:25) |
| Deterministic counter baseline as CI gate | partial | `core_microbench.py --baseline --check` exits 1 on a read-count regression (`benchmarks/core_microbench.py:103-130`) | no timing involved; `benchmarks/core_baseline.json` |
| Bounded ensemble early stopping (`expert_argmax`) | partial | `min(box,ball)` bound, lazy evaluation, incremental slack (`core.py:178-251`) | 4% fewer evals (experiments.md:18); trained heads 97-99% saved but 0.6-0.7x wall-clock (experiments.md:62); real LM head certified 0 of 8 shards (experiments.md:79) |
| Guarded int64 fast path with exact fallback | partial (always-exact `Fraction` buckets) | conservative magnitude guard then int64 or bignum (`core.py:52-81`) | numpy fast path ~20-44x (README.md:9); I128 0.194 -> 1.303 ms, 6.7x slower (xl-benchmarks.md:50) |

Top 3: the integer margin-table certificate; the envelope sampler over mmap
checkpoints (same law, one page read); the support/CDF certificates that make
top-k/top-p truncation exact and checkable.

## experiments (remote, README-level only - not on this machine)

Measured-experiment lab (compression, attention indexing, latent transfer). Worth
cloning for a real survey. README headline rows relevant to SpearVM:

- XPv4 argmax on real Q,K,V: 4/16 int8 -> 0/16 int4 -> **16/16 exact with FP32 rerank
  (5.6x)** - the same "certified selection + fp32 fallback" design as `kv8`.
- XENO BF16 ratio model `ratio = P*(0.5 + H/16 + 0.0031 + 1.5p)` predicts all 11
  sources within 0.0011.
- **Negative**: their dual-bound pruning kernel is **6.8-16.6x slower** than brute
  force - a direct caution for bound-based code paths (ours included).
- Plato's Key (Procrustes): Qwen base<->instruct cosine 0.9968, top-8 retrieval 99.8%.

## xeno-audit-cli (remote, README-level only)

Readiness audit CLI + parity profiler for XENO/XPv4 artifacts. Nothing to port into
SpearVM: it is a tool that audits xeno artifacts, not a kernel or algorithm. Useful
only if we want to audit xeno files.

## Cross-repo top picks for SpearVM (ranked)

1. BF16 x FP32 AVX2 GEMV (xeno-jepa) - the only bf16 path that works without
   `avx512_bf16`; small kernel, oracle test pattern, closes a documented limit.
2. Envelope sampler over the mmap checkpoint (omega-inference) - same-law lazy
   sampling, one page read per draw; pairs with `spur_math/checkpoint.py`.
3. Kulisch bucket exact sum in C (xeno-u) - makes exact accumulation true in the
   C kernels; verify against `exact.py`'s `Fraction` reference; decide the
   NaN/Inf (exponent 255) policy.
4. Weight-swap PPL gate + decile diagnostics (xeno-llamacpp) - turns quality
   claims into measured ratios on MiniGPT; cosine is NOT a bound.
5. Integer margin-table certificate (omega-inference) - exact decision
   certificate with a re-checkable `verify()`.
6. Top7-3Bit codec for `.xnt` (xeno-u) - real size win for checkpoints
   (74.60% vs 65.78% Shannon bound, parity asserted); a size win, not speed.
7. GGUF tensor-table reader (xeno-llamacpp) - mmap real GGUF checkpoints with no
   llama.cpp dependency.
8. Content-hash native build cache (xeno-jepa) - rebuild only when a source
   changes; pure-Python fallback without a compiler.

Honest notes: most speedups quoted above are the source repos' own claims on their
own data; they must be re-measured in SpearVM before any claim. xeno's ratios are
data-dependent, and several of their own results are negative (lm_head pruning
0.91x, ensemble stopping 0.6-0.7x wall-clock, dual-bound kernel slower) - kept on
purpose.
