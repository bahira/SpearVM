# Survey - cortex-artificial-cognition: what SpearVM can reuse

Input: `C:\Users\Yuri\Documents\cortex-artificial-cognition` (jacksonjp0311-gif).
Method: two parallel read-only surveys (GGUF/X-Ray tooling; the cortex_lab core),
code read rather than the README. The README makes many self-reported claims
("internal rubric 99.8%"), so only what the code shows is listed here.
Every number is the repo's own; nothing was executed.

## GGUF / X-Ray tooling (`cortex_lab/gguf_xray.py`)

| Technique | SpearVM | Mechanism + evidence | Number (source) |
|---|---|---|---|
| Full GGML type registry + exact byte math | partial | 30-id table `(name, block_elems, block_bytes)` + `ggml_tensor_nbytes` (`:63-96,117-129`); SpearVM now decodes Q4_0/Q5_0/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/MXFP4 but names 26 ids | `15: ("Q8_K", 256, 292)` (`:77`) |
| HTTP Range / byte-seek reading | missing | `_ByteReader` streams local-seek or HTTP Range chunks, per-tensor range GETs, 3 retries (`:376-442,505-512`) | chunk 2 MiB (`:384`) |
| Multi-shard GGUF autodiscovery | missing | `_SHARD_RE` on `-NNNNN-of-NNNNN.gguf`, HF URL expansion, merged index (`:695-799`) | `"n_shards": 3` (receipt) |
| GGUF <-> HF Safetensors name mapping | missing | 19 per-layer suffixes + 3 globals, bidirectional (`:806-859`); unmapped names pass through silently (`:847`) | - |
| Safetensors header + dtype decode | missing | 8-byte length + JSON header over Range; F32/F16/BF16/FP8-E4M3FN with UE8M0 or F32 scales (`frontier_xray.py:225-288`) | `block_size = 32` (`:61`) |
| Static logit lens over a GGUF | missing | tokenizer from shard 0, project directions through `output.weight` (`:1197-1243`) | `top_k_tokens = 12` (`:1203`) |
| Exact factored SVD of LoRA dW | missing | thin QR of B and A^T, SVD of the r x r core (`xray_v6.py:108-150`) | repo claims `< 1e-12`, its own test asserts `< 1e-5` |

## cortex_lab core

| Technique | SpearVM | Mechanism + evidence | Number (source) |
|---|---|---|---|
| Canonical JSON SHA-256 receipt + passport | partial | sorted compact JSON digest; passport seals its own body minus `passport_sha256` (`crucible.py:22-25,185-223`) | non-claim lock text (`crucible.py:205`) |
| Blind pre-registered crucible (commit -> reveal) | missing | SHA-256 commitment over manifest + predictions before labels; tamper refusal (`blind_crucible.py:40-137`) | - |
| Paired sign-flip permutation test | now in `spur_math/stats.py` | exact sign randomization, one-sided, +1 smoothing (`crucible.py:28-57`) | `n_perm = 20000`, `seed = 202616` (`:28`) |
| Haar-random orthogonal null | now in `spur_math/stats.py` | QR of a Gaussian with sign correction of R (`crucible.py:60-69`) | - |
| Holm-Bonferroni | now in `spur_math/stats.py` | sorted p, running max (`crucible.py:72-88`) | `mult = m - rank` (`:84`) |
| Exact McNemar + Wilson CI | now in `spur_math/stats.py` | discordant-pair exact tail; Wilson interval (`blind_crucible.py:140-156,343-357`) | `z = 1.959963984540054` |
| Matched Marchenko-Pastur null + PR audit | now in `spur_math/spectral.py` | exact float64 covariance eigs vs matched Gaussian null, PR ratio (`spectral.py:23-133`); outlier-ablated + z-scored PR (`:135-164`) | `pr_ratio = round(null / real, 2)` (`:132`) |
| Collapse-vs-erasure regime audit | now in `spur_math/spectral.py` | RMS norm + Fisher SNR separate a thin shell from trivial zeroing (`spectral.py:415-472`) | `min_rms_norm 1e-2`, `min_fisher_snr 0.05` |
| Neural-collapse trivial-zero witness | missing | AM-GM threshold + exact CE+L2 objective at zero vs ETF probe (`spectral.py:339-412`) | `1/(K sqrt(n))` (`:367`) |
| Bilateral K-FAC nullspace protection | missing | project A and B away from input/output subspaces every step; post-fold leak on the stored weight diff (`kfac.py:761-860`) | `k_in_max = 64`, `decay_prev = 0.85` |
| Eviction-safe incremental SVD basis (CGS2) | missing | lock the mandatory `prev_Q`, twice-orthogonalized projection, float64 thin SVD (`kfac.py:382-454`) | `k_cap = 192` |
| Grassmann principal angles | missing | SVD of `U_a^T U_b`, mean squared singular values (`kfac.py:309-331`) | - |
| Orthogonal Procrustes + whitened PCA | missing | `R = U V^T` of `Zd^T Zs`, ridge-whitened basis, covariant pullback (`cartridge.py:127-179`) | `ridge_frac = 0.25`, `k = 64` |
| Conformal OOD abstention + ECE + AUROC | missing | split-conformal quantile, Mahalanobis+residual distance, Mann-Whitney AUROC (`shift_audit.py:37-217`) | `ood_alpha = 0.10` |

## Top picks for SpearVM

1. The statistical core - taken into `spur_math/stats.py` (permutation, Haar, Holm, Wilson, McNemar).
2. The matched MP null + PR audit with an explicit collapse-vs-erasure split - taken into `spur_math/spectral.py`.
3. The missing GGML decoders + full type table - taken into `spur_math/gguf.py` (Q2_K, Q3_K, Q5_K, IQ4_NL, MXFP4), each checked against a per-element reference written from llama.cpp.

## Skeptical notes

- `cortex verify` re-hashes stored JSON receipts and checks their recorded numbers against thresholds; it does not re-run the experiments (only a few live checks). SHA-256 protects integrity, not the truth of a measurement.
- `fp32_sidebranch.py`'s docstring claims an exact 0.0 bit-for-bit reload; `load_fp32_sidebranch` performs no equality check (the real audit lives in `portability.py:221-261`).
- `N_crit` is quoted as both ~1.5B and ~1.69B in docstrings; neither is computed in the functions read.
- In `blind_crucible.py` the directional gate `dir_acc >= 0.75` is reported but does not gate the final PASS (`:490`).
- The GGUF X-Ray "bit-exact" claim is tested on 6 types only; the IQ4_NL/MXFP4 LUTs are said to be llama.cpp's but are not cross-checked in-repo.
