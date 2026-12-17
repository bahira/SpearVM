# Mapping - ecosystem techniques -> SpearVM bricks

Milestone M2. Status "has" means the brick exists in this repo today (file
cited); "partial" means an ingredient exists; "missing" means nothing does.

## What SpearVM has today (the bricks)

- `src/spur_kernels.c`: AVX2+FMA f32 / scalar f64 GEMM (`matmul`, `matmul_nt`),
  fused GEMM+GELU (inference and training variants), GELU erf + backward,
  row softmax, layernorm, Adam, with runtime AVX-512 dispatch and OpenMP
  above `SPUR_OMP_MIN` elements.
- `spur_math/nn.py`, `transformer.py`: SpearMLP, MiniGPT (attention, CE loss,
  exact hand-written backward, gradcheck 1.8e-7), Adam, KV cache for
  incremental decoding (this GOAL), `.npz` checkpoints.
- `spur_math/autodiff.py` (reverse-mode tape), `spur_math/linalg.py`,
  `spur_math/sparse.py`, `spur_jit` (runtime code generation via `src/spur_posix.c`).
- XENO compression lives in its own repo (surveyed separately) - SpearVM itself
  has no bf16/fp16 path (no avx512_bf16 hardware to verify it).

## DeepSeek

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| MLA (latent KV cache) | `transformer.py` `kv_rank` + `_attn_latent` + `absorb` | has | latent cache (2r per position), exact at full rank, lossy below; trained bases + absorbed decode measured (C6) |
| MTP (multi-token prediction) | `spec_decode.py` draft/verify | partial | repurposed as a speculative-decoding draft: exact output, negative speed result at this scale (C3) |
| MoE + aux-free balancing | - | missing | out of CPU scope for now (routing kernel + gather/scatter) |
| DSA sparse attention | - | missing | block selection needs a top-k kernel |

## MiniMax

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Lightning (linear) attention | `spur_math/linear_attn.py` + `spur_linear_attn_f32` C kernel | has | O(N) scan with exact backward, fused C kernel (C2) |
| Hybrid 7:1 linear/softmax | `transformer.py` per-layer `attn` patterns | partial | expressible; 2-layer and 4-layer curves measured (linear wall dominates, C4); 8-layer 7:1 not run |
| Reversal lesson (M2 = full attention) | `examples/bench_hybrid.py` | has | quality measured, not only speed |

## Fujitsu PHOTON

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Chunk hierarchy (encoder/decoder) | `spur_math/photon.py` (`PhotonLM`) | has | one coarse level: chunk encoder, causal context block, converter, local decoder |
| Bounded local attention (R+C-1) | `transformer.py` `window=W` + truncated KV cache | has | PHOTON-lite (C5); cache bounded at `window` |
| Recursive reconstruction loss | `PhotonLM.train_step` | has | next-token CE + reconstruction MSE + next-context MSE |

## kernel-forge (survey-forge-arch.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Three-semantics VM (float/exact/interval) | `spur_jit` + `certify.py` `Iv` + `certified.py` | partial | float JIT runtime; exact rational / interval paths are Python, not JIT backends |
| Bernstein-hull certificate | `certify.py` (`bernstein_hull`, `certify_erf_rational`, `certify_gelu_erf`) | has | shipped erf rational proved <= 1.472e-4; GELU formula <= 3.6425e-4 + tail (C8) |
| Exact rational intervals + series enclosures | `certify.py` (`Iv`, `erf_over_x_series_iv`) | has | reference semantics for the certified path |
| Certified degree search + error propagation | `activations.py` (`certify_rational_sqrt`) | partial | certifies fixed forms; no automatic degree search |
| Pointwise parity audit | kernel parity tests | has | `tests/test_transformer.py::test_kernels_match_numpy` is the same idea (now rounding-level) |
| Exponent-bucket exact accumulation | `spur_math/exact.py` | has | order-free exact sums/dots, Freivalds check, exact matmul audit (C7) |

## speararchitecture (survey-forge-arch.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Rational-sqrt SiLU/GELU (no exp/erf) | `activations.py` (`silu`, `gelu`, `_rstep`) | has | implemented + certified; rejected by the fast-slot gate (slower, less accurate than `gelu_erf`) |
| Algebraic Phi (CDF without erf) | `activations.py` (`phi`) | has | certificate <= 0.014237 on [-4, 4] |
| Softplus Pade, softsign gate | `activations.py` (`softplus`, `tanh_indomain`, `softsign`) | has | cheap activations |
| Exact O(n) Wasserstein-1 | `activations.py` (`wasserstein1`) | has | exact by the CDF identity |
| Linear attention O(N) + variants | `linear_attn.py` | has | see MiniMax row - same operator (C2) |
| Falsification ledger | `docs/goal/` itself | has | this GOAL run follows the same discipline |
| Hall-of-Fame audit harness | kernel parity tests + benches | partial | claims implemented verbatim and measured; still no generic harness |
| Interleaved timing / multi-seed | `bench_activations.py`, `bench_hybrid.py` | partial | medians + 2 seeds; `fast_slot_admissible` gate implements the <3 sigma rule |
| ALU cost model | `activations.py` (`ALU_COST`) | has | units/elem table |
| KV-cache bit-exact parity | `generate(use_cache)` + test | has | `test_kv_cache_matches_full_recompute` |

## xeno (survey-xeno.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| XENO-BF16 v3 adaptive block codec | - | missing | weight codec lives in xeno; SpearVM has no bf16 path |
| Zero-aware tANS-11 exponent-plane tier | - | missing | entropy coder, GPR-only decode, 8 KiB L1 table |
| v7/v7e per-block router + `.xnt` container | `spur_math/xnt.py` | partial | XNT1 container read/write (raw entries, zero-copy mmap) verified against xeno's reader; the v7/v7e router + bf16 blob codec is still missing |
| XPv4 exact dual-bound page search | - | missing | exact top-k skeleton with outward-rounded bounds |
| INT8 pre-filter + exact re-rank | matmul kernels | partial | no search layer to plug it into |
| XPv4Mmap out-of-core index | - | missing | tiny resident table + OS-mapped bulk |
| Lazy-decode VFS (LD_PRELOAD / uffd / IAT) | - | missing | OS plumbing, only for transparent use |
| Certified tier pruning | `spur_math/certified.py` | has | `bf16_truncate`, `trunc_error_bound`, `certified_argmax`: 0 disagreements, up to 100% certified at k=7 (C9) |
| Freivalds over F_{2^61-1} | `spur_math/exact.py` (`freivalds_verify`) | has | cheap principled verification of a fast kernel (C7) |
| Exact bucket accumulation (Kulisch, BF16 GEMV) | `spur_math/exact.py` | has | same primitive as K8; measured 0.04x speed there |
| Lean 4 proofs of kernel invariants | - | missing | the 5-10 algebraic facts each kernel assumes |
| CUDA kernels (Top7, dp4a exact, XPv4) | - | n/a | SpearVM is a CPU project |
| Orthonormal FWHT | `spur_math/fwht.py` (`fwht_last_axis`) | has | O(d log d) structured rotation, tested (C11) |
| Micro-arch findings (NT stores, register blocking) | f32 audit | has | same "measure, don't assume" discipline |

## superspear (survey-superspear.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Multi-objective GP search (NSGA-II) | - | missing | SpearVM has no kernel-discovery search; its kernels are hand-written |
| ALU/SFU cost model in the objective | `activations.py` (`ALU_COST`) | has | cost table exists; not wired to a search objective |
| Annealed parsimony + dual population + UCB bandits | - | missing | search heuristics |
| Constant refinement + closed-form snapping | - | missing | snap to pi/e/sqrt2 only if the score strictly improves |
| Protected division + documented rails semantics | - | missing | SpearVM kernels are total over R by construction |
| Keijzer linear scaling with shaped-node discipline | - | missing | store the formula whose metric you store |
| AST-as-truth ledger + `audit-champions` recomputation | `docs/goal/` + tests | partial | this GOAL's ledger and provenance tags follow the same spirit |
| Precise + fast operating point per kernel | `activations.py` (`fast_slot_admissible`) + `bench_activations.py` | has | champion vs candidates gate measured on CI (C10) |
| Milestone ladder as certification level | tests + docs | partial | no formal level scale |
| MISRA-C99 / WASM / Rust / PyTorch exporters | - | missing | SpearVM ships C kernels only |
| Wall-clock cost validation + resolution floor | `bench_activations.py` | has | call floor 0.29 us (0.004 ns/elem); differences <3 sigma unresolvable |
| f32 degradation disclosure | f32 audit | has | exactly what `AUDIT-F32-TRAINING.md` does |
| Cross-backend op tests including rails | kernel parity tests | partial | no rails to probe (total kernels) |
| Multi-seed reporting | 2-seed A/B in `bench_hybrid.py` | partial | mean over 2 seeds only |
| Holdout / OOD probe, farm workers, npm package | - | missing | not needed at SpearVM's scale yet |

## Summary

Status reflects the end of the infra round (CI run 50137670719 on
`691f4f7`).

The four bricks that unlocked the combos are implemented and CI-verified:
1. a linear-attention operator (MiniMax lightning + speararchitecture S5),
2. exponent-bucket exact accumulation (kernel-forge K8),
3. speculative decoding via a draft model (DeepSeek MTP repurposed),
4. local-window attention on a truncated KV cache (PHOTON-lite).

The follow-up round added RoPE (sliding-window cache), trained MLA bases +
absorbed inference, a fused linear-attention C kernel, the algebraic
activation family with centered-interval certificates, the GELU certificate,
orthonormal FWHT, certified tier pruning (xeno) and the PHOTON full
hierarchy (chunk encoder, converter, local decoder, 3 losses). All 7
surveys are complete, superspear included.

The infra round closed the practical gaps: fused causal/GQA attention C
kernel, GQA/MQA (`n_kv_heads`), int8 KV cache with the xeno exact score
bound and certified argmax, top-k heap kernel (the missing brick for MoE /
DSA), batched generation with top-k/top-p sampling, byte-level BPE
tokenizer, training recipe (warmup/cosine, clipping, accumulation), CRC32
mmap checkpoint container, wheel packaging verified in a clean venv, and a
~1M-parameter scale bench with a JSON perf registry artifact.

Still missing or partial: MoE and DSA sparse attention (the top-k kernel
now exists, the layers do not), xeno's codecs and search layers (out of
scope here), Lean proofs, a generic Hall-of-Fame harness, the 8-layer 7:1
layout, a trained MLA at scale, and int8 KV wired into the model loop.
