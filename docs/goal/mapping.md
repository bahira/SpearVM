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
| MLA (latent KV cache) | KV cache (new) | partial | cache exists; the low-rank latent compression is missing - a natural next kernel |
| MTP (multi-token prediction) | MiniGPT head | missing | draft heads could double as a speculative-decoding draft (see combos) |
| MoE + aux-free balancing | - | missing | out of CPU scope for now (routing kernel + gather/scatter) |
| DSA sparse attention | - | missing | block selection needs a top-k kernel |

## MiniMax

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Lightning (linear) attention | matmul kernels | partial | pure mul/add/div: implementable on top of the existing GEMM + a cumsum |
| Hybrid 7:1 linear/softmax | MiniGPT layers | missing | only meaningful once linear attention exists |
| Reversal lesson (M2 = full attention) | - | note | any linear-attention port must measure quality, not just speed |

## Fujitsu PHOTON

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Chunk hierarchy (encoder/decoder) | MiniGPT blocks | missing | multi-resolution latents: a structural change on top of the block |
| Bounded local attention (R+C-1) | `_attn` with t_past | partial | the offset-mask attention added for the KV cache is exactly the primitive a local window needs |
| Recursive reconstruction loss | CE loss | missing | three-term loss: next-token + reconstruction + next-context |

## kernel-forge (survey-forge-arch.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Three-semantics VM (float/exact/interval) | `spur_jit` + `autodiff` | partial | the JIT runs float code; exact rational and interval backends are missing |
| Bernstein-hull certificate | - | missing | pure rational arithmetic; needs an interval library first |
| Exact rational intervals + series enclosures | - | missing | reference semantics for the certified path |
| Certified degree search + error propagation | - | missing | depends on the two above |
| Pointwise parity audit | kernel parity tests | has | `tests/test_transformer.py::test_kernels_match_numpy` is the same idea (now rounding-level) |
| Exponent-bucket exact accumulation | numpy sums | missing | ~15 lines, gives order-free reproducible reductions |

## speararchitecture (survey-forge-arch.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Rational-sqrt SiLU/GELU (no exp/erf) | `gelu_erf` kernel | partial | a second GELU form; needs a sqrt kernel in the ISA (trivial) |
| Algebraic Phi (CDF without erf) | - | missing | same shape as above |
| Softplus Pade, softsign gate | - | missing | cheap activations |
| Exact O(n) Wasserstein-1 | - | missing | one line, exact by identity |
| Linear attention O(N) + variants | matmul | partial | see MiniMax row - same operator |
| Falsification ledger | `docs/goal/` itself | has | this GOAL run follows the same discipline |
| Hall-of-Fame audit harness | kernel parity tests | partial | a generic "implement the claim verbatim and measure" harness is missing |
| Interleaved timing / multi-seed | bench scripts | partial | `examples/bench_audit.py` A/B is the start |
| ALU cost model | - | missing | cheap to add to the docs |
| KV-cache bit-exact parity | `generate(use_cache)` + test | has | `test_kv_cache_matches_full_recompute` |

## xeno (survey-xeno.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| XENO-BF16 v3 adaptive block codec | - | missing | weight codec lives in xeno; SpearVM has no bf16 path |
| Zero-aware tANS-11 exponent-plane tier | - | missing | entropy coder, GPR-only decode, 8 KiB L1 table |
| v7/v7e per-block router + `.xnt` container | - | missing | random-access blocks, mmap-friendly |
| XPv4 exact dual-bound page search | - | missing | exact top-k skeleton with outward-rounded bounds |
| INT8 pre-filter + exact re-rank | matmul kernels | partial | no search layer to plug it into |
| XPv4Mmap out-of-core index | - | missing | tiny resident table + OS-mapped bulk |
| Lazy-decode VFS (LD_PRELOAD / uffd / IAT) | - | missing | OS plumbing, only for transparent use |
| Certified tier pruning | - | missing | lossy fast path with an exact error bound |
| Freivalds over F_{2^61-1} | - | missing | cheap principled verification of a fast kernel |
| Exact bucket accumulation (Kulisch, BF16 GEMV) | kernel-forge K8 idea | partial | same primitive as K8; measured 0.04x speed there |
| Lean 4 proofs of kernel invariants | - | missing | the 5-10 algebraic facts each kernel assumes |
| CUDA kernels (Top7, dp4a exact, XPv4) | - | n/a | SpearVM is a CPU project |
| Orthonormal FWHT | - | missing | O(d log d) structured rotation |
| Micro-arch findings (NT stores, register blocking) | f32 audit | has | same "measure, don't assume" discipline |

## superspear (survey-superspear.md)

| Technique | SpearVM brick | Status | Note |
|---|---|---|---|
| Multi-objective GP search (NSGA-II) | - | missing | SpearVM has no kernel-discovery search; its kernels are hand-written |
| ALU/SFU cost model in the objective | - | missing | ~20-line cost table, reusable |
| Annealed parsimony + dual population + UCB bandits | - | missing | search heuristics |
| Constant refinement + closed-form snapping | - | missing | snap to pi/e/sqrt2 only if the score strictly improves |
| Protected division + documented rails semantics | - | missing | SpearVM kernels are total over R by construction |
| Keijzer linear scaling with shaped-node discipline | - | missing | store the formula whose metric you store |
| AST-as-truth ledger + `audit-champions` recomputation | `docs/goal/` + tests | partial | this GOAL's ledger and provenance tags follow the same spirit |
| Precise + fast operating point per kernel | gelu variants (`gelu_erf` vs `gelu_quintic`) | partial | two GELUs exist, no validated fast-slot gate |
| Milestone ladder as certification level | tests + docs | partial | no formal level scale |
| MISRA-C99 / WASM / Rust / PyTorch exporters | - | missing | SpearVM ships C kernels only |
| Wall-clock cost validation + resolution floor | `bench_audit.py` A/B | partial | A/B exists, no floor/noise-significance rule |
| f32 degradation disclosure | f32 audit | has | exactly what `AUDIT-F32-TRAINING.md` does |
| Cross-backend op tests including rails | kernel parity tests | partial | no rails to probe (total kernels) |
| Multi-seed reporting | 2-seed A/B in `bench_hybrid.py` | partial | mean over 2 seeds only |
| Holdout / OOD probe, farm workers, npm package | - | missing | not needed at SpearVM's scale yet |

## Summary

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
