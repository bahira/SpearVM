# Findings - cross-ecosystem technique synthesis

Milestone M5. Everything below was measured or read in a cited source; the
provenance of every number is stated. Companion files: `survey.md`,
`survey-forge-arch.md` (+ superspear/xeno when their surveys land),
`mapping.md`, `combos.md`, `PLAN.md`.

## What was delivered

Three measured prototypes in the repo, each on its own CI-verified branch,
plus the analysis (survey -> mapping -> ranked combos).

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
| M4 Speculative decoding (C3) | done | output identical to plain greedy (f64 K=1,3,5; f32 K=3; f32 K=2,4,8 within the window); acceptance 24.1/12.0/6.0%, speedup 0.59x/0.44x/0.29x (K=2/4/8) | negative speed result with this draft; exactness holds only inside ctx |
| M4 Exact accumulation + Freivalds (C7) | done | order-free exact sums (50 permutations), P^-rounds false accept, audit O(1) on a correct product and >1e6 on a corrupted entry | exact path is a Python loop: a checker, not a hot path |
| M4 Linear attention in MiniGPT (C4) | done | gradcheck f64 at the same 1e-6 as softmax; quality A/B on CI: softmax 2.8056 vs linear 3.6037 mean loss (2 seeds) - the published short-T wall reproduced; forward at T=512 13.1 vs 14.8 ms | one block only (no 7:1 hybrid stack); no fused scan kernel |

## The three honest lessons

1. **The KV cache is the foundation.** Every technique surveyed (MLA,
   lightning attention, PHOTON hierarchy) attacks KV-cache memory traffic;
   SpearVM had none. The cache is bit-exact against full recompute and pays
   off increasingly with context (3x at ctx 256, growing).
2. **Linear attention wins on pure speed, and the win is structural.** O(N)
   against O(N^2) on the same numpy stack: already faster at T=128 (1.75x on
   CI) and 26.8x at T=2048. The published caveat (quality degrades at short
   T, hybrid recovers) is not contradicted by anything measured here - it
   was not tested (that is combo C4).
3. **Speculative decoding is exact but not automatically faster.** The
   draft can never change the output (proved by the tests), yet with a weak
   draft and a cheap CPU target the overhead dominates: 0.59x at best. A
   negative result worth keeping: the recipe needs a good draft and an
   expensive target, not just the algorithm.

## What was NOT done (and why)

- bf16/fp16 kernels: no avx512_bf16 hardware to verify them (repo rule:
  every number measured).
- Hybrid linear/softmax quality at scale (C4 full hybrid), PHOTON-lite
  hierarchy (C5), MLA latent cache (C6), Bernstein certificate on the GELU
  kernel (C8): ranked in `combos.md` with feasibility and verification
  plans, not implemented in this run.

## Reproduce

    python -m pytest tests/test_transformer.py tests/test_linear_attn.py tests/test_spec_decode.py -q
    python examples/bench_kv.py
    python examples/bench_linear_attn.py
    python examples/bench_spec.py

Branches: `audit/kv-cache`, `audit/combo-linear-attn`, `audit/combo-specdecode`
(each stacked on the previous one; CI green on each).
