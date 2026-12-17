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
rational.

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
| M4 Linear attention in MiniGPT (C4) | done | gradcheck f64 at the same 1e-6 as softmax; quality A/B on CI: softmax 2.8056 vs linear 3.6037 mean loss (2 seeds) - the published short-T wall reproduced; 2-layer stack on CI: ss 2.7979 vs ls 3.6047 vs ll 3.6868 - one softmax out of two does not recover quality | the 8-layer 7:1 layout is expressible but beyond the bench budget; no fused scan kernel |
| M4 MLA latent cache (C6) | done | CI: f64 exact at full rank (4.11e-15 vs the full cache), absorbed projections (score cost T.r), per-rank error curve (1.67e-6 at dh, lossy below), cache 1-8x smaller | random untrained projections are destructive below full rank; no CPU speed win at this size (33.2 vs 67.4 ms) |
| M4 PHOTON-lite window (C5) | done (decoder primitive) | gradcheck f64, window=1 is the identity mask, truncated cache exact at 1e-12 and bounded; CI: quality full 2.8056 vs window 8 2.7514, decode at ctx 256 18.8 vs 28.2 ms | chunk encoder, converter and the two extra losses not implemented; cache dropped once the window slides (absolute positions) |
| M4 Bernstein certificate (C8) | done | certified 1.472e-4 >= measured 2.337e-5 on [0, 3.5] (exact rational arithmetic, platform-independent); plain subdivision 7.7e5 (10 orders looser) | only [0, 3.5] certified; beyond the clamp the error is bounded analytically but not certified |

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
4. **Mixing linear and softmax is not a free lunch either.** One softmax
   layer out of two does not recover softmax quality (CI: 3.60 vs 2.80),
   and the PHOTON window costs nothing at short context (2.75 vs 2.81) while
   bounding the cache 8x. The certificate closes the loop on rigor: the
   shipped erf rational's error is now *proved* <= 1.472e-4 (measured
   2.337e-5), where plain interval arithmetic could only say 7.7e5.

## What was NOT done (and why)

- bf16/fp16 kernels: no avx512_bf16 hardware to verify them (repo rule:
  every number measured).
- The full PHOTON hierarchy (chunk encoder, context converter, the
  recursive-reconstruction and next-context losses): only the bounded local
  decoder is implemented (C5). Its cache stays exact only while positions
  fit in ctx - learned absolute position embeddings go stale when the
  window slides (RoPE would fix that).
- The 8-layer 7:1 hybrid layout (C4) and a trained MLA (C6): both are
  expressible now (per-layer `attn` patterns, `kv_rank`) but need a longer
  training budget than this bench; their small-scale counterparts are
  measured.

## Reproduce

    python -m pytest tests/test_transformer.py tests/test_linear_attn.py tests/test_spec_decode.py tests/test_exact.py tests/test_certify.py -q
    python examples/bench_kv.py
    python examples/bench_linear_attn.py
    python examples/bench_spec.py
    python examples/bench_hybrid.py
    python examples/bench_mla.py
    python examples/bench_photon.py

Branches: `audit/kv-cache`, `audit/combo-linear-attn`, `audit/combo-specdecode`,
`audit/combo-exact-attn` (each stacked on the previous one; CI green on each).
