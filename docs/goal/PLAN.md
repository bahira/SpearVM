# GOAL: cross-ecosystem technique synthesis

Objective: analyze the techniques used by DeepSeek, MiniMax, Fujitsu (Photon),
superspear, xeno (and neighbours: kernel-forge, speararchitecture, xeno-lang),
map them onto what SpearVM already has, and prototype the most promising
combinations - measured, not asserted.

## Milestones

| # | Milestone | Done criterion | Class |
|---|---|---|---|
| M1 | Survey the sources | `docs/goal/survey.md` lists each technique with its source and a one-line mechanism | quick win |
| M2 | Map onto SpearVM bricks | `docs/goal/mapping.md`: every technique -> existing SpearVM component or "missing" | quick win |
| M3 | Rank combos | `docs/goal/combos.md`: ranked list, each with novelty + feasibility + how to verify | quick win |
| M4 | Prototype the top combos | At least 2 combos implemented in the repo and measured (test + numbers) | main work |
| M5 | Verify and report | Full suite green; `docs/goal/findings.md`; issues updated; no unverified number | close |

## Ledger

- M1 done: all 7 sources surveyed - `survey.md` (DeepSeek/MiniMax/Photon,
  web-verified), `survey-forge-arch.md` (kernel-forge + speararchitecture),
  `survey-xeno.md` and `survey-superspear.md` - each spot-checked against
  its source repo (xeno: FOULEK/Parseval absence, 66.29%, the 5-lane bound
  comment; superspear: 92 ledger files, OP_COST pdiv=4, the "79 of 89" audit
  line, the 1.198 ns floor).
- M3 done: `combos.md` ranked 8 combos (C1-C8), each with novelty,
  feasibility and verification plan.
- M4 done (3 measured prototypes):
  - KV cache in MiniGPT: bit-exact vs recompute (f64 atol 1e-12), CI
    speedup 1.06-1.11x / 1.24-1.29x / 1.65-1.76x / 3.00-3.32x at ctx
    32/64/128/256 - branch `audit/kv-cache`.
  - Linear attention O(N) + exact backward: exact vs the quadratic
    definition, gradchecked; CI speedup 1.75x / 3.44x / 6.97x / 14.61x /
    26.76x at T=128..2048 - branch `audit/combo-linear-attn`.
  - Speculative decoding: output identical to greedy by construction
    (tested f64 K=1,3,5 and f32), measured acceptance 24/12/6% and speedup
    0.59x/0.44x/0.29x (K=2/4/8) - a measured NEGATIVE speed result, the
    machinery is exact but the draft is too weak - branch
    `audit/combo-specdecode`.
- M2 done: `mapping.md` covers all 7 sources - every technique mapped to a
  SpearVM brick (has/partial/missing) with the file.
- M4 extended (8 measured prototypes, all CI-verified): the 3 above plus
  - exact accumulation + Freivalds audit (`spur_math/exact.py`, C7):
    order-free exact sums, P^-rounds false accept, exact matmul audit -
    branch `audit/combo-exact-attn`.
  - linear attention as a MiniGPT option (C4): gradchecked at 1e-6, but the
    quality A/B on CI shows the published wall - softmax 2.8056 vs linear
    3.6037 mean loss (2 seeds, 120 steps) - same branch.
  - multi-layer stack with per-layer attention patterns (C4 full): 2 layers
    on CI, ss 2.7979 vs ls 3.6047 vs ll 3.6868 - one softmax out of two does
    not recover the quality; the 7:1 pattern is expressible.
  - MLA latent KV cache (C6): exact at full rank in f64 (4.11e-15 on CI),
    absorbed projections, rank curve + cache bytes measured.
  - PHOTON-lite bounded window (C5): exact truncated cache, quality parity
    at short context (2.7514 vs 2.8056), 8x cache bound.
  - Bernstein certificate of the shipped erf rational (C8): proved
    1.472e-4 vs measured 2.337e-5; plain subdivision 7.7e5.
