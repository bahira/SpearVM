# Combos - ranked candidate fusions

Milestone M3. Each combo: the ingredients (with their sources), what is
genuinely new about the combination, feasibility on CPU with the current
bricks, and how it would be verified. "Novelty" is judged against the sources
surveyed in `survey.md`, `survey-forge-arch.md` and (pending)
`survey-superspear.md`, `survey-xeno.md` - a combo is novel when no single
source does it.

Ranking is by (verifiable here) x (value) / (effort).

## C1. KV cache + sliding-window fallback  [DONE, measured]

Ingredients: PHOTON's bounded attention insight, ordinary KV caching.
Novelty: low (standard engineering), but it is the foundation of everything
else: a cache that is bit-exact against full recompute while the window
grows, and honestly falls back to recompute when absolute positions slide.
Feasibility: done.
Verification: `test_kv_cache_matches_full_recompute` (atol 1e-12) and
`examples/bench_kv.py` on CI: logits diff 0.0; speedup 1.06x / 1.24x / 1.76x
/ 3.00x at ctx 32 / 64 / 128 / 256 (ubuntu runner).

## C2. Linear attention O(N) operator with exact backward  [IN PROGRESS]

Ingredients: MiniMax lightning attention, speararchitecture S5 (same
operator, with a validation matrix: speed crossover ~1k tokens, pure-linear
quality degrades at short T, hybrid recovery).
Novelty: low as an operator (published), but it is the missing brick that
unlocks C4 and C5.
Feasibility: pure mul/add/div on the existing numpy/GEMM path; the backward
is a reverse-cumsum, gradcheckable in f64.
Verification: exactness vs the quadratic definition (1e-12), finite-
difference gradcheck, and the measured speed crossover vs softmax
(`examples/bench_linear_attn.py`). Quality measurement is C4's job.

## C3. Speculative decoding with an MTP-style draft head

Ingredients: DeepSeek MTP (draft heads sharing embedding/output), MiniGPT,
KV cache (C1).
Novelty: medium - MTP heads repurposed as a self-draft at inference is
mentioned in the DeepSeek report; doing it on a CPU char-LM with a measured
acceptance rate is the new part here.
Feasibility: a smaller draft (the same MiniGPT with fewer layers, or a
char-MLP) + the rejection-sampling verification rule.
Verification: exactness is provable - greedy draft+verify must output the
same sequence as plain greedy on the target (assert equality); then measure
acceptance rate and wall-clock speedup with the KV cache.

## C4. Hybrid linear/softmax GPT (7:1) with quality measurement

Ingredients: MiniMax's hybrid layout, C2, MiniGPT training loop.
Novelty: low-medium (MiniMax did it at scale); the honest local question is
whether the crossover and the quality cost reproduce on a 0.1M-param char LM.
Feasibility: needs C2 integrated as a layer type in MiniGPT.
Verification: train both variants on the same corpus/seed/steps, compare
loss and decode speed at T >= 1k - the MiniMax "reversal" lesson applied.

## C5. PHOTON-lite hierarchy on MiniGPT

Ingredients: PHOTON (chunk encoder, bounded local decoder, three losses),
C1 (the offset-mask attention is already the bounded-window primitive).
Novelty: medium - the paper is recent; a minimal 2-level version with the
three losses on a char LM would be the first small-scale reproduction here.
Feasibility: structural but small at 2 levels (chunk = 4): encoder over
chunks, local decoder with window R + C - 1, recursive reconstruction loss.
Verification: KV memory ratio and throughput vs the flat MiniGPT, plus the
perplexity delta (the paper's own trade-off: big memory win, real quality
cost).

## C6. MLA-style latent KV cache

Ingredients: DeepSeek MLA, C1.
Novelty: low as described, but a *measured* latent-cache ratio vs quality
on CPU is a useful data point.
Feasibility: down/up projections around the existing cache; the kernel work
is a small GEMM.
Verification: cache bytes vs logits error at several ranks, decode speed.

## C7. Exact exponent-bucket accumulation as a deterministic reduction

Ingredients: kernel-forge K8 (measured there: 24 distinct naive sums vs 1
exact over 50 orderings).
Novelty: low (known trick), but ~15 lines and it makes every benchmark
reproducible bit-for-bit.
Feasibility: trivial in numpy.
Verification: equality with the rational sum and order independence.

## C8. Bernstein certificate for the shipped GELU kernel

Ingredients: kernel-forge K1+K3+K5+K6, SpearVM's `gelu_erf` (currently its
error is estimated by sampling, not proved).
Novelty: high for this repo - it turns "approximation with sampled error"
into "rigorous sup-norm bound" for a kernel that actually ships.
Feasibility: needs the exact-rational interval library first (K5 is ~100
lines); the Bernstein hull itself is small.
Verification: certified bound must dominate the measured max error on a
dense grid, and a test asserts tight < loose/10 as in kernel-forge.

## Top picks for this run

C1 (done) and C2 (in progress) are the two measured prototypes required by
M4; C3 is next if the budget allows. C8 is the most valuable long-term item
but is a multi-milestone effort (interval library + certificate + audit).
