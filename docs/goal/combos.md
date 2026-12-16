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
`examples/bench_kv.py` on CI: logits diff 0.0; speedup 1.06-1.11x / 1.24-1.29x
/ 1.65-1.76x / 3.00-3.32x at ctx 32 / 64 / 128 / 256 (two ubuntu CI runs).

## C2. Linear attention O(N) operator with exact backward  [DONE, measured]

Ingredients: MiniMax lightning attention, speararchitecture S5 (same
operator, with a validation matrix: speed crossover ~1k tokens, pure-linear
quality degrades at short T, hybrid recovery).
Novelty: low as an operator (published), but it is the missing brick that
unlocks C4 and C5.
Feasibility: pure mul/add/div on the existing numpy/GEMM path; the backward
is a reverse-cumsum, gradchecked in f64.
Verification: exactness vs the quadratic definition (1e-12, normalized and
not), finite-difference gradcheck of dq/dk/dv. Speed (`bench_linear_attn.py`
on the ubuntu CI runner, numpy stack): linear wins from T=128 (1.75x), 3.44x
at 256, 6.97x at 512, 14.61x at 1024, 26.76x at 2048 - the softmax arm
materializes T x T, so the crossover is much earlier than the hd=16 theory.
Caveat: the softmax arm is the numpy reference, not the AVX2 kernel path.
Quality measurement is C4's job.

## C3. Speculative decoding with an MTP-style draft head  [DONE, measured - negative speed result]

Ingredients: DeepSeek MTP (draft heads sharing embedding/output), MiniGPT,
KV cache (C1).
Novelty: medium - MTP heads repurposed as a self-draft at inference is
mentioned in the DeepSeek report; doing it on a CPU char-LM with a measured
acceptance rate is the new part here.
Feasibility: done - a smaller MiniGPT as draft + greedy acceptance.
Verification: exactness is proved by construction and asserted - the
speculative output is identical to plain greedy for K=1,3,5 (f64) and K=3
(f32) (`tests/test_spec_decode.py`). Measured on the ubuntu CI runner
(`bench_spec.py`: target d=64 120 steps loss 2.56, draft d=16 120 steps loss
3.17, 40 tokens): acceptance 24.1% (K=2), 12.0% (K=4), 6.0% (K=8) and
speedup 0.59x / 0.44x / 0.29x - i.e. speculative decoding is a LOSS with
this draft. Honest reading: the draft is too weak (acceptance collapses as
K grows) and the target is too cheap on CPU for the draft overhead to pay
off. The machinery is exact and reusable; the upgrade path is a better draft
(train longer, or MTP heads sharing the target's embeddings) and a more
expensive target (longer ctx, where one target pass is worth more).

## C4. Linear/softmax attention A/B in MiniGPT  [DONE, measured - quality cost reproduced]

Ingredients: MiniMax's hybrid lesson, C2, MiniGPT training loop.
Novelty: low-medium (MiniMax did it at scale); the honest local question was
whether the quality cost reproduces on a 0.1M-param char LM - it does.
Feasibility: `attn="linear"` is a MiniGPT option (forward, exact backward,
checkpoint, generate); the 7:1 *hybrid* itself needs a multi-layer stack
that MiniGPT does not have yet.
Verification: `test_gradcheck_f64[linear]` passes at the same 1e-6 threshold
as softmax; `bench_hybrid.py` on the ubuntu CI runner, same corpus / batch
order / 120 steps / 2 seeds: mean final loss **softmax 2.8056 vs linear
3.6037** - the linear block loses ~0.8 nats at short context, exactly the
MiniMax "pure linear degrades short-T quality" wall. Forward speed at T=512
(B=2, whole block): softmax 13.1 ms vs linear 14.8 ms - at this size the
GEMMs dominate and the prefix-scan implementation (which materializes the
outer-product tensor) does not pay yet; the isolated attention bench shows
where it does (C2, 26.8x at T=2048). Honest conclusion: linear attention is
a long-context tool, and a hybrid layout (or a fused scan kernel) is the
documented upgrade path.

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

## C7. Exact exponent-bucket accumulation as a deterministic reduction  [DONE]

Ingredients: kernel-forge K8 (measured there: 24 distinct naive sums vs 1
exact over 50 orderings), xeno's Freivalds/certificate ideas.
Novelty: low (known trick), but it is the reference every benchmark needs.
Feasibility: done in `spur_math/exact.py` - `exact_sum`/`exact_dot` (bucket
by exponent, Fraction combination), `freivalds_verify` over F_{2^61-1}, and
`audit_matmul` (exact audit of a float product, normalized by eps*sum|ab|).
Verification: `tests/test_exact.py` - [1e16, 1, -1e16, 1] sums to 2 in any
order while naive gives 1.0 or 0.0; 50 permutations agree with fsum;
Freivalds accepts a true product and catches a 1-entry corruption; the audit
scores O(1) on a correct product and >1e6 on a corrupted entry.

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
