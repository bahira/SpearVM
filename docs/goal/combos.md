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
Feasibility: `attn` is a per-layer pattern now (`"ls"`, `"llllllls"`...), so
the 7:1 *hybrid layout* is expressible; the 8-layer 7:1 itself is beyond the
bench budget.
Verification: `test_gradcheck_f64[ls]` passes at the same threshold as
softmax; `bench_hybrid.py` on the ubuntu CI runner, same corpus / batch
order / 120 steps / 2 seeds: mean final loss **softmax 2.8056 vs linear
3.6037** (1 layer) and, 2 layers, **ss 2.7979 vs ls 3.6047 vs ll 3.6868** -
one softmax layer out of two does NOT recover softmax quality, the linear
wall dominates even at 50%. Forward at T=512 (B=2, 2 layers, CI): ss 35.5 /
ls 31.5 / ll 27.8 ms - the linear layer is cheaper, but the block is
GEMM-dominated. Honest conclusion: linear attention is a long-context tool,
and the hybrid ratio that recovers quality is higher than 1:1 - a documented
upgrade path.

## C5. PHOTON-lite: bounded local attention  [DONE, measured - the decoder primitive]

Ingredients: PHOTON (bounded local decoder, window R + C - 1), C1.
Novelty: low as a mask; the measured memory/quality trade-off on a char LM
is the value.
Feasibility: `window=W` is a MiniGPT option - the causal mask also drops
keys older than W, with the absolute position offset tracked through a
truncated KV cache (`start`), so the bounded cache stays bit-exact vs a full
forward while positions fit in ctx.
Verification: gradcheck f64 with window=3; window=1 makes attention the
identity on v (out == v, probs == I); the truncated cache equals the full
forward at 1e-12 while staying at `window` entries; `bench_photon.py`:
quality full 2.8056 vs window 8 2.7514 (2 seeds - locality costs nothing at
short context), decode at ctx 256 with window 32: 64 tokens in 18.8 ms
cached vs 28.2 ms recompute (CI, 1.5x), cache bound 8x smaller.
Not implemented (scope): the chunk encoder, the context converter and the
recursive-reconstruction / next-context losses - the full PHOTON hierarchy.
Once the context window slides the cache is dropped: learned absolute
position embeddings go stale (same root cause as C1; fixed by RoPE).

## C6. MLA-style latent KV cache  [DONE, measured]

Ingredients: DeepSeek MLA, C1.
Novelty: low as described, but a *measured* latent-cache ratio vs quality
on CPU is a useful data point.
Feasibility: `kv_rank=r` in MiniGPT - the cache stores k.Dk and v.Dv (2r
values per position instead of 2.dh) and the up-projections are absorbed
into the query (q.Dk) and the output ((p.c_v).Dv^T), so the score cost is
T.r too.
Verification: f64 at r = dh with orthonormal D: max logit diff 4.11e-15 vs
the full cache (exact). Rank curve (f32, untrained random bases): r=dh
1.67e-6, dh/2 2.7, dh/4 3.9 - below full rank random projections are
destructive (a trained MLA learns them, absorbed into Wk/Wv/Wo), so the
cache win (dh/r: 1x / 2x / 4x / 8x smaller) costs quality until trained.
Decode 128 tokens at ctx 64 (CI): 33.2 ms full vs 67.4 ms latent - no CPU
speed win at this size, the extra kernel calls dominate the FLOP saving.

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

## C8. Bernstein certificate for the shipped GELU kernel  [DONE, measured]

Ingredients: kernel-forge K1+K3+K5+K6, SpearVM's `gelu_erf` (its error was
estimated by sampling, not proved).
Novelty: high for this repo - it turns "approximation with sampled error"
into "rigorous sup-norm bound" for a kernel that actually ships.
Feasibility: `spur_math/certify.py` - exact rational intervals (`Iv`), the
erf series enclosure with an alternating tail bound, the Bernstein hull and
the certificate of the shipped erf rational (`certify_erf_rational`).
Verification: certified sup |erf - xP(x^2)/Q(x^2)| over [0, 3.5] =
**1.472e-4** vs the measured max **2.337e-5** on a 400k-point grid: the
certificate dominates and is 6.3x loose. Plain interval subdivision gives
**7.711e5** - 10 orders of magnitude worse (the dependency problem, exactly
as kernel-forge measured: 2.7e-10 vs 5.9e-1). `tests/test_certify.py`
asserts bound >= measured, bound < 100x measured and loose > 1e5 x bound.

## Top picks for this run

All eight combos are now DONE or explicitly scoped: C1-C4, C6-C8 measured, C5
at the decoder primitive (the full hierarchy is documented as not
implemented). The remaining upgrades are the ones each entry names: RoPE for
a sliding cache, a trained MLA, the 8-layer 7:1 layout, the PHOTON chunk
encoder with its two extra losses.
