# Combos - ranked candidate fusions

Milestone M3. Each combo: the ingredients (with their sources), what is
genuinely new about the combination, feasibility on CPU with the current
bricks, and how it would be verified. "Novelty" is judged against the sources
surveyed in `survey.md`, `survey-forge-arch.md`, `survey-superspear.md` and
`survey-xeno.md` - a combo is novel when no single source does it.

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
Quality measurement is C4's job. Follow-up: fused C scan kernel
`spur_linear_attn_f32` reaches 1432x vs numpy softmax at T=2048 (see below).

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
Follow-up: retried with a 360-step draft and a cached-greedy baseline - still
a loss (0.37x/0.28x/0.16x vs cached, see below).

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
upgrade path. Follow-up: a 4-layer curve (`ssss` 3.2468 vs >= 3.6014 for any
pattern with a linear layer) confirms one linear layer dominates the loss
(see below).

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
Not implemented in this round (scope): the chunk encoder, the context
converter and the recursive-reconstruction / next-context losses - the
full PHOTON hierarchy. Follow-up: implemented as `spur_math/photon.py`
(see "Follow-up round" below). Once the context window slides the cache is
dropped: learned absolute position embeddings go stale (same root cause as
C1; fixed by RoPE in the follow-up, 2.90x faster cached than learned).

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
Follow-up: trained bases + absorbed decode measured - absorbed is 1.56x/1.51x
faster than the explicit latent path but still behind the full cache, and
trained bases do not beat fixed at this budget (see below).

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
Follow-up: the full shipped GELU formula is certified <= 3.6425e-4 inside the
clamp plus a 1.93e-6 tail (`certify_gelu_erf`); the algebraic activations get
their own certificates (see below).

## Follow-up round (all DONE, CI run on `6befcee`)

- **RoPE sliding-window cache (upgrade of C1/C5)** - `pos="rope"` rotates
  q/k instead of learned absolute embeddings, so the cache stays exact and
  bounded beyond ctx. CI (`bench_rope.py`, ctx 256, window 64, 320 tokens,
  2 layers d 128): `cached == uncached` asserted for both; learned cached
  872.5 vs uncached 1682.0 ms (1.93x); RoPE cached 301.3 vs uncached
  1974.3 ms (6.55x); RoPE cached 2.90x faster than learned cached.
- **Trained MLA bases + absorbed decode (upgrade of C6)** - `train_bases=True`
  makes Dk/Dv trainable (gradcheck f64); `absorb()` precomputes the
  absorbed inference weights. CI (`bench_mla.py`): absorbed decode 1.56x
  (r=8) / 1.51x (r=4) faster than the explicit latent path (max diff
  2.1e-6 / 1.9e-6), still behind the full cache (51.0 vs 55.4/56.7 ms);
  quality rank 4: full 2.7308, latent fixed 2.8156, latent trained 2.8235 -
  trained bases do NOT beat fixed at this budget (negative result kept).
- **Fused linear-attention C kernel (upgrade of C2)** - `spur_linear_attn_f32`
  in `src/spur_kernels.c`, bound as `linear_attn_kernel`; f32 matches the
  f64 reference to 1e-4 relative. CI: 0.09/0.16/0.30/0.58/1.14 ms at
  T=128..2048 = 87x/183x/351x/714x/1432x vs numpy softmax.
- **4-layer hybrid ratio curve (upgrade of C4)** - CI, 60 steps, 1 seed,
  batch 16: `ssss` 3.2468, `lsss` 3.6037, `llss` 3.6014, `llls` 3.6047,
  `llll` 3.6345 - one linear layer anywhere dominates the loss. Forward
  B=2 T=512: `ssss` 87.4 ms vs `llll` 70.9 ms.
- **Spec-decode retry (upgrade of C3)** - draft trained 360 steps (loss
  2.7578 vs target 2.6006), cached greedy baseline added (`greedy_cached`,
  exact). CI: plain 24.5 ms, cached 15.8 ms, spec K=2/4/8 42.9/56.6/100.7 ms
  = 0.57x/0.43x/0.24x uncached and 0.37x/0.28x/0.16x cached, acceptance
  30.0/15.0/7.5% - still a loss (negative result kept).
- **Full PHOTON hierarchy (upgrade of C5)** - `spur_math/photon.py`:
  chunk encoder, causal context block, converter (R conditioning vectors),
  local decoder, reconstruction + next-context MSE losses. CI
  (`bench_photon_full.py`): 2.7957 vs MiniGPT 2.7857 mean loss (2 seeds,
  120 steps), 140601 vs 51001 params; KV cache at T=256 22528 vs 131072 B
  (5.82x smaller); forward B=2 T=512 28.4 vs 18.6 ms.
- **C9 Certified tier pruning (xeno)** - `spur_math/certified.py`:
  `bf16_truncate`, `trunc_error_bound` (exact formula), `certified_argmax`.
  CI (`bench_certified.py`): 0 disagreements; certified fraction k=0..7:
  0/0/1.0/18.8/49.5/76.6/92.2/100.0%.
- **C10 Activation fast-slot + algebraic certificates (superspear +
  kernel-forge)** - `spur_math/activations.py`: rational-sqrt silu/gelu/phi,
  softplus Pade, exact softsign, Wasserstein-1, ALU cost table, fast-slot
  gate, centered-interval certificates. CI: call floor 0.004 ns/elem;
  `gelu_erf` 0.963 ns/elem champion (Linf 2.05e-5); `gelu_quintic` 0.656
  ns/elem, Linf 1.74e-2, ADMIT unresolvable (<3 sigma); rational gelu/silu
  reject (9.21/8.17 ns/elem, Linf 5.10e-2/7.53e-2); certificates gelu
  rational <= 0.20082, phi rational <= 0.014237. GELU certificate
  (`certify_gelu_erf`): <= 3.6425e-4 inside the clamp + 1.93e-6 tail.
- **C11 Orthonormal FWHT (xeno)** - `spur_math/fwht.py`: `fwht_last_axis`,
  self-inverse, preserves L2 norm and inner products, zero-pads to a power
  of two, dtype preserved (tests).

## Infra round (10 must-have items, CI run 50137670719 on `691f4f7`)

- **Fused C attention kernel (C1/C5 upgrade)** - `spur_attn_f32` bound as
  `attn_kernel`: causal QK^T + softmax + PV in one call (dh <= 64, GQA,
  `t_past`/`start`/`window`, optional probs, OpenMP). CI: 6.59x forward vs
  numpy (0.8 vs 5.6 ms, B=4 T=128 H=4 dh=32), 12.94x cached single-token
  decode (T_all=256, 0.02 vs 0.26 ms), max diff 6.6e-7; MiniGPT f32 vs f64
  logits max diff 7.1e-7.
- **GQA / MQA (E: DeepSeek-style kv sharing)** - `MiniGPT(n_kv_heads=h)`,
  gradchecked f64, cache exact; hkv=4/2/1 params 53856/49760/47712, KV cache
  at ctx 256 131/65.5/32.8 kB.
- **int8 KV cache + certified argmax (xeno `ub_t`)** - `spur_math/kv8.py`:
  3.56x smaller cache (36 vs 128 B/value at dh=32), score bound >= measured
  error, 75.0% argmax certified with 0 disagreements; numpy reference, not
  wired into the model loop.
- **Top-k heap kernel** - `spur_topk_f32`: O(n log k), deterministic ties by
  smaller index, NaN skipped; feeds `top_k` sampling.
- **Batched generation + top-k/top-p sampling** - `generate_batch` equals one
  `generate` per seed exactly; `top_k=1` / tiny `top_p` == greedy.
- **Byte-level BPE tokenizer** - 512 tokens on 30.3 kB docs = 1.85 B/token,
  train 1.5 s, heap encode 1486 kB/s (identical ids to the naive scan);
  exact roundtrip, deterministic, JSON save/load; MiniGPT trains on its ids.
- **`.xnt` interop (xeno)** - `spur_math/xnt.py`: reads/writes the XNT1
  shard container (`magic | u32 hlen | JSON | blobs`, raw entries, zero-copy
  mmap); verified against xeno's own reader locally. bf16 entries (XENO
  codec) are refused by name.
- **Training recipe** - warmup + cosine `lr_at`, global-norm `clip_grads`,
  `train_step_accum` (equals one big batch within 1e-5).
- **mmap checkpoint container (xeno container shape)** - 64-byte header +
  JSON index + CRC32, zero-copy `np.memmap` views, corruption raises;
  MiniGPT `save_mmap`/`load_mmap` bit-identical.
- **Packaging** - `package` CI job builds sdist + wheel, installs the wheel
  in a clean venv outside the checkout, imports and runs the C kernels.
- **Scale bench + perf registry** - 986,745-param MiniGPT, ctx 256: 12x2x256
  train 1.0 s (6262 tok/s), cached decode 903 tok/s; JSON uploaded as CI
  artifact (`perf-registry`).

## Top picks for this run

All eight combos are DONE or explicitly scoped: C1-C4, C6-C8 measured, C5
at the decoder primitive. The follow-up round closed every named upgrade:
RoPE (sliding cache), trained MLA + absorbed decode, fused C kernel,
4-layer hybrid curve, 360-step spec-decode retry, the full PHOTON hierarchy
(one coarse level), plus certified BF16 tier pruning, the activation
fast-slot family with certificates and orthonormal FWHT. The infra round
then added the 10 must-have items above (fused attention kernel, GQA, int8
KV bound, top-k, batch/sampling, BPE, training recipe, mmap checkpoints,
packaging, scale bench + registry). The remaining upgrades are longer
training budgets (8-layer 7:1, MLA at scale), a nested multi-level PHOTON,
and MoE / DSA sparse attention on top of the new top-k kernel.
