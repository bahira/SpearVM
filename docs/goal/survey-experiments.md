# Survey - bahira/experiments: what SpearVM can reuse

Inputs: `C:\Users\Yuri\Documents\experiments` (cloned from bahira/experiments).
Method: two parallel read-only surveys - the C code (`xpv4/`, `plato/c/`) and the
Python lab (`science/`, `bench/`, `tools/`, `docs/feed.json`) - each checked
against SpearVM's tree. Every number below is copied from the repo's own docs
or reports; nothing was executed here, so none of them is re-measured.
Status is has / partial / missing **in SpearVM**.

## C code (xpv4/, plato/c/)

| Technique | Status | Mechanism + evidence | Number (source) |
|---|---|---|---|
| Exact-only argmax election | partial | Seed the election with the exact winner, never the int8 probe max: `XP_FP32_RERANK` resets to `-FLT_MAX` and elects on exact scores (`xpv4/xp_d128_gqa.c:854-860`). The probe is an over-estimate, so the exact winner loses otherwise. SpearVM has `certified_argmax` but no shortlist-election path nor a regression test for this pitfall | before: exact winner lost 12/16 (`docs/I-09-xpv4-real-data.md:121`); after: 16/16, 5.6x vs FP32 at B=16 (`:124-125`) |
| Dual box/ball KV bound + exact query-error budget | partial | Query int16-quantized, exact residual `eps_Q1` added to both bounds; box = one integer dot after blending U/L by sign; bound = min(box, ball) (`xpv4/xp_d128_gqa.c:166-184,234-258`). SpearVM's `kv8` has one bound family (`0.5*attn_scale*||q||_1*s_k`), no block stats, no query budget | context scaling ~3.5x at T=4096 to ~30x at T=8960 (`docs/G-2-xpv4-longer-context.md:18`) |
| VNNI i16 x i8 exact integer dot | missing | `_mm512_dpwssd_epi32` over D=128 in 32-lane steps (`xpv4/xp512_d128.c:10-19`), box variant blends U/L then one VNNI dot (`:21-34`), dispatch on avx512f+bw+vnni. SpearVM's AVX-512 is f32/f64 only | contract: both paths return the same integers (`xpv4/xp512_d128.h:5-8`) |
| Hierarchical page k-d tree + banded exact/mean tiers | missing | Bottom-up tree of page boxes/radii (`xp_d128_gqa.c:445-489`), prune under `thr = m_best - g_cut*rel` (`:505-527`), exact inside a band, page-mean aggregate far (`:692-742`) | defaults `g_cut=21.0f`, `g_far=5.0f` (`:441-442`) |
| Exhaustive bound-violation audit as PASS | partial | Every page member checked against its bound, PASS only when `viol == 0 && nb_f == nb_t && calign > 0.99` (`plato/c/xp_plato_d128.c:214-240`). SpearVM tests bounds on random tensors, not on real QKV | 0 violations at D=64/128/256 (`docs/M06-plato-real-dims.md:27-29`) |
| Ellipsoid (diagonal Mahalanobis) page bound | missing | `<q,x-mu> = sum(q_d s_d)((x_d-mu_d)/s_d) <= ||diag(s)q|| R_M`, min'ed with box/ball (`xp_d128_gqa.c:371-423,530-534`) | sigma floored at 1e-6, R_M inflated (1+1e-6) (`:411,423`) |
| Procrustes polar fit + closed-form scale | missing | Higham iteration `R <- (R + R^-T)/2` from `M/||M||_F` (`plato/c/xp_plato_d128.c:165-175`), `s = trace(R^T M)/||A||_F^2` (`:176-179`) | D=64: s=1.84983 (true 1.85), orth_err 3.73e-13, cos(adjoint) 0.999991 (`M06-plato-real-dims.md:27`) |
| Adjoint query transform | missing | `<q_B, sR k_A> = <sR^T q_B, k_A>`: rotate the query once, O(D^2), instead of every key (`xp_plato_d128.c:6-7,193-206`) | cos(adjoint) 0.999991 vs control -0.20369 (`M06:27`) |

## Python lab (science/, bench/, tools/, docs)

| Technique | Status | Mechanism + evidence | Number (source) |
|---|---|---|---|
| Exact-invariant battery | partial | Every fast path against an independent exact reference: MLA absorption, chunked CE vs fp64, Blelloch scan, Min-P mask, RoPE matrix vs phasor, INT4 KV | "MLA ... 8.88e-16", "4.44e-16" (`docs/J-batch7-spear-invariants.md:36-49`) |
| Rotation invariance of bounds + Procrustes recovery | missing | Rotate K,Q by orthogonal R: ball bound invariant, AABB not; Procrustes recovers R, noise sweep | ball shift 1.78e-15 vs AABB 0.3367 (`docs/M48-j04-adversarial.md:27-28`); cos 0.999997 at sigma<=1e-3, 0.375 at sigma=1 (`docs/feed.json:296`) |
| Adversarial + relative-tolerance bound audit | missing | Families target degenerate/tight chunks; false negatives at abs 1e-9 vs rel 1e-12 | tight_far9: AABB 35 / ball 45 / dual 60 of 300 at abs tol, 0 at rel (`M48:78-114`) |
| Ellipsoid dual-norm block bound | missing | `s_max <= (q.c + ||(K_b-c)q||_2)/sqrt(d)` from `A-uu^T >= 0`, exhaustive false-negative check | d=64 B=8: pruned 6.1% -> 31.7% (`docs/M08-j03-dual-bound.md:106`); mean opened 82.6% vs 93.7% ball (`M08:38-57`) |
| Materialized bound-pruned kernel: cost measured | partial | Interleaved timing of brute vs pruned vs bound-only | pruned "x6.8 to x16.6" slower than brute; "the bound alone already costs 2.3 to 12.8x the complete bruteforce" (`docs/J03-pruned-kernel.md:103-107`) |
| Compression speed regime (L3 vs DRAM) | partial | Raw vs compressed while traversing cache levels | compressed GEMV "~2.9x SLOWER than raw"; XENO decomp "~0.4 GB/s" flat while raw 5.81->2.99 GB/s (`docs/I-06-l3-vs-dram-result.md:7-36`) |
| int8 top-K shortlist + exact FP32 rescore | partial | Sorted top-K during the probe, exact rescore of candidates, election on exact scores (`docs/M02-int8-probe.md:44-58`) | K=16: 16/16 vs int8 4/16; second head 0/16, true max rank 750-896 (`M02-int8-probe.md`) |
| Winner's curse of int8 key error | partial | Sign of `e = e_q.K + qhat.e_K` conditioned on winning vs exact top1-top2 gaps | std(e)=1.548, winner error +1.44..+3.07, gaps 0.005-0.24 (`docs/M02-int8-exact.md:34-44`) |
| Analytic bf16 ratio model | partial | ratio from exponent-code entropy H, exception fraction p, padding P | `ratio = P*(0.5 + H/16 + 0.0031 + 1.5p)`, `|delta| <= 0.0011` over 11 sources (`docs/E8-ratio-invariance.md:57-117`) |
| Shannon rate-distortion sanity bound | missing | Every empirical (H, D) point must lie above `R(D) = 0.5 log2(sigma^2/D)` | 0 points below the bound; gap +0.845 / +0.9470 bits (`docs/feed.json:102,203`) |
| Fair-thread pinning + N-run stats + JSONL | partial | Pin 1 thread before import, N repeats, median/pstdev, append JSONL | medians 46.1/102.7/109.2/1.0 MB/s, std 19.2/52.7/63.3/0.37 (`docs/G2-G4-fair-thread-stats.md:9-32`) |
| Local-vs-CI repro check + machine-readable feed | missing | Normalize headers, mask timing tokens, compare with atol/rtol, exit 0/1/2; feed.json schema | "j07 DIFFERE then IDENTIQUE at atol 1e-12" (`feed.json:287`) |
| Histogram softmax over residual-quantized codes | missing | 256-bin histogram turns the softmax sum into <=256 terms per surviving bucket | lnZ 3.55e-15, top-1 agreement 100%, 0.46x brute time (`docs/feed.json:167`) |
| Bitmask + Hamming exact upper bounds | missing | Binary keys in u64, UB from AND/OR masks and centroid + max|q|, best-first descent | argmax exact; blocks opened 21.7% clustered / 27.6% uniform (`feed.json:145`) |
| Cross-ISA integer invariant under SDE | partial | Same kernels compiled AVX2 and AVX-512 VNNI, case-by-case vs scalar under Intel SDE, extreme inputs | 4096 cases per function, 0 differences (`docs/M17-avx512.md:9-95`) |

## Top picks for SpearVM (ranked)

1. **Exact-only argmax election + regression test** - one correctness rule; the
   measured payoff was 4/16 -> 16/16 hits. Cheap and directly about `kv8`'s
   certified argmax.
2. **Ellipsoid dual bound for `kv8`** - tightens the ball at small blocks
   (6.1% -> 31.7% pruned), BUT the same lab measured bounds costing more than
   they save (`x6.8 to x16.6` slower): port it only with an end-to-end timing
   check in the same commit.
3. **int8 shortlist + exact rescore, with the N-06 failure kept** - K=16 gave
   16/16 on one head and 0/16 on the next: a fixed K must not ship without a
   rank bound or adaptive K. This is exactly SpearVM's 75% certified / 25%
   fallback situation.
4. **Exact-invariant battery** - each invariant is a cheap one-file test against
   an exact reference; a regression template for every certificate.
5. **VNNI i16 x i8 dot** - bit-exact parity with the scalar path makes it
   trivially verifiable, and it moves the int8 bound path into C.
6. **Analytic bf16 ratio model** - predicts compressed sizes within 0.0011;
   useful for `bf16_codec` sizing decisions.
7. **Procrustes + adjoint query transform** - cross-model query alignment with
   a measured identity check and no-adjoint control.
8. **Cross-ISA integer invariant under SDE** - the protocol (4096 cases, 0
   differences) SpearVM's AVX-512 integer kernels would need.

## Honest negatives (kept on purpose)

- Bound-pruned kernels are slower than brute force in that lab (`x6.8-16.6`),
  and the bound alone costs 2.3-12.8x - a caution for our own bound-based code.
- Compressed GEMV is ~2.9x slower than raw; XENO decompression is DRAM-flat at
  ~0.4 GB/s - compression is a size win, not a speed win.
- int8 shortlist with fixed K does not generalise to a second head (0/16).
- INT4 selection never hit the exact argmax (0/16) without an FP32 rerank.

Not verified here: nothing was executed, the numbers are the repo's own; the
SpearVM statuses rest on grep plus the files cited, not a full audit.

## Ported into SpearVM (2026-12-25)

- **Histogram softmax (`J-10`)**: `spur_math/histogram_softmax.py` (`ResidualQuantIndex`, exact vs brute force `O(N)` reference).
- **Exact Top7-3Bit ratio predictor (`N-09` analog)**: `predict_top7_ratio` in `spur_math/bf16_codec.py` (exact byte match against `compressed_size(compress(x))`).
- **Procrustes + adjoint query + P8 boilerplate strip**: `spur_math/closed_forms.py` (`procrustes_align`, `adjoint_query`, `strip_boilerplate_mean_pool`).
- **Exact closed forms (`J-38`)**: `spur_math/closed_forms.py` (`e8_roots`, Conway-Sloane `project_e8`, `eigvalsh_3x3_cardano`, `wasserstein1_1d`).
- **Exact-only election & flat-score regression (`I-09` / `N-06`)**: `tests/test_experiments_salvage.py`.
