# kernel-forge + speararchitecture - techniques

Survey of two read-only clones:
`C:\Users\Yuri\AppData\Local\Temp\opencode\survey\kernel-forge` and
`C:\Users\Yuri\AppData\Local\Temp\opencode\survey\speararchitecture`.
Every source file, test, benchmark script and stored result file was read. Numbers below are
quoted from the repo; each one carries its source path. Where a number exists only as a README
sentence or a ledger entry (not a stored benchmark output), that is stated.

Provenance tags used below:
- **[stored]** = a JSON/Markdown measurement file in the repo.
- **[script]** = printed by a script at run time; no stored output file in the repo.
- **[ledger]** = a claim recorded in `loop_state.json` (the project's own log), not a raw output.
- **[README claim]** = a README sentence only.

---

# Part 1 - kernel-forge (certified minimax kernels in a bytecode VM)

Repo layout: `kernelforge/{vm,minimax,bernstein,interval,expr,audit,exact}.py`, `tests/test_kernel.py`,
`demo.py`, `docs/MEASURED.md`.

## K1. One bytecode, three semantics (float64 / exact rational / exact interval)

- **Mechanism**: a program is a flat list of ops (`C` push constant, `X` push argument, `ADD`,
  `MUL`, `NEG`, `SAVE` pop to register, `LOAD` push register). A single generic stack driver is
  parameterized by the arithmetic, so the *same* bytecode runs as float64 (what ships), as exact
  `Fraction` arithmetic, and as exact rational intervals. A transcendental argument is computed
  once, `SAVE`d, and re-`LOAD`ed by each Horner step of the polynomial that replaces the call (one
  register suffices because saves are properly nested).
- **Where**: `kernelforge/vm.py` - `_stack` (lines 26-50), `precompile` (53-55, converts constants
  to float once for the fast path), `run_fast`/`run_exact`/`run_iv` (58-72), `horner_prog` (75-84).
- **Measured** [stored]: `docs/MEASURED.md` - "float VM (precompiled) 234.8 us/point",
  "exact VM 1.2 ms/point - 5x the float path"; "parity at 100 points: float path vs exact
  bytecode <= 1.6 ulps". The test `tests/test_kernel.py::test_vm_semantics_agree` asserts
  `run_exact ==` the polynomial value, the interval contains it, and the float result is within
  8 ulps.
- **Transferable to SpearVM?** Yes. The three-semantics trick is the cheapest way to guarantee the
  fast path and the certified path never silently disagree: one interpreter, three arithmetic
  backends. The exact VM cost is paid once per range, not per point.

## K2. Chebyshev proposal, re-expanded exactly to monomial rational coefficients

- **Mechanism**: use the Chebyshev interpolant (near-minimax for smooth functions) in the
  well-conditioned Chebyshev basis, then convert to the monomial basis *exactly* with rational
  arithmetic. Coefficients are kept as `Fraction(float(c))` - the exact binary value of each
  float - so nothing is ever rounded behind the proof. The proposal is explicitly *not* trusted:
  it is only a candidate, the certificate is the claim.
- **Where**: `kernelforge/minimax.py` - `chebyshev` (lines 22-37) does the basis conversion with
  binomial coefficients; the module docstring (lines 1-13) states "The Chebyshev proposal is
  near-minimax, not minimax: the certificate is the claim, and it certifies exactly what was
  built." (also `README.md` line 58).
- **Measured**: no standalone number; it is the input to K3/K4 (erf degree 14 proposal etc. in
  `docs/MEASURED.md`).
- **Transferable to SpearVM?** Yes. Proposal in a stable basis + exact re-expansion + independent
  certificate is a clean separation of "heuristic search" from "proof".

## K3. Bernstein-hull certificate (tight, exact, immune to the dependency problem)

- **Mechanism**: for a kernel `f` with a known power series `f = sum a_k x^k + R` (R an interval
  bounding the tail), the difference `q = f - p` is *one* polynomial `sum (a_k - p_k) x^k` plus R.
  Over `[u,v]` the graph of a polynomial lies in the convex hull of its Bernstein control points
  for any degree `N >= deg(q)`; so `max q <= max_i B_i` and `min q >= min_i B_i`, exactly in
  rational arithmetic. Degree elevation (`nextra=16`) makes the control polygon converge to the
  curve, so the bound gets tight. Because `q` is one polynomial and not two intervals subtracted,
  the interval-dependency problem disappears.
- **Where**: `kernelforge/bernstein.py` - `shifted_power_coeffs` (21-30), `bernstein_coeffs`
  (33-44), `hull` (47-56), `_exp_series`/`_erf_series` with closed-form tail bounds (61-84),
  `certify_series` (91-107, subdivides 32 subintervals and takes the worst hull).
- **Measured** [stored]: `docs/MEASURED.md` - erf on [0,2], degree 14:
  "Bernstein certificate (whole range): 2.683e-10  [2.8 s exact]" and
  "measured max on 1e5 points:          2.468e-10".
  The same polynomial with plain subdivision: "plain interval certificate:          5.911e-01".
  Composite `exp(-x*x) * erf(x/2)`: "propagated certificate (whole range): 1.985e-06" vs
  "plain subdivision (cross-check):      1.251e+00 - the dependency problem".
  `tests/test_kernel.py::test_bernstein_is_tighter_than_subdivision` asserts
  `tight < loose / 10` for erf degree 12.
- **Transferable to SpearVM?** Yes - highest-value item. It converts "polynomial approximation
  with a sampled error estimate" into "rigorous sup-norm bound over the whole range", and it is
  pure rational arithmetic, i.e. exactly the kind of workload an exact-numerics VM exists for.
  Cost: only kernels with an implemented series (`exp`, `erf` here) get it; others fall back to K4.

## K4. Plain interval-subdivision certificate (rigorous, loose; used as cross-check)

- **Mechanism**: subdivide `[a,b]` into `nsub` intervals; on each, evaluate `ref_iv(x) - poly_iv(x)`
  with exact interval arithmetic and take the worst magnitude. Rigorous over the whole range, but
  loose when coefficients alternate in sign, because interval arithmetic cannot see that the
  reference and the polynomial vary together.
- **Where**: `kernelforge/minimax.py` - `poly_iv` (45-50), `certify` (53-68).
- **Measured** [stored]: `docs/MEASURED.md` - 5.911e-01 vs the Bernstein 2.683e-10 for the same
  erf polynomial (9 orders of magnitude loose, still rigorous).
- **Transferable to SpearVM?** Yes, but only as an independent cross-check (the repo itself uses
  it exactly that way: `audit.certify_expr(..., subdiv=32)` computes `loose` alongside `bound`).

## K5. Exact rational intervals with rigorous series enclosures

- **Mechanism**: `Iv` is a closed interval with `Fraction` endpoints. Transcendentals come back
  as provable enclosures with closed-form remainders: `exp` via partial sum + geometric tail; `erf`
  via the alternating series with tail bound and an interval for `2/sqrt(pi)`; `log` via
  `2*atanh(z)` after range reduction by powers of 2 with a rational enclosure of `ln 2`; `sqrt`
  via integer `isqrt` on a scaled rational (exact by construction); `tanh` and `gelu` are derived
  from these. Constants are rational enclosures (`PI`, `LN2`), never float values.
- **Where**: `kernelforge/interval.py` - `PI`/`LN2` (23-24), `sqrt_frac` (27-35), class `Iv`
  (38-92), `_exp_parts`/`exp_iv` (97-120), `_erf_nonneg`/`erf_iv` (130-152), `_log1p_series`/
  `log_iv` (157-188), `sqrt_iv` (193-196), `tanh_iv`/`gelu_iv` (201-215).
- **Measured** [stored]: `tests/test_kernel.py::test_series_enclosures_contain_the_true_values`
  checks containment against `math.*` for exp/erf/log/sqrt/tanh at fixed points (tolerance 4 ulps);
  `test_gelu_enclosure_contains_the_true_value` additionally asserts `iv.hi - iv.lo < 1e-6`.
  `pytest -q`: "11 passed" (`docs/MEASURED.md`).
- **Transferable to SpearVM?** Yes. This is the reference semantics the VM's certified path needs;
  the remainder bounds are the part people usually get wrong.

## K6. Certified degree search + exact error propagation through the program

- **Mechanism**: range analysis first computes an exact interval for every AST node. Each
  transcendental gets a local error budget `target / (4 * #calls)`. `best_kernel` scans degrees,
  starts certifying at the first degree whose cheap grid error is `<= target/2`, and keeps
  certifying upward until the certified bound passes the target (keeping the best so far).
  Error through the program is propagated exactly: `ADD` adds errors; `MUL` uses
  `ma*eb + mb*ea + ea*eb` with `ma`,`mb` the operand magnitudes; a kernel call returns its
  certified bound. The result is a rigorous `|compiled - reference|` bound for the shipped program.
- **Where**: `kernelforge/expr.py` - `best_kernel` (142-175), `compile_expr` (178-234), the
  `emit` closure's error rules (199-231); certificate dataclass in `kernelforge/audit.py` (16-27).
- **Measured** [stored]: `docs/MEASURED.md` - "kernels: exp degree 15 certified 1.06e-08, erf
  degree 11 certified 3.62e-08", "propagated certificate (whole range): 1.985e-06  [7.6 s]",
  "|float path - true value| <= 7.263e-09 (upon the certificate 2.0e-06)".
  `tests/test_kernel.py::test_compiled_expression_is_certified` asserts
  `cert.bound <= target * 4` (documented "budget slack is x4 per kernel").
- **Transferable to SpearVM?** Yes. Per-node interval range analysis + exact op-level error
  propagation is the core of a certifying compiler, and it is small (about 60 lines here).

## K7. Pointwise parity audit of the float path

- **Mechanism**: at sample points, run the shipped float bytecode and the exact bytecode on the
  same input; report the worst difference in ulps of the exact value, and the worst distance from
  the float result to the reference interval endpoints. This is the "fast path vs certified path"
  audit on top of the range certificate.
- **Where**: `kernelforge/audit.py` - `parity` (43-56).
- **Measured** [stored]: `docs/MEASURED.md` - "parity at 100 points: float path vs exact
  bytecode <= 1.6 ulps".
- **Transferable to SpearVM?** Yes - it is the runtime half of the K1 promise (the static half is
  the certificate).

## K8. Exponent-bucket exact accumulation (the XENO idea)

- **Mechanism**: a finite float is an integer mantissa times a power of two (`frexp`, then
  `m * 2^53`, exponent `e-53`). Summing floats grouped by exponent becomes an integer sum:
  associative, order-free, bit-for-bit reproducible. Dot products bucket by `ex + ey`. Unbucketing
  is exact via `Fraction(v) * 2^e`. The float path is not order-free.
- **Where**: `kernelforge/exact.py` - `split` (13-18), `exact_sum` (25-30), `exact_dot` (33-39),
  `naive_sum` (42-46).
- **Measured** [stored]: `docs/MEASURED.md` - for `[1e16, 1.0, -1e16, 1.0]`: "naive sum, left to
  right: 1.0", "naive sum, reversed:      0.0", "fsum (correctly rounded): 2.0",
  "exact (exponent buckets): 2.0  = 2"; and "200 random floats, 50 orderings: naive sum takes
  24 distinct values, exact takes 1". Tests assert equality with the rational sum and order
  independence (`tests/test_kernel.py` lines 96-122).
- **Transferable to SpearVM?** Yes. It is a tiny primitive that gives deterministic reductions (1 thread == 8 threads), useful anywhere a VM accumulates.

---

# Part 2 - speararchitecture (validated algebraic operators for ML + hyper-light char-LM)

Repo layout: `spear_activations.py`, `spear_constants.json`, `portable/` (C99 header, JS module, C audit),
`spear_llm.py`, `drift_monitor.py`, `bench_*.py`, `refine_fit*.py`, `hof_verify.py`, `loop_state.json`,
stored results in `bench_attn.json`, `bench_light.json`, `hof_results.json`, `results_ops.json`.
The README is in French; all quotes were translated only where marked.

## S1. Rational-sqrt activation family (SiLU and GELU without exp/erf)

- **Mechanism**: one shape, `x * (a + b*x / (c + sqrt(d + x*x)))`, fitted minimax-style to
  `x*sigmoid(x)` (SiLU) and `x*Phi(x)` (GELU). Constants live in one JSON and are shared by
  Python, C99 and JS. The GELU linear-cap family failed (see S6); this rational-sqrt family was
  discovered by the refit loop and restored training parity.
- **Where**: `spear_activations.py` - constants `C` (22-31), `silu` (39-42), `gelu` (44-46),
  `_np_rstep`/`silu_np`/`gelu_np` (89-99); `spear_constants.json`; `portable/spear_activations.h`
  (`spear_rstep` 50-53, `spear_silu` 55-59, `spear_gelu` 61-65); `portable/spear_kernels.js`
  (6-20); fitting in `spear_ops.py` `refit()` (74-101) and `refine_fit.py` / `refine_fit2.py`.
- **Measured** [stored]:
  - Accuracy: `results_ops.json` `refit2.silu_linf` = `0.04016131243711207`;
    `refit3.gelu_rational_linf` = `0.05096189841174527`. (The header's "4.0e-2" / "5.1e-2" are
    rounded versions of these.)
  - Training parity (tiny_shakespeare char-level, 500 steps, seed 1337) [ledger]
    `loop_state.json` `training_ledger_500steps_seed1337`: d96nl3 0.35M - `silu` 2.9873 vs
    `spear_silu` 2.9584; d64nl2 0.11M - `silu` 3.0309 vs `spear_silu` 3.0122. Seed 1338 [README
    claim, `README.md` §5.2]: `silu` 3.0811 vs `spear_silu` 2.9626 (loop_state.json iter 19:
    "l'algebrique gagne 2/2 seeds (Δ +0.029 puis +0.119)").
  - Eager torch speed is *worse* [stored]: `results_ops.json` `torch_speed` - F.silu
    `speedup 0.5198638243863436` (ref `8.238883333979174` ms vs spear `15.848156666227926` ms on 4M elements);
    F.gelu `0.8097760460148997`; softplus `0.34888861255474246`; tanh `0.6084277776909968`.
    README §7 is honest about this: the real win is JS (×2.96, [README claim]), MCU and custom kernels.
  - ALU cost model: 12 units vs 27 for SiLU, 12 vs 27-34 for GELU (`portable/spear_activations.h`
    lines 9-10; `bench_light.py` `cost_table`, lines 55-71).
- **Transferable to SpearVM?** Yes, with one caveat: the VM needs a `sqrt` kernel in its ISA
  (`kernelforge` already shows how to enclose `sqrt` exactly). The shape is one sqrt + one div +
  a few mul/add per element - a natural VM kernel - and it comes with a training-parity protocol,
  not just an error number.

## S2. Purely algebraic Gaussian CDF (Phi without erf)

- **Mechanism**: `clamp(0.5 + 0.5 * (b*x) / (c + sqrt(d + x*x)), 0, 1)` - the same rational-sqrt
  shape, calibrated to the true CDF. It saturates outside the nominal domain by clamping.
- **Where**: `spear_activations.py` `phi` (55-59), `phi_np` (102-104); constants
  `spear_constants.json` `"phi"`; `portable/spear_activations.h` `spear_phi` (74-82);
  `portable/spear_kernels.js` (30-36).
- **Measured**:
  - Global L-inf vs the true CDF [stored]: `hof_results.json` `phi_ours_global` =
    `0.04437013537353013`, identical to `spear_constants.json`
    `"validated".phi_linf_true_cdf` = `0.04437013537353013`.
  - The nominal-domain figure 3.7e-3 on [-4,4] and the C audit threshold 5.0e-3
    (`portable/test_spear.c` line 71) are [README claim] / code thresholds - no stored per-domain
    measurement file for [-4,4] exists.
  - Honest bug record [ledger]: `loop_state.json` iteration 12, "G-FACT#4 phi etait fitte contre
    la sigmoide logistique au lieu de la vraie CDF - attrape par l'audit C, corrige". The
    `refit3.phi_linf` = `0.009844410057825659` in `results_ops.json` is from the *buggy*
    sigmoid-target fit; do not cite it as CDF accuracy.
- **Transferable to SpearVM?** Yes - it is a cheap, bounded, erf-free CDF kernel; pair it with the
  exact `erf_iv` reference to keep the certificate honest.

## S3. Softplus (one exp), in-domain tanh Pade, exact softsign gate

- **Mechanism**:
  - Softplus: `max(x,0) + u*(A+u)/(B+C*u)` with `u = exp(-|x|)` - a Pade[2/2] of `log1p(u)`, one
    exp instead of exp+log.
  - Tanh: Pade[3/2] `(x + a*x^3)/(b + c*x^2)` clamped to [-1,1]; valid in-domain only.
  - Softsign: the exact rational gate `x/(1+|x|)`, bounded, zero transcendence (6 ALU units). It
    was adopted from the Hall-of-Fame audit *as a gate primitive*, explicitly not as a sigmoid
    replacement.
- **Where**: `spear_activations.py` `softplus` (49-52), `softsign` (62-65), `tanh_indomain_np`
  (113-116); `portable/spear_activations.h` (67-72, 84-95); `spear_constants.json`
  `"softplus"`/`"tanh_indomain"`.
- **Measured** [stored]: `results_ops.json` parity - softplus `0.0001700874374714889`
  (`refit2.softplus_linf` = `0.0001700874374713779` - two independent fits agreeing to 1e-16);
  tanh on [-1,1] published form `0.23475675212326524` -> refit `1.4417933415611373e-05`; tanh on
  [-8,8] `0.6937146990797154` (unusable outside the domain). Softsign-as-gate error vs sigmoid
  (7.2e-4) is a [README claim]; `hof_verify.py` computes it but `hof_results.json` does not store it.
- **Transferable to SpearVM?** Yes for softplus and softsign; tanh only if the VM carries a domain
  guard, since the clamp hides unbounded error outside [-1,1].

## S4. Exact O(n) Wasserstein-1 for 1-D histograms

- **Mechanism**: for normalized histograms on a common grid, `W1 = sum_i |CDF_p(i) - CDF_q(i)|`
  (bin units): one pass, two running sums, no solver, no iteration. Exact by identity, not by
  approximation.
- **Where**: `spear_activations.py` `exact_wasserstein1` (119-121);
  `portable/spear_activations.h` `spear_exact_wasserstein1` (97-111);
  `portable/spear_kernels.js` `wasserstein1` (56-65); uses: `drift_monitor.py`,
  `examples/ex2_drift_monitoring.py` (`DriftMonitor` class), `bench_ot.py`, `bench_w1_suite.py`.
- **Measured**:
  - `bench_ot.py` [script] (D=256 random histograms; printed, no stored JSON; same table in
    `README.md` §5.5): exact W1 = 3.778550 bins; SPEAR exact 0.09 ms; scipy `wasserstein_distance`
    2.49 ms (relerr 2.4e-14, "x28"); Sinkhorn log-domain 3000 it 57.7 s with 76 % error
    ("x642000"). `loop_state.json` iteration 11 [ledger] records the same.
  - D=2048 [README claim] §5.9 / [ledger] `loop_state.json` iter 21: "x9-17 vs scipy valeurs
    identiques".
  - Drift monitor [README claim] §5.6 / [ledger] iter 12: threshold 2.37 bins calibrated on 25
    clean batches, 0 false alarms, drift injected t=40 detected t=44 (1024 samples), 76/80
    post-drift ticks alerting, x6.9 vs scipy cumulative.
- **Transferable to SpearVM?** Yes - one line of code, no dependency, exact by identity. Ideal as a
  deterministic reduction kernel and as a drift metric for anything the VM produces.

## S5. Linear attention, O(N) - the operator in detail

- **Mechanism (formula)**: per head,
  `O_i = (sum_{j<=i} k_j (x) v_j) . q_i / (q_i . sum_{j<=i} k_j)` with `eps = 1e-6` added to the
  denominator. With `normalize=True` (the default), `q` and `k` are L2-normalized first, which makes
  the score a scale-invariant cosine (the "Cauchy-Schwarz" name). The causal prefix sums are
  implemented as `cumsum` over the outer products `k_j (x) v_j` and over `k_j`, so the sequence
  cost is a scan instead of a T x T score matrix.
- **Complexity**: O(N) in sequence length for a fixed head dim; per token and head the work is
  `hd^2` (outer product + matrix-vector) plus a cumulative sum. Memory in this implementation is
  `O(B*h*T*hd^2)` because the full outer-product tensor is materialized before `cumsum`; the
  comment in `examples/ex3_linear_attention.py` (line 19) gives the crossover heuristic
  "hd=16 -> crossover theorique ~hd^2=256 tokens". No softmax, no exp - pure mul/add/div.
- **Where**: `spear_llm.py` `LinearAttn` (lines 120-151). Variants in the same file:
  - `DecayedLinearAttn` (154-195): RetNet-style decay `S_t = lam*S_{t-1} + k_t (x) v_t`, computed as
    `lam^t * cumsum(k (x) v / lam^j)`; `lam` learned per head, bounded [0.60, 0.95]; computed
    internally in float64 because "lam^-j atteint ~1e20+, float32 deborde en backward" (comment,
    lines 179-180).
  - `DeltaRuleAttn` (198-235): `S_t = S_{t-1} + beta*(v_t - S_{t-1} k_t) k_t^T`, `o_t = S_t q_t`,
    sequential exact scan, L2-normalized keys to bound S, learned `beta` per head.
  - `hybrid` (Block/GPT wiring, 244-251 and 316-317): alternate softmax/linear layers.
- **How it is validated**:
  - Speed: `bench_attn.py` times forward+backward (`B=2, D=96, H=4` i.e. hd=24, 10 reps) against
    `SoftmaxAttn`. Stored in `bench_attn.json` [stored]: T=128 `0.47877703863297616`; T=256
    `0.20907916650128103`; T=512 `0.29028898546624193`; T=1024 `1.0104898482388571`; T=2048
    `1.0764516069547698`; T=4096 `1.9145523310367638`. I.e. linear loses below ~1024 and wins
    above. The hd=16 rows in `README.md` §5.3 ("4096: x3.73, 8192: x5.06-8.46") and the headline
    "x1.9 @2048, x5.1 @8192" are [README claim] / [ledger] (`loop_state.json` iter 7: "crossover
    T~1024, x1.91@4096 (hd24), x3.73@4096 / x8.46@8192 (hd16)"); there is no stored JSON for the
    hd=16 or 8192 runs - `bench_attn.py` hardcodes D=96, H=4 and stops at 4096.
  - Quality: training parity table (`README.md` §5.2; `loop_state.json` training ledger + verdicts)
    [ledger] - pure linear attention degrades short-T quality ("qualité T=128 dégradée (~3.35)",
    iter 7); RetNet decay fails (3.3471), delta-rule fails (3.3460), hybrid recovers to 3.1208
    vs softmax references 2.9873-3.0128. Verdict recorded: "PERF VALIDEE long-T seulement
    (x1.9-8.5 à 4k-8k) ; qualité courte-T mur non resolu".
- **Transferable to SpearVM?** Yes for the operator itself: it is pure arithmetic (mul/add/div,
  optional normalize), causal by construction, and maps to a scan/cumsum primitive plus a
  matrix-vector kernel; hd^2 per token is a fixed, VM-friendly constant. The documented failures
  (decay, delta rule, short-T quality) are part of the package: don't expect the O(N) form alone to
  match softmax at short context.

## S6. Falsification / refit ledger (the "grounded loop")

- **Mechanism**: every claim is formulated falsifiably, measured by an executable script, refit if
  it fails, cross-audited adversarially (C <-> Python <-> JS, fixed seeds), and given a typed
  verdict. Gaps are typed (`G-FACT`, `G-PERF`, `G-SPEC`...), verdicts are logged, and the ledger
  keeps the negative results too.
- **Where**: `loop_state.json` (iterations with depth L3/L4, `gaps`, `verdicts`, `bugs_fixed`,
  `training_ledger_500steps_seed1337`, `convergence: PROVISIONAL`); `README.md` §6.
- **Measured**: it is a process, but it caught real errors, e.g. [ledger]: the Phi fit against the
  logistic sigmoid instead of the true CDF (iter 12), the inflated SDPA speedup claim x4.22 ->
  corrected x1.37 median after an interleaved re-measurement (iters 15 and 17), and the
  float32 overflow in decayed attention (iter 14).
- **Transferable to SpearVM?** Yes - the ledger format (typed gaps + verdicts + retained negative
  results) is a cheap discipline that keeps benchmark claims honest.

## S7. Hall-of-Fame audit harness

- **Mechanism**: implement each champion formula verbatim from the registry and compare it to
  ground truth on its *nominal* domain; verdict ADOPTED / FAST SLOT / REJECTED. It also audits the
  repo's own formulas with the same harness.
- **Where**: `hof_verify.py`; results in `hof_results.json`.
- **Measured** [stored] (`hof_results.json`): `silu_hof` `0.2230068219976146` (published claim
  7.8e-4); `gelu_hof` `0.07973826863275854` (claim 5.3e-4); `phi_hof_global`
  `0.036753730901237125` (claim 1.4e-4); `softplus_hof` `1.2266236517100353` (claim 2.3e-4);
  `tanh_hof_dom1` `0.30679133896398836` (claim 1.6e-4); `softplus_hof_fast`
  `61.683860314862265`. Own formulas for comparison: `phi_ours_global` `0.04437013537353013`,
  `softplus_ours` `0.0001700874374714889`, `tanh_ours_dom1` `1.4417933415611373e-05`.
- **Transferable to SpearVM?** Yes - a standard "implement the claim verbatim, measure on the
  nominal domain, publish the verdict" harness applies to any kernel library.

## S8. Measurement discipline (interleaved timing, adversarial probe, multi-seed)

- **Mechanism**: alternate the two arms round by round to neutralize machine-load drift; keep
  best-of-N with early stop on noisy machines; re-run headline claims with a second seed; assign a
  subagent to attack the claim.
- **Where**: `bench_speed.py` (manual vs fused SDPA vs bf16); `bench_cache.py` ("best-of-3 (les
  timings Windows sont bruites : outliers >30x vus)", lines 41-52); `loop_state.json` iters 15/17/19.
- **Measured** [ledger]: `README.md` / `loop_state.json` - SDPA: initial non-interleaved claim
  x4.22, corrected to "x1.37 median" after 6 interleaved rounds, "la variance machine est x4 entre
  rounds"; SDPA logits identical to 6e-7 [README claim]; bf16 autocast abandoned (~20x slower on
  CPU); multi-seed activation win +0.029 / +0.119.
- **Transferable to SpearVM?** Yes - especially for any kernel speed comparison on this Windows box.

## S9. ALU cost model for kernel comparison

- **Mechanism**: cost units `mul/add = 1, div = 4, sqrt = 2, exp/log = 20`; count units per
  element and per token to compare exact vs algebraic kernels (and to bill the whole model).
- **Where**: `bench_light.py` `cost_table` (55-84), `portable/spear_activations.h` comment (line 3
  of the JS header: "Unites ALU : mul/add=1, div=4, sqrt=2, exp/log~=20").
- **Measured** [stored]: `bench_light.json` (model-level): fp32 val `2.9653301000595094`, int8 val
  `2.965954899787903`, disk `1396.9892578125` KB -> `440.3642578125` KB, throughput field
  `speedup: 1.651026679428315` (fp32 tok/s over int8 tok/s - i.e. int8 is *slower*; the README's
  latency ratio 0.61 is the inverse), ternary post-training val `3.767703652381897` (packed
  `145.8984375` KB). README §5.1: activation bill -56 % op-level, -2.6 % end-to-end [README claim;
  the cost table is reproducible from `bench_light.py`].

## S10. KV-cache incremental generation with bit-exact parity

- **Mechanism**: prefill the prompt, then decode one token per step with a per-layer K/V cache; the eviction experiment ranks keys by future attention mass and compares scoring rules.
- **Where**: `spear_llm.py` `GPT.generate` (346-367), `kv_parity` (370-376), `cmd_kv` (558-602); `bench_cache.py`.
- **Measured** [README claim / ledger]: parity "max|diff| = 0.0" bit-exact (§5.8; iter 21);
  speedup x1.14-1.92 (overhead-bound, ~4 ms fixed dispatch on the micro-model); eviction at 50 %:
  H2O 0.64-0.75, tri-dimensional rules 0.58-0.70, random ~0.50, window ~0.40 (§5.7; iter 8 -
  the tri-dim rules reach ~67 % of the paper claim but do not beat plain H2O).
- **Transferable to SpearVM?** Partial - the parity harness (naive forward vs incremental prefill
  must be bit-identical) is worth copying; the eviction results are model-specific.

---

# Top 3 ideas worth porting

1. **Bernstein-hull certificate on a three-semantics VM** (K1 + K3 + K5 + K6).
   Why: it is the only technique here that turns a numerical kernel into a *proved* one, it is pure
   rational arithmetic (the native workload of SpearVM), and the same bytecode gives ship path,
   exact path and certified path with no chance of silent divergence. The error-propagation rules and
   per-kernel budget split are small enough to port almost verbatim.
2. **Cauchy-Schwarz O(N) linear attention** (S5).
   Why: pure mul/add/div, causal by construction, `hd^2` per token, and it comes with a full
   validation matrix (speed crossover, quality failures of the decay/delta variants, hybrid
   recovery). Directly implementable as a VM operator plus a cumsum primitive; the honest caveat is
   short-T quality.
3. **Exponent-bucket exact accumulation** (K8).
   Why: ~15 lines that make reductions associative, order-free and bit-for-bit reproducible
   (measured: 24 distinct naive results vs 1 exact over 50 orderings); it is a natural VM
   primitive and the foundation for deterministic parallel kernels.

Honorable mentions: exact O(n) Wasserstein-1 with the drift-monitor pattern (S4) - one line, x28
vs scipy, immediately useful; and the rational-sqrt activation family with its training-parity
protocol (S1).
