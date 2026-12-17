# superspear - techniques

Survey of the repository cloned at `C:\Users\Yuri\AppData\Local\Temp\opencode\survey\superspear`
(read-only survey; HEAD `8a658fbef97a61bcf1a83183e72b84962eeedcbb`, 2026-12-15, package version 1.11.3).
Paths below are relative to that repository root.

What the project is: **SPEAR** ("Symbolic Pareto Evolutionary Algorithm for Research") is a TypeScript
symbolic-regression engine (NSGA-II genetic programming over expression trees), a benchmark registry of
111 tasks, a ledger of 92 audited kernels, and a multi-backend exporter (JS, WebAssembly, MISRA-C:2012 C99,
CUDA C, PyTorch, Rust, Triton). This survey records only techniques and numbers actually read in the repo.

**Provenance rule used throughout:** numbers marked *(measurement file)* come from a generated report or
JSON artifact; numbers marked *(README claim)* are prose claims in README/PAPER/RESEARCH-REFERENCE that are
not re-derived here; numbers marked *(computed)* were counted by me from the files.

---

## 1. Search strategy

### 1.1 Multi-objective GP: NSGA-II over (accuracy, tree size) with an ALU/SFU cost model
- **Mechanism:** Expression trees are evolved with non-dominated sorting + crowding distance; the Pareto
  objectives are the task metric (selection fitness, parsimony-penalised) and tree size; a third
  constrained objective (OOD violation) is layered on Deb's constrained NSGA-II rule (feasible dominates
  infeasible).
- **Where:** `src/lib/spear/engine.ts` (`nonDominatedSort`, `crowdingDistance`, `dominates`, `evolve`),
  `src/lib/spear/loop.ts` (per-task generation loop).
- **Cost model:** `OP_COST` in `engine.ts`: `add/sub/mul/relu/abs/neg/sq/max/min = 1`, `cube/sqrt = 2`,
  `pdiv = 4`, every transcendental (`exp sin cos atan log asin tanh acos erf`) = 20. Mirrored in
  `spear-rs/src/ir.rs` (`op_cost`). A knob `setTranscendentalCost(1)` switches to a "GPU mode" where SFU
  ops are treated as free.
- **Transferable to SpearVM?** Yes. A cheap op-cost table inside the search objective is directly reusable
  for any kernel-fitting search; it is a small table that needs no infrastructure.

### 1.2 Parsimony pressure annealed over the budget
- **Mechanism:** selection fitness is `metric × (1 + p·min(80,size))` (min tasks) where
  `p = 0.0014·(0.3 + progress²·2.5)`, `progress = iterations/budget`: exploration early, compact deployable
  formulas late. The penalty never alters the reported metric.
- **Where:** `src/lib/spear/loop.ts` (`parsimony`, `selectFitness`, `PARSIMONY_BASE = 0.0014`).
- **Transferable to SpearVM?** Yes. Annealing size pressure is a one-function change to any GP loop.

### 1.3 Dual population A/B (heritage vs exploration) with migration
- **Mechanism:** population of 72 is split: slots `[0,36)` are "heritage" (seeded from the task's seed pool
  and mutated only by local polish/crossover, arbitrated by a UCB bandit), slots `[36,72)` are "exploration"
  (random trees, aggressive crossover/mutate bandit). Every 8 generations, 3 elites from each half swap with
  the worst of the other half (the generation elite is never migrated away).
- **Where:** `src/lib/spear/loop.ts` (`HERITAGE = POP >> 1`, `MIGRATE_EVERY = 8`, `MIGRATE_K = 3`,
  `OperatorBandit`).
- **Transferable to SpearVM?** Yes, as a pattern: it is a cheap way to keep a "local search" lineage and a
  "global search" lineage alive simultaneously without running two processes.

### 1.4 UCB bandits over breeding operators and across tasks
- **Mechanism:** (a) per-task UCB1 bandit chooses between `polish` / `cross` (heritage) and
  `cross` / `mutate` / `cross+mutate` (exploration); reward = signed relative metric improvement of the
  child vs parent, clipped to ±1. (b) A global UCB allocator chooses which task gets the next iteration:
  `score = max(0, recentImprovement) + 0.9·sqrt(ln(totalSteps+2)/(iterations+1)) + urgency`.
- **Where:** `src/lib/spear/loop.ts` (`OperatorBandit`, `UCB_C = 0.9`, budget-allocation block).
- **Measured negative result:** the same bandit idea applied to polish *magnitudes* ("autosteer") scored
  worse than the fixed schedule on every seed: "baseline (fixed polish magnitudes) 671 | autosteer v1 397 |
  autosteer v2 510" (`REPORTS/DISCOVER_AUTOSTEER.md`, *measurement file*, sumLevels over 3 seeds).
  Verdict in that file: "Only 3 seeds and a single machine, so this is a strong hint, not a proof."
- **Transferable to SpearVM?** Yes for the operator bandit; the autosteer result is a useful warning that
  adapting polish step size by bandit is not automatically a win.

### 1.5 Constant refinement by coordinate descent + closed-form snapping
- **Mechanism:** every numeric constant is hill-climbed with a shrinking step ladder
  (`[scale, scale·0.3, scale·0.08, 0.02, 0.005, 0.001]`, ± directions, budget 40–600 evals), then constants
  are snapped to a precomputed table of closed forms (π, e, √2, ln2, π/2, 15π/4, 128/3, small rationals
  n/d …), but a snap is kept only if it strictly improves the score. `roundConst` truncates to 6 decimals
  unless the value is a recognised closed form (then full f64 is preserved).
- **Where:** `src/lib/spear/engine.ts` (`refineConstants`, `CLOSED_FORMS`, `snapConstants`, `roundConst`).
- **Numbers in the code comment:** truncation cost "kerr 1.7e-23 -> 3.8e-17, mel_scale 3.9e-25 -> 9.1e-2"
  (`engine.ts`, *in-code measured claim*, single-constant snap isolation makes kerr worse: "snapping 128/3 alone
  makes the metric WORSE (5.8e-17 vs 3.8e-17) … yet 15pi/4 AND 128/3 together give 1.7e-23").
- **Transferable to SpearVM?** Yes, strongly. Exactness in kernel fitting is usually lost to constant
  truncation; snap-if-and-only-if-better plus combined-candidate testing is a small, general trick.

### 1.6 Pruning and algebraic simplification
- **Mechanism:** `prune` replaces subtrees by a child when the score stays within a tolerance
  (`≤ score·1.002`), 3 passes, then simplifies. `simplify` does constant folding, nested-constant collapse
  (`(x+a)+b → x+(a+b)`, `c1·(c2·x) → (c1c2)·x`), `x/const → x·(1/const)` **only when |const| ≥ 1e-4**
  (below that the protected-division rails are semantic), `x²·x → x³`, `x/√x`-style rules, etc.
- **Where:** `src/lib/spear/engine.ts` (`prune`, `simplify`, `canonicalKey`).
- **Transferable to SpearVM?** Yes. Note the subtlety: the `1/c` rewrite is gated by the evaluator's
  protection floor because discovered formulas exploit the rails as saturation.

### 1.7 Seeded end-to-end RNG + canonical memo cache
- **Mechanism:** a mulberry32-style seeded PRNG (`setSeed`, `rand`) drives evolution; every AST is memoized
  under a canonical string key (`canonicalKey`), cache capped at 20 000 entries; dataset noise uses a
  *separate* fixed-seed xorshift stream keyed per task tag (FNV-1a hash), so metrics depend only on the
  formula, never on search seed or task construction order.
- **Where:** `src/lib/spear/engine.ts` (`setSeed`, `rand`, `canonicalKey`), `src/lib/spear/math-utils.ts`
  (`DATASET_SEED`, `withDataset`, `resetDatasetStream`), `src/lib/spear/loop.ts` (`cachedEval`).
- **Why it matters (documented incident):** previously `setUniformSource(rand)` wired dataset noise to the
  search PRNG, so "free_fall wandered over 2.9e-4 … 5.1e-4 for one fixed formula" (comment in
  `math-utils.ts`; see also `REPORTS/AUDIT-2026-09.md` §2.2).
- **Transferable to SpearVM?** Yes. Separate data stream from search stream is a requirement for any
  replayable benchmark ledger.

### 1.8 Scaffold seeding / warm-up (the project's stated biggest lever)
- **Mechanism:** each task has a `seedPool` of shape-only ASTs (rationals, Padé [3/2], rsqrt family,
  reciprocal powers, exponential decay, trig carriers, task-specific motifs), which are constant-refined
  once ("multi-start warm-up") before evolution. Champions from *other* tasks are re-injected as warm-up
  bricks, variable-renamed, size-capped (`size ≤ 14`, `depth ≤ 6`), and explicitly never the task's own law
  (`loadBootstrapSeeds` in `src/lib/spear/tasks/shared.ts`).
- **Where:** `src/lib/spear/loop.ts` (warm-up block), `src/lib/spear/heritage.ts` (`compositeSeeds`),
  `src/lib/spear/tasks/factories.ts`, `src/lib/spear/tasks/shared.ts`.
- **Numbers (README claim, `RESEARCH-REFERENCE.md`):** adding reciprocal powers + rsqrt seeds produced "Kerr
  light deflection 5.4e-5 → 1.4e-7 ~380×", "Lennard-Jones 9.0e-2 → 4.4e-4 ~200×", "KdV soliton 9.6e-1 →
  7.4e-3 ~130×". Lesson quoted there: "discovery quality depends less on budget than on which algebraic
  bricks are available at warm-up."
- **Transferable to SpearVM?** Yes. This is the single most portable search idea: seed shapes, not
  constants; let refinement tune constants.

### 1.9 Regime taxonomy (R1-R4)
- **Mechanism:** a qualitative classification of tasks: R1 served law (exact form expressible with served
  primitives), R2 classic approximant (human form exists), R3 unintuitive substitution (cheaper algebra
  exists), R4 hidden human trick (needs an insight / scaffold).
- **Where:** `PAPER.md` §3, `paper/main.tex` §"The Four Difficulty Regimes".
- **Transferable to SpearVM?** Partly; it is a planning vocabulary, not code.

---

## 2. Closed-form kernel forms and the cost/accuracy trade-off

### 2.1 Two operating points per kernel: `precise` and `fast`
- **Mechanism:** every ledger task can hold two validated forms: the precise champion (lowest error) and a
  fast variant (cheapest form that still passes level ≥ 2, or deployment grade R² ≥ 0.98). A cost-sorted
  archive of validated forms is maintained across the whole population each generation (cap 12), because the
  metric-elite Pareto front evicts cheap shapes. A displaced champion is demoted to `fast`, never lost.
- **Where:** `src/lib/spear/loop.ts` (`fastArchive`, `FAST_ARCHIVE_MAX = 12`), `src/lib/spear/tasks/types.ts`
  (`r2` hook), ledger entries (`fast`, `fastTree`, `fast.deploy`).
- **Computed counts from `ledger/`:** 92 entries, all with an AST; 56 carry a `fast` slot; 18 of those are
  flagged `deploy: true`; 84 carry a `holdout` number; 31 carry `speedupSource: "measured"`.
- **README claim:** "56 of 92 ledger kernels keep a validated fast slot (54 strictly cheaper than their
  champion)" (`RESEARCH-REFERENCE.md`).
- **Transferable to SpearVM?** Yes. A second, cheaper operating point per kernel with a validation gate is
  directly useful for any kernel library.

### 2.2 Fast-slot production pipeline (five independent mechanisms)
1. **Cost-sorted archive during search** (`loop.ts`, above).
2. **Git-archaeology backfill:** `scripts/backfill-fast.ts` replays every historical `spear-hall-of-fame.json`
   revision (`git rev-list` + `git show`), re-scores each old champion against *current* task data, and keeps
   it as fast slot only if it is validated (level ≥ 2), strictly less accurate than the champion, and strictly cheaper.
   Incident quoted in that file: an old revision priced `erf(x)` at 1 unit, so one run "overwrote 7 good fast
   slots with the exact law"; hence the AST is the only trusted source of cost/metric/level/text.
3. **Padé/Taylor algebraization:** `scripts/fill-fast-slots.ts` substitutes transcendental subtrees with
   algebraic approximants (`e^v` Padé [2/2], `sin` Taylor to v⁵, `cos` Taylor to v⁴, `tanh` Padé-style),
   then prunes and coordinate-refines constants against the task metric; a slot is written only if cheaper
   than the champion and validated (level ≥ 2 or R² ≥ 0.98).
4. **Sister-task donation:** the same script builds `shapeKey` (canonical tree key with variables renamed
   v0, v1…) of one-variable champions, harvests their validated fast slots as donors, and transplants them
   into any task with the same champion shape. Documented example (README claim,
   `RESEARCH-REFERENCE.md`): `swiglu_fused = u·silu(g)` inherits silu's 3-unit relu slot → "4 units instead
   of the 23" a local Padé on `exp` costs.
5. **Re-fit after donation:** `scripts/refit-fast-slots.ts` loops `refineConstants` to a fixed point on donated
   slots. Documented number in its header: "refit de swiglu_fused 9.011e-3 -> 7.628e-3 (-15 %) à coût égal"
   (*in-code measurement claim*).
- **Transferable to SpearVM?** Yes, especially (4): shape-key matching lets one validated approximation be
  reused across kernels that share a subtree.

### 2.3 Fast slots are pruned when the hardware disagrees
- **Mechanism:** measured wall-clock of champion vs fast slot overrides the cost model; a fast slot that
  measures slower than its champion is deleted from the ledger (`repair-ledger.ts`,
  `audit-champions.ts` rule `fast-slot-slower`).
- **Where:** `scripts/repair-ledger.ts`, `scripts/audit-champions.ts`, `REPORTS/fast-slots-bench.md`.
- **Numbers:** "**40 resolvable** of 46 measured. **32** deliver ≥1.2× real speedup; **5** deliver under 1.05×"
  (`REPORTS/fast-slots-bench.md`, *measurement file*). `RESEARCH-REFERENCE.md` reports "ten fast slots
  deleted" after measurement (e.g. `bessel_j0` ×0.37, `fast_exp_alu` ×0.92, `gaussian_kernel` ×0.96) and
  "Validated fast slots read 65 → 55" (README claim).
- **Transferable to SpearVM?** Yes. Never ship a "fast" variant that has not been measured faster than what it replaces.

### 2.4 Minimax fitting: not present
- **Finding:** The repo does **not** implement minimax (Chebyshev/Remez) fitting. L∞ appears only as a
  *reported secondary metric* (`linfError` in `src/lib/spear/math-utils.ts`, stored as `secondary` in task
  evaluations) and as a small fitness term in the ad-hoc discover tools (`scripts/discover.ts`:
  `fitness: -(m + 0.05 * linfError(pred, ys))`). The primary objective is always MSE; one comment
  (`src/lib/spear/tasks/shared.ts` line 928, layernorm rsqrt) only mentions "a bounded minimax algebraic
  form" as motivation. The KV task is the only max-direction metric ("Masse d'attention future conservée (%)").
- **Transferable to SpearVM?** n/a (absence). If SpearVM needs worst-case error guarantees, minimax fitting
  would have to be added; SPEAR offers no implementation to copy.

### 2.5 Noise-floor-calibrated milestones
- **Mechanism:** for regression tasks, the exact generating law is evaluated on the noisy data to obtain the irreducible noise floor; milestones are `≤ 3×`, `1.5×`, `1.1×` floor. For noiseless tasks the floor is replaced by a precision floor `(max|y|·1e-15)²`, because `MSE ≤ 3·0` would be unreachable ("Nine machine-exact laws were pinned at L2 by this").
- **Where:** `src/lib/spear/tasks/factories.ts` (`buildRegressionTask`, lines ~403-423 and milestone block).
- **Transferable to SpearVM?** Yes. Calibrating pass thresholds against the achievable floor instead of absolute MSE avoids unreachable or meaningless gates.

---

## 3. Evaluation rails and numerical semantics

### 3.1 Protected division as a semantic primitive
- **Mechanism:** `pdiv(a,b)` floors the denominator at ±1e-4 (sign preserved) and clamps the result to
  ±1e4. Every backend reproduces this exactly (JS, WASM opcode sequence, C `copysignf`/`fminf`/`fmaxf`,
  Python `min/max`, Rust helper, Triton helper). Discovered formulas *exploit* the rails as free
  saturation: PAPER.md §2.3 states "the Gaussian CDF champion *exploits these rails as free saturation* —
  its tiny divisor (3.4e-5) turns the division into a hard plateau, exactly the shape of Φ" (README-level
  claim; note the current `ledger/gaussian_cdf.json` precise champion is an erf-based form at cost 23,
  speedup ×1.48, so that description predates or refers to a different champion revision).
- **Where:** `src/lib/spear/engine.ts` (`evaluateNode`, `toC`, `toMisraC`, `toPython`), `src/lib/spear/wasm.ts`
  (`pdiv` opcode sequence), `spear-rs/src/eval.rs` (`pdiv`), `spear-rs/src/emit.rs` (`_spear_pdiv`).
- **Transferable to SpearVM?** Yes. If the search may emit divisions, a total, documented division operator
  (plus the rule that optimization must not rewrite below its floor) is what keeps every backend bit-consistent.

### 3.2 Documented evaluation rails
- **Mechanism:** `exp` clamps input to ±50; `log` floors at 1e-30; `asin/acos` clamp to [-1,1]; `sqrt` is
  `sqrt(|x|)` (sign erased). All rails are identical on every backend and are what the parity tests probe.
- **Where:** `src/lib/spear/engine.ts`, probed in `scripts/test-operators.ts` ("[21] rails" section: e.g.
  `clamp exp haut` == `Math.exp(50)`, `plancher pdiv 0` == `1e4`, `plancher log` == `Math.log(1e-30)`).
- **Transferable to SpearVM?** Yes. Rails make an otherwise partial expression language total and testable.

### 3.3 Keijzer linear scaling with "shaped node" discipline
- **Mechanism:** fitness of a shape is judged after the optimal affine rescale `a·p+b` (least squares), and
  the *reported* formula is the wrapped, self-contained tree, so the metric always belongs to the exact
  formula displayed. The loop's memo returns the shaped node, not the raw one.
- **Where:** `src/lib/spear/engine.ts` (`fitLinearScaling`, `wrapAffine`), `src/lib/spear/tasks/factories.ts`
  (`evaluateScored`), `src/lib/spear/loop.ts` (`cachedEval` comment).
- **Why it matters (documented incident):** pairing a raw AST with the metric of its wrapped form shipped
  fast slots like "`atan(x)`" labelled 3.6e-4 while atan(x) really scores 8.9e-1 (`REPORTS/AUDIT-2026-09.md` §2.1).
- **Transferable to SpearVM?** Yes. Linear scaling massively helps GP on kernels with unknown output scale;
  the discipline "store the formula whose metric you store" is mandatory.

---

## 4. Ledger and certification format

### 4.1 Ledger layout: one JSON per task + generated bundle
- **Mechanism:** `ledger/<taskId>.json` is the source of truth (granular diffs); `spear-hall-of-fame.json`
  (1 509 026 bytes in this clone) is a generated compatibility bundle rebuilt on every write by
  `saveLedger()`, the single write door. Orphan files are pruned when their task disappears.
- **Where:** `src/lib/spear/ledger.ts`, `ledger/` (92 files).
- **Transferable to SpearVM?** Yes. Per-task files avoid whole-file rewrite conflicts; a generated bundle keeps old readers working.

### 4.2 Entry schema (observed fields)
- **Mechanism:** a ledger entry (e.g. `ledger/gaussian_cdf.json`) carries: `taskId`, `title`, `direction`
  (`min`/`max`), `metric`, `level` (0-5 milestone grade), `formula` (printed text), `seed`, `iteration`,
  `holdout`, `tree` (serialized AST `{o, v, n, c}`), `fast` `{formula, metric, level, formulaCost, deploy,
  measured}` and `fastTree`, and `speed` `{formulaCost, exactCost, speedup, speedupModelled,
  speedupSource, costProfile, measured {measuredSpeedup, nsFormula, nsExact, nsChampion, nsFast,
  agreement, resolvable, harness}, vsIterative, vsSolverContext {label, speedup, note, honestSpeedupVsReference}}`.
- **Where:** `ledger/*.json`; consumers `spear-rs/src/ledger.rs`, `scripts/*.ts`.
- **Transferable to SpearVM?** Yes. The important design choice is that the AST, not the text or the metric, is the record's identity, and every derived number is annotated with its provenance (`speedupSource`).

### 4.2b Milestone ladder as the certification level
- **Mechanism:** `level` is the max milestone reached: activations use fixed MSE thresholds (`<1e-2,
  1e-3, 1e-4, 1e-5, 1e-6`); regression tasks use noise-floor multiples; KV uses oracle-gap closure. Level ≥ 2
  is the minimum for a fast slot; R² ≥ 0.98 is the alternate deployment grade.
- **Where:** `src/lib/spear/tasks/factories.ts`, `src/lib/spear/tasks/shared.ts` (`buildKvTask` milestones).
- **Transferable to SpearVM?** Yes. A milestone ladder tied to the achievable floor rather than absolute MSE is a portable certification grade; keeping the threshold definitions in the task definition (not in the ledger) means the ledger only stores the achieved level.

### 4.3 Self-audit: recompute everything from the AST, trust nothing stored
- **Mechanism:** `scripts/audit-champions.ts` re-derives metric, level, formula text, cost, speedup, holdout,
  OOD, R² and fast-slot coherence from each stored AST against the live task definition, assigns severity
  `ok/info/warn/fail` per issue code (`metric-drift`, `level-inflated`, `formula-desync`, `cost-stale`,
  `strawman-baseline`, `fast-not-faster`, `fast-metric-drift`, `overfit`, `ood-blowup`, `low-r2`,
  `speedup-not-real`, `speedup-unmeasurable`, `no-seed`, …), classifies provenance
  (`recovered-seed` / `rewrite-of-law` / `search`), and `--strict` exits 1 on any fail. It runs in CI.
- **Where:** `scripts/audit-champions.ts`, `REPORTS/champion-audit.md`, `.github/workflows/ci.yml`.
- **Numbers:** "Verdict initial : **79 des 89 records se contredisaient eux-mêmes**" → "records en échec
  79/89 → 0" after repair (`REPORTS/AUDIT-2026-09.md` §1, §5, *measurement file*). Metric reproduction uses
  `REL_TOL = 1e-6` with `ABS_FLOOR = 1e-30` (below ~1e-20 drift is treated as platform libm noise).
- **Transferable to SpearVM?** Yes, strongly. This is the core certification idea: the ledger is only as trustworthy as an independent recomputation from the stored artifact.

### 4.4 Provenance classification (recovery vs discovery)
- **Mechanism:** a champion textually equal to the seeded reference law is `recovered-seed`; one exact where
  the law is also exact is `rewrite-of-law`; otherwise `search`. The repo states: "15 of the 16 exact
  'search' champions were exactly this (gelu, legendre_p2, cosh_curve…)". The CI workflow comment
  (`.github/workflows/ci.yml`) notes the package once shipped "89 of 90 kernels".
- **Where:** `scripts/audit-champions.ts` (provenance block), `REPORTS/champion-audit.md`.
- **Transferable to SpearVM?** Yes. Seeding the reference law is legitimate, but calling recovery a discovery is not.

### 4.5 The "strawman baseline" rule
- **Mechanism:** `iterativeBaseline` is contractually "how practitioners compute this *without* a closed form".
  If a task also ships a closed-form reference, any advertised multiplier vs the iterative solver is moved to
  `speed.vsSolverContext` (context, never a speed claim) and CI fails if it reappears.
- **Where:** `scripts/audit-champions.ts`, `scripts/price-fast.ts`, `scripts/run-farm.ts` (`stripStrawman`),
  `scripts/fix-strawman-baselines.ts`.
- **Numbers:** `gaussian_cdf` "×2000" advertised vs "×1.48" honest (inflation 1353×); `kerr` ×184.6 → ×1.31;
  `qfi_dephasing` ×28.6 → ×0.79 (`REPORTS/AUDIT-2026-09.md` §6bis). PAPER.md §4.3 withdraws the earlier
  ×1840 claim explicitly.
- **Transferable to SpearVM?** Yes. Any "speedup vs solver" claim needs an accuracy-matched, realistic baseline.

---

## 5. Export targets

### 5.1 WebAssembly: hand-rolled binary encoder, no toolchain
- **Mechanism:** `toWasmBytes` emits a real `.wasm` module byte-by-byte: type section with two signatures
  (main: `f64^n → f64`; imported unary `f64 → f64`), import section `env.{exp,sin,cos,atan,asin,log,tanh,acos,erf}`,
  function/export sections (export name `spear`), code section. Core ops are native WASM f64 opcodes
  (`add/sub/mul/div/min/max/abs/neg/sqrt`); `relu → max(0,x)`; `sq/cube → repeated mul`; transcendentals are
  imports; rails are emitted inline (clamp sequences, `copysign` via `0xa6` for `pdiv`).
- **Where:** `src/lib/spear/wasm.ts`, `src/lib/spear/wasm.ts` header comments; `docs/spear-wasm.js`.
- **Documented bug fixed:** imports previously referenced the main function type, so multi-variable modules with
  trig imports failed with "not enough arguments" (`REPORTS/engineering-fixes.md` #3).
- **Transferable to SpearVM?** Yes if WASM is a target: ~190 lines, zero dependencies, and the ABI is just
  positional f64. The import-based transcendental strategy is a deliberate choice (WASM core has no exp).

### 5.2 MISRA-C:2012 strict C99 exporter + static linter
- **Mechanism:** `toMisraC` emits fixed-width `float32_t` (typedef), branchless `fminf/fmaxf`, no loops,
  no heap, FMA-friendly `sq/cube` as repeated multiplies (never `powf`), rails inline, and a `pdiv` using
  `copysignf(fmaxf(fabsf(b), 1e-4f), b)` clamped to ±1e4. `lintMisraC` statically rejects
  `malloc/calloc/realloc/free/new`, loops, `if/switch/goto/case`, bare `float`/`double`, and `powf`.
- **Where:** `src/lib/spear/engine.ts` (`toMisraC`, `lintMisraC`), `scripts/export-audit.ts`, `c99/README.md`,
  `scripts/export-c99.ts`.
- **Honesty caveat:** `c99/README.md` says "This source exporter and its static lint are not formal MISRA certification."
- **Transferable to SpearVM?** Yes. Branchless, fixed-width, no-heap emission is exactly the shape an embedded numerical kernel needs, and the linter is a ~15-line regex gate.

### 5.3 Python/PyTorch and CUDA C exporters
- **Mechanism:** `toPython` maps each op to `torch.*` with the same rails (protected division as a Python
  `min/max` expression, not a C ternary); `toC` emits CUDA `__device__ inline float` with the same rails.
- **Where:** `src/lib/spear/engine.ts` (`PY` table, `toPython`, `toC`).
- **Transferable to SpearVM?** Yes. One shared semantic spec, several emitters is the pattern described in
  `docs/CODEX-INTEGRATION.md` ("one shared semantic specification, multiple emitters").

### 5.4 Rust drop-in kernels + Triton emission (spear-rs)
- **Mechanism:** the Rust port reads the ledger, re-executes champions through a postfix VM and a recursive
  reference evaluator, and emits `#[inline(always)] pub fn spear_<id>(...)` plus a fused slice pass
  `spear_<id>_into(&[f64], ..., &mut [f64])` (one write per element, zero allocation per node). `--f32`
  switches the whole kernel including rails to f32 (9-decimal literals), `--triton` emits `@triton.jit`
  element functions plus a masked launch kernel.
- **Where:** `spear-rs/src/emit.rs`, `spear-rs/src/eval.rs`, `spear-rs/src/bin/spear.rs`, `spear-rs/README.md`.
- **Numbers (measurement file `spear-rs/README.md`, `emit-bench`, rustc -O, best of 9):** silu 9.36 → **1.06**
  ns/el (×8.8); gelu 11.52 → **1.01** (×11.4); tanh_sat 17.98 → **1.06** (×17.0); swiglu_fused 9.30 → **1.39**;
  rope_rot 17.49 → 17.57 (×1.0); bilateral_weight 10.37 → 15.90 (×0.65). Cross-check with ledger gcc numbers:
  "SiLU fast 2,73 ns (TS) contre 1,06 ns ici, GELU fast 3,1 ns contre 1,01 ns".
- **Transferable to SpearVM?** Yes. The scalar + fused-slice pair and the "rails as inline helpers" pattern are directly reusable for a Rust runtime.

### 5.5 npm package as the deployment artifact
- **Mechanism:** `scripts/gen-kernels-package.ts` generates a zero-dependency package where each kernel has
  `precise.{js,eval,c,py,wasmBase64}`, optional `fast`, and `meta {metric, level, formulaCost, exactCost,
  speedupVsExact, vsIterative}`. CI regenerates the package and fails on any diff, and a smoke test
  instantiates every shipped WASM with the documented env and compares it to the shipped JS.
- **Where:** `packages/spear-kernels/` (`index.js` 678 305 bytes, `index.cjs`, `index.d.ts`, `stats.js`),
  `.github/workflows/ci.yml`.
- **Transferable to SpearVM?** Yes. Shipping JS+C+Py+WASM variants of the same AST with shared metadata is a clean kernel-distribution format.

---

## 6. Error certification and measurement methodology

### 6.1 Per-kernel parity budgets with documented exceptions
- **Mechanism:** C export is f32 while the WASM reference is f64, so parity is measured as relative error
  normalised by `max(1e-3, |ref|)`; the default budget is 1e-4 relative, widened to 1e-3 only for named
  kernels with a written numerical reason (`rope_freq`, `cosh_curve`, `mel_scale`, `smoothstep`,
  `srgb_decode`, `blackbody_b`, `bessel_j2`, `blackbody_r`, `diffusion_beta` in `PARITY_BUDGET`).
- **Where:** `scripts/parity-shared.ts` (`PARITY_BUDGET`, `parityError`, `sampleGrid`, `mulberry32`),
  `scripts/export-audit.ts`.
- **Transferable to SpearVM?** Yes. "A numerical tolerance must be declared per task and target; never widen it globally" (also written in `docs/CODEX-INTEGRATION.md`) is exactly right, and the reason-annotated exception table makes widening reviewable.

### 6.2 Wall-clock validation of the cost model, with a measured resolution floor
- **Mechanism:** champion and exact law are both emitted as C99, compiled `gcc -O2 -fno-lto`, timed on the
  same buffer (65 536 elements, median of 9 reps × 40 passes, volatile sink). An empty out-of-line function
  measures the call-overhead floor; rows within ~2.5× of the floor or whose difference is under 3σ of the
  measurement noise are marked unresolvable and excluded from the median agreement.
- **Where:** `scripts/bench-wallclock.ts`, `REPORTS/wallclock-bench.md`.
- **Numbers (*measurement file*):** floor "**1.198 ns/elem**"; "**Median agreement: 1.16** across the 40
  resolvable tasks (43 of 83 were call-overhead bound and excluded)"; `kepler_solver` ×18.04 measured vs
  ×2.91 modelled; `probit_quantile` ×12.72 vs ×0.97; `bessel_j0` model ×3.08 vs hardware ×0.83;
  `european_call` ×0.05.
- **Transferable to SpearVM?** Yes, strongly. Measuring the harness floor and declaring rows unresolvable is what separates a benchmark from a number generator.

### 6.2b Cost-model calibration attempt (negative result, kept documented)
- **Mechanism:** isolated op chains were timed to fit `OP_COST`; the result was rejected because it made
  predictions worse.
- **Where:** `scripts/calibrate-cost-model.ts`, `REPORTS/cost-model-calibration.md`.
- **Numbers (*measurement file*):** median `|log(modelled/measured)|` "rose from **0.097 to 0.177**";
  measured relative weights: `acos` 43.62, `exp` 29.50, `cos` 23.99, `tanh` 21.03, `sqrt` 19.90, `pdiv` 19.48,
  `log` 3.98, `min` 3.25, `max` 3.22, `mul` 1.00. Reason given: isolated chains measure *latency*, real kernels are *throughput*-bound.
- **Transferable to SpearVM?** As a lesson: calibrate cost weights on whole kernels, not isolated ops.

### 6.3 float32 degradation disclosure
- **Mechanism:** re-evaluate every champion with all arithmetic rounded to f32 and report the deviation next
  to the f64 metric; reported, never failed in CI (expected physics, ~7 significant digits).
- **Where:** `scripts/test-f32-degradation.ts`, `REPORTS/f32-degradation.md`.
- **Numbers (*measurement file*):** "**40 champions checked. 30 are machine-exact in f64 but not in f32.**"
  (deviations 1e-13..1e-15); `mel_scale` f64 3.95e-25 → f32 2.29e-8.
- **Transferable to SpearVM?** Yes. If the export target is f32, the f64 record is not the error a user sees.

### 6.4 Holdout (interleaved split) and OOD probe, selection-free
- **Mechanism:** every 5th sample is held out (20 %), and the affine scaling is fitted on train only; the
  holdout metric is a *diagnostic*, never a selection signal (`reportMetric` returns the train metric; the
  comment explains that using holdout for selection would stop it being held out). The OOD probe measures
  relative RMSE on an extrapolation band `[lo−span/2, lo] ∪ [hi, hi+span/2]`, returning a constraint
  violation `max(0, rel − 0.5)` (κ = 0.5) for constrained NSGA-II.
- **Where:** `src/lib/spear/heritage.ts` (`makeHoldoutProbe`, `interleavedSplit`, `makeOodProbe`,
  `OOD_KAPPA = 0.5`), `src/lib/spear/loop.ts` (`reportMetric`, `holdoutOf`), `src/lib/spear/tasks/factories.ts`.
- **Numbers:** "Ratio holdout/train médian **0.98**, 68 sur 70 sous 2×" (`REPORTS/AUDIT-2026-09.md` §4.1).
- **Transferable to SpearVM?** Yes. Interleaved (not tail) split measures interpolation; the tail band is the OOD probe's job, so the two are not conflated.

### 6.5 Op-by-op cross-backend unit tests including the rails
- **Mechanism:** for each of the 20 operators, probe points (deliberately including rail triggers: pdiv ~0,
  exp |>50|, log <0, asin/acos |>1|, sqrt <0) are evaluated in JS, WASM, compiled C and torch, and compared
  with per-backend tolerances (JS/WASM 1e-12, JS/C 1e-5, JS/torch 1e-12, erf 2e-7), plus OP_COST assertions
  and rail assertions.
- **Where:** `scripts/test-operators.ts`.
- **Transferable to SpearVM?** Yes. Testing operators *at their rails* is the highest-value part of a cross-backend suite.

### 6.6 Benchmarks: medians, black_box, noise threshold
- **Mechanism:** warm-up pass, median of samples (not mean), `black_box` on the accumulator, no core pinning, and an explicit statement that differences under ~20 % are not significant.
- **Where:** `spear-rs/src/measure.rs`, `spear-rs/README.md` ("Pas d'épinglage de cœur ni de fréquence fixe : les écarts inférieurs à ~20 % ne sont pas significatifs."), `scripts/bench-wallclock.ts`.
- **Transferable to SpearVM?** Yes.

### 6.7 Multi-seed reporting instead of best-of-seeds
- **Mechanism:** `scripts/bench-multiseed.ts` reports mean±std over log10(MSE) across seeds and a success rate, with a caveat that the loop's UCB allocator shares a budget across the subset so subsets must be fixed when comparing seeds.
- **Where:** `REPORTS/multiseed-*.md`.
- **Numbers (*measurement file*, 5 seeds, budget 120):** `kv_bytes_token` "4/5 (80%)" success, median 4.72e-29;
  `arrhenius_lnk` "4/5 (80%)", median 1.01e-29; per-seed failures 1.18e+2 and 1.27e+1 respectively.
- **Transferable to SpearVM?** Yes. Single-seed best-of is exactly how a stochastic search lies to itself.

---

## 7. Engineering patterns worth noting

### 7.1 Farm: N worker processes over disjoint task slices, single-writer lock
- **Mechanism:** `run-farm.ts` spawns one process per worker with a `SPEAR_TASKS` slice, merges partial JSON ledgers at one write point, demotes displaced champions to fast, prunes non-cheaper fast slots, strips strawman solver multipliers, and guards concurrent farms with `.farm-lock`.
- **Where:** `scripts/run-farm.ts`, `scripts/farm-child.ts`.
- **Transferable to SpearVM?** Yes. Task-level parallelism is trivially parallel and the merge-point invariants prevent most ledger corruption.

### 7.2 Primitive-landing audit (stale "hard mode" premises)
- **Mechanism:** a committed snapshot of served ops (`.spear-primitives.json`, 21 ops) is diffed against `ALL_OPS`; benchmark prose markers claiming a primitive is missing are scanned and flagged stale if that op is now served; open walls (level ≤ 1) become re-seed candidates. CI runs `--strict`.
- **Where:** `scripts/audit-scaffolds.ts`, `.spear-primitives.json`.
- **Transferable to SpearVM?** Yes. Whenever the operator set grows, old task assumptions silently become wrong.

### 7.3 XPv4 signature index: exact branch-and-bound over int8 signatures
- **Mechanism:** each candidate is summarised by its 64-point prediction vector, mean-centred, normalised, quantised to int8; signatures are grouped in chunks of 16 with per-dimension int8 min/max bounds, giving an exact upper bound on the dot product per chunk; chunks are visited in bound order and pruned when `ub ≤ best`, so the returned argmax is identical to brute force.
- **Where:** `src/lib/spear/xpv4-index.ts`, demo `scripts/xpv4-index-demo.mjs`.
- **Numbers:** the index code itself carries no measured numbers; `docs/XENO-TOP50.md` claims "65.0x moins de dot products à 5% de bruit, SCORE_EXACT=true" (README-style claim about the prototype) and "1M : 0.129 ms (1085x) ; 4.19M : 0.74 ms (3863x) ; mais 24k = 1.0x" (claim sourced to XENO, not re-measured here).
- **Transferable to SpearVM?** Yes as an idea for screening large candidate/vector sets with a zero-false-negative guarantee; it is orthogonal to numerical kernels.

### 7.4 MCP server with a validity gate
- **Mechanism:** five tools (`discover`, `list_kernels`, `get_kernel`, `evaluate_kernel`, `run_benchmark`) wrapping the engine; `discover` refuses to return exports when R² < 0.9, on the ground that "Exports for a formula that explains nothing are worse than no result".
- **Where:** `src/mcp/server.ts` (`MIN_R2 = 0.9`).
- **Transferable to SpearVM?** Yes if SpearVM exposes tools to agents; the refusal rule is the interesting part.

### 7.5 PySR head-to-head harness with honesty caveats
- **Mechanism:** export 12 registry tasks to CSV (X + y) plus a manifest containing the SPEAR champion re-scored on exactly those rows (self-check ratio should be ×1.000), run `PySRRegressor(niterations=40, populations=15, ...)` on the same rows, compare plain MSE only; the README explicitly forbids comparing wall-clock and cost units.
- **Where:** `integrations/pysr-comparison/`.
- **Transferable to SpearVM?** Yes. A baseline harness that states what may and may not be concluded is more valuable than its numbers.

---

## 8. Where the project's numbers disagree (read before trusting any headline)

- Registry size: README says "111 tasks registered, 92 audited as kernels"; `RELEASE_NOTES.md` (older) says "48-task benchmark registry"; `REPORTS/benchmark-snapshot.md` is a dated v1.10 snapshot "89 tâches, 44 exactes"; `REPORTS/INDEX.md` says the snapshot is dated and does not move. The ledger in this clone has 92 files (computed).
- Fast-slot coverage: README "56"; `spear-rs/BENCH.md` "64 tâches ont un fast slot"; `RESEARCH-REFERENCE.md` "Validated fast slots read 65 → 55" in one paragraph and "56 of 92" elsewhere; `benchmark-snapshot.md` "85/89" (dated). These are different dates and different definitions (validated vs present). One local example: the swiglu_fused donated slot is "4 units" in `RESEARCH-REFERENCE.md` and in `spear-rs/BENCH.md` (fast cost 4), but the `scripts/fill-fast-slots.ts` comment says "5 units".
- KV-cache: the 80.31 % figure is real (`kv-real-results.json`), but `REPORTS/INDEX.md` and the audit call it a statistical tie: at cap=320 random already retains 73.8 %, H2O wins at cap=64 (45.94 vs 45.60), and the +0.118 pt margin is "~500× smaller than sample dispersion".
- Speed multipliers: modelled vs measured can differ by 3-6× on individual kernels (`REPORTS/wallclock-bench.md`); 31 records now carry measured speedups (computed from `ledger/`).

---

## Top 3 ideas worth porting

1. **AST-as-truth ledger with independent recomputation (`scripts/audit-champions.ts` +
   `src/lib/spear/ledger.ts`).** Store the serialized AST plus every derived number annotated with its
   provenance, and have a strict CI audit re-derive metric, level, cost, holdout, OOD and fast-slot coherence
   from the AST alone. It is the mechanism that caught 79 of 89 self-contradicting records, and it costs one
   script plus a CI step. For a numerical-kernel project this is the certification backbone.
2. **Measured-over-modelled discipline with a resolution floor (`scripts/bench-wallclock.ts`,
   `scripts/repair-ledger.ts`, `REPORTS/wallclock-bench.md`).** Measure the harness's own call-overhead floor,
   mark rows unresolvable when the delta is below noise, and let a resolvable wall-clock measurement
   override the analytic cost model in the ledger, deleting "fast" variants that measure slower than what
   they replace. It converted 10 fast slots from advertised wins to deletions.
3. **Shape-seeded search with constant refinement and closed-form snapping (`src/lib/spear/loop.ts`,
   `src/lib/spear/engine.ts` `refineConstants`/`snapConstants`, `src/lib/spear/heritage.ts`).** Seed shapes
   (Padé, rsqrt, reciprocal powers, composite motifs, cross-task champions) rather than constants; refine
   constants by coordinate descent; snap to exact closed forms only when the combined snap strictly
   improves. Documented jumps: Kerr ~380×, Lennard-Jones ~200× (README claim), and exactness recovered where
   6-decimal truncation had destroyed it (kerr 3.8e-17 → 1.7e-23, in-code claim).

---

Skipped / not checked: the Next.js dashboard (`src/app`, `src/components`), the browser-bot package, and
`docs/*.html` site pages were not surveyed beyond their role. I did not run any of the repo's benchmark or
audit scripts, so every number above is quoted as found in the repo, not re-measured; where a number is a
README claim rather than a measurement artifact, the text says so. Residual risk: the repo's own docs
contradict each other on registry size and fast-slot coverage (see §8), so cite the ledger artifacts, not the
prose, when a number matters.
