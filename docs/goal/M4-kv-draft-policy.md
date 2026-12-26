# M4 - Adaptive KV draft policy ported to Python

Status: done (`spur_math/kv_policy.py`, `tests/test_kv_policy.py`,
`examples/bench_kv_policy.py`).

## What was ported

From `superspear/include/usecases/spear_kv_draft_policy.h` plus the helpers in
`usecases/spear_common.h` (the SpearVM copies under `include/usecases/` are
byte-identical, re-checked with `fc /b`):

- `spear_draft_next_k(accept_ema, entropy)`:
  `raw = pdiv(pdiv(entropy, entropy), |entropy|) + accept_ema^2`; non-finite
  `raw` returns exactly `1.0`, otherwise `clamp(raw, 1, 16)`. `spear_pdiv_f32`
  floors the denominator at `+/-1e-4` and clamps the quotient to `+/-1e4`, so
  near-zero entropy saturates K at 16.
- `spear_kv_evict_score_2col(attn, recency, score, n)`:
  `score_i = attn_i * expf(sqrtf(|recency_i|))`, exp argument clamped to
  `[-50, 50]`.

The port works entirely on numpy float32 values so every add/mul/div/clamp
rounds like the C `float` expressions. `expf` is the only operation that is
not bit-reproducible in principle; the port uses double `exp` rounded once to
float32.

## Port accuracy vs C

`tests/test_kv_policy.py` compiles the vendored header into a shared library
(`gcc -std=c99 -shared -fPIC -O2`) and compares through ctypes:

| function | grid | bit-exact | max ULP |
|---|---|---|---|
| `draft_next_k` | 2436 pairs (entropy x accept_ema, incl. 0, -0.0, +/-1e-5, +/-1e-4, +/-inf, NaN, subnormals) | 2436/2436 | 0 |
| `kv_evict_score_2col` | 16383 pairs (incl. subnormals, +/-inf, NaN, exp saturation at +/-50, overflow to inf) | 16383/16383 | 0 |

Measured on Windows with gcc 15.2 (MinGW). The test asserts bit-exactness for
`draft_next_k` and `<= 1` ULP for the eviction score (glibc's `expf` may
differ from the double exp by an ULP on another platform). It skips cleanly
when no compiler is available.

## Bench (SIMULATION - not a real model)

`examples/bench_kv_policy.py`: 8 seeds x 2000 rounds (50 warmup), depth-decay
acceptance model `P(accept at depth d) = p_t * 0.85^d`, one target pass per
round emitting accepted + 1 bonus tokens. `accept_ema` is an EMA (alpha 0.2)
of accepted/drafted; entropy is a noisy proxy `0.05 + 2*(1-p_t)` nats. The
policy never sees `p_t`. Simulation parameters are assumptions, not
measurements of any model.

Run on 2026-12-26 (`python examples/bench_kv_policy.py`):

```
                      policy  acceptance  tok/pass  drafted
 adaptive (port of C policy)      0.5291     2.152    33981
                   fixed K=1      0.6912     1.691    15600
                   fixed K=2      0.5635     2.127    31200
                   fixed K=4      0.3682     2.473    62400
                   fixed K=8      0.1933     2.546   124800
                  fixed K=16      0.0967     2.547   249600
```

(`acceptance = accepted/drafted`, `tok/pass = (accepted + passes)/passes`.)

Reading, honestly: the adaptive policy raises acceptance from 0.3682 (fixed
K=4) to 0.5291 with 46% fewer drafted tokens (33981 vs 62400), but emits fewer
tokens per target pass (2.152 vs 2.473). If draft work is treated as free, a
larger fixed K wins in this simulation (K=16: 2.547). Which policy is better
depends on the target-pass vs draft-token cost ratio, which this simulation
does not model - no speedup is claimed.

## Not verified

- Any real model, real acceptance traces or wall-clock time. The bench is a
  simulation with an assumed geometric acceptance model and an assumed
  entropy proxy; different assumptions can change the ranking.
- The C policy's own quality: the port matches the header bit-for-bit, but
  whether the formula is a good draft policy is not established here.
- `expf` on other libms (the test's 1 ULP tolerance covers the expected
  difference; only the Windows/MinGW reference was measured at 0 ULP).
- superspear's own usecase test (`npx tsx scripts/test-usecases-top10.ts`).

## Review (Socratic, 2026-12-26)

- Q: what exactly was verified? A: port bit-identical to the vendored C on dense grids (0 ULP measured), test re-run by the reviewer: 292 passed (M4+M5+M6 together).
- Q: what would falsify the 0 ULP claim? A: a different libm for `expf` in `kv_evict_score_2col`; the test tolerates <= 1 ULP there, so the claim is only "exact on MinGW glibc-ish libm".
- Q: which number comes from a run vs text? A: bench table from `examples/bench_kv_policy.py` (simulation, parameters assumed); no speedup claimed. Accepted.

