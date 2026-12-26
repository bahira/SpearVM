# M6 - Learned index + certified filter ported to Python

Status: done.

## What was ported

From the superspear C99 headers (read at
`C:\Users\Yuri\Documents\superspear\include\usecases\`, byte-identical copies
vendored here in `include/usecases/`) into `spur_math/learned_index.py`:

| Python port | C source |
|---|---|
| `learned_predict_pos` | `spear_learned_predict_pos_f32` (`spear_learned_index.h`) |
| `learned_compute_err` | `spear_learned_compute_err_f32` (`spear_learned_index.h`) |
| `learned_lower_bound` | `spear_learned_lower_bound_f32` (`spear_learned_index.h`) |
| `rbf_upper_bound` | `spear_rbf_upper_bound_f32` (`spear_certified_filter.h`) |
| `topk_fast_reject` | `spear_topk_fast_reject_f32` (`spear_certified_filter.h`) |

Every floating-point step is done on `numpy.float32` scalars in the same order
as the C code (no float64 promotion), so the port reproduces C single
precision. `topk_fast_reject` returns `(keep_mask, pruned)` in place of the C
out-parameters.

## How it was checked

`tests/test_learned_index.py` writes a small C wrapper that includes both
headers, compiles it into a shared library with

    gcc -std=c99 -O2 -ffp-contract=off -shared -fPIC -I include wrapper.c -lm

and compares the Python ports against the C functions through `ctypes`
(`-ffp-contract=off` so gcc cannot fuse multiply-add). Without a C compiler
the test module skips.

Environment of the recorded run: Windows, Python 3.10.4, numpy 2.2.6,
gcc 15.2.0 (MinGW).

## Result of the recorded run (`pytest tests/test_learned_index.py -s`: 5 passed)

| Function | Comparisons | Result |
|---|---|---|
| `learned_predict_pos` | 340 compared (13 skipped, see below) | 0 mismatches, exact integers |
| `learned_compute_err` | 9 datasets | 0 mismatches, exact integers |
| `learned_lower_bound` | 1570 compared | 0 mismatches, exact integers |
| `rbf_upper_bound` | 3013 points, 1339 in [-3, 3] | bit-identical on [-3, 3]; outside max 2 ulp, max abs diff 1.45519e-11 |
| `topk_fast_reject` | n=522, 8 thresholds | 0 mask flips, 0 pruned-count mismatches |

`learned_lower_bound` was also required to equal `np.searchsorted(keys, q,
side="left")` on sorted datasets, which it did for every comparison.

The only float inexactness is the `expf` branch of `rbf_upper_bound` (|x| > 3):
the C runtime's `expf` and numpy's `exp` can differ by 2 ulp. The polynomial
branch on [-3, 3] (sqrtf-based) is bit-exact. The test tolerance is 4 ulp.

## Edge cases covered

- `n = 0` and `n = 1` (all three learned-index functions).
- Keys sorted, unsorted and all-equal; heavy duplicates (`searchsorted` cross-check
  included).
- Spans below the C `1e-12f` clamp (`1e-30`-scale keys), spans of ~1 ulp at 1.0.
- Extreme magnitudes up to `+-1e38` for every function, and `+-FLT_MAX` for
  `learned_predict_pos`.
- Queries equal to keys, below min, above max, `+-0.0`, subnormals (`+-1e-45`),
  and `+-inf`.
- `exact_err` in {0, 1, 3, n, n+1}; `pruned_out == NULL` is allowed by the C API
  and checked to give the same mask.

## Not verified / known limits

- 13 `learned_predict_pos` comparisons were skipped. With keys spanning
  `+-FLT_MAX`, `kmax - kmin` and `q - kmin` both overflow to inf, so C computes
  NaN and `lrintf(NaN)` is unspecified (MSVCRT returns a huge value, then cast
  to `size_t`). The Python port does not reproduce that unspecified result.
- `learned_lower_bound`'s C `size_t` wraparound for `exact_err` near `SIZE_MAX`
  (e.g. `pred + exact_err + 1` wrapping) is not reproduced; the port assumes a
  realistic error bound. Python integers do not wrap.
- NaN inputs are not tested: comparisons in C and the port would both leave
  NaN unclamped, but downstream rounding is unspecified, as above.
- Only the compiler/libm/numpy versions of the recorded run were exercised; a
  different libm could change the 2 ulp `expf` figure (the test still allows
  up to 4 ulp).
- Nothing in superspear was modified; the C headers were used read-only, and
  the vendored copies in this repo were the ones compiled.

## Review (Socratic, 2026-12-26)

- Q: what exactly was verified? A: integer outputs exact vs C (predict/compute_err/lower_bound), float outputs bit-identical on [-3,3] and <= 2 ulp outside (expf); re-run by the reviewer: 5 passed.
- Q: what would falsify it? A: a libm whose `expf` differs more than 4 ulp, or a compiler folding the C multiply-adds - the test compiles with `-ffp-contract=off` to rule the latter out.
- Q: what was not checked? A: the 13 overflow-to-NaN predict cases (`lrintf(NaN)` is unspecified) and size_t wraparound near SIZE_MAX - documented, not hidden. Accepted.

