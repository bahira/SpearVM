# M3 - Wiring decision (which champions to integrate)

Status: done - decision: **integrate none**, with evidence.

## Evidence (from M2, docs/goal/M2-champion-audit.md)

- The only champions that beat a SpearVM kernel on Linf call a libm transcendental:
  `gelu` and `erf_prob` call `erf`, `tanh_sat` calls `tanh`. SpearVM's kernels are ALU-only
  polynomials; a libm-backed champion is not a like-for-like replacement.
- 11 of the 38 activation-like champions are ALU-only (smoothstep, huber_loss, aces_fit,
  kelly_criterion, fresnel_schlick, smootherstep, back_ease_out, sqrt_lo, log_win, exp_win_hi,
  repetition_penalty) - none has a SpearVM counterpart to score against.
- The superspear "fast slots" were already evaluated earlier and rejected as less accurate than
  SpearVM's kernels (docs/CHAMPIONS_SUPERSPEAR.md; the `fast_slot_admissible` gate in
  spur_math/activations.py re-checks it on CI: gelu_erf champion, gelu_quintic ADMIT but
  unresolvable, rationals rejected on error and speed).

## Decision

No champion is wired into the runtime. The vendored C99 header stays a reference
(compile-tested, sync-checked by CI). SpearVM keeps its ALU-only kernels as defaults.

Revisit when: a concrete workload trades speed for accuracy (then a libm-backed champion is
legitimate), or superspear evolves an ALU-only champion for gelu/erf/tanh/sigmoid that beats the
current kernels on the same grid.

Not verified: speed or instruction counts of the champions - the audit's libm column is a textual
count in the C source, not a measurement.
