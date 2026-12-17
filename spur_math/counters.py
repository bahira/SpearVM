"""Deterministic counter gate: compare integer counters, never timings.

Performance regressions are tracked on counters (array reads, function
evaluations, pages opened, kernel calls, ...) so a noisy shared CI runner
cannot flip the gate.

CLI (what a CI step calls)::

    python -m spur_math.counters metrics.json baseline.json [--update]

exits 1 when a counter regressed, 0 otherwise.
"""

import argparse
import json
import sys


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def gate(metrics, baseline, *, tol=0, lower_is_better=True):
    """Compare a dict of counters (name -> int) against the baseline.

    Returns ``(regressions, missing)``: regressions maps name -> (old, new)
    for counters that got worse by more than ``tol``; missing maps name ->
    (old, new) for counters present on only one side (None where absent),
    which the gate ignores.
    """
    regressions = {}
    missing = {}
    for name in sorted(set(metrics) | set(baseline)):
        old = baseline.get(name)
        new = metrics.get(name)
        if old is None or new is None:
            missing[name] = (old, new)
            continue
        worse = new > old + tol if lower_is_better else new < old - tol
        if worse:
            regressions[name] = (old, new)
    return regressions, missing


def check_file(path, baseline_path, **kw):
    """Load JSON, gate() against the baseline and raise AssertionError naming
    the regressed counters when any. Returns the regression dict."""
    regressions, _missing = gate(_load(path), _load(baseline_path), **kw)
    if regressions:
        detail = ", ".join(f"{name}: {old} -> {new}"
                           for name, (old, new) in sorted(regressions.items()))
        raise AssertionError(f"counter regression: {detail}")
    return regressions


def update(path, baseline_path):
    """Rewrite the baseline file with the counters from the metrics file."""
    metrics = _load(path)
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
        f.write("\n")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m spur_math.counters",
        description="Fail on deterministic counter regressions.")
    parser.add_argument("metrics", help="JSON counters of the current run")
    parser.add_argument("baseline", help="JSON reference counters")
    parser.add_argument("--update", action="store_true",
                        help="rewrite the baseline from the metrics file")
    args = parser.parse_args(argv)
    if args.update:
        update(args.metrics, args.baseline)
        print(f"baseline updated: {args.baseline}")
        return 0
    try:
        check_file(args.metrics, args.baseline)
    except AssertionError as exc:
        print(exc)
        return 1
    print("counters OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
