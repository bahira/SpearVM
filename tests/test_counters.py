"""Tests for the deterministic counter gate (spur_math.counters)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from spur_math.counters import check_file, gate, update

ROOT = Path(__file__).resolve().parents[1]


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_regression_reported_and_check_file_raises(tmp_path):
    base = _write(tmp_path / "baseline.json", {"reads": 100, "evals": 10})
    new = _write(tmp_path / "metrics.json", {"reads": 120, "evals": 10})
    regressions, missing = gate({"reads": 120, "evals": 10},
                                {"reads": 100, "evals": 10})
    assert regressions == {"reads": (100, 120)}
    assert missing == {}
    with pytest.raises(AssertionError, match="reads"):
        check_file(new, base)


def test_equal_and_improved_values_pass(tmp_path):
    base = _write(tmp_path / "baseline.json", {"reads": 100})
    for value in (100, 60):
        new = _write(tmp_path / "metrics.json", {"reads": value})
        regressions, missing = gate({"reads": value}, {"reads": 100})
        assert regressions == {}
        assert missing == {}
        assert check_file(new, base) == {}


def test_higher_is_better_flips_the_comparison():
    # an accuracy-style counter regresses when it drops
    regressions, _ = gate({"hit": 7}, {"hit": 10}, lower_is_better=False)
    assert regressions == {"hit": (10, 7)}
    assert gate({"hit": 12}, {"hit": 10}, lower_is_better=False)[0] == {}


def test_tol_absorbs_small_increase(tmp_path):
    base = _write(tmp_path / "baseline.json", {"reads": 100})
    new = _write(tmp_path / "metrics.json", {"reads": 105})
    assert gate({"reads": 105}, {"reads": 100}, tol=10)[0] == {}
    assert gate({"reads": 105}, {"reads": 100}, tol=4)[0] == {
        "reads": (100, 105)}
    assert check_file(new, base, tol=10) == {}
    with pytest.raises(AssertionError):
        check_file(new, base, tol=4)


def test_missing_counters_ignored_not_regressions(tmp_path):
    regressions, missing = gate({"new_only": 3, "reads": 100},
                                {"reads": 100, "old_only": 7})
    assert regressions == {}
    assert missing == {"new_only": (None, 3), "old_only": (7, None)}
    base = _write(tmp_path / "baseline.json", {"reads": 100, "old_only": 7})
    new = _write(tmp_path / "metrics.json", {"reads": 100, "new_only": 3})
    assert check_file(new, base) == {}


def test_update_rewrites_baseline_then_check_passes(tmp_path):
    base = _write(tmp_path / "baseline.json", {"reads": 100})
    new = _write(tmp_path / "metrics.json", {"reads": 130})
    with pytest.raises(AssertionError, match="reads"):
        check_file(new, base)
    update(new, base)
    assert json.loads(base.read_text(encoding="utf-8")) == {"reads": 130}
    assert check_file(new, base) == {}


def test_cli_exits_1_on_regression_then_0_after_update(tmp_path):
    base = _write(tmp_path / "baseline.json", {"reads": 100})
    new = _write(tmp_path / "metrics.json", {"reads": 130})

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "spur_math.counters", str(new),
             str(base), *args],
            cwd=ROOT, capture_output=True, text=True)

    failed = run()
    assert failed.returncode == 1
    assert "reads" in failed.stdout + failed.stderr

    assert run("--update").returncode == 0
    assert run().returncode == 0
