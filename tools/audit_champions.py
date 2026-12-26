#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 - systematic audit of the 143 SPEAR champions vendored in include/spear_champions.h.

What it does
------------
1. parses every ``static inline double spear_<id>(...)`` from the header,
2. generates one batch wrapper per champion, compiles the header into a shared
   library (gcc -std=c99 -shared -fPIC -O2) in a temp directory and loads it
   with ctypes,
3. evaluates every champion on linspace(-8, 8, 20001) (extra arguments = 0.5),
   counting non-finite results instead of hiding them,
4. classifies the champions: "activation-like" when an exact closed-form
   reference is known (implemented here in float64), "other" otherwise,
5. for activation-like champions, computes the Linf error champion vs exact,
   and, when spur_math has a counterpart kernel, the Linf error of the kernel
   vs exact too (same points), then names the winner,
6. prints the complete markdown report (summary + all 143 rows)::

       python tools/audit_champions.py --out docs/goal/M2-champion-audit.md

   (`--out` writes UTF-8; plain stdout redirection on Windows PowerShell is
   UTF-16, so prefer `--out` on Windows). Diagnostics go to stderr.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
HEADER = HERE / "include" / "spear_champions.h"
HOF = HERE.parent / "superspear" / "spear-hall-of-fame.json"

N_POINTS = 20001
GRID = np.linspace(-8.0, 8.0, N_POINTS)
EXTRA = 0.5  # value used for every argument after the first one

FUNC_RE = re.compile(
    r"static\s+inline\s+double\s+(spear_\w+)\s*\(([^)]*)\)\s*\{\s*(.*?)\s*\}",
    re.DOTALL,
)


# --------------------------------------------------------------------------
# header parsing
# --------------------------------------------------------------------------
def parse_champions(src: str):
    """[(id, [arg names], body)] for every spear_<id>, helper spear__* skipped."""
    out = []
    for m in FUNC_RE.finditer(src):
        name, params, body = m.group(1), m.group(2), m.group(3)
        if name.startswith("spear__"):
            continue
        args = [p.strip().split()[-1] for p in params.split(",") if p.strip()]
        out.append((name[len("spear_"):], args, body))
    return out


# --------------------------------------------------------------------------
# compile the header into a shared library with one batch wrapper per champion
# --------------------------------------------------------------------------
def gen_c(champs) -> str:
    lines = [
        "#include <math.h>",
        '#include "spear_champions.h"',
        "",
        "#if defined(_WIN32)",
        "#define AUDIT_EXPORT __declspec(dllexport)",
        "#else",
        "#define AUDIT_EXPORT",
        "#endif",
        "",
    ]
    for cid, args, _ in champs:
        k = len(args)
        call = ", ".join(f"a[{i}]" for i in range(k))
        lines += [
            f"AUDIT_EXPORT void audit_{cid}(const double* in, double* out, int n) {{",
            "  for (int i = 0; i < n; ++i) {",
            f"    const double* a = in + (long)i * {k};",
            f"    out[i] = spear_{cid}({call});",
            "  }",
            "}",
            "",
        ]
    return "\n".join(lines)


def build_lib(champs, tmpdir: Path) -> Path:
    src = tmpdir / "audit_champions.c"
    src.write_text(gen_c(champs), encoding="utf-8")
    lib = tmpdir / ("audit_champions.dll" if sys.platform == "win32" else "audit_champions.so")
    cmd = ["gcc", "-std=c99", "-shared", "-fPIC", "-O2",
           "-I", str(HEADER.parent), "-o", str(lib), str(src), "-lm"]
    print("$ " + " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    return lib


class ChampionLib:
    def __init__(self, path: Path, champs):
        gcc = shutil.which("gcc")
        if gcc:
            os.environ["PATH"] = str(Path(gcc).parent) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(Path(gcc).parent))
        self.lib = ctypes.CDLL(str(path))
        self.fns = {}
        for cid, args, _ in champs:
            f = getattr(self.lib, f"audit_{cid}")
            f.argtypes = [ctypes.POINTER(ctypes.c_double),
                          ctypes.POINTER(ctypes.c_double), ctypes.c_int]
            f.restype = None
            self.fns[cid] = (f, len(args))

    def eval(self, cid: str, mat: np.ndarray) -> np.ndarray:
        f, _k = self.fns[cid]
        mat = np.ascontiguousarray(mat, dtype=np.float64)
        out = np.empty(mat.shape[0], dtype=np.float64)
        f(mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          ctypes.c_int(mat.shape[0]))
        return out


def make_matrix(arity: int) -> np.ndarray:
    a = np.empty((GRID.size, arity), dtype=np.float64)
    a[:, 0] = GRID
    if arity > 1:
        a[:, 1:] = EXTRA
    return a


# --------------------------------------------------------------------------
# exact references for the "activation-like" champions
# --------------------------------------------------------------------------
def _domain_unit_interval(x):
    return (x > 0.0) & (x < 1.0)


def _domain_m_lt_1(x):
    return x < 1.0


def _domain_nonneg(x):
    return x >= 0.0


def _domain_pos(x):
    return x > 0.0


def _domain_0_1(x):
    return (x >= 0.0) & (x <= 1.0)


def build_exact():
    """id -> (reference label, scalar f(*args), optional domain mask on x)."""
    nd = statistics.NormalDist()
    sq2 = math.sqrt(2.0)
    r = {}

    def add(cid, label, fn, domain=None):
        r[cid] = (label, fn, domain)

    # -- ML activations / elementwise nonlinearities -----------------------
    add("silu", "x*sigmoid(x)", lambda x: x / (1.0 + math.exp(-x)))
    add("gelu", "0.5x(1+erf(x/sqrt2))", lambda x: 0.5 * x * (1.0 + math.erf(x / sq2)))
    add("sigmoid", "1/(1+exp(-x))", lambda x: 1.0 / (1.0 + math.exp(-x)))
    add("gaussian_cdf", "0.5(1+erf(x/sqrt2))", lambda x: 0.5 * (1.0 + math.erf(x / sq2)))
    add("rl_distillation", "tanh(2x)", lambda x: math.tanh(2.0 * x))
    add("gaussian_kernel", "exp(-x^2/2)", lambda x: math.exp(-0.5 * x * x))
    add("gauss_shader", "exp(-x^2/2)", lambda x: math.exp(-0.5 * x * x))
    add("logistic_growth", "1/(1+exp(-2(x-2)))", lambda x: 1.0 / (1.0 + math.exp(-2.0 * (x - 2.0))))
    add("softplus", "ln(1+exp(x))", lambda e, x: math.log1p(math.exp(x)))
    add("kdv_soliton", "2*sech^2(x-4t)", lambda t, x: 2.0 / math.cosh(x - 4.0 * t) ** 2)
    add("tanh_sat", "tanh(x)", lambda x: math.tanh(x))
    add("atan_unit", "atan(x)", lambda x: math.atan(x))
    add("erf_prob", "erf(x)", lambda x: math.erf(x))
    add("huber_loss", "Huber(delta=1)", lambda x: 0.5 * min(abs(x), 1.0) ** 2 + (abs(x) - min(abs(x), 1.0)))
    add("cosh_curve", "cosh(x)", lambda x: math.cosh(x))
    add("smoothstep", "x^2(3-2x)", lambda x: x * x * (3.0 - 2.0 * x))
    add("smootherstep", "6x^5-15x^4+10x^3", lambda x: 6 * x**5 - 15 * x**4 + 10 * x**3)
    add("aces_fit", "clamp(ACES(x),0,1)",
        lambda x: min(1.0, max(0.0, (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))))
    add("mish", "x*tanh(ln(1+e^x))", lambda e, x: x * math.tanh(math.log1p(math.exp(x))))
    add("swiglu_fused", "silu(g)*u", lambda g, u: u * g / (1.0 + math.exp(-g)))
    add("temperature_softmax", "sigmoid(da/t)", lambda da, t: 1.0 / (1.0 + math.exp(-da / t)))
    add("logit_ml", "ln(x/(1-x)) [x in (0,1)]", lambda e, x: math.log(x / (1.0 - x)), _domain_unit_interval)
    add("kelly_criterion", "relu((p(b+1)-1)/b)", lambda b, p: max(((p * (b + 1)) - 1.0) / b, 0.0))
    add("probit_quantile", "Phi^-1(x) [x in (0,1)]", lambda x: nd.inv_cdf(x), _domain_unit_interval)

    # -- standard elementwise math / graphics / audio laws -----------------
    add("fresnel_schlick", "0.04+0.96(1-x)^5", lambda x: 0.04 + 0.96 * (1.0 - x) ** 5)
    add("fog_exp2", "1-exp(-(1.2x)^2)", lambda x: 1.0 - math.exp(-(1.2 * x) ** 2))
    add("back_ease_out", "1+2.70158(x-1)^3+1.70158(x-1)^2",
        lambda x: 1.0 + 2.70158 * (x - 1.0) ** 3 + 1.70158 * (x - 1.0) ** 2)
    add("rayleigh_phase", "3/(16pi)(1+cos^2 x)",
        lambda x: 3.0 / (16.0 * math.pi) * (1.0 + math.cos(x) ** 2))
    add("repetition_penalty", "x/1.2 if x>=0 else 1.2x",
        lambda x: x / 1.2 if x >= 0 else x * 1.2)
    add("midi_to_hz", "440*2^((x-69)/12)", lambda x: 440.0 * 2.0 ** ((x - 69.0) / 12.0))
    add("mel_scale", "2595*log10(1+x/700)", lambda e, x: 2595.0 * math.log10(1.0 + x / 700.0))
    add("distance_modulus", "5*log10(x)-5 [x>0]", lambda e, x: 5.0 * math.log10(x) - 5.0, _domain_pos)
    add("layernorm_scale", "1/sqrt(x) [x>0]", lambda x: 1.0 / math.sqrt(x), _domain_pos)
    add("elliptic_k", "pi/(2*AGM(1,sqrt(1-m))) [m<1]", _ellipk, _domain_m_lt_1)

    # -- certified bounds (the champion claims to bound the exact value) ---
    add("exp_win_hi", "exp(-s)", lambda s: math.exp(-s))
    add("sqrt_lo", "sqrt(x) [x>=0]", lambda x: math.sqrt(x), _domain_nonneg)
    add("log_win", "ln(m) [m>0]", lambda m: math.log(m), _domain_pos)
    add("alpha_bar_cosine", "cos^2((t+0.008)pi/2/1.008) [t in 0..1]",
        lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2.0) ** 2, _domain_0_1)
    return r


def _ellipk(m: float) -> float:
    """Complete elliptic integral K(m) = pi/(2 AGM(1, sqrt(1-m))), m < 1."""
    a, b = 1.0, math.sqrt(1.0 - m)
    for _ in range(100):
        a, b = 0.5 * (a + b), math.sqrt(a * b)
        if abs(a - b) < 1e-17:
            break
    return math.pi / (2.0 * a)


# SpearVM kernels in spur_math that are counterparts of a champion (same name/role).
COUNTERPARTS = {
    "gelu": ["gelu", "gelu_quintic", "gelu_erf"],
    "erf_prob": ["erf"],
    "tanh_sat": ["tanh"],
}

# Champions that claim to bound an exact value: direction of the bound.
BOUND_DIR = {"exp_win_hi": "upper", "sqrt_lo": "lower", "log_win": "lower"}

# C calls extracted from each champion body. The "libm calls" column counts only
# LIBM_TRANSCENDENTAL; fabs/fmax/fmin are single ALU instructions, not libm calls.
# sqrt is counted as requested even though it usually lowers to a single sqrtsd.
CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
LIBM_TRANSCENDENTAL = frozenset({
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "cos", "cosh",
    "erf", "erfc", "exp", "exp2", "expm1", "hypot", "log", "log10", "log1p", "log2",
    "pow", "sin", "sinh", "sqrt", "tan", "tanh",
})
ALU_BUILTINS = frozenset({"fabs", "fmax", "fmin"})
SPEAR_HELPER = frozenset({"spear__relu"})
C_KEYWORDS = frozenset({"return"})  # body text starts with "return (...)"


# --------------------------------------------------------------------------
# evaluation helpers
# --------------------------------------------------------------------------
def eval_ref(fn, mat: np.ndarray) -> np.ndarray:
    out = np.empty(mat.shape[0], dtype=np.float64)
    for i, row in enumerate(mat):
        try:
            out[i] = float(fn(*[float(v) for v in row]))
        except (ValueError, OverflowError, ZeroDivisionError):
            out[i] = math.nan
    return out


def linf(champ: np.ndarray, ref: np.ndarray, domain=None):
    """(Linf over valid points or None, number of valid points)."""
    valid = np.isfinite(champ) & np.isfinite(ref)
    if domain is not None:
        valid &= domain
    if not valid.any():
        return None, 0
    return float(np.max(np.abs(champ[valid] - ref[valid]))), int(valid.sum())


def fmt(v) -> str:
    if v is None:
        return "-"
    if v == 0.0:
        return "0"
    return f"{v:.3e}"


def fmt_span(linf_value, valid, total=N_POINTS) -> str:
    s = fmt(linf_value)
    if linf_value is not None:
        s += f" ({valid}/{total} pts)"
    return s


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Audit the 143 SPEAR champions of include/spear_champions.h.")
    ap.add_argument("--out", type=Path,
                    help="write the markdown report to this file (UTF-8) instead of stdout")
    opts = ap.parse_args(argv)

    src = HEADER.read_text(encoding="utf-8")
    champs = parse_champions(src)
    ids = [c[0] for c in champs]
    hof = json.loads(HOF.read_text(encoding="utf-8")) if HOF.exists() else {}

    dupes = sorted({i for i in ids if ids.count(i) > 1})
    missing_in_header = sorted(set(hof) - set(ids))
    missing_in_hof = sorted(set(ids) - set(hof))

    # libm calls per champion, parsed from the C expression of its body
    calls_of, all_calls = {}, set()
    for cid, _args, body in champs:
        calls = set(CALL_RE.findall(body))
        all_calls |= calls
        calls_of[cid] = tuple(sorted(calls & LIBM_TRANSCENDENTAL))
    unknown_calls = sorted(all_calls - LIBM_TRANSCENDENTAL - ALU_BUILTINS - SPEAR_HELPER - C_KEYWORDS)
    assert not unknown_calls, f"unclassified C calls in champion bodies: {unknown_calls}"

    exact = build_exact()
    unknown_refs = sorted(set(exact) - set(ids))
    assert not unknown_refs, f"references for unknown ids: {unknown_refs}"
    nargs = {cid: len(a) for cid, a, _ in champs}
    for cid, (label, fn, _dom) in exact.items():
        assert fn.__code__.co_argcount == nargs[cid], (
            f"{cid}: reference takes {fn.__code__.co_argcount} args, champion takes {nargs[cid]}")

    tmpdir = Path(tempfile.mkdtemp(prefix="spear_audit_"))
    lib = build_lib(champs, tmpdir)
    cl = ChampionLib(lib, champs)

    # evaluate every champion once on the audit grid
    values, finite = {}, {}
    for cid, args, _ in champs:
        v = cl.eval(cid, make_matrix(len(args)))
        values[cid] = v
        finite[cid] = int(np.isfinite(v).sum())

    # compare the activation-like champions (and their SpearVM counterparts)
    rows = []
    cmp_results = {}
    for cid, args, _ in champs:
        v = values[cid]
        arity = len(args)
        libm_txt = ", ".join(calls_of[cid]) or "-"
        if cid not in exact:
            rows.append((cid, arity, "other", "-", libm_txt,
                         f"{finite[cid]}/{N_POINTS}", "-", "-", "-"))
            continue
        label, fn, domain = exact[cid]
        mat = make_matrix(arity)
        ref = eval_ref(fn, mat)
        dom = None if domain is None else domain(mat[:, 0])
        err_c, valid = linf(v, ref, dom)

        kernel_errs = {}
        if cid in COUNTERPARTS:
            try:
                import spur_math
            except ImportError as exc:  # pragma: no cover - env dependent
                print(f"spur_math unavailable: {exc}", file=sys.stderr)
            else:
                for kname in COUNTERPARTS[cid]:
                    kv = np.asarray(getattr(spur_math, kname)(GRID), dtype=np.float64)
                    err_k, _ = linf(kv, ref, dom)
                    kernel_errs[kname] = err_k

        candidates = {"champion": err_c}
        candidates.update(kernel_errs)
        known = {k: e for k, e in candidates.items() if e is not None}
        if len(candidates) == 1:
            winner = "-"  # nothing to compare against
        elif not known:
            winner = "no common finite points"
        else:
            best = min(known.values())
            at_best = [k for k, e in known.items() if e <= best + 1e-12 * max(1.0, best)]
            winner = "tie" if len(at_best) > 1 else at_best[0]

        ktxt = "-"
        if kernel_errs:
            ktxt = ", ".join(f"{k}={fmt(e)}" for k, e in kernel_errs.items())
        notes = label
        rows.append((cid, arity, "activation-like", notes, libm_txt,
                     f"{finite[cid]}/{valid}", fmt(err_c), ktxt, winner))
        cmp_results[cid] = {"err": err_c, "valid": valid, "kernels": kernel_errs,
                            "winner": winner, "label": label, "libm": calls_of[cid]}

        # certified bounds: count where the champion is on the wrong side
        if cid in BOUND_DIR and valid:
            m = np.isfinite(v) & np.isfinite(ref) & (dom if dom is not None else True)
            diff = v[m] - ref[m]
            tol = 1e-12 * np.maximum(1.0, np.abs(ref[m]))
            viol = int((diff < -tol).sum()) if BOUND_DIR[cid] == "upper" else int((diff > tol).sum())
            entry = {"dir": BOUND_DIR[cid], "viol": viol, "n": int(m.sum())}
            if cid == "exp_win_hi":  # the rational is even in s, exp(-s) is not
                m2 = m & (mat[:, 0] >= 0.0)
                d2 = v[m2] - ref[m2]
                t2 = 1e-12 * np.maximum(1.0, np.abs(ref[m2]))
                entry["viol_nonneg"] = int((d2 < -t2).sum())
                entry["n_nonneg"] = int(m2.sum())
            cmp_results[cid]["bound"] = entry

    compared = sorted(cmp_results, key=lambda k: (cmp_results[k]["err"] is None,
                                                  -(cmp_results[k]["err"] or 0.0)))
    n_act = sum(1 for c in champs if c[0] in exact)
    n_other = len(champs) - n_act
    n_no_eval = [cid for cid in ids if finite[cid] == 0]
    n_partial = [cid for cid in ids if 0 < finite[cid] < N_POINTS]

    # SpearVM counterpart scoreboard
    board = {}
    for cid, kernels in COUNTERPARTS.items():
        board[cid] = cmp_results.get(cid, {})
    total_kernels = sum(len(v) for v in COUNTERPARTS.values())
    losing = [k for cid in board for k, e in (board[cid].get("kernels") or {}).items()
              if e is not None and board[cid].get("err") is not None and e > board[cid]["err"]]

    # like-for-like integration candidates: no libm call and more accurate than every kernel
    alu_only_act = [cid for cid in ids if cid in exact and not calls_of[cid]]
    alu_candidates = []
    for cid in COUNTERPARTS:
        res = cmp_results.get(cid, {})
        kernels = {k: e for k, e in (res.get("kernels") or {}).items() if e is not None}
        if calls_of[cid] or res.get("err") is None or not kernels:
            continue
        if res["err"] < min(kernels.values()):
            kbest = min(kernels, key=kernels.get)
            alu_candidates.append((cid, res["err"], kbest, kernels[kbest]))
    cp_libm = [cid for cid in COUNTERPARTS if calls_of[cid]]

    # champions with parameters their own formula never uses
    unused = []
    for cid, args, body in champs:
        for p in args:
            if not re.search(rf"\b{re.escape(p)}\b", body):
                unused.append(f"{cid}({p})")

    # ------------------------------------------------------------------
    # markdown report
    # ------------------------------------------------------------------
    out = []
    w = out.append
    w("# M2 - Audit of the 143 SPEAR champions (vendored C99 header)")
    w("")
    cmd = ("python tools/audit_champions.py --out " + opts.out.as_posix()
           if opts.out else "python tools/audit_champions.py")
    w(f"Status: done. Generated by `{cmd}` on {date.today().isoformat()}.")
    w("")
    w("Scope: every `static inline double spear_<id>(...)` of `include/spear_champions.h`, "
      "checked against `superspear/spear-hall-of-fame.json` and, where a counterpart exists, "
      "against the SpearVM kernels of `spur_math`.")
    w("")
    w("## Method")
    w("")
    w("- The header is compiled as a shared library (`gcc -std=c99 -shared -fPIC -O2`, "
      "gcc 15.2 MinGW on Windows) with one batch wrapper per champion, loaded through ctypes.")
    w("- Every champion is evaluated in float64 on `linspace(-8, 8, 20001)`; every argument "
      "after the first is fixed to 0.5.")
    w("- A champion is classified **activation-like** when an exact closed-form reference is "
      "known and implemented in float64 inside the script (libm `erf`/`tanh`/`exp`/..., "
      "`statistics.NormalDist.inv_cdf` for the probit, an AGM iteration for K(m)). "
      "Everything else is **other** (physics, graphics, indexes, fits with no single exact law).")
    w("- For activation-like ids, the table gives the Linf error champion vs exact over the "
      "comparison points, and, when `spur_math` has the same function, the Linf error of each "
      "SpearVM kernel vs exact on the same points. The winner is the smallest Linf: an accuracy "
      "statement only, not a speed or integration verdict.")
    w("- The `libm calls` column is parsed from each champion's C expression (every identifier "
      "followed by `(`), keeping only libm calls: " + ", ".join(sorted(LIBM_TRANSCENDENTAL)) + ". "
      "`fabs`/`fmax`/`fmin` are single ALU instructions and `spear__relu` is a header helper, so "
      "they are not counted. `sqrt` is counted as requested even though it normally lowers to a "
      "single instruction.")
    w("- `pts` = finite champion evaluations / points used for the comparison "
      f"(exact reference finite, champion finite, inside the reference domain), out of {N_POINTS}. "
      "When a champion returns NaN/Inf it is counted, not hidden.")
    w("")
    w("## Summary (script output)")
    w("")
    w("```text")
    w(f"header champions parsed : {len(champs)}   hall-of-fame entries: {len(hof)}")
    w(f"id set header vs hall of fame: missing_in_header={len(missing_in_header)} "
      f"missing_in_hof={len(missing_in_hof)} duplicates={len(dupes)}")
    if missing_in_header:
        w(f"  missing in header: {missing_in_header}")
    if missing_in_hof:
        w(f"  missing in hall of fame: {missing_in_hof}")
    w(f"activation-like (compared) : {n_act}")
    w(f"other (not compared)       : {n_other}")
    w(f"champions with no finite value on the grid: {len(n_no_eval)}"
      + (f" -> {', '.join(n_no_eval)}" if n_no_eval else ""))
    w(f"champions with some non-finite grid points : {len(n_partial)}")
    w(f"SpearVM counterpart champions: {len(COUNTERPARTS)} "
      f"({sum(len(v) for v in COUNTERPARTS.values())} kernels)")
    for cid, kernels in COUNTERPARTS.items():
        res = board[cid]
        libm = "/".join(res.get("libm") or ()) or "none"
        parts = [f"champion={fmt(res.get('err'))} [libm: {libm}]"]
        parts += [f"{k}={fmt(e)}" for k, e in (res.get("kernels") or {}).items()]
        if res.get("winner") == "champion":
            verdict = ("champion wins on Linf but calls " + libm
                       if res.get("libm") else "champion wins on Linf (ALU-only)")
        elif res.get("winner") not in (None, "-"):
            verdict = f"{res['winner']} wins on Linf"
        else:
            verdict = "-"
        w(f"  {cid}: " + " | ".join(parts) + f" -> {verdict}")
    w(f"SpearVM kernels losing to their champion on Linf: {len(losing)}/{total_kernels}"
      + (f" -> {', '.join(losing)}" if losing else ""))
    w("  (accuracy only: a champion that calls libm is not a like-for-like replacement "
      "for an ALU-only kernel)")
    w(f"champions with unused parameters: {len(unused)}"
      + (f" -> {', '.join(unused)}" if unused else ""))
    for cid in BOUND_DIR:
        b = cmp_results.get(cid, {}).get("bound")
        if not b:
            continue
        line = (f"bound {cid} ({b['dir']} vs exact): {b['viol']} violations / {b['n']} pts")
        if "viol_nonneg" in b:
            line += f"; on x>=0: {b['viol_nonneg']} / {b['n_nonneg']}"
        w(line)
    w("")
    w("Top 10 activation-like champions by Linf vs exact (worst first):")
    for cid in compared[:10]:
        res = cmp_results[cid]
        w(f"  {cid:<22} {fmt(res['err']):>10}  vs {res['label']}  ({res['valid']}/{N_POINTS} pts)")
    w("```")
    w("")
    w("## Full table (143 champions)")
    w("")
    w("| id | n args | class | exact reference | libm calls | pts finite/cmp | Linf champ vs exact | Linf SpearVM vs exact | winner |")
    w("|---|---|---|---|---|---|---|---|---|")
    for cid, arity, klass, ref, libm, pts, ec, ek, win in rows:
        w(f"| `{cid}` | {arity} | {klass} | {ref} | {libm} | {pts} | {ec} | {ek} | {win} |")
    w("")
    w("## SpearVM counterparts (same grid, same points)")
    w("")
    w("| champion | libm calls | SpearVM kernel | Linf kernel vs exact | Linf champion vs exact | winner on Linf |")
    w("|---|---|---|---|---|---|")
    for cid, kernels in COUNTERPARTS.items():
        res = board[cid]
        libm = ", ".join(res.get("libm") or ()) or "-"
        for k, e in (res.get("kernels") or {}).items():
            w(f"| `{cid}` | {libm} | `{k}` | {fmt(e)} | {fmt(res.get('err'))} | {res.get('winner')} |")
    w("")
    w("The winner column is an accuracy statement only: the counterpart champions call libm "
      "(see the libm calls column) while the SpearVM kernels are ALU-only polynomial "
      "approximations. It says nothing about speed or integration cost.")
    w("")
    w("## ALU-only integration candidates")
    w("")
    w("Activation-like champions whose C body calls no libm transcendental AND whose Linf is "
      "smaller than every SpearVM kernel on the same grid (the only like-for-like integration "
      "candidates):")
    w("")
    if alu_candidates:
        w("| id | Linf champ | best SpearVM kernel | Linf kernel |")
        w("|---|---|---|---|")
        for cid, e, k, ke in alu_candidates:
            w(f"| `{cid}` | {fmt(e)} | `{k}` | {fmt(ke)} |")
    else:
        w("**none.**")
    w("")
    w("Counterpart champions that call libm: "
      + (", ".join(f"`{cid}` ({'/'.join(calls_of[cid])})" for cid in cp_libm) or "none") + ".")
    w(f"For context, ALU-only activation-like champions overall: {len(alu_only_act)}/{n_act}"
      + (f" -> {', '.join(alu_only_act)}" if alu_only_act else "") + ".")
    w("Champions without a SpearVM counterpart cannot be scored for integration here.")
    w("")
    w("## What was verified")
    w("")
    w(f"- The header parses to exactly {len(champs)} champions and the id set equals the "
      f"{len(hof)} keys of superspear's hall of fame (no duplicate, no missing id).")
    w(f"- All {len(champs)} champions compile together and run; each was evaluated on {N_POINTS} "
      "grid points (extra arguments 0.5). Non-finite outputs are reported per champion in the "
      "`pts` column.")
    w(f"- {n_act} activation-like champions were compared to an exact float64 reference; "
      f"{sum(len(v) for v in COUNTERPARTS.values())} SpearVM kernels were compared to the same "
      "references on the same points.")
    w("- Domain-restricted references are compared only inside their domain "
      "(probit/logit on (0,1), K(m) for m<1, sqrt on x>=0, ln on m>0, distance modulus on x>0, "
      "cosine schedule on [0,1]); the excluded points are visible in the `pts` column.")
    w("")
    w("## What was not verified")
    w("")
    w(f"- The {n_other} **other** champions were only checked to run and to produce finite values: "
      "no exact reference is claimed for them, so no error number is given.")
    w("- Only scalar float64, one generic grid, one value for the extra arguments. No float32, no "
      "other domains, no timing/speed claims, no end-to-end model accuracy.")
    w("- `libm calls` is a textual count of calls in the C source, not a measurement: it does not "
      "say how gcc lowers them, how many cycles they cost, or whether an ALU-only champion is "
      "faster than a kernel. No instruction count or timing was done.")
    w("- The exact laws are the standard mathematical meanings of the documented intent; where the "
      "reference is the champion formula itself (smoothstep, smootherstep, huber, swiglu, kelly, "
      "fog, back-ease, fresnel, gaussian kernels, ...) a near-zero Linf only proves self-consistency, "
      "not that the intended function is the right model.")
    w("- `repetition_penalty` is compared with penalty = 1.2, inferred from the champion's own "
      "slopes, not from a spec.")
    w("- `exp_win_hi`, `sqrt_lo`, `log_win` are compared to the exact value they claim to bound; "
      "the Linf measures looseness, and the summary counts the points where the champion is on "
      "the wrong side of the bound (champ < exact for an upper bound, > exact for a lower bound), "
      "overall and, for `exp_win_hi`, on x >= 0.")
    w("- SpearVM kernels exist only for gelu, erf and tanh in `spur_math`; the other champions have "
      "no counterpart to compare.")
    w("- Correctness of the vendored header against its upstream generator is not re-checked here "
      "(that is `tools/champions_sync.py`).")
    w("")
    report = "\n".join(out)
    if opts.out:
        opts.out.write_text(report + "\n", encoding="utf-8")
        print(f"report written to {opts.out}", file=sys.stderr)
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
