"""Deterministic automated graders for Upscale multi-benchmark campaigns.

1. Math (`grade_math`): exact numeric/normalized + `math-verify` (matching AMS
   `groupthink/code/math_swarm_explore/mathswarm/grading.py`, including Python `**` -> LaTeX `^{}`).
2. Competitive Programming (`grade_lcb`): deterministic isolated subprocess execution
   against LiveCodeBench public + hidden private test cases (both stdin/stdout and
   functional LeetCode-style `fn_name` tasks).
"""
from __future__ import annotations

import json
import os
import re
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse as mv_parse, verify as mv_verify
    _HAS_MATH_VERIFY = True
except Exception:
    _HAS_MATH_VERIFY = False


@dataclass
class GradeOutcome:
    correct: bool
    method: str
    detail: str = ""
    passed_tests: int = 0
    total_tests: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Deterministic Math Grader (AMS mathswarm parity)
# ---------------------------------------------------------------------------

def _normalize_math_text(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s, flags=re.DOTALL).strip()
    s = s.strip("$").strip()
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(",", "").replace(" ", "")
    return s


def _as_fraction(s: str) -> Optional[Fraction]:
    s = _normalize_math_text(s)
    m = re.fullmatch(r"\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}", s)
    if m:
        den = int(m.group(2))
        return Fraction(int(m.group(1)), den) if den != 0 else None
    try:
        return Fraction(s)
    except Exception:
        return None


def _powers_to_latex(text: str) -> str:
    """Convert Python `a**b` powers to LaTeX `a^{b}` (verbatim AMS mathswarm rule)."""
    out, at = [], 0
    while (found := text.find("**", at)) >= 0:
        end = start = found + 2
        if end < len(text) and text[end] in "+-":
            end += 1
        if end < len(text) and text[end] == "(":
            depth = 0
            for end in range(end, len(text)):
                depth += (text[end] == "(") - (text[end] == ")")
                if depth == 0:
                    break
            end += 1
        else:
            while end < len(text) and (text[end].isalnum() or text[end] in "._"):
                end += 1
        out += [text[at:found], "^{", _powers_to_latex(text[start:end]), "}"]
        at = end
    return "".join([*out, text[at:]])


@lru_cache(maxsize=4096)
def _mv_parsed(text: str) -> tuple:
    t = (text or "").strip()
    if not any(m in t for m in ("$", "\\boxed", "\\(", "\\[")):
        t = f"${t}$"
    return tuple(mv_parse(t, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()]))


def grade_math(gold: str, pred: Optional[str]) -> GradeOutcome:
    if pred is None or not str(pred).strip():
        return GradeOutcome(False, "empty", "no prediction extracted")
    g_raw = str(gold).strip()
    p_raw = str(pred).strip()
    if _normalize_math_text(g_raw) == _normalize_math_text(p_raw):
        return GradeOutcome(True, "exact", "normalized string match")
    fg, fp = _as_fraction(g_raw), _as_fraction(p_raw)
    if fg is not None and fp is not None:
        return GradeOutcome(fg == fp, "number", f"{fp} vs {fg}")
    if _HAS_MATH_VERIFY:
        try:
            g_p = list(_mv_parsed(g_raw))
            p_p = list(_mv_parsed(p_raw))
            if g_p and p_p and bool(mv_verify(g_p, p_p)):
                return GradeOutcome(True, "math_verify", "symbolic match")
            p_pow = _powers_to_latex(p_raw)
            if p_pow != p_raw:
                p_p2 = list(_mv_parsed(p_pow))
                if g_p and p_p2 and bool(mv_verify(g_p, p_p2)):
                    return GradeOutcome(True, "math_verify_pow", "symbolic match after **->^")
            return GradeOutcome(False, "math_verify", "not equivalent")
        except Exception as e:
            return GradeOutcome(False, "math_verify_error", str(e))
    return GradeOutcome(False, "mismatch", "exact/number failed and math_verify unavailable")


def canonical_math_key(ans: Optional[str]) -> str:
    """Canonical grouping key for majority voting."""
    if not ans:
        return ""
    f = _as_fraction(ans)
    if f is not None:
        return f"NUM:{f.numerator}/{f.denominator}"
    return "STR:" + _normalize_math_text(ans)


# ---------------------------------------------------------------------------
# 2. Deterministic LiveCodeBench Execution Grader (Public + Private Tests)
# ---------------------------------------------------------------------------

def _limit_child(cpu_s: int = 5, mem_mb: int = 1024) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    except Exception:
        pass
    try:
        mem = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except Exception:
        pass


def _norm_stdout(s: str) -> str:
    lines = [ln.rstrip() for ln in (s or "").replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines).strip()


def _parse_metadata(meta: Any) -> Dict[str, Any]:
    if isinstance(meta, dict):
        return meta
    if isinstance(meta, str) and meta.strip():
        try:
            parsed = json.loads(meta)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


_FUNC_HARNESS = r"""
import json, sys, inspect
import solution

with open(sys.argv[1], "r", encoding="utf-8") as f:
    tests = json.load(f)
fn_name = sys.argv[2]

target = None
if hasattr(solution, "Solution"):
    inst = solution.Solution()
    if hasattr(inst, fn_name):
        target = getattr(inst, fn_name)
if target is None and hasattr(solution, fn_name):
    target = getattr(solution, fn_name)
if target is None:
    print(json.dumps({"passed": 0, "total": len(tests), "error": f"Function {fn_name} not found"}))
    sys.exit(0)

passed = 0
first_err = ""
for idx, t in enumerate(tests):
    raw_in = t.get("input", "")
    raw_out = t.get("output", "")
    try:
        lines = [ln for ln in raw_in.splitlines() if ln.strip() != ""]
        args = [json.loads(ln) for ln in lines]
        expected = json.loads(raw_out.strip())
        got = target(*args)
        ok = (got == expected)
        if not ok and isinstance(got, float) and isinstance(expected, (int, float)):
            ok = abs(got - float(expected)) <= 1e-5 * max(1.0, abs(float(expected)))
        if ok:
            passed += 1
        elif not first_err:
            first_err = f"test {idx}: got {repr(got)[:120]} != expected {repr(expected)[:120]}"
    except Exception as e:
        if not first_err:
            first_err = f"test {idx} exception: {type(e).__name__}: {e}"

print(json.dumps({"passed": passed, "total": len(tests), "error": first_err}))
"""


def run_lcb_tests(
    code: Optional[str],
    tests: List[Dict[str, Any]],
    metadata: Any = None,
    *,
    per_test_timeout_s: int = 4,
    max_tests: Optional[int] = None,
) -> GradeOutcome:
    """Execute candidate Python code against a list of LiveCodeBench test cases."""
    if not code or not code.strip():
        return GradeOutcome(False, "empty_code", "no python code extracted", 0, len(tests))
    if not tests:
        return GradeOutcome(False, "no_tests", "dataset record has no tests", 0, 0)

    run_tests = tests[:max_tests] if max_tests else tests
    meta = _parse_metadata(metadata)
    fn_name = meta.get("func_name") or meta.get("fn_name")
    testtype = str(run_tests[0].get("testtype", "")).lower()
    is_functional = bool(fn_name) or testtype == "functional"

    tmp_dir = tempfile.mkdtemp(prefix="lat_lcb_")
    env = {
        "PATH": os.path.dirname(sys.executable) + ":/usr/bin:/bin",
        "HOME": tmp_dir,
        "TMPDIR": tmp_dir,
        "PYTHONHASHSEED": "0",
        "PYTHONINTMAXSTRDIGITS": "0",
        "PYTHONIOENCODING": "utf-8",
    }

    try:
        sol_path = Path(tmp_dir) / "solution.py"
        sol_path.write_text(
            "from typing import *\nimport math, collections, heapq, bisect, itertools, functools\n"
            + code
            + "\n",
            encoding="utf-8",
        )

        if is_functional and fn_name:
            tests_path = Path(tmp_dir) / "tests.json"
            tests_path.write_text(json.dumps(run_tests), encoding="utf-8")
            harness_path = Path(tmp_dir) / "run_func.py"
            harness_path.write_text(_FUNC_HARNESS, encoding="utf-8")
            total_timeout = min(60, max(10, per_test_timeout_s * len(run_tests)))
            try:
                proc = subprocess.run(
                    [sys.executable, str(harness_path), str(tests_path), str(fn_name)],
                    cwd=tmp_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=total_timeout,
                    preexec_fn=(lambda: _limit_child(total_timeout, 1536)) if os.name != "nt" else None,
                )
                if proc.returncode != 0:
                    return GradeOutcome(False, "func_runtime_err", (proc.stderr or "")[:300], 0, len(run_tests))
                res = json.loads(proc.stdout.strip().splitlines()[-1])
                passed = int(res.get("passed", 0))
                total = int(res.get("total", len(run_tests)))
                return GradeOutcome(
                    passed == total and total > 0,
                    "lcb_functional",
                    res.get("error", ""),
                    passed,
                    total,
                )
            except subprocess.TimeoutExpired:
                return GradeOutcome(False, "func_timeout", f"timeout after {total_timeout}s", 0, len(run_tests))
            except Exception as e:
                return GradeOutcome(False, "func_harness_err", str(e)[:300], 0, len(run_tests))

        # Standard stdin/stdout execution
        passed = 0
        first_err = ""
        for idx, t in enumerate(run_tests):
            inp = str(t.get("input", ""))
            exp = _norm_stdout(str(t.get("output", "")))
            try:
                proc = subprocess.run(
                    [sys.executable, str(sol_path)],
                    input=inp,
                    cwd=tmp_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=per_test_timeout_s,
                    preexec_fn=(lambda: _limit_child(per_test_timeout_s, 1024)) if os.name != "nt" else None,
                )
                if proc.returncode != 0:
                    if not first_err:
                        first_err = f"test {idx} rc={proc.returncode}: {(proc.stderr or '')[:160]}"
                    continue
                got = _norm_stdout(proc.stdout)
                if got == exp:
                    passed += 1
                elif not first_err:
                    first_err = f"test {idx} WA: got {got[:80]!r} != exp {exp[:80]!r}"
            except subprocess.TimeoutExpired:
                if not first_err:
                    first_err = f"test {idx} TLE ({per_test_timeout_s}s)"
            except Exception as e:
                if not first_err:
                    first_err = f"test {idx} err: {e}"

        return GradeOutcome(
            passed == len(run_tests) and len(run_tests) > 0,
            "lcb_stdin",
            first_err,
            passed,
            len(run_tests),
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def grade_lcb(problem: Dict[str, Any], code: Optional[str]) -> GradeOutcome:
    """Full post-hoc evaluation against BOTH public and hidden private tests."""
    pub = problem.get("public_test_cases") or []
    priv = problem.get("private_test_cases") or []
    all_tests = list(pub) + list(priv)
    return run_lcb_tests(code, all_tests, problem.get("metadata"))
