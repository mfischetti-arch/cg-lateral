"""Local sandboxed unit tests for cluster_upscale (zero GPU / zero network)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from aggregate_upscale import aggregate_dir, mcnemar_exact, wilson_ci
from graders import grade_lcb, grade_math
from lateral_arms import ARM_REGISTRY
from run_upscale_bench import strip_private_fields
from vllm_client import BudgetTracker, CodexResponse, extract_boxed, extract_python_code


class MockVLLMClient:
    """Deterministic mock client exercising all arms and recording every prompt."""

    def __init__(self, domain: str = "math", force_split: bool = False):
        self.domain = domain
        self.force_split = force_split
        self.seen_prompts: List[tuple[str, str]] = []

    def call(
        self,
        prompt: str,
        role: str = "",
        *,
        effort: Optional[str] = None,
        budget: Optional[BudgetTracker] = None,
        timeout_s: Optional[float] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        seed: Optional[int] = None,
        tool_policy: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> CodexResponse:
        if budget is not None:
            budget.reserve()
        self.seen_prompts.append((role, prompt))
        if role == "ams_cfvs":
            text = '```json\n{"counterfactuals": [{"text": "cf1", "probability": 0.5, "responses": [{"text": "app1", "probability": 1.0}]}, {"text": "cf2", "probability": 0.5, "responses": [{"text": "app2", "probability": 1.0}]}]}\n```'
        elif role == "w1_consensus_auditor":
            text = '```json\n{"refuted_with_counterexample": false, "counterexample": "", "verdict": "PASS", "findings": "verified"}\n```'
        elif role in ("w1_falsifier_judge", "w2_falsifier_judge"):
            text = '```json\n{"broken_labels": [], "counterexamples": {}, "best_label": "Cand-A", "scores": {"Cand-A": {"S5": 8}}, "findings": "ok"}\n```'
        elif "falsifier" in role:
            text = '```json\n{"broken_indices": [1], "survivors": [2], "broken_labels": [], "counterexamples": {}, "findings": "proposal 1 fails n=1"}\n```'
        elif "blind_judge" in role:
            text = '```json\n{"best_label": "Cand-A", "scores": {"Cand-A": {"S5": 6, "S4": 7}}, "rationale": "solid"}\n```'
        elif "fresh_auditor" in role:
            verdict = "PASS" if role.startswith("w2") else "FAIL"
            text = f'```json\n{{"refuted_with_counterexample": false, "counterexample": "", "verdict": "{verdict}", "confidence": 0.9, "fatal_flaw": ""}}\n```'
        elif "ams_verifier" in role:
            text = '```json\n{"definite": true, "verdict": "sound", "acknowledged_gap": false, "reason": "ok"}\n```'
        else:
            if self.domain == "math":
                if self.force_split and role.startswith("w1_"):
                    ans = str(10 + len(self.seen_prompts))
                else:
                    ans = "42" if ("taboo" in role or "po" in role or "team" in role or "crossover" in role) else "41"
                text = f"Derivation complete.\n\\boxed{{{ans}}}"
            else:
                text = "```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 2)\n```"

        resp = CodexResponse(
            text=text,
            extracted_boxed=extract_boxed(text) if self.domain == "math" else None,
            model_requested="mock",
            model_actual="mock",
            effort=effort or "medium",
            role=role,
            input_tokens=500,
            output_tokens=200,
            total_tokens=700,
            ams_usd=0.00026,
            tool_calls_count=1 if tool_policy != "none" else 0,
            exit_code=0,
        )
        if budget is not None:
            budget.record(resp)
        return resp


def test_strip_private_and_graders() -> None:
    math_rec = {"problem_id": "p1", "benchmark": "apex_shortlist", "statement": "Find 6*7.", "gold_answer": "42"}
    pub = strip_private_fields(math_rec, "math")
    assert "gold_answer" not in pub
    assert grade_math("42", "42").correct
    assert grade_math(r"\frac{1}{2}", "0.5").correct
    assert not grade_math("42", "41").correct

    lcb_stdin = {
        "problem_id": "lcb_1",
        "question_content": "Double input",
        "public_test_cases": [{"input": "3\n", "output": "6\n", "testtype": "stdin"}],
        "private_test_cases": [{"input": "21\n", "output": "42\n", "testtype": "stdin"}],
        "metadata": "{}",
    }
    pub_lcb = strip_private_fields(lcb_stdin, "coding")
    assert "private_test_cases" not in pub_lcb
    code = "import sys\nprint(int(sys.stdin.read().strip()) * 2)\n"
    g = grade_lcb(lcb_stdin, code)
    assert g.correct and g.passed_tests == 2 and g.total_tests == 2

    lcb_func = {
        "problem_id": "lcb_2",
        "question_content": "Add two ints",
        "public_test_cases": [{"input": "2\n3\n", "output": "5", "testtype": "functional"}],
        "private_test_cases": [{"input": "10\n20\n", "output": "30", "testtype": "functional"}],
        "metadata": json.dumps({"func_name": "add"}),
    }
    code_func = "class Solution:\n    def add(self, a, b):\n        return a + b\n"
    gf = grade_lcb(lcb_func, code_func)
    assert gf.correct and gf.passed_tests == 2
    print("  [PASS] test_strip_private_and_graders")


def test_all_five_arms_and_causal_ablation() -> None:
    prob = {"problem_id": "apex_01", "benchmark": "apex_shortlist", "statement": "Find x."}
    for arm_name, fn in ARM_REGISTRY.items():
        client = MockVLLMClient("math")
        if arm_name == "naive_pass1":
            res = fn(client, prob, domain="math")
            assert res["calls_used"] == 1
        elif arm_name == "naive_maj_k":
            res = fn(client, prob, domain="math", k=8)
            assert res["calls_used"] == 8
        else:
            res = fn(client, prob, domain="math", max_calls=12, max_tokens=160_000)
            assert 1 <= res["calls_used"] <= 12
        assert res["final_answer"] in ("41", "42")

        all_prompts = "\n".join(p for _, p in client.seen_prompts)
        if arm_name == "lateral_v2":
            assert "LATERAL PROVOCATION (PO)" in all_prompts
            assert "TABOO PROMPTING" in all_prompts
            assert "ANTI-PROVER COUNTER-MODEL" in all_prompts
            assert res["diagnostics"]["wave2_triggered"] is True
        elif arm_name == "lateral_no_po_no_taboo":
            assert "LATERAL PROVOCATION (PO)" not in all_prompts
            assert "TABOO PROMPTING" not in all_prompts
            assert "ANTI-PROVER COUNTER-MODEL" not in all_prompts
            assert res["diagnostics"]["wave2_triggered"] is True
            roles = {r for r, _ in client.seen_prompts}
            assert "w1_falsifier" in roles and "w1_blind_judge" in roles and "w1_fresh_auditor" in roles

    # Coding domain smoke across arms
    lcb_prob = {
        "problem_id": "lcb_01",
        "benchmark": "livecodebench_v6",
        "question_title": "Double",
        "question_content": "Double n",
        "public_test_cases": [{"input": "3\n", "output": "6\n", "testtype": "stdin"}],
        "metadata": "{}",
    }
    for arm_name in ("naive_pass1", "ams_official", "lateral_v2"):
        c = MockVLLMClient("coding")
        r = ARM_REGISTRY[arm_name](c, lcb_prob, domain="coding")
        assert r["final_answer"] and "sys.stdin" in r["final_answer"]
    print("  [PASS] test_all_five_arms_and_causal_ablation")


def test_lateral_v22_consensus_gating_and_escape() -> None:
    prob = {"problem_id": "apex_v22_01", "benchmark": "apex_shortlist", "statement": "Find x."}

    # 1. Strong consensus (>=3/4 agree, auditor does not explicitly refute) -> 5-call early stop!
    c_cons = MockVLLMClient("math", force_split=False)
    r_cons = ARM_REGISTRY["lateral_v22"](c_cons, prob, domain="math", max_calls=12, max_tokens=320_000)
    assert r_cons["calls_used"] == 5, f"expected 5 calls on strong consensus, got {r_cons['calls_used']}"
    assert r_cons["diagnostics"]["early_stop"] is True
    assert r_cons["diagnostics"]["wave2_triggered"] is False
    assert r_cons["diagnostics"]["consensus_tier"] == "strong"
    assert r_cons["final_answer"] == "41"

    # 2. Split / stall -> triggers full Wave 2 escape with PO/Taboo/Seed/Anti-Prover (<=12 calls)
    c_split = MockVLLMClient("math", force_split=True)
    r_split = ARM_REGISTRY["lateral_v22"](c_split, prob, domain="math", max_calls=12, max_tokens=320_000)
    assert 1 <= r_split["calls_used"] <= 12
    assert r_split["diagnostics"]["early_stop"] is False
    assert r_split["diagnostics"]["wave2_triggered"] is True
    split_prompts = "\n".join(p for _, p in c_split.seen_prompts)
    assert "LATERAL PROVOCATION (PO)" in split_prompts
    assert "TABOO PROMPTING" in split_prompts
    assert "TWO-STAGE SEED INCUBATION" in split_prompts
    assert "ANTI-PROVER COUNTER-MODEL" in split_prompts
    assert "LATERAL CROSSOVER" in split_prompts

    # 3. Exact causal ablation lateral_v22_no_prov on split -> Wave 2 WITHOUT provocation
    c_abl = MockVLLMClient("math", force_split=True)
    r_abl = ARM_REGISTRY["lateral_v22_no_prov"](c_abl, prob, domain="math", max_calls=12, max_tokens=320_000)
    assert 1 <= r_abl["calls_used"] <= 12
    assert r_abl["diagnostics"]["wave2_triggered"] is True
    abl_prompts = "\n".join(p for _, p in c_abl.seen_prompts)
    assert "LATERAL PROVOCATION (PO)" not in abl_prompts
    assert "TABOO PROMPTING" not in abl_prompts
    assert "TWO-STAGE SEED INCUBATION" not in abl_prompts
    assert "ANTI-PROVER COUNTER-MODEL" not in abl_prompts

    # 4. Coding domain smoke for lateral_v22 (strong consensus early stop + split)
    lcb_prob = {
        "problem_id": "lcb_v22_01",
        "benchmark": "livecodebench_v6",
        "question_title": "Double",
        "question_content": "Double n",
        "public_test_cases": [{"input": "3\n", "output": "6\n", "testtype": "stdin"}],
        "metadata": "{}",
    }
    c_code = MockVLLMClient("coding")
    r_code = ARM_REGISTRY["lateral_v22"](c_code, lcb_prob, domain="coding", max_calls=12)
    assert r_code["calls_used"] == 5 and r_code["diagnostics"]["early_stop"] is True
    assert r_code["final_answer"] and "sys.stdin" in r_code["final_answer"]
    print("  [PASS] test_lateral_v22_consensus_gating_and_escape")


def test_aggregator() -> None:
    with tempfile.TemporaryDirectory() as td:
        d1 = Path(td) / "base"
        d2 = Path(td) / "v22"
        d1.mkdir()
        d2.mkdir()
        rows1 = []
        rows2 = []
        for i in range(20):
            bench = "apex_shortlist" if i < 10 else "hmmt_feb_2026"
            rows1.append({"problem_id": f"p{i}", "benchmark": bench, "arm": "lateral_v2", "correct": i < 15, "wave1_correct": i < 12, "calls_used": 9, "tokens_used": 20000, "output_tokens_used": 8000, "wall_clock_s": 30.0})
            rows1.append({"problem_id": f"p{i}", "benchmark": bench, "arm": "ams_official", "correct": i < 10, "wave1_correct": i < 8, "calls_used": 10, "tokens_used": 22000, "output_tokens_used": 9000, "wall_clock_s": 35.0})
            rows2.append({"problem_id": f"p{i}", "benchmark": bench, "arm": "lateral_v22", "correct": i < 18, "wave1_correct": i < 16, "calls_used": 7, "tokens_used": 18000, "output_tokens_used": 7000, "wall_clock_s": 25.0})
        (d1 / "results_shard0.jsonl").write_text("\n".join(json.dumps(r) for r in rows1) + "\n", encoding="utf-8")
        (d2 / "results_shard0.jsonl").write_text("\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8")
        agg = aggregate_dir([d1, d2])
        assert agg["arms"]["lateral_v2"]["k"] == 15
        assert agg["arms"]["lateral_v22"]["k"] == 18
        assert agg["paired_mcnemar"]["lateral_v2_vs_ams_official"]["a_rescues"] == 5
        assert agg["paired_mcnemar"]["lateral_v22_vs_ams_official"]["a_rescues"] == 8
        assert agg["paired_mcnemar_by_subbenchmark"]["hmmt_feb_2026"]["lateral_v22_vs_ams_official"]["a_rescues"] == 8
    print("  [PASS] test_aggregator")


def test_ams_adapter_patched_fixes() -> None:
    from ams_vllm_adapter import _answer_key, _parse_bool

    assert _parse_bool("false", True) is False
    assert _parse_bool("False", True) is False
    assert _parse_bool("true", False) is True
    assert _parse_bool(None, False) is False

    # Full SHA-256 coding dedup key distinguishes programs identical in first 240 chars
    prefix = "x = 1\n" * 50
    assert _answer_key(prefix + "print(1)", "coding") != _answer_key(prefix + "print(2)", "coding")

    class FreqAndFallbackClient(MockVLLMClient):
        def call(self, prompt: str, role: str = "", *, effort=None, budget=None, **kw) -> CodexResponse:
            if budget is not None:
                budget.reserve()
            self.seen_prompts.append((role, prompt))
            if role == "ams_seed":
                text = "Seed guess \\boxed{11}"
            elif role == "ams_cfvs":
                text = '```json\n{"counterfactuals": [{"text": "cf1", "probability": 0.5, "responses": [{"text": "a1", "probability": 1.0}]}, {"text": "cf2", "probability": 0.5, "responses": [{"text": "a2", "probability": 1.0}]}]}\n```'
            elif role.startswith("ams_rollout"):
                text = "Rollout consensus \\boxed{99}"
            elif role == "ams_verifier_0":
                # Missing definite + gap -> should NOT stop, and fallback stays 99
                text = '```json\n{"definite": "false", "verdict": "gap", "acknowledged_gap": false}\n```'
            elif role == "ams_verifier_1":
                # Explicit false verdict -> must NOT overwrite best_fallback (99) with 11!
                text = '```json\n{"definite": true, "verdict": "false", "acknowledged_gap": false}\n```'
            elif role.startswith("ams_team0"):
                text = "Team 0 proof \\boxed{99}"
            else:
                text = "Team 1 proof \\boxed{11}"
            resp = CodexResponse(
                text=text,
                extracted_boxed=extract_boxed(text),
                model_requested="mock",
                model_actual="mock",
                effort=effort or "medium",
                role=role,
                input_tokens=200,
                output_tokens=100,
                total_tokens=300,
                ams_usd=0.0001,
                tool_calls_count=1,
                exit_code=0,
            )
            if budget is not None:
                budget.record(resp)
            return resp

    prob = {"problem_id": "p_ams_fix", "benchmark": "apex_shortlist", "statement": "Find x."}
    c = FreqAndFallbackClient("math")
    res = ARM_REGISTRY["ams_adapter_patched"](c, prob, domain="math", max_calls=12, max_tokens=320_000)
    # Candidate 99 had 2 rollout votes vs 1 seed vote -> team 0 MUST receive 99 first,
    # verifier_0 with definite="false" must NOT stop, and verifier_1 verdict="false" must NOT overwrite fallback 99!
    t0_prompt = next(p for r, p in c.seen_prompts if r == "ams_team0_a1")
    assert "CANDIDATE: 99" in t0_prompt, f"Expected frequency-1st candidate 99 in team0, got: {t0_prompt[:200]}"
    assert res["verified_stop"] is False
    assert res["final_answer"] == "99", f"Expected protected fallback 99, got {res['final_answer']}"
    print("  [PASS] test_ams_adapter_patched_fixes")


if __name__ == "__main__":
    test_strip_private_and_graders()
    test_all_five_arms_and_causal_ablation()
    test_lateral_v22_consensus_gating_and_escape()
    test_ams_adapter_patched_fixes()
    test_aggregator()
    print("ALL UPSCALE LOCAL UNIT TESTS PASSED (EXIT 0).")
