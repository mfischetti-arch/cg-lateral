"""Local mock unit tests verifying strict hard token reservation, decomposed timing, and all Trial 1–2 arms."""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lateral_arms import (
    ARM_REGISTRY,
    _dirichlet_mode_prob,
    run_adaptive_consistency,
    run_ams_adapter_hard,
    run_ams_adapter_wide,
    run_cg_direct_paired_gate,
    run_cg_lateral_paired_gate,
    run_maj8_hard,
    run_wave44_simple,
)
from vllm_client import BudgetExceededError, BudgetTracker, VLLMClient


class MockVLLMClient(VLLMClient):
    """Offline mock overriding _chat_once to simulate realistic token usage & latencies under concurrency."""

    def __init__(self, *, mode: str = "math", max_tokens: int = 4096, out_per_call: int = 2500):
        self.model = "mock-qwen"
        self.base_url = "http://mock/v1"
        self.tool_policy = "local_python"
        self.max_tokens = max_tokens
        self.temperature = 0.7
        self.effort = "medium"
        self.timeout_s = 30.0
        self.python_timeout_s = 5
        self.max_tool_turns = 2
        self.system_prompt = "You are a helpful solver."
        self._sem = threading.Semaphore(8)
        self._mode = mode
        self._out_per_call = out_per_call
        self._lock = threading.Lock()
        self.calls_seen = 0

    def _chat_once(self, messages, *, use_tools, max_tokens, temperature, seed=None, extra_body=None):
        time.sleep(0.01)
        with self._lock:
            self.calls_seen += 1
            idx = self.calls_seen
        prompt_text = " ".join(str(m.get("content", "")) for m in messages)
        in_tok = max(120, len(prompt_text) // 4)
        out_tok = min(max_tokens, self._out_per_call)

        if "Counterexample" in prompt_text or "Auditor" in prompt_text:
            content = '```json\n{"refuted_with_counterexample": false, "counterexample": "", "verdict": "PASS", "findings": "ok"}\n```'
        elif "Falsifier" in prompt_text or "Comparative Judge" in prompt_text:
            content = '```json\n{"broken_labels": [], "counterexamples": {}, "best_label": "Cand-A", "scores": {"Cand-A": {"S5": 8}, "Cand-B": {"S5": 7}}, "findings": "ok"}\n```'
        elif "counterfactuals" in prompt_text:
            content = '```json\n{"counterfactuals": [{"text": "cf1", "probability": 0.4, "responses": [{"text": "app1", "probability": 0.5}]}, {"text": "cf2", "probability": 0.3, "responses": [{"text": "app2", "probability": 0.5}]}, {"text": "cf3", "probability": 0.2, "responses": [{"text": "app3", "probability": 0.5}]}, {"text": "cf4", "probability": 0.1, "responses": [{"text": "app4", "probability": 0.5}]}]}\n```'
        elif "AMS Independent Verifier" in prompt_text:
            content = '```json\n{"definite": true, "verdict": "sound", "acknowledged_gap": false, "reason": "verified"}\n```'
        elif self._mode == "coding":
            content = "```python\ndef solve():\n    import sys\n    print(int(sys.stdin.read().strip()) * 2)\nif __name__ == '__main__':\n    solve()\n```"
        else:
            content = f"Reasoning step {idx}. Final answer: \\boxed{{42}}"

        usage = SimpleNamespace(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=out_tok // 2),
        )
        msg = SimpleNamespace(content=content, reasoning_content="", tool_calls=[])
        return SimpleNamespace(model=self.model, usage=usage, choices=[SimpleNamespace(message=msg)])


def test_strict_budget_zero_overshoot_concurrent():
    client = MockVLLMClient(mode="math", max_tokens=4096, out_per_call=3900)
    cap = 15_000
    budget = BudgetTracker(max_calls=12, max_tokens=cap, strict_budget=True)

    def _worker(i: int):
        try:
            client.call(f"Solve x + {i} = 10", f"role_{i}", budget=budget, effort="high", seed=i)
        except BudgetExceededError:
            pass

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_worker, i) for i in range(10)]
        for f in futs:
            f.result()

    snap = budget.snapshot()
    assert snap["tokens_used"] <= cap, f"OVERSHOOT! used={snap['tokens_used']} > cap={cap}"
    assert snap["tokens_reserved"] == 0, f"LEAKED RESERVATION: {snap['tokens_reserved']}"
    assert not snap["overshoot"], "overshoot flag set!"
    assert snap["llm_api_s"] > 0.0
    assert snap["api_requests_count"] >= 3
    print(f"[PASS] concurrent strict_budget: used={snap['tokens_used']}/{cap}, reqs={snap['api_requests_count']}, overshoot={snap['overshoot']}")


def test_dirichlet_stopping():
    p3 = _dirichlet_mode_prob([3])
    p4 = _dirichlet_mode_prob([4])
    p31 = _dirichlet_mode_prob([3, 1])
    assert p3 < 0.95, f"Expected p3 < 0.95, got {p3}"
    assert p4 >= 0.95, f"Expected p4 >= 0.95, got {p4}"
    assert p31 < 0.90, f"Expected p31 < 0.90, got {p31}"
    print(f"[PASS] dirichlet_stopping: p([3])={p3:.4f}, p([4])={p4:.4f}, p([3,1])={p31:.4f}")


def test_all_trial_arms_math_and_coding():
    math_prob = {"problem_id": "mock_m1", "statement": "Compute 6 * 7."}
    code_prob = {
        "problem_id": "mock_c1",
        "question_title": "Double",
        "question_content": "Read an integer and print 2*x.",
        "starter_code": "",
        "public_test_cases": [{"input": "5\n", "output": "10\n", "testtype": "stdin"}],
    }

    for domain, prob in (("math", math_prob), ("coding", code_prob)):
        for cap in (25_000, 80_000):
            client = MockVLLMClient(mode=domain, max_tokens=4096, out_per_call=2200)
            for arm_name in (
                "cg_direct_paired_gate",
                "cg_lateral_paired_gate",
                "cg_direct_hard",
                "cg_lateral_hard",
                "adaptive_consistency",
                "wave44_simple",
                "maj8_hard",
                "ams_adapter_hard",
                "ams_adapter_wide",
            ):
                fn = ARM_REGISTRY[arm_name]
                res = fn(client, prob, domain=domain, max_calls=12, max_tokens=cap, strict_budget=True)
                snap = res["budget_snapshot"]
                assert snap["tokens_used"] <= cap, f"{domain}/{arm_name} overshoot: {snap['tokens_used']} > {cap}"
                assert snap["tokens_reserved"] == 0, f"{domain}/{arm_name} leaked reserved: {snap['tokens_reserved']}"
                assert not snap["overshoot"], f"{domain}/{arm_name} overshoot flag True"
                if arm_name.endswith("_paired_gate"):
                    assert "paired_early_on" in res, f"{arm_name} missing paired_early_on"
                    peo = res["paired_early_on"]
                    assert peo["would_early_stop"] is True
                    assert peo["budget_snapshot"]["tokens_used"] <= snap["tokens_used"]
                if arm_name == "adaptive_consistency":
                    assert res["calls_used"] <= 8
                if arm_name == "wave44_simple":
                    assert res["calls_used"] <= 8
            print(f"[PASS] all 9 Trial 1-2 arms on domain={domain}, cap={cap} (0 overshoots)")


if __name__ == "__main__":
    test_strict_budget_zero_overshoot_concurrent()
    test_dirichlet_stopping()
    test_all_trial_arms_math_and_coding()
    print("ALL STRICT-BUDGET & TRIAL 1-2 UNIT TESTS PASSED (EXIT 0).")
