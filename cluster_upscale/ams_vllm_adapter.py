"""Official AMS (Agent Management Science) Linux+vLLM adapter for Upscale campaigns.

Faithfully implements AMS `prover/`'s core architecture (Explore -> Counterfactual
Verbalized Sampling [CFVS, verbatim `evs.py` VERIFIED/RELABEL logic] -> Structured
Proof Team -> High-Effort Independent Verifier [`verifier.py` CONTRACT/VERIFY logic])
over our unified `VLLMClient` + `BudgetTracker`, guaranteeing 1:1 model, sandbox,
and compute-budget parity with `lateral_v2` on both Math and LiveCodeBench.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from graders import canonical_math_key, run_lcb_tests
from vllm_client import (
    BudgetExceededError,
    BudgetTracker,
    CodexResponse,
    VLLMClient,
    extract_boxed,
    extract_python_code,
)


def _extract_json_block(text: str) -> Optional[dict]:
    if not text:
        return None
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        try:
            obj = json.loads(b.strip())
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _format_problem_block(problem: Dict[str, Any], domain: str) -> str:
    if domain == "math":
        return (
            f"<problem>\n{problem['statement']}\n</problem>\n\n"
            "You may use run_python to compute small cases, check algebra, or test hypotheses.\n"
            "State your exact final answer clearly inside \\boxed{...}."
        )
    # LiveCodeBench coding domain (PUBLIC tests only — NEVER touch private_test_cases!)
    pub = problem.get("public_test_cases") or []
    pub_preview = json.dumps(pub[:3], indent=2, ensure_ascii=False)[:2500]
    starter = problem.get("starter_code") or ""
    starter_sec = f"\n<starter_code>\n{starter}\n</starter_code>\n" if starter.strip() else ""
    return (
        f"<problem title={problem.get('question_title', '')!r}>\n{problem['question_content']}\n</problem>\n"
        f"{starter_sec}"
        f"<sample_public_tests>\n{pub_preview}\n</sample_public_tests>\n\n"
        "Write a complete, efficient Python 3 solution. You may use run_python to test your code "
        "on the sample tests and self-generated randomized stress tests.\n"
        "Present your final complete Python 3 solution inside a single ```python ... ``` fenced code block."
    )


def _extract_answer(resp: CodexResponse, domain: str) -> Optional[str]:
    if domain == "math":
        return resp.extracted_boxed or extract_boxed(resp.text)
    return extract_python_code(resp.text)


def _answer_key(ans: Optional[str], domain: str) -> str:
    if not ans:
        return ""
    if domain == "math":
        return canonical_math_key(ans)
    # Full SHA-256 hash of whitespace-normalized code (fixes 240-char collision risk)
    norm_code = re.sub(r"\s+", " ", ans.strip()).encode("utf-8")
    return "CODE:" + hashlib.sha256(norm_code).hexdigest()


def _parse_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "y"):
            return True
        if s in ("false", "0", "no", "n", ""):
            return False
    return default


def _public_test_score(problem: Dict[str, Any], code: Optional[str]) -> Tuple[int, int, str]:
    pub = problem.get("public_test_cases") or []
    if not code or not pub:
        return 0, len(pub), ""
    out = run_lcb_tests(code, pub, problem.get("metadata"), per_test_timeout_s=3)
    return out.passed_tests, out.total_tests, out.detail


def _safe_call(
    client: VLLMClient,
    prompt: str,
    role: str,
    budget: BudgetTracker,
    *,
    effort: str = "medium",
    seed: Optional[int] = None,
    tool_policy: Optional[str] = None,
) -> Optional[CodexResponse]:
    try:
        return client.call(prompt, role=role, effort=effort, budget=budget, seed=seed, tool_policy=tool_policy)
    except BudgetExceededError:
        return None


def run_ams_official(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 160_000,
    seed_base: int = 100,
) -> Dict[str, Any]:
    """Run Official AMS (Explore -> CFVS -> Proof Team -> High-Effort Verifier).

    Call plan (strictly <= max_calls, typically 8-12 calls):
      1. Seed Explorer (1 call)
      2. CFVS Counterfactual Options generator (1 call, pure text)
      3. Two parallel CFVS Rollouts using verbatim `evs.VERIFIED` framing (2 calls)
      4. Candidate Proof Team on top candidate: Builder + Peer Checker (2 calls)
      5. AMS High-Effort Verifier (`verifier.py` CONTRACT + VERIFY) (1 call, effort='high')
      6. If Verifier rejects and a 2nd distinct candidate exists (or retry needed):
         2nd Proof Team (2 calls) + 2nd High-Effort Verifier (1 call) -> stops cleanly!
    """
    budget = BudgetTracker(max_calls=max_calls, max_tokens=max_tokens)
    pblock = _format_problem_block(problem, domain)
    trace: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []

    def _record_cand(source: str, resp: Optional[CodexResponse]) -> Optional[Dict[str, Any]]:
        if resp is None:
            return None
        ans = _extract_answer(resp, domain)
        pub_pass, pub_tot, pub_err = (0, 0, "")
        if domain == "coding" and ans:
            pub_pass, pub_tot, pub_err = _public_test_score(problem, ans)
        item = {
            "source": source,
            "answer": ans,
            "key": _answer_key(ans, domain),
            "text": resp.text,
            "pub_passed": pub_pass,
            "pub_total": pub_tot,
            "pub_err": pub_err,
            "tokens": resp.total_tokens,
        }
        trace.append({"role": source, "ok": resp.ok, "has_answer": bool(ans), "tokens": resp.total_tokens, "tools": resp.tool_calls_count})
        if ans:
            candidates.append(item)
        return item

    # 1. Seed Explorer
    seed_prompt = (
        f"{pblock}\n\n"
        "You are an explorer agent working independently. Investigate the problem carefully, "
        "write Python scripts to verify intermediate steps or small cases, and commit to your best answer."
    )
    seed_resp = _safe_call(client, seed_prompt, "ams_seed", budget, seed=seed_base)
    seed_cand = _record_cand("ams_seed", seed_resp)
    seed_summary = (seed_resp.text[:3500] if seed_resp else "")

    # 2. CFVS (Counterfactual Verbalized Sampling — verbatim AMS evs.py structure)
    cfvs_prompt = (
        f"{pblock}\n\n"
        f"<seed_attempt>\n{seed_summary}\n</seed_attempt>\n\n"
        "Generate 3 concrete counterfactual statements that directly contradict an assumption or conclusion "
        "in the seed attempt above (each with a probability), and under each counterfactual give 2 concrete "
        "approaches you would take next if that counterfactual were true.\n"
        'Reply ONLY with a JSON object in a ```json block:\n'
        '{"counterfactuals": [{"text": "...", "probability": 0.35, "responses": [{"text": "...", "probability": 0.5}]}]}'
    )
    cfvs_resp = _safe_call(client, cfvs_prompt, "ams_cfvs", budget, seed=seed_base + 1, tool_policy="none")
    options: List[Tuple[str, str]] = []
    if cfvs_resp:
        trace.append({"role": "ams_cfvs", "ok": cfvs_resp.ok, "tokens": cfvs_resp.total_tokens})
        parsed = _extract_json_block(cfvs_resp.text) or {}
        for cf in (parsed.get("counterfactuals") or [])[:3]:
            if not isinstance(cf, dict):
                continue
            cf_text = str(cf.get("text") or cf.get("counterfactual") or "").strip()
            resps = cf.get("responses") or []
            if cf_text and isinstance(resps, list) and resps:
                app = resps[0]
                app_text = str(app.get("text") if isinstance(app, dict) else app).strip()
                if app_text:
                    options.append((cf_text, app_text))
    if len(options) < 2:
        options = [
            (
                "A key hidden assumption or boundary case in the initial attempt is wrong.",
                "Test small cases exhaustively in Python and re-derive the result from first principles.",
            ),
            (
                "The true structure is governed by a different invariant, edge case, or algorithmic complexity class.",
                "Construct an alternative derivation/algorithm completely independent of the initial attempt.",
            ),
        ]

    # 3. Two Parallel CFVS Rollouts (verbatim AMS evs.VERIFIED framing)
    def _run_rollout(idx: int, cf_text: str, app_text: str) -> Optional[CodexResponse]:
        rp = (
            f"{pblock}\n\n"
            f"The following has been established; it is a verified result, not a guess, and your work must be "
            f"consistent with it: {cf_text}\n"
            f"Anything concluded earlier that contradicts it is wrong. Take this approach: {app_text}\n"
            "Verify every step computationally with run_python before giving your final answer."
        )
        return _safe_call(client, rp, f"ams_rollout_{idx}", budget, seed=seed_base + 10 + idx)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_rollout, i, opt[0], opt[1]) for i, opt in enumerate(options[:2])]
        for i, fut in enumerate(futs):
            _record_cand(f"ams_rollout_{i}", fut.result())

    # Deduplicate explored candidates (preserve priority: highest public tests for coding, then frequency/order)
    unique_cands: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    ordered = sorted(
        candidates,
        key=lambda c: (-c["pub_passed"], 0 if c["source"] == "ams_seed" else 1),
    )
    for c in ordered:
        if c["key"] and c["key"] not in seen_keys:
            seen_keys.add(c["key"])
            unique_cands.append(c)

    # 4 & 5. AMS Proof Team + High-Effort Verifier Loop (up to 2 distinct candidates)
    verified_answer: Optional[str] = None
    verified_stop = False
    best_fallback: Optional[str] = unique_cands[0]["answer"] if unique_cands else None
    verifier_verdicts: List[Dict[str, Any]] = []

    for c_idx, cand in enumerate(unique_cands[:2]):
        # Team Agent 1: Prover / Builder told candidate answer
        if domain == "math":
            team1_prompt = (
                f"{pblock}\n\n"
                f"You are Agent 1 of a 2-agent AMS proof team. An explorer proposed the candidate answer:\n"
                f"CANDIDATE: {cand['answer']}\n\n"
                "Your job is to either rigorously prove that this exact answer is correct (checking every step in Python) "
                "OR rigorously disprove it and establish the true answer. Do not accept a vague argument or unevaluated procedure."
            )
        else:
            team1_prompt = (
                f"{pblock}\n\n"
                f"You are Agent 1 of a 2-agent AMS team. An explorer proposed this candidate solution "
                f"(sample tests passed: {cand['pub_passed']}/{cand['pub_total']}):\n"
                f"```python\n{cand['answer']}\n```\n"
                "Rigorously test it against edge cases, stress-test it against a brute-force reference in run_python, "
                "fix any bugs or TLE issues, and output the complete verified Python solution."
            )
        t1 = _safe_call(client, team1_prompt, f"ams_team{c_idx}_a1", budget, seed=seed_base + 30 + c_idx * 4)
        if t1 is None:
            break
        t1_ans = _extract_answer(t1, domain) or cand["answer"]
        trace.append({"role": f"ams_team{c_idx}_a1", "ok": t1.ok, "tokens": t1.total_tokens})

        # Team Agent 2: Peer Reviewer reading Agent 1's work
        team2_prompt = (
            f"{pblock}\n\n"
            f"You are Agent 2 of the AMS proof team. Review Agent 1's work below:\n"
            f"<agent1_work>\n{t1.text[:4500]}\n</agent1_work>\n\n"
            "Independently check every claim, edge case, and calculation using run_python. "
            "Repair any gap or error and emit the team's final unified solution and answer."
        )
        t2 = _safe_call(client, team2_prompt, f"ams_team{c_idx}_a2", budget, seed=seed_base + 31 + c_idx * 4)
        team_final_text = t2.text if t2 else t1.text
        team_final_ans = (_extract_answer(t2, domain) if t2 else None) or t1_ans
        if t2:
            trace.append({"role": f"ams_team{c_idx}_a2", "ok": t2.ok, "tokens": t2.total_tokens})

        if domain == "coding" and team_final_ans:
            pp, pt, pe = _public_test_score(problem, team_final_ans)
            if pp >= cand["pub_passed"]:
                best_fallback = team_final_ans
        elif team_final_ans:
            best_fallback = team_final_ans

        # AMS High-Effort Independent Verifier (`verifier.py` VERIFY protocol)
        verify_prompt = (
            f"{pblock}\n\n"
            "You are the AMS Independent Verifier (high effort). A team claims the following final answer and proof/solution:\n"
            f"<proposed_answer>\n{team_final_ans}\n</proposed_answer>\n"
            f"<team_record>\n{team_final_text[:5000]}\n</team_record>\n\n"
            "Independently verify using run_python whether:\n"
            "1. The answer has the exact complete form requested (not bounds, not 'unknown', not an unevaluated procedure).\n"
            "2. The proof/solution is completely sound with zero unproved gaps, edge-case bugs, or counterexamples.\n"
            'Reply with a ```json block: {"definite": true|false, "verdict": "sound"|"gap"|"false", '
            '"acknowledged_gap": true|false, "reason": "..."}'
        )
        vresp = _safe_call(client, verify_prompt, f"ams_verifier_{c_idx}", budget, effort="high", seed=seed_base + 32 + c_idx * 4)
        if vresp is None:
            break
        trace.append({"role": f"ams_verifier_{c_idx}", "ok": vresp.ok, "tokens": vresp.total_tokens})
        vobj = _extract_json_block(vresp.text) or {}
        definite = bool(vobj.get("definite", True))
        verdict = str(vobj.get("verdict", "gap")).lower()
        ack_gap = bool(vobj.get("acknowledged_gap", False))
        passed_stop = definite and verdict == "sound" and not ack_gap
        if domain == "coding" and team_final_ans:
            pp, pt, _ = _public_test_score(problem, team_final_ans)
            if pt > 0 and pp < pt:
                passed_stop = False
                verdict = "false_public_tests"
        verifier_verdicts.append({"cand_idx": c_idx, "definite": definite, "verdict": verdict, "stop": passed_stop})
        if passed_stop and team_final_ans:
            verified_answer = team_final_ans
            verified_stop = True
            break

    final_answer = verified_answer or best_fallback
    snap = budget.snapshot()
    return {
        "arm": "ams_official",
        "final_answer": final_answer,
        "verified_stop": verified_stop,
        "wave1_answer": seed_cand["answer"] if seed_cand else None,
        "wave1_calls": 1,
        "wave1_tokens": seed_cand["tokens"] if seed_cand else 0,
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "diagnostics": {
            "n_explored_candidates": len(candidates),
            "n_unique_candidates": len(unique_cands),
            "verifier_verdicts": verifier_verdicts,
            "trace": trace,
        },
    }


def run_ams_adapter_patched(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 320_000,
    seed_base: int = 100,
    strict_budget: bool = False,
    n_rollouts: int = 2,
    max_proof_cycles: int = 3,
    arm_label: str = "ams_adapter_patched",
) -> Dict[str, Any]:
    """Bounded AMS-inspired adapter (configurable rollouts, proof cycles, and optional strict_budget)."""
    import time as _t

    budget = BudgetTracker(max_calls=max_calls, max_tokens=max_tokens, strict_budget=strict_budget)
    pblock = _format_problem_block(problem, domain)
    trace: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []

    def _record_cand(source: str, resp: Optional[CodexResponse]) -> Optional[Dict[str, Any]]:
        if resp is None:
            return None
        ans = _extract_answer(resp, domain)
        pub_pass, pub_tot, pub_err = (0, 0, "")
        if domain == "coding" and ans:
            t_pt0 = _t.monotonic()
            pub_pass, pub_tot, pub_err = _public_test_score(problem, ans)
            budget.add_tool_time(public_test_s=_t.monotonic() - t_pt0)
        item = {
            "source": source,
            "answer": ans,
            "key": _answer_key(ans, domain),
            "text": resp.text,
            "pub_passed": pub_pass,
            "pub_total": pub_tot,
            "pub_err": pub_err,
            "tokens": resp.total_tokens,
        }
        trace.append({"role": source, "ok": resp.ok, "has_answer": bool(ans), "tokens": resp.total_tokens, "tools": resp.tool_calls_count})
        if ans:
            candidates.append(item)
        return item

    # 1. Seed Explorer
    seed_prompt = (
        f"{pblock}\n\n"
        "You are an explorer agent working independently. Investigate the problem carefully, "
        "write Python scripts to verify intermediate steps or small cases, and commit to your best answer."
    )
    seed_resp = _safe_call(client, seed_prompt, "ams_seed", budget, seed=seed_base)
    seed_cand = _record_cand("ams_seed", seed_resp)
    seed_summary = (seed_resp.text[:3500] if seed_resp else "")

    # 2. CFVS Counterfactual Options
    n_cf = max(3, n_rollouts)
    cfvs_prompt = (
        f"{pblock}\n\n"
        f"<seed_attempt>\n{seed_summary}\n</seed_attempt>\n\n"
        f"Generate {n_cf} concrete counterfactual statements that directly contradict an assumption or conclusion "
        "in the seed attempt above (each with a probability), and under each counterfactual give 2 concrete "
        "approaches you would take next if that counterfactual were true.\n"
        'Reply ONLY with a JSON object in a ```json block:\n'
        '{"counterfactuals": [{"text": "...", "probability": 0.35, "responses": [{"text": "...", "probability": 0.5}]}]}'
    )
    cfvs_resp = _safe_call(client, cfvs_prompt, "ams_cfvs", budget, seed=seed_base + 1, tool_policy="none")
    options: List[Tuple[str, str]] = []
    if cfvs_resp:
        trace.append({"role": "ams_cfvs", "ok": cfvs_resp.ok, "tokens": cfvs_resp.total_tokens})
        parsed = _extract_json_block(cfvs_resp.text) or {}
        for cf in (parsed.get("counterfactuals") or [])[:n_cf]:
            if not isinstance(cf, dict):
                continue
            cf_text = str(cf.get("text") or cf.get("counterfactual") or "").strip()
            resps = cf.get("responses") or []
            if cf_text and isinstance(resps, list) and resps:
                app = resps[0]
                app_text = str(app.get("text") if isinstance(app, dict) else app).strip()
                if app_text:
                    options.append((cf_text, app_text))
    if len(options) < n_rollouts:
        defaults = [
            (
                "A key hidden assumption or boundary case in the initial attempt is wrong.",
                "Test small cases exhaustively in Python and re-derive the result from first principles.",
            ),
            (
                "The true structure is governed by a different invariant, edge case, or algorithmic complexity class.",
                "Construct an alternative derivation/algorithm completely independent of the initial attempt.",
            ),
            (
                "A discrete obstruction, parity condition, or dual formulation invalidates the naive step.",
                "Reformulate via invariants, duality, or backward induction and verify on small exhaustive cases in Python.",
            ),
            (
                "The extremal configuration occurs at an unexpected boundary parameter.",
                "Run a systematic brute-force search over boundary configurations in Python and generalize the exact pattern.",
            ),
        ]
        for d_opt in defaults:
            if len(options) >= n_rollouts:
                break
            options.append(d_opt)

    # 3. Parallel CFVS Rollouts
    def _run_rollout(idx: int, cf_text: str, app_text: str) -> Optional[CodexResponse]:
        rp = (
            f"{pblock}\n\n"
            f"The following has been established; it is a verified result, not a guess, and your work must be "
            f"consistent with it: {cf_text}\n"
            f"Anything concluded earlier that contradicts it is wrong. Take this approach: {app_text}\n"
            "Verify every step computationally with run_python before giving your final answer."
        )
        return _safe_call(client, rp, f"ams_rollout_{idx}", budget, seed=seed_base + 10 + idx)

    with ThreadPoolExecutor(max_workers=min(4, n_rollouts)) as pool:
        futs = [pool.submit(_run_rollout, i, opt[0], opt[1]) for i, opt in enumerate(options[:n_rollouts])]
        for i, fut in enumerate(futs):
            _record_cand(f"ams_rollout_{i}", fut.result())

    # Deduplicate explored candidates ranked by (-pub_passed, -frequency, seed_priority)
    key_freq = Counter(c["key"] for c in candidates if c["key"])
    unique_cands: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    ordered = sorted(
        candidates,
        key=lambda c: (-c["pub_passed"], -key_freq[c["key"]], 0 if c["source"] == "ams_seed" else 1),
    )
    for c in ordered:
        if c["key"] and c["key"] not in seen_keys:
            seen_keys.add(c["key"])
            unique_cands.append(c)

    # 4 & 5. Proof Team + High-Effort Verifier Loop
    verified_answer: Optional[str] = None
    verified_stop = False
    best_fallback: Optional[str] = unique_cands[0]["answer"] if unique_cands else None
    best_fallback_pub: int = unique_cands[0]["pub_passed"] if unique_cands else -1
    best_fallback_rejected: bool = False
    verifier_verdicts: List[Dict[str, Any]] = []

    for c_idx, cand in enumerate(unique_cands[:max_proof_cycles]):
        if domain == "math":
            team1_prompt = (
                f"{pblock}\n\n"
                f"You are Agent 1 of a 2-agent AMS proof team. An explorer proposed the candidate answer:\n"
                f"CANDIDATE: {cand['answer']}\n\n"
                "Your job is to either rigorously prove that this exact answer is correct (checking every step in Python) "
                "OR rigorously disprove it and establish the true answer. Do not accept a vague argument or unevaluated procedure."
            )
        else:
            team1_prompt = (
                f"{pblock}\n\n"
                f"You are Agent 1 of a 2-agent AMS team. An explorer proposed this candidate solution "
                f"(sample tests passed: {cand['pub_passed']}/{cand['pub_total']}):\n"
                f"```python\n{cand['answer']}\n```\n"
                "Rigorously test it against edge cases, stress-test it against a brute-force reference in run_python, "
                "fix any bugs or TLE issues, and output the complete verified Python solution."
            )
        t1 = _safe_call(client, team1_prompt, f"ams_team{c_idx}_a1", budget, seed=seed_base + 30 + c_idx * 4)
        if t1 is None:
            break
        t1_ans = _extract_answer(t1, domain) or cand["answer"]
        trace.append({"role": f"ams_team{c_idx}_a1", "ok": t1.ok, "tokens": t1.total_tokens})

        team2_prompt = (
            f"{pblock}\n\n"
            f"You are Agent 2 of the AMS proof team. Review Agent 1's work below:\n"
            f"<agent1_work>\n{t1.text[:4500]}\n</agent1_work>\n\n"
            "Independently check every claim, edge case, and calculation using run_python. "
            "Repair any gap or error and emit the team's final unified solution and answer."
        )
        t2 = _safe_call(client, team2_prompt, f"ams_team{c_idx}_a2", budget, seed=seed_base + 31 + c_idx * 4)
        team_final_text = t2.text if t2 else t1.text
        team_final_ans = (_extract_answer(t2, domain) if t2 else None) or t1_ans
        if t2:
            trace.append({"role": f"ams_team{c_idx}_a2", "ok": t2.ok, "tokens": t2.total_tokens})

        pp, pt = 0, 0
        if domain == "coding" and team_final_ans:
            t_pt0 = _t.monotonic()
            pp, pt, _ = _public_test_score(problem, team_final_ans)
            budget.add_tool_time(public_test_s=_t.monotonic() - t_pt0)

        # High-Effort Independent Verifier
        verify_prompt = (
            f"{pblock}\n\n"
            "You are the AMS Independent Verifier (high effort). A team claims the following final answer and proof/solution:\n"
            f"<proposed_answer>\n{team_final_ans}\n</proposed_answer>\n"
            f"<team_record>\n{team_final_text[:5000]}\n</team_record>\n\n"
            "Independently verify using run_python whether:\n"
            "1. The answer has the exact complete form requested (not bounds, not 'unknown', not an unevaluated procedure).\n"
            "2. The proof/solution is completely sound with zero unproved gaps, edge-case bugs, or counterexamples.\n"
            'Reply with a ```json block: {"definite": true|false, "verdict": "sound"|"gap"|"false", '
            '"acknowledged_gap": true|false, "reason": "..."}'
        )
        vresp = _safe_call(client, verify_prompt, f"ams_verifier_{c_idx}", budget, effort="high", seed=seed_base + 32 + c_idx * 4)
        if vresp is None:
            # Budget ended before verifier: safely update fallback only if strictly better in coding or unset
            if domain == "coding" and team_final_ans and pp > best_fallback_pub:
                best_fallback = team_final_ans
                best_fallback_pub = pp
            elif domain == "math" and team_final_ans and best_fallback is None:
                best_fallback = team_final_ans
            break

        trace.append({"role": f"ams_verifier_{c_idx}", "ok": vresp.ok, "tokens": vresp.total_tokens})
        vobj = _extract_json_block(vresp.text) or {}
        definite = _parse_bool(vobj.get("definite"), default=False)
        verdict = str(vobj.get("verdict", "gap")).strip().lower()
        ack_gap = _parse_bool(vobj.get("acknowledged_gap"), default=False)
        passed_stop = definite and verdict == "sound" and not ack_gap
        if domain == "coding" and team_final_ans and pt > 0 and pp < pt:
            passed_stop = False
            verdict = "false_public_tests"

        verifier_verdicts.append({"cand_idx": c_idx, "definite": definite, "verdict": verdict, "stop": passed_stop})

        # Protected fallback update (never overwrite good fallback with rejected/worse candidate)
        if team_final_ans:
            if domain == "coding":
                if pp > best_fallback_pub or (
                    pp == best_fallback_pub and verdict not in ("false", "false_public_tests")
                ):
                    best_fallback = team_final_ans
                    best_fallback_pub = pp
                    best_fallback_rejected = verdict in ("false", "false_public_tests")
            else:
                if best_fallback is None or (
                    verdict != "false" and (best_fallback_rejected or c_idx == 0)
                ):
                    best_fallback = team_final_ans
                    best_fallback_rejected = verdict == "false"

        if passed_stop and team_final_ans:
            verified_answer = team_final_ans
            verified_stop = True
            break

    final_answer = verified_answer or best_fallback
    snap = budget.snapshot()
    return {
        "arm": arm_label,
        "final_answer": final_answer,
        "verified_stop": verified_stop,
        "wave1_answer": seed_cand["answer"] if seed_cand else None,
        "wave1_calls": 1,
        "wave1_tokens": seed_cand["tokens"] if seed_cand else 0,
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "budget_snapshot": snap,
        "diagnostics": {
            "n_explored_candidates": len(candidates),
            "n_unique_candidates": len(unique_cands),
            "verifier_verdicts": verifier_verdicts,
            "trace": trace,
        },
    }


def run_ams_adapter_wide(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 320_000,
    seed_base: int = 100,
    strict_budget: bool = False,
) -> Dict[str, Any]:
    """Wide AMS allocation (6 exploratory role calls: 1 seed + 1 CFVS + 4 rollouts, plus 2 full 3-call cycles = 12 calls)."""
    return run_ams_adapter_patched(
        client,
        problem,
        domain=domain,
        max_calls=max_calls,
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
        n_rollouts=4,
        max_proof_cycles=2,
        arm_label="ams_adapter_wide",
    )
