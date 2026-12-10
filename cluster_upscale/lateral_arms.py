"""Five strictly budget-matched experimental arms for Upscale Blackwell HPC.

All 5 arms execute on the exact same local vLLM server, weights, Python sandbox,
and pre-call BudgetTracker:
  1. naive_pass1            : 1 independent call.
  2. naive_maj_k            : K=8 independent calls + majority vote (math) / public-test rank (coding).
  3. ams_official           : Official AMS CFVS + Proof Team + High-Effort Verifier (max_calls=12).
  4. lateral_v2             : Full provocative `lateral` v2 (Wave 1 Direct + Blind PO + Mimic ->
                              Falsifier -> Blind Comparative Judge (S5..S1) -> Fresh Auditor +
                              Wave 2 Black-Hole Escape: Taboo Prompting + Blind Seed Incubation +
                              Anti-Prover Counter-Model -> Falsifier -> Blind Judge -> Fresh Auditor).
  5. lateral_no_po_no_taboo : CAUSAL ABLATION — 100% identical skeleton, call/token caps, Falsifier,
                              Blind Judge, Fresh Auditor, and Wave-2 escalation trigger, WITHOUT
                              PO provocation, Taboo stripping, Blind Seed Incubation, or Anti-Prover.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from ams_vllm_adapter import (
    _answer_key,
    _extract_answer,
    _extract_json_block,
    _format_problem_block,
    _public_test_score,
    _safe_call,
    run_ams_adapter_patched,
    run_ams_adapter_wide,
    run_ams_official,
)
from vllm_client import BudgetTracker, CodexResponse, VLLMClient


PO_CUES = (
    "hinge",
    "sieve",
    "shadow",
    "prism",
    "pendulum",
    "ledger",
    "loom",
    "compass",
    "ballast",
    "echo",
    "keystone",
    "crucible",
)

PARADIGM_LENSES_MATH = (
    "Hunt for conserved invariants, monovariants, parity/modular obstructions, or extremal barriers.",
    "Encode the structure in a generating function, recurrence, or dual/adjoint formulation.",
    "Compute exact values for tiny parameters in Python and reverse-engineer the exact inductive mechanism.",
    "Reinterpret counts or bounds probabilistically via expectations, couplings, or symmetry group actions.",
)

PARADIGM_LENSES_CODING = (
    "Invert the problem: instead of simulating forward, solve backward from the target state or dual graph.",
    "Replace naive state transitions with a monotone data structure (monotonic stack/deque, convex hull trick, Fenwick/segment tree, or binary search on the answer).",
    "Look for a conserved invariant, parity/SCC/bipartite reduction, or greedy exchange argument that collapses DP states.",
    "Write a tiny exact brute-force oracle in Python for small N first to discover the true pattern and catch hidden edge cases.",
)


def _deterministic_pick(problem_id: str, items: Tuple[str, ...], offset: int = 0) -> str:
    h = int(hashlib.sha256(f"{problem_id}:{offset}".encode("utf-8")).hexdigest()[:8], 16)
    return items[h % len(items)]


def _extract_dominant_terms(texts: List[str], top_k: int = 8) -> List[str]:
    """Extract high-frequency domain-specific technical terms from Wave 1 for Taboo stripping."""
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "have", "then", "thus", "hence",
        "therefore", "since", "where", "when", "which", "will", "must", "each", "both", "such",
        "only", "into", "over", "under", "using", "given", "find", "show", "prove", "answer",
        "problem", "solution", "python", "return", "print", "range", "import", "true", "false",
        "boxed", "check", "case", "cases", "value", "values", "number", "numbers", "step", "steps",
    }
    counts: Counter = Counter()
    for t in texts:
        for w in re.findall(r"[a-zA-Z]{5,}", t.lower()):
            if w not in stop:
                counts[w] += 1
    return [w for w, _ in counts.most_common(top_k)]


# ---------------------------------------------------------------------------
# Arm 1: naive_pass1
# ---------------------------------------------------------------------------

def run_naive_pass1(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_tokens: int = 40_000,
    seed_base: int = 10,
) -> Dict[str, Any]:
    budget = BudgetTracker(max_calls=1, max_tokens=max_tokens)
    pblock = _format_problem_block(problem, domain)
    prompt = f"{pblock}\n\nSolve this problem carefully and give your final answer."
    resp = _safe_call(client, prompt, "naive_pass1", budget, seed=seed_base)
    ans = _extract_answer(resp, domain) if resp else None
    snap = budget.snapshot()
    return {
        "arm": "naive_pass1",
        "final_answer": ans,
        "verified_stop": bool(ans),
        "wave1_answer": ans,
        "wave1_calls": snap["calls_used"],
        "wave1_tokens": snap["tokens_used"],
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "diagnostics": {"tool_calls": resp.tool_calls_count if resp else 0},
    }


# ---------------------------------------------------------------------------
# Arm 2: naive_maj_k (Matched-compute independent sampling)
# ---------------------------------------------------------------------------

def run_naive_maj_k(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    k: int = 8,
    max_tokens: int = 160_000,
    seed_base: int = 20,
    strict_budget: bool = False,
    arm_label: str = "naive_maj_k",
) -> Dict[str, Any]:
    budget = BudgetTracker(max_calls=k, max_tokens=max_tokens, strict_budget=strict_budget)
    pblock = _format_problem_block(problem, domain)
    prompt = f"{pblock}\n\nSolve this problem independently and carefully, verifying your work with run_python."

    samples: List[Dict[str, Any]] = []

    def _one(i: int) -> Optional[CodexResponse]:
        return _safe_call(client, prompt, f"naive_k_{i}", budget, seed=seed_base + i)

    with ThreadPoolExecutor(max_workers=min(4, k)) as pool:
        futs = [pool.submit(_one, i) for i in range(k)]
        for i, fut in enumerate(futs):
            r = fut.result()
            if r is None:
                continue
            ans = _extract_answer(r, domain)
            pp, pt = 0, 0
            if domain == "coding" and ans:
                t_pt0 = time.monotonic()
                pp, pt, _ = _public_test_score(problem, ans)
                budget.add_tool_time(public_test_s=time.monotonic() - t_pt0)
            samples.append(
                {
                    "idx": i,
                    "answer": ans,
                    "key": _answer_key(ans, domain),
                    "pub_passed": pp,
                    "pub_total": pt,
                    "tokens": r.total_tokens,
                }
            )

    valid = [s for s in samples if s["answer"]]
    chosen: Optional[str] = None
    vote_detail: Dict[str, Any] = {}
    if valid:
        if domain == "math":
            key_counts = Counter(s["key"] for s in valid)
            top_key, top_cnt = key_counts.most_common(1)[0]
            chosen = next(s["answer"] for s in valid if s["key"] == top_key)
            vote_detail = {"top_votes": top_cnt, "n_valid": len(valid), "n_distinct": len(key_counts)}
        else:
            valid.sort(key=lambda s: (-s["pub_passed"], s["idx"]))
            chosen = valid[0]["answer"]
            vote_detail = {
                "best_pub_passed": valid[0]["pub_passed"],
                "pub_total": valid[0]["pub_total"],
                "n_valid": len(valid),
            }

    snap = budget.snapshot()
    return {
        "arm": arm_label,
        "final_answer": chosen,
        "verified_stop": bool(chosen),
        "wave1_answer": valid[0]["answer"] if valid else None,
        "wave1_calls": 1,
        "wave1_tokens": valid[0]["tokens"] if valid else 0,
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "budget_snapshot": snap,
        "diagnostics": vote_detail,
    }


# ---------------------------------------------------------------------------
# Shared core for Arm 4 (`lateral_v2`) and Arm 5 (`lateral_no_po_no_taboo`)
# ---------------------------------------------------------------------------

def _run_lateral_skeleton(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    enable_provocation: bool = True,
    max_calls: int = 12,
    max_tokens: int = 160_000,
    seed_base: int = 200,
) -> Dict[str, Any]:
    """Unified engine for `lateral_v2` (enable_provocation=True) and its exact
    causal ablation `lateral_no_po_no_taboo` (enable_provocation=False)."""
    arm_name = "lateral_v2" if enable_provocation else "lateral_no_po_no_taboo"
    pid = str(problem["problem_id"])
    budget = BudgetTracker(max_calls=max_calls, max_tokens=max_tokens)
    pblock = _format_problem_block(problem, domain)

    diag: Dict[str, Any] = {
        "enable_provocation": enable_provocation,
        "early_stop": False,
        "wave2_triggered": False,
        "falsifier_flagged_w1": False,
        "falsifier_flagged_w2": False,
        "auditor_w1_pass": False,
        "auditor_w2_pass": False,
        "w1_judge_top_score": 0.0,
        "w2_judge_top_score": 0.0,
        "trace": [],
    }

    def _run_wave_candidates(prompts: List[Tuple[str, str]], offset: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []

        def _one(idx: int, role: str, prm: str) -> Tuple[str, Optional[CodexResponse]]:
            return role, _safe_call(client, prm, role, budget, seed=seed_base + offset + idx)

        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futs = [pool.submit(_one, i, role, prm) for i, (role, prm) in enumerate(prompts)]
            for fut in futs:
                role, r = fut.result()
                if r is None:
                    continue
                ans = _extract_answer(r, domain)
                pp, pt, pe = _public_test_score(problem, ans) if (domain == "coding" and ans) else (0, 0, "")
                diag["trace"].append({"role": role, "ok": r.ok, "has_ans": bool(ans), "tokens": r.total_tokens, "tools": r.tool_calls_count})
                out.append(
                    {
                        "role": role,
                        "answer": ans,
                        "key": _answer_key(ans, domain),
                        "text": r.text,
                        "pub_passed": pp,
                        "pub_total": pt,
                        "pub_err": pe,
                    }
                )
        return out

    def _verify_wave(cands: List[Dict[str, Any]], wave_tag: str, offset: int) -> Tuple[Optional[Dict[str, Any]], bool, float, bool]:
        valid = [c for c in cands if c["answer"]]
        if not valid:
            return None, False, 0.0, False

        # 1. Adversarial Falsifier (attempts to break candidates via Python edge cases / counterexamples)
        cand_blocks = []
        for idx, c in enumerate(valid):
            extra = f" [sample tests: {c['pub_passed']}/{c['pub_total']} {c['pub_err']}]" if domain == "coding" else ""
            cand_blocks.append(f"--- Proposal {idx + 1} ---\nAnswer: {c['answer']}{extra}\nSummary:\n{c['text'][:2200]}")
        falsifier_prompt = (
            f"{pblock}\n\n"
            "You are an Adversarial Falsifier. Your ONLY goal is to DISPROVE or BREAK the candidate "
            "proposals below by finding counterexamples, boundary failures, hidden assumptions, or "
            "computational contradictions using run_python.\n\n"
            + "\n\n".join(cand_blocks)
            + '\n\nReply with a ```json block:\n'
            '{"broken_indices": [1-based ints], "survivors": [1-based ints], "findings": "concise falsification report"}'
        )
        f_resp = _safe_call(client, falsifier_prompt, f"{wave_tag}_falsifier", budget, seed=seed_base + offset)
        f_report = ""
        falsifier_flagged = False
        broken_idx_set = set()
        if f_resp:
            diag["trace"].append({"role": f"{wave_tag}_falsifier", "ok": f_resp.ok, "tokens": f_resp.total_tokens})
            fobj = _extract_json_block(f_resp.text) or {}
            broken = fobj.get("broken_indices") or []
            for bi in broken:
                try:
                    broken_idx_set.add(int(bi) - 1)
                except Exception:
                    pass
            falsifier_flagged = len(broken_idx_set) > 0
            f_report = f_resp.text[:2500]

        # Prefer unbroken survivors whenever any exist
        unbroken = [c for i, c in enumerate(valid) if i not in broken_idx_set]
        pool_for_judge = unbroken if unbroken else valid

        # 2. Blind Comparative Graded Judge (anonymized, shuffled labels Cand-A..C, S5..S1)
        rng = random.Random(f"{pid}:{wave_tag}:{arm_name}")
        perm = list(range(len(pool_for_judge)))
        rng.shuffle(perm)
        labels = [f"Cand-{chr(65 + i)}" for i in range(len(perm))]
        label_to_cand = {labels[i]: pool_for_judge[perm[i]] for i in range(len(perm))}

        anon_blocks = []
        for lbl in labels:
            c = label_to_cand[lbl]
            extra = f" (public sample tests passed: {c['pub_passed']}/{c['pub_total']})" if domain == "coding" else ""
            anon_blocks.append(f"=== {lbl} ===\nProposed Answer: {c['answer']}{extra}\nArgument:\n{c['text'][:2400]}")

        judge_prompt = (
            f"{pblock}\n\n"
            "You are a Blind Comparative Judge. Candidate labels are randomized and anonymized.\n"
            "Score each candidate on a [0, 10] scale for S5 (soundness & freedom from counterexamples) "
            "and S4 (completeness, edge-case coverage, and computational verification). Pick the single "
            "strongest candidate label.\n\n"
            + "\n\n".join(anon_blocks)
            + f"\n\n<adversarial_falsifier_report>\n{f_report}\n</adversarial_falsifier_report>\n\n"
            'Reply ONLY with a ```json block:\n'
            '{"best_label": "Cand-A", "scores": {"Cand-A": {"S5": 8, "S4": 8}}, "rationale": "..."}'
        )
        j_resp = _safe_call(client, judge_prompt, f"{wave_tag}_blind_judge", budget, seed=seed_base + offset + 1, tool_policy="none")
        best_cand = pool_for_judge[0]
        top_score = 5.0
        if domain == "coding":
            best_cand = sorted(pool_for_judge, key=lambda c: -c["pub_passed"])[0]
        if j_resp:
            diag["trace"].append({"role": f"{wave_tag}_blind_judge", "ok": j_resp.ok, "tokens": j_resp.total_tokens})
            jobj = _extract_json_block(j_resp.text) or {}
            bl = str(jobj.get("best_label", "")).strip()
            if bl in label_to_cand:
                picked = label_to_cand[bl]
                # Never let judge pick a coding candidate that fails public tests over one that passes more
                if domain != "coding" or picked["pub_passed"] >= best_cand["pub_passed"]:
                    best_cand = picked
                sc = (jobj.get("scores") or {}).get(bl) or {}
                try:
                    top_score = float(sc.get("S5", 5.0))
                except Exception:
                    top_score = 5.0

        # 3. Fresh-Context Independent Auditor (STRICT ZERO PRIOR TRAJECTORY, effort='high')
        auditor_prompt = (
            f"{pblock}\n\n"
            "You are a Fresh-Context Independent Referee auditing a SINGLE candidate solution from scratch. "
            "You have NO prior conversation history. Independently check every claim and edge case with run_python.\n\n"
            f"<candidate_answer>\n{best_cand['answer']}\n</candidate_answer>\n\n"
            f"<candidate_proof_or_code>\n{best_cand['text'][:4500]}\n</candidate_proof_or_code>\n\n"
            "Decide strictly whether this answer is COMPLETE (not a hedge/procedure) and 100% SOUND.\n"
            'Reply with a ```json block: {"verdict": "PASS"|"FAIL", "confidence": 0.0-1.0, "fatal_flaw": "..."}'
        )
        a_resp = _safe_call(client, auditor_prompt, f"{wave_tag}_fresh_auditor", budget, effort="high", seed=seed_base + offset + 2)
        auditor_pass = False
        if a_resp:
            diag["trace"].append({"role": f"{wave_tag}_fresh_auditor", "ok": a_resp.ok, "tokens": a_resp.total_tokens})
            aobj = _extract_json_block(a_resp.text) or {}
            auditor_pass = str(aobj.get("verdict", "FAIL")).upper() == "PASS"
        if domain == "coding" and best_cand["pub_total"] > 0 and best_cand["pub_passed"] < best_cand["pub_total"]:
            auditor_pass = False

        return best_cand, auditor_pass, top_score, falsifier_flagged

    # ---- WAVE 1 (3 parallel candidates) ----
    if enable_provocation:
        cue = _deterministic_pick(pid, PO_CUES, offset=1)
        lens = _deterministic_pick(pid, PARADIGM_LENSES_MATH if domain == "math" else PARADIGM_LENSES_CODING, offset=2)
        w1_prompts = [
            (
                "w1_direct",
                f"{pblock}\n\nSolve this problem directly with full rigor. Verify intermediate steps with run_python.",
            ),
            (
                "w1_blind_po",
                f"{pblock}\n\n"
                f"LATERAL PROVOCATION (PO): Deliberately suspend the standard textbook framing. "
                f"Use the structural metaphor '{cue}' and apply this orthogonal paradigm lens:\n{lens}\n"
                "Explore a non-obvious reformulation, test it via run_python, and deduce the exact answer.",
            ),
            (
                "w1_mimic_prefilter",
                f"{pblock}\n\n"
                "COMPUTATIONAL MIMIC & SMALL-N PRE-FILTER: Before theorizing, write a clean Python script "
                "using run_python to exhaustively solve small/reduced instances, enumerate boundary cases, "
                "detect hidden invariants or traps, and then prove/generalize to the full problem.",
            ),
        ]
    else:
        # CAUSAL ABLATION: 3 standard independent Direct solvers (ZERO PO, ZERO lens, ZERO Mimic framing)
        w1_prompts = [
            ("w1_direct_1", f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."),
            ("w1_direct_2", f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."),
            ("w1_direct_3", f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."),
        ]

    w1_cands = _run_wave_candidates(w1_prompts, offset=0)
    w1_best, w1_pass, w1_score, w1_flag = _verify_wave(w1_cands, "w1", offset=10)
    diag["falsifier_flagged_w1"] = w1_flag
    diag["auditor_w1_pass"] = w1_pass
    diag["w1_judge_top_score"] = w1_score

    w1_snap = budget.snapshot()
    wave1_answer = w1_best["answer"] if w1_best else None

    # Early-Stop Gate: unanimous agreement (or >=2 agreeing) + high Judge S5 + Fresh Auditor PASS
    w1_valid_keys = [c["key"] for c in w1_cands if c["key"]]
    w1_top_agree = Counter(w1_valid_keys).most_common(1)[0][1] if w1_valid_keys else 0
    early_stop = bool(w1_pass and w1_best and w1_score >= 8.0 and (w1_top_agree >= 2 or (domain == "coding" and w1_best["pub_passed"] == w1_best["pub_total"] > 0)))

    if early_stop:
        diag["early_stop"] = True
        return {
            "arm": arm_name,
            "final_answer": wave1_answer,
            "verified_stop": True,
            "wave1_answer": wave1_answer,
            "wave1_calls": w1_snap["calls_used"],
            "wave1_tokens": w1_snap["tokens_used"],
            "calls_used": w1_snap["calls_used"],
            "tokens_used": w1_snap["tokens_used"],
            "output_tokens_used": w1_snap["output_tokens_used"],
            "reasoning_tokens_used": w1_snap["reasoning_tokens_used"],
            "synthetic_usd": w1_snap["usd_used"],
            "diagnostics": diag,
        }

    # ---- WAVE 2: Black-Hole Escape (lateral_v2) vs Standard Retry (ablation) ----
    diag["wave2_triggered"] = True
    w1_lead_ans = wave1_answer or "NONE"

    if enable_provocation:
        taboo_terms = _extract_dominant_terms([c["text"] for c in w1_cands], top_k=7)
        taboo_str = ", ".join(taboo_terms) if taboo_terms else "standard direct expansion"
        cue2 = _deterministic_pick(pid, PO_CUES, offset=7)
        lens2 = _deterministic_pick(pid, PARADIGM_LENSES_MATH if domain == "math" else PARADIGM_LENSES_CODING, offset=9)
        w2_prompts = [
            (
                "w2_taboo_escape",
                f"{pblock}\n\n"
                f"BLACK-HOLE ESCAPE — TABOO PROMPTING: Earlier attempts stalled or failed audit. "
                f"You are STRICTLY FORBIDDEN from reusing the dominant framing concepts: [{taboo_str}]. "
                "Start from a completely different representation or reduction, check small cases with run_python, "
                "and derive the exact answer from scratch.",
            ),
            (
                "w2_seed_incubation",
                f"{pblock}\n\n"
                f"TWO-STAGE SEED INCUBATION: First invent a crisp abstract mechanism inspired by '{cue2}' "
                f"and the lens: {lens2}\n"
                "Then map that mechanism cleanly onto the exact problem above, test it computationally with run_python, "
                "and commit to the verified final answer.",
            ),
            (
                "w2_anti_prover",
                f"{pblock}\n\n"
                f"ANTI-PROVER COUNTER-MODEL & PROOF-GAP CLOSER: Earlier work leaned toward the candidate answer:\n{w1_lead_ans}\n\n"
                "FIRST assume this candidate is WRONG: actively construct a counterexample, missed edge case, or "
                "alternative witness using run_python that disproves it — if broken, derive the true answer. "
                "HOWEVER, if every adversarial test confirms the candidate, close the exact missing proof gap via "
                "an independent derivation and commit to the verified answer (never ban an unrefuted answer).",
            ),
        ]
    else:
        # CAUSAL ABLATION Wave 2: standard refinement/retry WITHOUT Taboo, Seed Incubation, or Anti-Prover
        w2_prompts = [
            ("w2_retry_1", f"{pblock}\n\nEarlier attempts did not pass audit. Re-solve carefully from scratch using run_python."),
            ("w2_retry_2", f"{pblock}\n\nEarlier attempts did not pass audit. Double-check all calculations and edge cases with run_python and solve cleanly."),
            ("w2_retry_3", f"{pblock}\n\nEarlier attempts did not pass audit. Produce a clean, complete, verified solution using run_python."),
        ]

    w2_cands = _run_wave_candidates(w2_prompts, offset=20)
    # Pool Wave 2 with Wave 1's best survivor so Blind Judge can compare best-of-W1 vs W2 escapes fairly
    pool_w2 = list(w2_cands) + ([w1_best] if w1_best else [])
    w2_best, w2_pass, w2_score, w2_flag = _verify_wave(pool_w2, "w2", offset=30)
    diag["falsifier_flagged_w2"] = w2_flag
    diag["auditor_w2_pass"] = w2_pass
    diag["w2_judge_top_score"] = w2_score

    # Never let an auditor-FAIL Wave 2 overwrite an auditor-PASS Wave 1 winner!
    if w1_pass and not w2_pass and w1_best is not None:
        final_cand = w1_best
    else:
        final_cand = w2_best or w1_best
    final_answer = final_cand["answer"] if final_cand else None
    verified_stop = bool(w2_pass or w1_pass)
    snap = budget.snapshot()
    return {
        "arm": arm_name,
        "final_answer": final_answer,
        "verified_stop": verified_stop,
        "wave1_answer": wave1_answer,
        "wave1_calls": w1_snap["calls_used"],
        "wave1_tokens": w1_snap["tokens_used"],
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "diagnostics": diag,
    }


def run_lateral_v2(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 160_000,
    seed_base: int = 200,
) -> Dict[str, Any]:
    return _run_lateral_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=True,
        max_calls=max_calls,
        max_tokens=max_tokens,
        seed_base=seed_base,
    )


def run_lateral_no_po_no_taboo(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 160_000,
    seed_base: int = 300,
) -> Dict[str, Any]:
    return _run_lateral_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=False,
        max_calls=max_calls,
        max_tokens=max_tokens,
        seed_base=seed_base,
    )


# ---------------------------------------------------------------------------
# Arm 6 (`lateral_v22`) & Arm 7 (`lateral_v22_no_prov`):
# Consensus-Gated Provocative Lateral v2.2 + Exact Causal Ablation
# ---------------------------------------------------------------------------

def _is_explicit_refutation(obj: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(obj, dict):
        return False
    if obj.get("refuted_with_counterexample") is not True:
        return False
    ce = str(obj.get("counterexample", "")).strip().lower()
    return ce not in ("", "none", "null", "n/a")


def _extract_verified_broken_labels(
    obj: Optional[Dict[str, Any]],
    label_to_cand: Dict[str, Dict[str, Any]],
    domain: str,
) -> Tuple[set[str], set[str]]:
    """Accept a label as broken only when backed by a concrete counterexample (or coding test failure)."""
    broken_labels: set[str] = set()
    broken_keys: set[str] = set()
    if not isinstance(obj, dict):
        return broken_labels, broken_keys
    raw_broken = obj.get("broken_labels") or []
    cex_map = obj.get("counterexamples") if isinstance(obj.get("counterexamples"), dict) else {}
    for lbl in raw_broken:
        s_lbl = str(lbl).strip()
        if s_lbl not in label_to_cand:
            continue
        cand = label_to_cand[s_lbl]
        ce = str(cex_map.get(s_lbl, "")).strip().lower()
        has_ce = ce not in ("", "none", "null", "n/a")
        failed_pub = (
            domain == "coding"
            and cand.get("pub_total", 0) > 0
            and cand.get("pub_passed", 0) < cand.get("pub_total", 0)
        )
        if has_ce or failed_pub:
            broken_labels.add(s_lbl)
            if cand.get("key"):
                broken_keys.add(cand["key"])
    return broken_labels, broken_keys


def _run_lateral_v22_skeleton(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    enable_provocation: bool = True,
    max_calls: int = 12,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = False,
    force_continue_paired: bool = False,
    shared_shuffle_seed: bool = False,
    hardened_gate: bool = False,
    arm_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Consensus-Gated Provocative Lateral v2.2 (with optional strict hard cap & paired early-stop ON/OFF isolation)."""
    t_arm0 = time.monotonic()
    arm_name = arm_label or ("lateral_v22" if enable_provocation else "lateral_v22_no_prov")
    pid = str(problem["problem_id"])
    budget = BudgetTracker(max_calls=max_calls, max_tokens=max_tokens, strict_budget=strict_budget)
    pblock = _format_problem_block(problem, domain)

    diag: Dict[str, Any] = {
        "enable_provocation": enable_provocation,
        "strict_budget": strict_budget,
        "force_continue_paired": force_continue_paired,
        "hardened_gate": hardened_gate,
        "early_stop": False,
        "would_early_stop": False,
        "consensus_tier": "split",
        "w1_top_agree": 0,
        "wave2_triggered": False,
        "auditor_w1_refuted": False,
        "auditor_w2_refuted": False,
        "final_vote_count": 0,
        "trace": [],
    }
    paired_early_on: Optional[Dict[str, Any]] = None

    def _run_wave_candidates(prompts: List[Tuple[str, str]], offset: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []

        def _one(idx: int, role: str, prm: str) -> Tuple[str, Optional[CodexResponse]]:
            return role, _safe_call(client, prm, role, budget, seed=seed_base + offset + idx)

        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futs = [pool.submit(_one, i, role, prm) for i, (role, prm) in enumerate(prompts)]
            for fut in futs:
                role, r = fut.result()
                if r is None:
                    continue
                ans = _extract_answer(r, domain)
                pp, pt, pe = 0, 0, ""
                if domain == "coding" and ans:
                    t_pt0 = time.monotonic()
                    pp, pt, pe = _public_test_score(problem, ans)
                    budget.add_tool_time(public_test_s=time.monotonic() - t_pt0)
                diag["trace"].append(
                    {"role": role, "ok": r.ok, "has_ans": bool(ans), "tokens": r.total_tokens, "tools": r.tool_calls_count}
                )
                out.append(
                    {
                        "role": role,
                        "answer": ans,
                        "key": _answer_key(ans, domain),
                        "text": r.text,
                        "pub_passed": pp,
                        "pub_total": pt,
                        "pub_err": pe,
                    }
                )
        return out

    # ---- WAVE 1: 4 parallel solvers ----
    if enable_provocation:
        cue = _deterministic_pick(pid, PO_CUES, offset=1)
        lens = _deterministic_pick(pid, PARADIGM_LENSES_MATH if domain == "math" else PARADIGM_LENSES_CODING, offset=2)
        w1_prompts = [
            (
                "w1_direct_1",
                f"{pblock}\n\nSolve this problem directly with full rigor. Verify intermediate steps with run_python.",
            ),
            (
                "w1_direct_2",
                f"{pblock}\n\nSolve this problem carefully and independently with full rigor. Verify key calculations and edge cases with run_python.",
            ),
            (
                "w1_blind_po",
                f"{pblock}\n\n"
                f"LATERAL PROVOCATION (PO): Deliberately suspend the standard textbook framing. "
                f"Use the structural metaphor '{cue}' and apply this orthogonal paradigm lens:\n{lens}\n"
                "Explore a non-obvious reformulation, test it via run_python, and deduce the exact answer.",
            ),
            (
                "w1_mimic_prefilter",
                f"{pblock}\n\n"
                "COMPUTATIONAL MIMIC & SMALL-N PRE-FILTER: Before theorizing, write a clean Python script "
                "using run_python to exhaustively solve small/reduced instances, enumerate boundary cases, "
                "detect hidden invariants or traps, and then prove/generalize to the full problem.",
            ),
        ]
    else:
        w1_prompts = [
            ("w1_direct_1", f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."),
            ("w1_direct_2", f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."),
            ("w1_direct_3", f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."),
            ("w1_direct_4", f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."),
        ]

    w1_cands = _run_wave_candidates(w1_prompts, offset=0)
    valid_w1 = [c for c in w1_cands if c["answer"]]

    # ---- WAVE 1 Consensus Measurement (0 LLM calls) ----
    lead_w1: Optional[Dict[str, Any]] = None
    strong_consensus = False
    moderate_consensus = False
    w1_top_agree = 0

    if valid_w1:
        if domain == "math":
            by_key: Dict[str, List[Dict[str, Any]]] = {}
            for c in valid_w1:
                if c["key"]:
                    by_key.setdefault(c["key"], []).append(c)
            if by_key:
                ordered_keys = sorted(
                    by_key.keys(),
                    key=lambda k: (-len(by_key[k]), -max(len(c["text"]) for c in by_key[k])),
                )
                top_key = ordered_keys[0]
                top_group = sorted(by_key[top_key], key=lambda c: -len(c["text"]))
                lead_w1 = top_group[0]
                w1_top_agree = len(top_group)
                strong_consensus = w1_top_agree >= 3
                moderate_consensus = w1_top_agree == 2
        else:
            passing_w1 = [c for c in valid_w1 if c["pub_total"] > 0 and c["pub_passed"] == c["pub_total"]]
            ranked_w1 = sorted(valid_w1, key=lambda c: (-c["pub_passed"], -len(c["text"])))
            lead_w1 = sorted(passing_w1, key=lambda c: (-c["pub_passed"], -len(c["text"])))[0] if passing_w1 else ranked_w1[0]
            w1_top_agree = len(passing_w1)
            strong_consensus = len(passing_w1) >= 2
            moderate_consensus = len(passing_w1) == 1

    diag["w1_top_agree"] = w1_top_agree
    diag["consensus_tier"] = "strong" if strong_consensus else ("moderate" if moderate_consensus else "split")

    broken_keys: set[str] = set()
    f_report = ""

    # ---- WAVE 1 Consensus-Gated Verification (<= 1 call) ----
    if strong_consensus and lead_w1 is not None:
        aud_prompt = (
            f"{pblock}\n\n"
            "You are a Fresh-Context Adversarial Counterexample Auditor. You have NO prior trajectory.\n"
            "Test the candidate solution below using run_python to check for ANY executable counterexample "
            "or concrete failing edge case. Do NOT reject for minor stylistic omissions unless you find an "
            "explicit counterexample or failing test case.\n\n"
            f"<candidate_answer>\n{lead_w1['answer']}\n</candidate_answer>\n\n"
            f"<candidate_solution>\n{lead_w1['text'][:4500]}\n</candidate_solution>\n\n"
            'Reply with a ```json block:\n'
            '{"refuted_with_counterexample": false, "counterexample": "", "verdict": "PASS"|"FAIL", "findings": "..."}'
        )
        a_resp = _safe_call(client, aud_prompt, "w1_consensus_auditor", budget, effort="high", seed=seed_base + 10)
        aobj_raw = _extract_json_block(a_resp.text) if (a_resp and a_resp.ok) else None
        aobj = aobj_raw or {}
        if a_resp:
            diag["trace"].append({"role": "w1_consensus_auditor", "ok": a_resp.ok, "tokens": a_resp.total_tokens})
        pub_fail = domain == "coding" and lead_w1["pub_total"] > 0 and lead_w1["pub_passed"] < lead_w1["pub_total"]
        explicitly_refuted = pub_fail or _is_explicit_refutation(aobj)
        auditor_usable = (aobj_raw is not None) if hardened_gate else True
        diag["auditor_w1_refuted"] = explicitly_refuted
        diag["auditor_w1_parsed"] = aobj_raw is not None
        if (not explicitly_refuted) and auditor_usable:
            diag["would_early_stop"] = True
            snap = budget.snapshot()
            if not force_continue_paired:
                diag["early_stop"] = True
                diag["final_vote_count"] = w1_top_agree
                return {
                    "arm": arm_name,
                    "final_answer": lead_w1["answer"],
                    "verified_stop": True,
                    "wave1_answer": lead_w1["answer"],
                    "wave1_calls": snap["calls_used"],
                    "wave1_tokens": snap["tokens_used"],
                    "calls_used": snap["calls_used"],
                    "tokens_used": snap["tokens_used"],
                    "output_tokens_used": snap["output_tokens_used"],
                    "reasoning_tokens_used": snap["reasoning_tokens_used"],
                    "synthetic_usd": snap["usd_used"],
                    "budget_snapshot": snap,
                    "diagnostics": diag,
                }
            paired_early_on = {
                "would_early_stop": True,
                "answer": lead_w1["answer"],
                "verified_stop": True,
                "consensus_tier": "strong",
                "w1_top_agree": w1_top_agree,
                "early_wall_s": round(time.monotonic() - t_arm0, 3),
                "budget_snapshot": snap,
            }
            f_report = (a_resp.text if a_resp else "Strong consensus unrefuted; forced continuation.")[:2000]
        else:
            if explicitly_refuted and lead_w1["key"]:
                broken_keys.add(lead_w1["key"])
            f_report = (a_resp.text if a_resp else "Consensus auditor unavailable or refuted.")[:2000]

    elif moderate_consensus and lead_w1 is not None:
        if domain == "math":
            rep_by_key: Dict[str, Dict[str, Any]] = {}
            for c in valid_w1:
                k = c["key"]
                if k and (k not in rep_by_key or len(c["text"]) > len(rep_by_key[k]["text"])):
                    rep_by_key[k] = c
            distinct_w1 = sorted(rep_by_key.values(), key=lambda c: -len(c["text"]))[:4]
        else:
            distinct_w1 = sorted(valid_w1, key=lambda c: (-c["pub_passed"], -len(c["text"])))[:3]

        shuffle_tag = "shared" if shared_shuffle_seed else arm_name
        rng = random.Random(f"{pid}:w1:{shuffle_tag}")
        perm = list(range(len(distinct_w1)))
        rng.shuffle(perm)
        labels = [f"Cand-{chr(65 + i)}" for i in range(len(perm))]
        label_to_cand = {labels[i]: distinct_w1[perm[i]] for i in range(len(perm))}
        anon_blocks = []
        for lbl in labels:
            c = label_to_cand[lbl]
            extra = f" (public sample tests passed: {c['pub_passed']}/{c['pub_total']})" if domain == "coding" else ""
            anon_blocks.append(f"=== {lbl} ===\nProposed Answer: {c['answer']}{extra}\nArgument:\n{c['text'][:2400]}")

        fj_prompt = (
            f"{pblock}\n\n"
            "You are a Combined Adversarial Falsifier and Blind Comparative Judge. Labels are anonymized and shuffled.\n"
            "Use run_python to test each candidate on edge cases and check for computational/logical contradictions.\n"
            "Mark a label in `broken_labels` ONLY when you find a concrete counterexample or failing test case, "
            "and record that exact counterexample in `counterexamples`. Score each candidate S5 in [0, 10] for soundness, "
            "and pick `best_label`.\n\n"
            + "\n\n".join(anon_blocks)
            + '\n\nReply with a ```json block:\n'
            '{"broken_labels": [], "counterexamples": {}, "best_label": "Cand-A", "scores": {"Cand-A": {"S5": 8}}, "findings": "..."}'
        )
        fj_resp = _safe_call(client, fj_prompt, "w1_falsifier_judge", budget, seed=seed_base + 10)
        picked_cand = lead_w1
        top_s5 = 0.0
        lead_own_s5 = 0.0
        if fj_resp:
            diag["trace"].append({"role": "w1_falsifier_judge", "ok": fj_resp.ok, "tokens": fj_resp.total_tokens})
            fj_obj = _extract_json_block(fj_resp.text) or {}
            _, b_keys = _extract_verified_broken_labels(fj_obj, label_to_cand, domain)
            broken_keys |= b_keys
            scores_map = fj_obj.get("scores") if isinstance(fj_obj.get("scores"), dict) else {}
            for lbl_i, cand_i in label_to_cand.items():
                if cand_i["key"] == lead_w1["key"]:
                    sc_i = scores_map.get(lbl_i) if isinstance(scores_map.get(lbl_i), dict) else {}
                    try:
                        lead_own_s5 = max(lead_own_s5, float(sc_i.get("S5", 0.0)))
                    except Exception:
                        pass
            bl = str(fj_obj.get("best_label", "")).strip()
            if bl in label_to_cand:
                picked_cand = label_to_cand[bl]
                sc = scores_map.get(bl) if isinstance(scores_map.get(bl), dict) else {}
                try:
                    top_s5 = float(sc.get("S5", 0.0))
                except Exception:
                    top_s5 = 0.0
            f_report = fj_resp.text[:2000]

        lead_broken = lead_w1["key"] in broken_keys
        if hardened_gate:
            early_ok = (
                not lead_broken
                and (
                    (picked_cand["key"] == lead_w1["key"] and top_s5 >= 7.0)
                    or (domain == "coding" and lead_w1["pub_total"] > 0 and lead_w1["pub_passed"] == lead_w1["pub_total"] and lead_own_s5 >= 7.0)
                )
            )
        else:
            early_ok = (
                not lead_broken
                and top_s5 >= 7.0
                and (
                    picked_cand["key"] == lead_w1["key"]
                    or (domain == "coding" and lead_w1["pub_total"] > 0 and lead_w1["pub_passed"] == lead_w1["pub_total"])
                )
            )
        if early_ok:
            diag["would_early_stop"] = True
            snap = budget.snapshot()
            if not force_continue_paired:
                diag["early_stop"] = True
                diag["final_vote_count"] = w1_top_agree
                return {
                    "arm": arm_name,
                    "final_answer": lead_w1["answer"],
                    "verified_stop": True,
                    "wave1_answer": lead_w1["answer"],
                    "wave1_calls": snap["calls_used"],
                    "wave1_tokens": snap["tokens_used"],
                    "calls_used": snap["calls_used"],
                    "tokens_used": snap["tokens_used"],
                    "output_tokens_used": snap["output_tokens_used"],
                    "reasoning_tokens_used": snap["reasoning_tokens_used"],
                    "synthetic_usd": snap["usd_used"],
                    "budget_snapshot": snap,
                    "diagnostics": diag,
                }
            paired_early_on = {
                "would_early_stop": True,
                "answer": lead_w1["answer"],
                "verified_stop": True,
                "consensus_tier": "moderate",
                "w1_top_agree": w1_top_agree,
                "early_wall_s": round(time.monotonic() - t_arm0, 3),
                "budget_snapshot": snap,
            }

    else:
        # Case C: Stall / Split — skip Judge & Auditor, extract concrete failures only
        if valid_w1:
            seen_k: set[str] = set()
            distinct_split: List[Dict[str, Any]] = []
            for c in sorted(valid_w1, key=lambda x: (-x["pub_passed"], -len(x["text"]))):
                if c["key"] not in seen_k:
                    seen_k.add(c["key"])
                    distinct_split.append(c)
                if len(distinct_split) >= 3:
                    break
            labels = [f"Cand-{chr(65 + i)}" for i in range(len(distinct_split))]
            label_to_cand = {labels[i]: distinct_split[i] for i in range(len(distinct_split))}
            blocks = [
                f"=== {lbl} ===\nProposed Answer: {label_to_cand[lbl]['answer']}\nSummary:\n{label_to_cand[lbl]['text'][:2000]}"
                for lbl in labels
            ]
            f_prompt = (
                f"{pblock}\n\n"
                "You are an Adversarial Falsifier. Wave 1 proposals disagreed or stalled. Use run_python to test "
                "each proposal, find concrete counterexamples, boundary bugs, or broken assumptions.\n\n"
                + "\n\n".join(blocks)
                + '\n\nReply with a ```json block:\n'
                '{"broken_labels": [], "counterexamples": {"Cand-A": "..."}, "findings": "concise failure diagnosis"}'
            )
            f_resp = _safe_call(client, f_prompt, "w1_falsifier", budget, seed=seed_base + 10)
            if f_resp:
                diag["trace"].append({"role": "w1_falsifier", "ok": f_resp.ok, "tokens": f_resp.total_tokens})
                f_obj = _extract_json_block(f_resp.text) or {}
                _, b_keys = _extract_verified_broken_labels(f_obj, label_to_cand, domain)
                broken_keys |= b_keys
                f_report = f_resp.text[:2000]

    w1_snap = budget.snapshot()
    wave1_answer = lead_w1["answer"] if lead_w1 else None

    # ---- WAVE 2: Black-Hole Escape (4 parallel solvers -> 8 total solver shots) ----
    diag["wave2_triggered"] = True
    f_summary = (f_report or "Wave 1 attempts disagreed or failed adversarial falsification.")[:1800]
    w1_lead_ans = wave1_answer or "NONE"

    # Build up to 2 anonymized Wave-1 snippets (no role names) for crossover
    w1_snippets: List[str] = []
    seen_snip_keys: set[str] = set()
    for c in sorted(valid_w1, key=lambda x: (-x["pub_passed"], -len(x["text"]))):
        if c["key"] in seen_snip_keys:
            continue
        seen_snip_keys.add(c["key"])
        w1_snippets.append(f"[Sketch {len(w1_snippets) + 1} | Answer: {c['answer']}]\n{c['text'][:1100]}")
        if len(w1_snippets) >= 2:
            break
    snippets_block = "\n\n".join(w1_snippets) if w1_snippets else "(no valid Wave 1 sketch)"

    if enable_provocation:
        taboo_terms = _extract_dominant_terms([c["text"] for c in w1_cands], top_k=7)
        taboo_str = ", ".join(taboo_terms) if taboo_terms else "standard direct expansion"
        cue2 = _deterministic_pick(pid, PO_CUES, offset=7)
        lens2 = _deterministic_pick(pid, PARADIGM_LENSES_MATH if domain == "math" else PARADIGM_LENSES_CODING, offset=9)
        cue3 = _deterministic_pick(pid, PO_CUES, offset=13)
        w2_prompts = [
            (
                "w2_taboo_escape",
                f"{pblock}\n\n"
                f"BLACK-HOLE ESCAPE — TABOO PROMPTING: Earlier attempts stalled or failed verification:\n{f_summary}\n\n"
                f"You are STRICTLY FORBIDDEN from reusing the dominant framing concepts: [{taboo_str}]. "
                "Start from a completely different representation or reduction, check small cases with run_python, "
                "and derive the exact answer from scratch.",
            ),
            (
                "w2_seed_incubation",
                f"{pblock}\n\n"
                f"TWO-STAGE SEED INCUBATION: First invent a crisp abstract mechanism inspired by '{cue2}' "
                f"and the lens: {lens2}\n"
                "Then map that mechanism cleanly onto the exact problem above, test it computationally with run_python, "
                "and commit to the verified final answer.",
            ),
            (
                "w2_anti_prover",
                f"{pblock}\n\n"
                f"ANTI-PROVER COUNTER-MODEL & PROOF-GAP CLOSER: Earlier work leaned toward:\n{w1_lead_ans}\n"
                f"Diagnostic findings:\n{f_summary}\n\n"
                "FIRST assume this candidate is WRONG: actively construct a counterexample, missed edge case, or "
                "alternative witness using run_python that disproves it — if broken, derive the true answer. "
                "HOWEVER, if every adversarial test confirms the candidate, close the exact missing proof gap via "
                "an independent derivation and commit to the verified answer (never ban an unrefuted answer).",
            ),
            (
                "w2_crossover_po",
                f"{pblock}\n\n"
                f"LATERAL CROSSOVER (PO metaphor: '{cue3}'): Review the failure report and anonymized sketches below. "
                "Salvage ONLY valid structural sub-insights, eliminate every documented bug via an inverted framing "
                "inspired by '{cue3}', verify thoroughly with run_python, and produce the complete final answer.\n\n"
                f"<failure_report>\n{f_summary}\n</failure_report>\n\n"
                f"<anonymized_sketches>\n{snippets_block}\n</anonymized_sketches>",
            ),
        ]
    else:
        w2_prompts = [
            ("w2_retry_1", f"{pblock}\n\nEarlier attempts did not resolve the problem:\n{f_summary}\n\nRe-solve carefully from scratch using run_python."),
            ("w2_retry_2", f"{pblock}\n\nEarlier attempts did not resolve the problem:\n{f_summary}\n\nDouble-check all calculations and edge cases with run_python and solve cleanly."),
            ("w2_retry_3", f"{pblock}\n\nEarlier attempts did not resolve the problem:\n{f_summary}\n\nProduce a clean, complete, verified solution using run_python."),
            ("w2_retry_4", f"{pblock}\n\nEarlier attempts did not resolve the problem:\n{f_summary}\n\nVerify independently with run_python and give the exact final answer."),
        ]

    w2_cands = _run_wave_candidates(w2_prompts, offset=20)
    all_valid = [c for c in (w1_cands + w2_cands) if c["answer"]]

    if not all_valid:
        snap = budget.snapshot()
        if force_continue_paired and paired_early_on is None:
            paired_early_on = {
                "would_early_stop": False,
                "answer": None,
                "verified_stop": False,
                "consensus_tier": diag["consensus_tier"],
                "w1_top_agree": w1_top_agree,
                "early_wall_s": round(time.monotonic() - t_arm0, 3),
                "budget_snapshot": snap,
            }
        empty_out: Dict[str, Any] = {
            "arm": arm_name,
            "final_answer": None,
            "verified_stop": False,
            "wave1_answer": wave1_answer,
            "wave1_calls": w1_snap["calls_used"],
            "wave1_tokens": w1_snap["tokens_used"],
            "calls_used": snap["calls_used"],
            "tokens_used": snap["tokens_used"],
            "output_tokens_used": snap["output_tokens_used"],
            "reasoning_tokens_used": snap["reasoning_tokens_used"],
            "synthetic_usd": snap["usd_used"],
            "budget_snapshot": snap,
            "diagnostics": diag,
        }
        if paired_early_on is not None:
            empty_out["paired_early_on"] = paired_early_on
        return empty_out

    # ---- WAVE 2 Cross-Wave Consensus-Weighted Arbitration (<= 2 calls) ----
    finalist: Dict[str, Any]
    verified_stop = False

    if domain == "math":
        vote_counts = Counter(c["key"] for c in all_valid if c["key"])
        reps: Dict[str, Dict[str, Any]] = {}
        for c in all_valid:
            k = c["key"]
            if not k:
                continue
            prev = reps.get(k)
            if prev is None:
                reps[k] = c
            else:
                # Prefer Wave 2 representative, then longest derivation
                c_rank = (1 if c["role"].startswith("w2_") else 0, len(c["text"]))
                p_rank = (1 if prev["role"].startswith("w2_") else 0, len(prev["text"]))
                if c_rank > p_rank:
                    reps[k] = c

        final_pool = sorted(
            reps.values(),
            key=lambda c: (c["key"] in broken_keys, -vote_counts[c["key"]], -len(c["text"])),
        )[:4]
        if not final_pool:
            final_pool = [all_valid[0]]

        shuffle_tag2 = "shared" if shared_shuffle_seed else arm_name
        rng = random.Random(f"{pid}:w2:{shuffle_tag2}")
        perm = list(range(len(final_pool)))
        rng.shuffle(perm)
        labels = [f"Cand-{chr(65 + i)}" for i in range(len(perm))]
        label_to_cand = {labels[i]: final_pool[perm[i]] for i in range(len(perm))}
        anon_blocks = [
            f"=== {lbl} ===\nProposed Answer: {label_to_cand[lbl]['answer']}\nArgument:\n{label_to_cand[lbl]['text'][:2400]}"
            for lbl in labels
        ]
        fj2_prompt = (
            f"{pblock}\n\n"
            "You are a Combined Adversarial Falsifier and Blind Comparative Judge. Labels are randomized and anonymized.\n"
            "Use run_python to check each candidate's claims and boundary cases. Mark a label in `broken_labels` ONLY "
            "if you find a concrete counterexample (recorded in `counterexamples`). Score each candidate S5 in [0, 10] "
            "and select `best_label`.\n\n"
            + "\n\n".join(anon_blocks)
            + '\n\nReply with a ```json block:\n'
            '{"broken_labels": [], "counterexamples": {}, "best_label": "Cand-A", "scores": {"Cand-A": {"S5": 8}}, "findings": "..."}'
        )
        fj2_resp = _safe_call(client, fj2_prompt, "w2_falsifier_judge", budget, seed=seed_base + 30)
        w2_broken_keys: set[str] = set()
        s5_by_key: Dict[str, float] = {}
        judge_best_key = ""
        if fj2_resp:
            diag["trace"].append({"role": "w2_falsifier_judge", "ok": fj2_resp.ok, "tokens": fj2_resp.total_tokens})
            fj2_obj = _extract_json_block(fj2_resp.text) or {}
            _, w2_broken_keys = _extract_verified_broken_labels(fj2_obj, label_to_cand, domain)
            bl = str(fj2_obj.get("best_label", "")).strip()
            if bl in label_to_cand:
                judge_best_key = label_to_cand[bl]["key"]
            scores_obj = fj2_obj.get("scores") if isinstance(fj2_obj.get("scores"), dict) else {}
            for lbl, cand in label_to_cand.items():
                sc = scores_obj.get(lbl) if isinstance(scores_obj.get(lbl), dict) else {}
                try:
                    s5_by_key[cand["key"]] = float(sc.get("S5", 5.0))
                except Exception:
                    s5_by_key[cand["key"]] = 5.0

        all_broken = broken_keys | w2_broken_keys
        ranked = sorted(
            final_pool,
            key=lambda c: (
                c["key"] not in all_broken,
                vote_counts[c["key"]] >= 3,
                vote_counts[c["key"]] if vote_counts[c["key"]] >= 3 else 0,
                vote_counts[c["key"]] >= 2,
                c["key"] == judge_best_key and s5_by_key.get(c["key"], 5.0) >= 7.0,
                s5_by_key.get(c["key"], 5.0),
                vote_counts[c["key"]],
            ),
            reverse=True,
        )
        finalist = ranked[0]
        aud_verdict = "FAIL"
        aud_refuted = False
        if budget.snapshot()["calls_used"] < max_calls:
            aud2_prompt = (
                f"{pblock}\n\n"
                "You are a Fresh-Context Adversarial Counterexample Auditor with NO prior trajectory.\n"
                "Independently verify the finalist answer below via run_python. Reject with "
                "`refuted_with_counterexample: true` ONLY if you produce a concrete counterexample or contradiction.\n\n"
                f"<candidate_answer>\n{finalist['answer']}\n</candidate_answer>\n\n"
                f"<candidate_solution>\n{finalist['text'][:4500]}\n</candidate_solution>\n\n"
                'Reply with a ```json block:\n'
                '{"refuted_with_counterexample": false, "counterexample": "", "verdict": "PASS"|"FAIL", "findings": "..."}'
            )
            a2_resp = _safe_call(client, aud2_prompt, "w2_fresh_auditor", budget, effort="high", seed=seed_base + 31)
            if a2_resp:
                diag["trace"].append({"role": "w2_fresh_auditor", "ok": a2_resp.ok, "tokens": a2_resp.total_tokens})
                a2_obj = _extract_json_block(a2_resp.text) or {}
                aud_verdict = str(a2_obj.get("verdict", "FAIL")).upper()
                aud_refuted = _is_explicit_refutation(a2_obj)
        diag["auditor_w2_refuted"] = aud_refuted
        if aud_refuted and len(ranked) > 1:
            finalist = ranked[1]
            aud_verdict = "FALLBACK"
            aud_refuted = False
        diag["final_vote_count"] = vote_counts[finalist["key"]]
        verified_stop = bool(aud_verdict == "PASS" or (vote_counts[finalist["key"]] >= 3 and not aud_refuted))
    else:
        max_pub = max(c["pub_passed"] for c in all_valid)
        top_pub = [c for c in all_valid if c["pub_passed"] == max_pub]
        dedup_code: List[Dict[str, Any]] = []
        seen_code_keys: set[str] = set()
        # Prefer W2 diversity + W1 best
        for c in sorted(top_pub, key=lambda x: (0 if x["role"].startswith("w2_") else 1, -len(x["text"]))):
            if c["key"] in seen_code_keys:
                continue
            seen_code_keys.add(c["key"])
            dedup_code.append(c)
            if len(dedup_code) >= 4:
                break
        final_pool = dedup_code if dedup_code else [top_pub[0]]

        shuffle_tag2 = "shared" if shared_shuffle_seed else arm_name
        rng = random.Random(f"{pid}:w2:{shuffle_tag2}")
        perm = list(range(len(final_pool)))
        rng.shuffle(perm)
        labels = [f"Cand-{chr(65 + i)}" for i in range(len(perm))]
        label_to_cand = {labels[i]: final_pool[perm[i]] for i in range(len(perm))}
        anon_blocks = [
            f"=== {lbl} === (public sample tests passed: {label_to_cand[lbl]['pub_passed']}/{label_to_cand[lbl]['pub_total']})\n"
            f"Code:\n{label_to_cand[lbl]['answer'][:3200]}"
            for lbl in labels
        ]
        fj2_prompt = (
            f"{pblock}\n\n"
            "You are an Adversarial Stress-Test Falsifier and Blind Comparative Judge. Labels are anonymized.\n"
            "Write and run a Python stress/edge-case test harness via run_python (testing empty/min/max/duplicates/"
            "overflow/tie-breaking and small brute-force comparisons) to expose bugs in the candidate implementations.\n"
            "Mark a label in `broken_labels` ONLY if you observe a failing edge case (record input/output in `counterexamples`).\n\n"
            + "\n\n".join(anon_blocks)
            + '\n\nReply with a ```json block:\n'
            '{"broken_labels": [], "counterexamples": {}, "best_label": "Cand-A", "scores": {"Cand-A": {"S5": 8}}, "findings": "..."}'
        )
        fj2_resp = _safe_call(client, fj2_prompt, "w2_falsifier_judge", budget, seed=seed_base + 30)
        w2_broken_labels: set[str] = set()
        s5_by_lbl: Dict[str, float] = {}
        best_label = ""
        if fj2_resp:
            diag["trace"].append({"role": "w2_falsifier_judge", "ok": fj2_resp.ok, "tokens": fj2_resp.total_tokens})
            fj2_obj = _extract_json_block(fj2_resp.text) or {}
            w2_broken_labels, _ = _extract_verified_broken_labels(fj2_obj, label_to_cand, domain)
            bl = str(fj2_obj.get("best_label", "")).strip()
            if bl in label_to_cand:
                best_label = bl
            scores_obj = fj2_obj.get("scores") if isinstance(fj2_obj.get("scores"), dict) else {}
            for lbl in labels:
                sc = scores_obj.get(lbl) if isinstance(scores_obj.get(lbl), dict) else {}
                try:
                    s5_by_lbl[lbl] = float(sc.get("S5", 5.0))
                except Exception:
                    s5_by_lbl[lbl] = 5.0

        surviving_lbls = [lbl for lbl in labels if lbl not in w2_broken_labels] or labels
        ranked_lbls = sorted(
            surviving_lbls,
            key=lambda lbl: (
                lbl == best_label,
                s5_by_lbl.get(lbl, 5.0),
                1 if label_to_cand[lbl]["role"].startswith("w2_") else 0,
            ),
            reverse=True,
        )
        ranked = [label_to_cand[lbl] for lbl in ranked_lbls]
        finalist = ranked[0]
        aud_refuted = False
        if budget.snapshot()["calls_used"] < max_calls:
            aud2_prompt = (
                f"{pblock}\n\n"
                "You are a Fresh-Context Adversarial Code Auditor with NO prior trajectory.\n"
                "Stress-test the candidate code below via run_python on tricky edge cases and small brute-force inputs. "
                "Set `refuted_with_counterexample: true` ONLY if you produce a concrete failing input/output.\n\n"
                f"<candidate_code>\n{finalist['answer'][:4000]}\n</candidate_code>\n\n"
                'Reply with a ```json block:\n'
                '{"refuted_with_counterexample": false, "counterexample": "", "verdict": "PASS"|"FAIL", "findings": "..."}'
            )
            a2_resp = _safe_call(client, aud2_prompt, "w2_fresh_auditor", budget, effort="high", seed=seed_base + 31)
            if a2_resp:
                diag["trace"].append({"role": "w2_fresh_auditor", "ok": a2_resp.ok, "tokens": a2_resp.total_tokens})
                a2_obj = _extract_json_block(a2_resp.text) or {}
                aud_refuted = _is_explicit_refutation(a2_obj)
        diag["auditor_w2_refuted"] = aud_refuted
        if aud_refuted and len(ranked) > 1:
            finalist = ranked[1]
            aud_refuted = False
        diag["final_vote_count"] = len(top_pub)
        verified_stop = bool(finalist["pub_total"] > 0 and finalist["pub_passed"] == finalist["pub_total"] and not aud_refuted)

    snap = budget.snapshot()
    if force_continue_paired and paired_early_on is None:
        paired_early_on = {
            "would_early_stop": False,
            "answer": finalist["answer"],
            "verified_stop": verified_stop,
            "consensus_tier": diag["consensus_tier"],
            "w1_top_agree": w1_top_agree,
            "early_wall_s": round(time.monotonic() - t_arm0, 3),
            "budget_snapshot": snap,
        }
    out_dict: Dict[str, Any] = {
        "arm": arm_name,
        "final_answer": finalist["answer"],
        "verified_stop": verified_stop,
        "wave1_answer": wave1_answer,
        "wave1_calls": w1_snap["calls_used"],
        "wave1_tokens": w1_snap["tokens_used"],
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "budget_snapshot": snap,
        "diagnostics": diag,
    }
    if paired_early_on is not None:
        out_dict["paired_early_on"] = paired_early_on
    return out_dict


def run_lateral_v22(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = False,
) -> Dict[str, Any]:
    return _run_lateral_v22_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=True,
        max_calls=max_calls,
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
    )


def run_lateral_v22_no_prov(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = False,
) -> Dict[str, Any]:
    return _run_lateral_v22_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=False,
        max_calls=max_calls,
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
    )


def run_cg_direct_paired_gate(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 11,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = True,
) -> Dict[str, Any]:
    """Trial 1: Pure early-stop isolation (CG-Direct sharing Wave 1 + gate verification)."""
    return _run_lateral_v22_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=False,
        max_calls=min(max_calls, 11),
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
        force_continue_paired=True,
        shared_shuffle_seed=True,
        hardened_gate=True,
        arm_label="cg_direct_paired_gate",
    )


def run_cg_lateral_paired_gate(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 11,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = True,
) -> Dict[str, Any]:
    """Trial 1: Pure early-stop isolation (CG-Lateral sharing Wave 1 + gate verification)."""
    return _run_lateral_v22_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=True,
        max_calls=min(max_calls, 11),
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
        force_continue_paired=True,
        shared_shuffle_seed=True,
        hardened_gate=True,
        arm_label="cg_lateral_paired_gate",
    )


def run_cg_direct_hard(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 11,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = True,
) -> Dict[str, Any]:
    return _run_lateral_v22_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=False,
        max_calls=min(max_calls, 11),
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
        force_continue_paired=False,
        shared_shuffle_seed=True,
        hardened_gate=True,
        arm_label="cg_direct_hard",
    )


def run_cg_lateral_hard(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 11,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = True,
) -> Dict[str, Any]:
    return _run_lateral_v22_skeleton(
        client,
        problem,
        domain=domain,
        enable_provocation=True,
        max_calls=min(max_calls, 11),
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
        force_continue_paired=False,
        shared_shuffle_seed=True,
        hardened_gate=True,
        arm_label="cg_lateral_hard",
    )


def _dirichlet_mode_prob(counts: List[int], *, alpha0: float = 1.0, n_draws: int = 4000, seed: int = 20261206) -> float:
    """Deterministic Dirichlet posterior probability that the leading count is the true mode (Aggarwal et al. 2023)."""
    if not counts:
        return 0.0
    ordered = sorted(counts, reverse=True)
    # Include one unseen residual bucket with prior alpha0 so 1-class counts don't trivially hit 1.0
    alphas = [c + alpha0 for c in ordered] + [alpha0]
    rng = random.Random(seed)
    wins = 0
    for _ in range(n_draws):
        draws = [rng.gammavariate(a, 1.0) for a in alphas]
        if draws[0] > max(draws[1:]):
            wins += 1
    return wins / n_draws


def run_adaptive_consistency(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 8,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = True,
    threshold: float = 0.95,
    min_k: int = 3,
) -> Dict[str, Any]:
    """Adaptive-Consistency baseline (Aggarwal et al., EMNLP 2023) with Dirichlet stopping threshold 0.95."""
    k_cap = min(max_calls, 8)
    budget = BudgetTracker(max_calls=k_cap, max_tokens=max_tokens, strict_budget=strict_budget)
    pblock = _format_problem_block(problem, domain)
    prompt = f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."

    samples: List[Dict[str, Any]] = []
    stopped_early = False
    stop_prob = 0.0

    def _process_resp(i: int, r: Optional[CodexResponse]) -> None:
        if r is None:
            return
        ans = _extract_answer(r, domain)
        pp, pt = 0, 0
        if domain == "coding" and ans:
            t_pt0 = time.monotonic()
            pp, pt, _ = _public_test_score(problem, ans)
            budget.add_tool_time(public_test_s=time.monotonic() - t_pt0)
        samples.append(
            {
                "idx": i,
                "answer": ans,
                "key": _answer_key(ans, domain),
                "pub_passed": pp,
                "pub_total": pt,
                "tokens": r.total_tokens,
            }
        )

    def _check_stop(step_i: int) -> Tuple[bool, float]:
        valid_now = [s for s in samples if s["answer"]]
        if len(valid_now) < min_k:
            return False, 0.0
        if domain == "math":
            cnts = list(Counter(s["key"] for s in valid_now if s["key"]).values())
            sp = _dirichlet_mode_prob(cnts, seed=20261206 + step_i)
            return (sp >= threshold), sp
        prof = Counter(
            "ALL_PASS" if (s["pub_total"] > 0 and s["pub_passed"] == s["pub_total"]) else f"P{s['pub_passed']}"
            for s in valid_now
        )
        n_all = prof.get("ALL_PASS", 0)
        if n_all >= 2:
            other_cnts = [v for k, v in prof.items() if k != "ALL_PASS"]
            sp = _dirichlet_mode_prob([n_all] + other_cnts, seed=20261206 + step_i)
            return (sp >= threshold), sp
        return False, 0.0

    # Parallelize the initial min_k samples (no stopping check occurs before min_k anyway)
    init_n = min(min_k, k_cap)
    with ThreadPoolExecutor(max_workers=init_n) as pool:
        futs = [(i, pool.submit(_safe_call, client, prompt, f"ac_sample_{i}", budget, seed=seed_base + i)) for i in range(init_n)]
        for i, fut in futs:
            _process_resp(i, fut.result())

    stopped_early, stop_prob = _check_stop(init_n - 1)
    if not stopped_early:
        for i in range(init_n, k_cap):
            r = _safe_call(client, prompt, f"ac_sample_{i}", budget, seed=seed_base + i)
            if r is None:
                break
            _process_resp(i, r)
            stopped_early, stop_prob = _check_stop(i)
            if stopped_early:
                break

    valid = [s for s in samples if s["answer"]]
    chosen: Optional[str] = None
    if valid:
        if domain == "math":
            kc = Counter(s["key"] for s in valid if s["key"])
            if kc:
                top_k = kc.most_common(1)[0][0]
                chosen = next(s["answer"] for s in valid if s["key"] == top_k)
            else:
                chosen = valid[0]["answer"]
        else:
            valid.sort(key=lambda s: (-s["pub_passed"], s["idx"]))
            chosen = valid[0]["answer"]

    snap = budget.snapshot()
    return {
        "arm": "adaptive_consistency",
        "final_answer": chosen,
        "verified_stop": stopped_early,
        "wave1_answer": valid[0]["answer"] if valid else None,
        "wave1_calls": min(len(samples), min_k),
        "wave1_tokens": sum(s["tokens"] for s in samples[:min_k]),
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "budget_snapshot": snap,
        "diagnostics": {
            "early_stop": stopped_early,
            "stop_prob": round(stop_prob, 4),
            "n_samples": len(samples),
            "n_valid": len(valid),
            "threshold": threshold,
        },
    }


def run_wave44_simple(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 8,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = True,
) -> Dict[str, Any]:
    """Simple 4+4 adaptive wave baseline (zero judge, zero auditor): stop after Wave 1 if >=3/4 math or >=2/4 code pass."""
    budget = BudgetTracker(max_calls=min(max_calls, 8), max_tokens=max_tokens, strict_budget=strict_budget)
    pblock = _format_problem_block(problem, domain)
    prompt = f"{pblock}\n\nSolve this problem carefully and verify your work with run_python."

    def _run_batch(offset: int, n: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []

        def _one(i: int) -> Tuple[int, Optional[CodexResponse]]:
            return i, _safe_call(client, prompt, f"w44_{offset + i}", budget, seed=seed_base + offset + i)

        with ThreadPoolExecutor(max_workers=n) as pool:
            futs = [pool.submit(_one, i) for i in range(n)]
            for fut in futs:
                i, r = fut.result()
                if r is None:
                    continue
                ans = _extract_answer(r, domain)
                pp, pt = 0, 0
                if domain == "coding" and ans:
                    t_pt0 = time.monotonic()
                    pp, pt, _ = _public_test_score(problem, ans)
                    budget.add_tool_time(public_test_s=time.monotonic() - t_pt0)
                out.append(
                    {
                        "idx": offset + i,
                        "answer": ans,
                        "key": _answer_key(ans, domain),
                        "pub_passed": pp,
                        "pub_total": pt,
                        "tokens": r.total_tokens,
                    }
                )
        return out

    w1 = _run_batch(0, 4)
    w1_valid = [s for s in w1 if s["answer"]]
    w1_snap = budget.snapshot()
    early_stop = False
    w1_choice: Optional[str] = None
    if w1_valid:
        if domain == "math":
            kc = Counter(s["key"] for s in w1_valid if s["key"])
            if kc:
                tk, tc = kc.most_common(1)[0]
                w1_choice = next(s["answer"] for s in w1_valid if s["key"] == tk)
                if tc >= 3:
                    early_stop = True
        else:
            passing = [s for s in w1_valid if s["pub_total"] > 0 and s["pub_passed"] == s["pub_total"]]
            w1_valid_sorted = sorted(w1_valid, key=lambda s: (-s["pub_passed"], s["idx"]))
            w1_choice = passing[0]["answer"] if passing else w1_valid_sorted[0]["answer"]
            if len(passing) >= 2:
                early_stop = True

    all_s = list(w1)
    if not early_stop:
        all_s.extend(_run_batch(20, 4))

    all_valid = [s for s in all_s if s["answer"]]
    chosen = w1_choice
    if not early_stop and all_valid:
        if domain == "math":
            kc = Counter(s["key"] for s in all_valid if s["key"])
            if kc:
                tk = kc.most_common(1)[0][0]
                chosen = next(s["answer"] for s in all_valid if s["key"] == tk)
            else:
                chosen = all_valid[0]["answer"]
        else:
            all_valid.sort(key=lambda s: (-s["pub_passed"], s["idx"]))
            chosen = all_valid[0]["answer"]

    snap = budget.snapshot()
    return {
        "arm": "wave44_simple",
        "final_answer": chosen,
        "verified_stop": early_stop,
        "wave1_answer": w1_choice,
        "wave1_calls": w1_snap["calls_used"],
        "wave1_tokens": w1_snap["tokens_used"],
        "calls_used": snap["calls_used"],
        "tokens_used": snap["tokens_used"],
        "output_tokens_used": snap["output_tokens_used"],
        "reasoning_tokens_used": snap["reasoning_tokens_used"],
        "synthetic_usd": snap["usd_used"],
        "budget_snapshot": snap,
        "diagnostics": {
            "early_stop": early_stop,
            "n_samples": len(all_s),
            "n_valid": len(all_valid),
        },
    }


def run_maj8_hard(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    k: int = 8,
    max_calls: int = 8,
    max_tokens: int = 320_000,
    seed_base: int = 400,
    strict_budget: bool = True,
) -> Dict[str, Any]:
    return run_naive_maj_k(
        client,
        problem,
        domain=domain,
        k=min(k, max_calls),
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
        arm_label="maj8_hard",
    )


def run_ams_adapter_hard(
    client: VLLMClient,
    problem: Dict[str, Any],
    *,
    domain: str = "math",
    max_calls: int = 12,
    max_tokens: int = 320_000,
    seed_base: int = 100,
    strict_budget: bool = True,
) -> Dict[str, Any]:
    return run_ams_adapter_patched(
        client,
        problem,
        domain=domain,
        max_calls=max_calls,
        max_tokens=max_tokens,
        seed_base=seed_base,
        strict_budget=strict_budget,
        n_rollouts=2,
        max_proof_cycles=3,
        arm_label="ams_adapter_hard",
    )


ARM_REGISTRY = {
    "naive_pass1": run_naive_pass1,
    "naive_maj_k": run_naive_maj_k,
    "ams_official": run_ams_official,
    "ams_adapter_patched": run_ams_adapter_patched,
    "lateral_v2": run_lateral_v2,
    "lateral_no_po_no_taboo": run_lateral_no_po_no_taboo,
    "lateral_v22": run_lateral_v22,
    "lateral_v22_no_prov": run_lateral_v22_no_prov,
    # Trial 1 & Trial 2 strict-budget & adaptive arms
    "cg_direct_paired_gate": run_cg_direct_paired_gate,
    "cg_lateral_paired_gate": run_cg_lateral_paired_gate,
    "cg_direct_hard": run_cg_direct_hard,
    "cg_lateral_hard": run_cg_lateral_hard,
    "adaptive_consistency": run_adaptive_consistency,
    "wave44_simple": run_wave44_simple,
    "maj8_hard": run_maj8_hard,
    "ams_adapter_hard": run_ams_adapter_hard,
    "ams_adapter_wide": run_ams_adapter_wide,
}
