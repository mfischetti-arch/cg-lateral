"""Reproducible asset generator for:
'Consensus-Gated Lateral Prompting: What Actually Drives Multi-Agent Reasoning Gains?'

Reads ONLY verified local archives (SHA-256 checked) and generates:
  - paper/paper_metrics_verified.json
  - paper/tables/val_metrics.tex          (all prose numbers as LaTeX macros)
  - paper/tables/tab_headline_main.tex    (compact summary table for Section 4)
  - paper/tables/tab_app_full280.tex      (Appendix A1: full N=280 breakdown)
  - paper/tables/tab_app_mcnemar.tex      (Appendix A2: exact McNemar + Holm-Bonferroni)
  - paper/tables/tab_app_factorial_splits.tex (Appendix A3: 2x2 factorial & splits)
  - paper/tables/tab_app_frontier_arxiv.tex   (Appendix A4: bounded ArXivMath diagnostic)
  - paper/figures/fig1_glance_280.pdf     (Section 1.2 hero figure)
  - paper/figures/fig2_architecture.pdf   (Section 2 workflow schematic)
  - paper/figures/fig3_causal_contingency.pdf (Section 4 causal decomposition)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
TABLES_DIR = PAPER_DIR / "tables"
FIGS_DIR = PAPER_DIR / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)

ZIP_SUITE1 = ROOT / "runs" / "upscale_qwen35_9b_all140.zip"
ZIP_SUITE2 = ROOT / "runs" / "upscale_suite2_all280.zip"
ZIP_TRIAL123 = ROOT / "runs" / "upscale_trial123_qwen35_9b_2260.zip"
ZIP_TRIAL3B = ROOT / "runs" / "upscale_trial3b_q32b_prospective60_300.zip"
DATASET_PROSPECTIVE60 = ROOT / "cluster_upscale" / "confirm_prospective_n60.jsonl"
ZIP_HAIKU = ROOT / "runs" / "claude_haiku55_v21_full23.zip"
ZIP_SONNET = ROOT / "runs" / "claude_sonnet55_v21_full23.zip"
GPT61_RESULTS = ROOT / "runs" / "gpt61_cg_lateral_full23" / "results.jsonl"
GOLD_ARXIV = ROOT / "benchmark" / "gold_locked.json"
PREREG_DOC = ROOT / "docs" / "PREREGISTRATION_TRIAL123_2026-12-06.md"

# Curated portfolio of 28 open-problem instances archived on Zenodo
# (excluding independent re-proofs of previously settled cases and prior-art overlaps).
# Tuple fields: (idx, domain, short_title, source_tag, status_tag, wall_h, audits_models, po_tag, lean_scope, lean_thms, doi_id)
# lean_scope: Full = full discrete/combinatorial statement in Lean; Core = finite/algebraic certificate core (no Mathlib R);
#             Axiom = axiomatic 3-sphere interface + external Python RUP checker for binary DRAT proofs.
ZENODO_28_RECORDS: List[Tuple[int, str, str, str, str, float, str, str, str, str, str]] = [
    # --- 13 Closed Open-Problem Instances ---
    (1,  "Covering \\& Hadwiger Geom.",     "Optimal covering of the unit square by $8$ equal disks",                   "Covering lit.", "Closed",    3.8, "4 (G,A,O)", "Yes*", "Core",  "94",   "24991409"),
    (2,  "Covering \\& Hadwiger Geom.",     "Optimal covering of the unit square by $9$ equal disks",                   "Covering lit.", "Closed",    3.0, "4 (G,A,O)", "Yes*", "Core",  "100",  "24992239"),
    (3,  "Covering \\& Hadwiger Geom.",     "Optimal covering of the unit square by $10$ disks (30+ yr open)",         "Covering lit.", "Closed",    3.9, "4 (G,A,O)", "No",   "Core",  "134",  "24997291"),
    (4,  "Covering \\& Hadwiger Geom.",     "Optimal covering of equilateral triangle by $7$ equal disks",              "Covering lit.", "Closed",    5.3, "5 (G,A,O)", "Yes*", "Core",  "172",  "24992131"),
    (5,  "Covering \\& Hadwiger Geom.",     "Optimal covering of equilateral triangle by $8$ equal disks",              "Covering lit.", "Closed",    3.9, "4 (G,A,O)", "Yes*", "Core",  "118",  "24991495"),
    (6,  "Covering \\& Hadwiger Geom.",     "Optimal covering of regular pentagon by $6$ equal disks",                  "Covering lit.", "Closed",    2.4, "5 (G,A,O)", "No",   "Core",  "113",  "24995645"),
    (7,  "Covering \\& Hadwiger Geom.",     "Optimal covering of regular pentagon by $7$ equal disks (0-split)",        "Covering lit.", "Closed",    2.6, "4 (G,A,O)", "No",   "Core",  "95",   "24997967"),
    (8,  "Covering \\& Hadwiger Geom.",     "Optimal covering of regular hexagon by $8$ equal disks (0-split)",         "Covering lit.", "Closed",    2.6, "5 (G,A,O)", "No",   "Core",  "91",   "24996322"),
    (9,  "Covering \\& Hadwiger Geom.",     "Optimal covering of regular hexagon by $9$ equal disks (0-split)",         "Covering lit.", "Closed",    2.3, "4 (G,A,O)", "No",   "Core",  "92",   "24997086"),
    (10, "Covering \\& Hadwiger Geom.",     "Hadwiger simplices $\\Gamma_{n+3}(S^n)$ ($n\\ge 3$) \\& $\\Gamma_7(S^3)=7/11$", "Covering lit.", "Closed", 2.3, "3 (G,A,O)", "No", "Core", "216", "25008484"),
    (11, "Discrete \\& Convex Geometry",    "Packing $n=6$ unit regular hexagons (\\#6.35)",                            "AlphaEvolve",   "Closed",    1.7, "2 (G,A,O)", "Yes*", "Core",  "75",   "24987716"),
    (12, "Discrete \\& Convex Geometry",    "Packing $n=7$ unit regular hexagons (\\#6.35, v2)",                        "AlphaEvolve",   "Closed",    3.7, "5 (G,A,O)", "Yes*", "Core",  "76",   "24986200"),
    (13, "Analysis \\& Poly.\\ Ineq.",      "Primal Smale mean value conjecture at $d=6$ ($\\mathbb{Q}$-SOS)",          "AlphaEvolve",   "Closed",    1.6, "2 (G,A,O)", "Yes*", "Core",  "253",  "24988335"),
    # --- 15 Challenging Open Subcases, Auxiliary Bounds & Sharpened Constants ---
    (14, "Polyhedral \\& Comb.\\ Opt.",     "Hirsch bound $\\Delta(4,13)\\le 9$ (4-polytopes \\& 3-spheres)",          "Classical",     "Subcase",   4.4, "10 (A,O)",  "No",   "Axiom", "110$^{\\dagger}$", "24917813"),
    (15, "Extremal Combinatorics",          "Frankl union-closed conjecture at height 5 (v2)",                          "Classical",     "Subcase",  15.7, "3 (A,O)",   "Yes*", "Full",  "108*", "24956450"),
    (16, "Math.\\ Physics \\& Biology",     "Static vacuum Einstein $\\Lambda > 0$ (cubic horizon-flux bound)",         "Classical",     "Subcase",   6.7, "9 (A,O)",   "No",   "Core",  "40",   "24922006"),
    (17, "Extremal Combinatorics",          "Tuza's conjecture ($\\Delta(T(G))\\le 5$, link-block $\\le 13$ / cycles, v2)", "Classical", "Subcase", 10.6, "10 (G,A,O)","No",   "Full",  "64",   "24974344"),
    (18, "Extremal Combinatorics",          "Tutte's 3-flow conjecture (5-edge-cut shores $\\le 11$)",                  "Classical",     "Subcase",   6.3, "9 (A,O)",   "No",   "Full",  "95",   "24928913"),
    (19, "Polyhedral \\& Comb.\\ Opt.",     "Seymour's dyadic conjecture ($|S\\cap B|\\le 5$)",                         "Classical",     "Subcase",   3.7, "7 (A,O)",   "No",   "Full",  "50",   "24932330"),
    (20, "Math.\\ Physics \\& Biology",     "Conformally hyperbolic AdS Penrose ($C^1$ trace threshold)",               "Classical",     "Subcase",   4.4, "10 (A,O)",  "No",   "Core",  "39",   "24945423"),
    (21, "Polyhedral \\& Comb.\\ Opt.",     "Seymour's dyadic conjecture ($|S\\cap B|\\le 7$, rank $\\le 7$)",          "Classical",     "Subcase",   2.1, "5 (A,O)",   "No",   "Full",  "85",   "24956990"),
    (22, "Extremal Combinatorics",          "Frankl conjecture (3-set $T$ with $h(D_T)\\le 3$, unbounded $h^*$)",       "Classical",     "Subcase",   3.2, "6 (G,A,O)", "No",   "Full",  "58",   "24961207"),
    (23, "Polyhedral \\& Comb.\\ Opt.",     "Conforti--Cornu\\'ejols (rank $\\le 3, \\tau\\le 2$, star-MFMC, 2-sum)",  "Classical",     "Subcase",   5.9, "6 (G,A,O)", "No",   "Full",  "92",   "24968574"),
    (24, "Polyhedral \\& Comb.\\ Opt.",     "Hirsch bound $\\Delta(4,14)\\le 10$ (4-polytopes \\& 3-spheres)",         "Classical",     "Subcase",   3.6, "6 (G,A,O)", "No",   "Axiom", "171$^{\\dagger}$", "24970388"),
    (25, "Math.\\ Physics \\& Biology",     "Dual-site phosphorylation unbounded multistability",                       "Classical",     "Subcase",   7.1, "8 (G,A,O)", "No",   "Core",  "74",   "24972589"),
    (26, "Extremal Combinatorics",          "Earth--Moon biplanar graphs ($i_3(G)\\le 1 \\Rightarrow \\chi(G)\\le 9$)", "FrontierMath",  "Subcase",   3.8, "10 (G,A,O)","No",   "Full",  "103",  "24973798"),
    (27, "Discrete \\& Convex Geometry",    "Szemer\\'edi--Trotter incidence lower-bound constant (\\#6.56, v2)",       "AlphaEvolve",   "Subcase",   4.8, "7 (G,A,O)", "Yes*", "Core",  "80",   "24985483"),
    (28, "Analysis \\& Poly.\\ Ineq.",      "Rudin polynomials on $\\mathbb{S}^d$ (low-degree bounds, v2)",             "AlphaEvolve",   "Subcase",   5.9, "8 (G,A,O)", "Yes*", "Core",  "129",  "24985988"),
]

# Ten additional Zenodo preprints archived during broader exploratory runs and excluded
# from the 28-instance curated portfolio due to prior-art overlap, independent re-proofs, or limited scope.
EXCLUDED_10_RECORDS: List[Tuple[int, str, str, str, str]] = [
    (1,  "CRNT global attractor ($n=4$, 3+3 linkage, 29{,}700 nets)",         "Classical",     "24946424", "Prior-art overlap (weakly reversible persistence)"),
    (2,  "CRNT global attractor ($n=4$, 4+2 linkage, 43{,}770 nets)",         "Classical",     "24953394", "Prior-art overlap (weakly reversible persistence)"),
    (3,  "CRNT global attractor ($n=4$, (3,2,2) linkage, 425{,}355 nets)",    "Classical",     "24960912", "Prior-art overlap (weakly reversible persistence)"),
    (4,  "Metric TSP $4/3$ gap (half-integral $\\le n+10$ edges, v3)",        "Classical",     "24971816", "Prior-art overlap with adjacent public preprint"),
    (5,  "Benguria--Loss ovals projection-averaging constant",                "AlphaEvolve",   "24985240", "Prior-art overlap (November 2026 preprint)"),
    (6,  "Erd\\H{o}s problem \\#324 (polynomial Sidon, limited regime)",       "FrontierMath",  "24985373", "Limited-scope note (partial regime only)"),
    (7,  "Sphere volume $C(10)$ upper-bound certification (v2)",              "AlphaEvolve",   "24986316", "Independent re-proof of known bound; no Lean 4"),
    (8,  "3D moving sofa conditional upper-bound proof (v2)",                 "AlphaEvolve",   "24986450", "Conditional / superseded bound; no Lean 4"),
    (9,  "Primal Smale mean value conjecture at $d=5$ ($\\mathbb{Q}$-SOS)",   "AlphaEvolve",   "24987885", "Independent re-proof of settled $d=5$ case"),
    (10, "Optimal covering of the unit square by $6$ equal disks",            "Covering lit.", "24989362", "Independent re-proof of settled case (2019)"),
]


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def mcnemar_exact(map_a: Dict[str, dict], map_b: Dict[str, dict]) -> Dict[str, Any]:
    pids = sorted(set(map_a) & set(map_b))
    n = len(pids)
    both = sum(1 for p in pids if map_a[p]["correct"] and map_b[p]["correct"])
    a_only = sum(1 for p in pids if map_a[p]["correct"] and not map_b[p]["correct"])
    b_only = sum(1 for p in pids if not map_a[p]["correct"] and map_b[p]["correct"])
    nd = a_only + b_only
    if nd == 0:
        pval = 1.0
    else:
        k = min(a_only, b_only)
        pval = min(1.0, 2.0 * sum(math.comb(nd, i) for i in range(k + 1)) / (2 ** nd))
    delta_pp = 100.0 * (a_only - b_only) / n if n else 0.0
    if n > 0:
        rng = np.random.default_rng(20261206)
        probs = [a_only / n, b_only / n, max(0.0, 1.0 - (a_only + b_only) / n)]
        draws = rng.multinomial(n, probs, size=20000)
        d_boot = 100.0 * (draws[:, 0] - draws[:, 1]) / n
        ci_lo, ci_hi = float(np.quantile(d_boot, 0.025)), float(np.quantile(d_boot, 0.975))
    else:
        ci_lo, ci_hi = 0.0, 0.0
    return {
        "n": n,
        "both": both,
        "a_only": a_only,
        "b_only": b_only,
        "delta_pp": round(delta_pp, 2),
        "ci_lo_pp": round(ci_lo, 1),
        "ci_hi_pp": round(ci_hi, 1),
        "p": pval,
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda t: t[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pv) in enumerate(indexed):
        val = min(1.0, pv * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    return f"{p:.4f}"


def fmt_p_short(p: float) -> str:
    if p < 1e-4:
        return "$p < 10^{-4}$"
    if p < 0.001:
        return f"$p = {p:.4f}$"
    return f"$p = {p:.3f}$"


# ---------------------------------------------------------------------------
# Data loading from verified archives
# ---------------------------------------------------------------------------

def load_all_upscale() -> Tuple[Dict[str, Dict[str, Dict[str, dict]]], Dict[str, str]]:
    data: Dict[str, Dict[str, Dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    lcb_diff: Dict[str, str] = {}

    with zipfile.ZipFile(ZIP_SUITE1, "r") as z1:
        for name in z1.namelist():
            if not name.endswith(".jsonl"):
                continue
            for line in z1.read(name).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                suite = "math80_9b" if "math80" in name else ("lcb60_9b" if "lcb60" in name else "other")
                data[suite][r["arm"]][r["problem_id"]] = r

    with zipfile.ZipFile(ZIP_SUITE2, "r") as z2:
        for name in z2.namelist():
            if name == "datasets/lcb_v6_n60.jsonl":
                for line in z2.read(name).decode("utf-8").splitlines():
                    if line.strip():
                        obj = json.loads(line)
                        lcb_diff[obj["problem_id"]] = str(obj.get("difficulty", ""))
                continue
            if not name.endswith(".jsonl") or name.startswith("datasets/"):
                continue
            if "math80_ams_patched" in name:
                suite = "math80_9b"
            elif "lcb60_ams_patched" in name or "lcb60_v22_ablation" in name:
                suite = "lcb60_9b"
            elif "u3_qwen3_32b_fp8_math80" in name:
                suite = "math80_32b"
            elif "u4_qwen35_9b_confirm60" in name:
                suite = "confirm60_9b"
            else:
                continue
            for line in z2.read(name).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                data[suite][r["arm"]][r["problem_id"]] = r

    return data, lcb_diff


def summarize_arm_map(arm_map: Dict[str, dict]) -> Dict[str, Any]:
    n = len(arm_map)
    k = sum(1 for r in arm_map.values() if r["correct"])
    w1 = sum(1 for r in arm_map.values() if r.get("wave1_correct"))
    calls = sum(r.get("calls_used", 0) for r in arm_map.values()) / max(1, n)
    out_t = sum(r.get("output_tokens_used", 0) for r in arm_map.values()) / max(1, n)
    tot_t = sum(r.get("tokens_used", 0) for r in arm_map.values()) / max(1, n)
    wall = sum(r.get("wall_clock_s", 0.0) for r in arm_map.values()) / max(1, n)
    lo, hi = wilson_ci(k, n)

    # Trace statistics (critic call share, W1->final regressions, W2 rescues, early stops)
    tot_role_calls = 0
    critic_role_calls = 0
    early_stops = 0
    w1_ok_fin_fail = 0
    w1_fail_fin_ok = 0
    overshoot_320k = 0
    max_tot_tok = 0
    for r in arm_map.values():
        toks = int(r.get("tokens_used", 0) or 0)
        if toks > 320000:
            overshoot_320k += 1
        if toks > max_tot_tok:
            max_tot_tok = toks
        diag = r.get("diagnostics") or {}
        if diag.get("early_stop"):
            early_stops += 1
        if r.get("wave1_correct") and not r["correct"]:
            w1_ok_fin_fail += 1
        if (not r.get("wave1_correct")) and r["correct"]:
            w1_fail_fin_ok += 1
        for tr in diag.get("trace") or []:
            role = str(tr.get("role", ""))
            tot_role_calls += 1
            if any(tok in role for tok in ("falsifier", "judge", "auditor", "verifier")):
                critic_role_calls += 1

    return {
        "k": k,
        "n": n,
        "acc": round(100.0 * k / max(1, n), 2),
        "ci_lo": round(lo, 1),
        "ci_hi": round(hi, 1),
        "w1_k": w1,
        "w1_acc": round(100.0 * w1 / max(1, n), 2),
        "calls": round(calls, 2),
        "out_tok": round(out_t, 0),
        "tot_tok": round(tot_t, 0),
        "wall_s": round(wall, 1),
        "overshoot_320k": overshoot_320k,
        "max_tot_tok": max_tot_tok,
        "early_stops": early_stops,
        "w1_ok_fin_fail": w1_ok_fin_fail,
        "w1_fail_fin_ok": w1_fail_fin_ok,
        "critic_calls": critic_role_calls,
        "total_trace_calls": tot_role_calls,
        "critic_share_pct": round(100.0 * critic_role_calls / max(1, tot_role_calls), 1) if tot_role_calls else 0.0,
    }


def load_arxiv_diagnostics() -> Dict[str, Any]:
    gold = json.loads(GOLD_ARXIV.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}
    for label, zpath in (("haiku55", ZIP_HAIKU), ("sonnet55", ZIP_SONNET)):
        with zipfile.ZipFile(zpath, "r") as zf:
            g_name = next(n for n in zf.namelist() if n.endswith("graded_results_llm.json"))
            r_name = next(n for n in zf.namelist() if n.endswith("results.jsonl"))
            graded = json.loads(zf.read(g_name).decode("utf-8"))
            rows = graded.get("rows") or graded.get("results") or []
            res_rows = [json.loads(l) for l in zf.read(r_name).decode("utf-8").splitlines() if l.strip()]
            res_by_key = {(r["problem_id"], r["arm"]): r for r in res_rows}
            by_arm: Dict[str, List[dict]] = defaultdict(list)
            for row in rows:
                by_arm[row["arm"]].append(row)
            arm_stats = {}
            for arm, lst in sorted(by_arm.items()):
                n = len(lst)
                right = sum(1 for x in lst if x.get("llm_final_right"))
                solved = sum(1 for x in lst if x.get("llm_final_solved"))
                usd = sum(res_by_key.get((x["problem_id"], arm), {}).get("total_ams_usd", 0.0) for x in lst) / max(1, n)
                calls = sum(res_by_key.get((x["problem_id"], arm), {}).get("total_calls", 0) for x in lst) / max(1, n)
                arm_stats[arm] = {
                    "n": n,
                    "right": right,
                    "right_pct": round(100.0 * right / max(1, n), 1),
                    "solved": solved,
                    "solved_pct": round(100.0 * solved / max(1, n), 1),
                    "usd": round(usd, 2),
                    "calls": round(calls, 1),
                }
            out[label] = arm_stats

    # Partial gpt-6.1-sol diagnostic (false-consensus early-stop failure mode)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from benchmark.grader import grade_pair

    g_map = {p["problem_id"]: p for p in gold["problems"]}
    g_rows = [json.loads(l) for l in GPT61_RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()] if GPT61_RESULTS.exists() else []
    g_lat = [r for r in g_rows if r["arm"] == "lateral_v22"]
    graded_lat = []
    for r in g_lat:
        gold_ans = g_map[r["problem_id"]]["gold_answer"]
        gr = grade_pair(r.get("final_answer"), gold_ans)
        graded_lat.append((r, bool(gr.correct)))
    right_lat = sum(1 for _, ok in graded_lat if ok)
    g_strong_early = sum(1 for r, ok in graded_lat if (not ok) and r.get("stop_reason") == "w1_strong_consensus_verified")
    g_mod_early = sum(1 for r, ok in graded_lat if (not ok) and r.get("stop_reason") == "w1_moderate_consensus_verified")
    ams_slice = [g_map[r["problem_id"]]["ams_full_prover"] for r in g_lat if r["problem_id"] in g_map]
    ams_slice_usd = sum(float(x.get("cost_usd", 0.0)) for x in ams_slice) / max(1, len(ams_slice))
    ams_slice_turns = sum(float(x.get("api_responses_total", x.get("api_responses", 0.0))) for x in ams_slice) / max(1, len(ams_slice))
    out["gpt61_partial"] = {
        "n_lateral": len(g_lat),
        "problem_ids": [r["problem_id"] for r in g_lat],
        "right_lateral": right_lat,
        "proof_graded": False,
        "solved_lateral": None,
        "early_stopped_wrong": g_strong_early + g_mod_early,
        "strong_early_wrong": g_strong_early,
        "moderate_early_wrong": g_mod_early,
        "mean_usd": round(sum(r.get("total_ams_usd", 0.0) for r in g_lat) / max(1, len(g_lat)), 2),
        "mean_calls": round(sum(r.get("total_calls", 0) for r in g_lat) / max(1, len(g_lat)), 1),
        "ams_solved_on_same_slice": sum(1 for x in ams_slice if x.get("solved")),
        "ams_usd_on_same_slice": round(ams_slice_usd, 2),
        "ams_turns_on_same_slice": round(ams_slice_turns, 1),
    }
    return out


def clustered_sign_flip_p(
    raw: Dict[str, Dict[str, Dict[str, dict]]],
    arm_a: str,
    arm_b: str,
    suites: Sequence[str] = ("math80_9b", "confirm60_9b", "lcb60_9b", "math80_32b"),
    drop_confirm_dups: bool = True,
    n_perm: int = 100000,
) -> Dict[str, Any]:
    """Problem-clustered sign-flip test + cluster-paired 95% bootstrap CI."""
    dups = {"aime_2026_I_10", "aime_2026_I_13"} if drop_confirm_dups else set()
    cluster_diffs: Dict[str, int] = defaultdict(int)
    cluster_sizes: Dict[str, int] = defaultdict(int)
    n_evals = 0
    for sk in suites:
        for pid in sorted(set(raw[sk][arm_a]) & set(raw[sk][arm_b])):
            if sk == "confirm60_9b" and pid in dups:
                continue
            n_evals += 1
            cid = f"matharena::{pid}" if sk in ("math80_9b", "math80_32b") else f"{sk}::{pid}"
            da = 1 if raw[sk][arm_a][pid]["correct"] else 0
            db = 1 if raw[sk][arm_b][pid]["correct"] else 0
            cluster_diffs[cid] += (da - db)
            cluster_sizes[cid] += 1

    cids = sorted(cluster_diffs.keys())
    c_diffs_all = np.array([cluster_diffs[c] for c in cids], dtype=np.int64)
    c_sizes_all = np.array([cluster_sizes[c] for c in cids], dtype=np.int64)
    diffs = c_diffs_all[c_diffs_all != 0]
    obs = int(diffs.sum())
    n_clusters = len(cids)
    rng = np.random.default_rng(20261206)
    if len(diffs) == 0:
        pval = 1.0
    else:
        signs = rng.choice(np.array([-1, 1], dtype=np.int64), size=(n_perm, len(diffs)))
        perm_sums = np.abs(signs @ diffs)
        pval = float((np.sum(perm_sums >= abs(obs)) + 1) / (n_perm + 1))

    # Cluster-paired 95% bootstrap CI
    if n_clusters > 0:
        idx = rng.integers(0, n_clusters, size=(20000, n_clusters))
        b_num = c_diffs_all[idx].sum(axis=1)
        b_den = c_sizes_all[idx].sum(axis=1)
        b_pp = 100.0 * b_num / np.maximum(1, b_den)
        ci_lo, ci_hi = float(np.quantile(b_pp, 0.025)), float(np.quantile(b_pp, 0.975))
    else:
        ci_lo, ci_hi = 0.0, 0.0
    return {
        "n_evals": n_evals,
        "n_clusters": n_clusters,
        "nonzero_clusters": int(len(diffs)),
        "net_diff": obs,
        "delta_pp": round(100.0 * obs / max(1, n_evals), 2),
        "ci_lo_pp": round(ci_lo, 1),
        "ci_hi_pp": round(ci_hi, 1),
        "p_clustered": pval,
    }


# ---------------------------------------------------------------------------
# Figure styling (clean AMS-blog / publication editorial style)
# ---------------------------------------------------------------------------

PALETTE = {
    "naive_pass1": "#94A3B8",          # Slate gray
    "naive_maj_k": "#64748B",          # Steel slate
    "ams_adapter_patched": "#D97706",  # Warm amber
    "lateral_no_po_no_taboo": "#CBD5E1",
    "lateral_v2": "#7C3AED",           # Muted violet (ablation only)
    "lateral_v22_no_prov": "#0F766E",  # Deep teal (CG-Direct)
    "lateral_v22": "#1D4ED8",          # Royal blue (CG-Lateral)
}

ARM_LABEL = {
    "naive_pass1": "Pass@1",
    "naive_maj_k": "Maj@8",
    "ams_adapter_patched": "AMS-Adapter",
    "lateral_no_po_no_taboo": "Ungated-Direct",
    "lateral_v2": "Ungated-Lateral",
    "lateral_v22_no_prov": "CG-Direct",
    "lateral_v22": "CG-Lateral",
}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIGS_DIR / f"_preview_{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def make_fig1_glance(metrics: Dict[str, Any]) -> None:
    """Hero figure for Section 1.2 'Main Findings at a Glance' (AMS editorial style)."""
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.15), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    # --- Panel A: Grouped bar chart across 4 testbeds + Pooled N=280 ---
    groups = [
        ("math80_9b", "MathArena\nQwen3.5-9B\n(N=80)"),
        ("confirm60_9b", "Confirm60\nQwen3.5-9B\n(N=60)"),
        ("lcb60_9b", "LiveCodeBench\nQwen3.5-9B\n(N=60)"),
        ("math80_32b", "MathArena\nQwen3-32B-FP8\n(N=80)"),
        ("pooled_280", "Pooled\nAll Suites\n(N=280)"),
    ]
    arms = ["naive_pass1", "naive_maj_k", "ams_adapter_patched", "lateral_v22_no_prov", "lateral_v22"]
    x = np.arange(len(groups), dtype=float)
    x[-1] += 0.25  # visual breathing room before Pooled summary
    width = 0.155

    # Subtle shaded card behind Pooled (N=280)
    ax1.axvspan(x[-1] - 0.48, x[-1] + 0.48, color="#F1F5F9", zorder=0, lw=0)
    ax1.axvline(x[-2] + 0.52, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)

    for idx, arm in enumerate(arms):
        vals = []
        for gkey, _ in groups:
            src = metrics["pooled"]["all_280"]["arms"] if gkey == "pooled_280" else metrics["suites"][gkey]
            vals.append(src[arm]["acc"])
        offsets = x + (idx - 2) * width
        bars = ax1.bar(
            offsets,
            vals,
            width=width * 0.92,
            color=PALETTE[arm],
            label=ARM_LABEL[arm],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        # Annotate all bars in Pooled, and top/AMS bars in individual suites cleanly
        for g_i, (bar, v) in enumerate(zip(bars, vals)):
            if g_i == len(groups) - 1 or arm in ("ams_adapter_patched", "lateral_v22_no_prov", "lateral_v22"):
                weight = "bold" if arm in ("lateral_v22_no_prov", "lateral_v22") else "normal"
                fs = 7.1 if g_i < len(groups) - 1 else 7.3
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.5,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=fs,
                    fontweight=weight,
                    color="#0F172A" if weight == "bold" else "#475569",
                    rotation=90,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in groups], fontsize=8.3)
    ax1.set_ylabel("Solve Accuracy (%)")
    ax1.set_ylim(0, 102)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Accuracy across four testbeds and pooled N = 280", loc="left", pad=10)
    ax1.legend(loc="upper left", ncol=3, fontsize=8.0, columnspacing=1.0, handlelength=1.2)

    # --- Panel B: Accuracy vs. Wall-Clock Latency Pareto Frontier (Pooled N=280) ---
    p280 = metrics["pooled"]["all_280"]["arms"]
    # Pareto frontier points: Pass@1 -> Maj@8 -> CG-Lateral -> CG-Direct
    pareto_arms = ["naive_pass1", "naive_maj_k", "lateral_v22", "lateral_v22_no_prov"]
    px = [p280[a]["wall_s"] for a in pareto_arms]
    py = [p280[a]["acc"] for a in pareto_arms]
    ax2.plot(px, py, linestyle="--", color="#94A3B8", linewidth=1.2, zorder=2, label="Empirical Pareto frontier")

    label_offsets = {
        "naive_pass1": (16, -12),
        "naive_maj_k": (-108, -8),
        "ams_adapter_patched": (-34, -30),
        "lateral_v22": (-108, 12),
        "lateral_v22_no_prov": (12, 10),
    }
    for arm in arms:
        d = p280[arm]
        size = (d["out_tok"] / 1000.0) * 2.1
        edge = "#0F172A" if arm in ("lateral_v22", "lateral_v22_no_prov") else "white"
        lw = 1.4 if arm in ("lateral_v22", "lateral_v22_no_prov") else 0.9
        ax2.scatter(
            d["wall_s"],
            d["acc"],
            s=size,
            color=PALETTE[arm],
            edgecolors=edge,
            linewidths=lw,
            zorder=4,
        )
        dx, dy = label_offsets[arm]
        tok_k = d["out_tok"] / 1000.0
        txt = f"{ARM_LABEL[arm]}\n{d['acc']:.1f}% ({tok_k:.0f}k out)"
        ax2.annotate(
            txt,
            (d["wall_s"], d["acc"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if arm in ("lateral_v22", "lateral_v22_no_prov") else "normal",
            color="#0F172A" if arm in ("lateral_v22", "lateral_v22_no_prov") else "#334155",
            arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.7),
        )

    ax2.set_xlabel("Mean Wall-Clock Time per Problem (s)")
    ax2.set_ylabel("Pooled Accuracy (%, N = 280)")
    ax2.set_xlim(200, 1650)
    ax2.set_ylim(24, 53.5)
    ax2.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Accuracy vs. mean wall-clock latency (N = 280)", loc="left", pad=10)

    save_fig(fig, "fig1_glance_280")


def make_fig2_architecture() -> None:
    """Clean editorial workflow schematic of CG-Lateral for Section 2."""
    setup_mpl()
    fig, ax = plt.subplots(figsize=(11.4, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#0F172A", body_color="#334155", fs_t=8.6, fs_b=7.5):
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=title_color, zorder=4)
        if body:
            ax.text(x + w / 2, y + h - 5.1, body, ha="center", va="top", fontsize=fs_b, color=body_color, linespacing=1.28, zorder=4)

    def arrow(x1, y1, x2, y2, color="#475569", label="", lx=None, ly=None, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=1.3, zorder=5
        )
        ax.add_patch(arr)
        if label:
            ax.text(
                lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2 + 1.1,
                label, ha="center", va="center", fontsize=7.2, fontweight="bold", color=color, zorder=6
            )

    # Wave 1
    box(
        0.8, 16.5, 19.6, 22.0,
        "Wave 1: 4 Parallel Solvers",
        "1. Direct-1 (independent)\n"
        "2. Direct-2 (independent)\n"
        "3. Blind PO + Orthogonal Lens\n"
        "4. Computational Mimic (Python)\n\n"
        "(CG-Direct: 4 Direct solvers)",
        fc="#EFF6FF", ec="#1D4ED8", title_color="#1E3A8A", fs_t=8.3, fs_b=7.3
    )

    # Consensus Gate
    box(
        23.4, 18.5, 17.6, 18.0,
        "Consensus Gate (0 calls)",
        "Normalize & count votes\n\n"
        "Strong: >=3/4 (or >=2 pass)\n"
        "Moderate: 2/4 (or 1 pass)\n"
        "Split / Stall: <=1/4",
        fc="#F8FAFC", ec="#475569", title_color="#0F172A", fs_t=8.0, fs_b=7.2
    )
    arrow(20.6, 27.5, 23.2, 27.5)

    # Fast-path Early Stop (top right)
    box(
        50.8, 32.0, 22.4, 11.5,
        "Fast Path: Early Stop (5 calls)",
        "Strong: 1 Fresh Auditor (stop unless\n"
        "refuted). Moderate: Blind F+J (stop if\n"
        "leader unrefuted and S5 >= 7/10).",
        fc="#ECFDF5", ec="#0F766E", title_color="#065F46", fs_t=8.3, fs_b=7.1
    )
    arrow(41.2, 32.0, 50.6, 37.5, color="#0F766E", label="Gate\nPass", lx=45.3, ly=37.0)

    # Wave 2 Escape (middle right)
    box(
        50.8, 12.5, 22.4, 17.5,
        "Wave 2: Black-Hole Escape",
        "4 Parallel Solvers (8 total shots)\n"
        "1. Tabu Escape (forbid top-7 terms)\n"
        "2. Two-Stage Seed Incubation (PO)\n"
        "3. Anti-Prover (refute or close gap)\n"
        "4. Lateral Crossover (anonymized)",
        fc="#FEF3C7", ec="#D97706", title_color="#92400E", fs_t=8.3, fs_b=7.2
    )
    arrow(41.2, 23.5, 50.6, 21.2, color="#B45309", label="Split /\nRefuted", lx=45.6, ly=19.2)

    # Cross-Wave Arbitration (far right)
    box(
        76.6, 16.5, 22.6, 21.5,
        "Cross-Wave Arbitration",
        "Pool all <=8 candidates (W1+W2)\n"
        "Demote counterexample-refuted\n\n"
        "1. Blind Shuffled Falsifier+Judge\n"
        "2. Math: protect >=3 votes;\n"
        "   Code: rank by public tests + F+J\n"
        "3. Fresh Counterexample Auditor",
        fc="#EFF6FF", ec="#1D4ED8", title_color="#1E3A8A", fs_t=8.3, fs_b=7.1
    )
    arrow(73.4, 21.5, 76.4, 26.5, color="#1D4ED8")

    # Bottom discipline banner: Answer Quarantine vs. Method Tabu
    box(
        0.8, 1.0, 98.4, 9.2,
        "Core Verification Discipline: Answer Quarantine vs. Method Tabu (Mitigating the No-Retry Trap)",
        "Answer Quarantine (demotion): triggered ONLY by a model-reported counterexample or failed public test.\n"
        "Method Tabu (prompt instruction): proof gaps discourage recurring Wave-1 terms, NEVER banning an unrefuted answer.",
        fc="#F1F5F9", ec="#64748B", title_color="#0F172A", fs_t=8.2, fs_b=7.3
    )

    save_fig(fig, "fig2_architecture")


def make_fig3_causal_contingency(metrics: Dict[str, Any]) -> None:
    """Two-panel causal decomposition and domain/model contingency plot for Section 4."""
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.25), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    fig.subplots_adjust(wspace=0.58)

    # --- Panel A: Paired 2x2 Architectural Comparison on Qwen3.5-9B (N=140: Math80 + LCB60) ---
    f140 = metrics["pooled"]["factorial_140"]["arms"]
    f_arms = ["lateral_no_po_no_taboo", "lateral_v2", "lateral_v22_no_prov", "lateral_v22"]
    f_labels = ["Ungated\nDirect", "Ungated\nLateral (PO)", "CG-Direct\n(CG pkg, no PO)", "CG-Lateral\n(CG pkg + PO)"]
    f_vals = [f140[a]["acc"] for a in f_arms]
    f_cols = ["#CBD5E1", "#8B5CF6", PALETTE["lateral_v22_no_prov"], PALETTE["lateral_v22"]]

    x = np.arange(4)
    bars = ax1.bar(x, f_vals, width=0.56, color=f_cols, edgecolor="white", linewidth=0.8, zorder=3)
    for bar, v, a in zip(bars, f_vals, f_arms):
        k = f140[a]["k"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.9,
            f"{v:.1f}%\n({k}/140)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if "v22" in a else "normal",
            color="#0F172A",
        )

    # Bracket highlighting CG architectural package lift (+9.3 pp, p=0.007)
    y_br = 54.0
    ax1.plot([0, 0, 2, 2], [51.8, y_br, y_br, 51.8], color="#0F766E", lw=1.3)
    ax1.text(1.0, y_br + 1.0, "CG Package: +9.3 pp (p = 0.007)", ha="center", va="bottom",
             fontsize=8.0, fontweight="bold", color="#0F766E")

    # Small note for PO effect with gating
    ax1.plot([2, 2, 3, 3], [48.2, 49.4, 49.4, 48.2], color="#475569", lw=1.0)
    ax1.text(2.5, 49.8, "-1.4 pp (n.s.)", ha="center", va="bottom", fontsize=7.3, color="#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels(f_labels, fontsize=8.3)
    ax1.set_ylabel("Pooled Accuracy (%, N = 140)")
    ax1.set_ylim(0, 61)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Paired 2×2 architectural comparison (9B, N = 140)", loc="left", pad=10)

    # --- Panel B: Marginal Effect of Automated PO/Taboo (CG-Lateral minus CG-Direct) ---
    rows = [
        ("Confirm60 (9B, Math)", metrics["suites"]["confirm60_9b"]),
        ("MathArena (9B, Math)", metrics["suites"]["math80_9b"]),
        ("Pooled All Suites (N=280)", metrics["pooled"]["all_280"]["arms"]),
        ("MathArena (32B-FP8, Math)", metrics["suites"]["math80_32b"]),
        ("LiveCodeBench (9B, Code)", metrics["suites"]["lcb60_9b"]),
    ]
    y = np.arange(len(rows))[::-1]
    deltas = []
    tok_deltas = []
    for _, src in rows:
        d_acc = src["lateral_v22"]["acc"] - src["lateral_v22_no_prov"]["acc"]
        d_tok = 100.0 * (src["lateral_v22"]["out_tok"] - src["lateral_v22_no_prov"]["out_tok"]) / src["lateral_v22_no_prov"]["out_tok"]
        deltas.append(d_acc)
        tok_deltas.append(d_tok)

    colors_b = ["#1D4ED8" if d > 0 else ("#64748B" if "Pooled" in r[0] else "#DC2626") for d, r in zip(deltas, rows)]
    ax2.axvline(0.0, color="#0F172A", linewidth=1.0, zorder=2)
    hbars = ax2.barh(y, deltas, height=0.52, color=colors_b, alpha=0.88, edgecolor="white", zorder=3)

    for yi, (d_acc, d_tok) in zip(y, zip(deltas, tok_deltas)):
        if d_acc >= 0:
            ax2.text(d_acc + 0.25, yi, f"{d_acc:+.1f} pp", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1E3A8A")
        else:
            ax2.text(d_acc - 0.25, yi, f"{d_acc:+.1f} pp", va="center", ha="right", fontsize=8.0, fontweight="bold", color="#991B1B")
        # Token saving column on right margin (teal for savings, amber for increase)
        tok_col = "#0F766E" if d_tok <= 0 else "#B45309"
        ax2.text(6.9, yi, f"{d_tok:+.1f}% tok", va="center", ha="left", fontsize=7.6, color=tok_col, fontweight="bold")

    ax2.text(6.9, len(rows) - 0.52, "Output\ntokens", va="bottom", ha="left", fontsize=7.4, fontweight="bold", color="#334155")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.2)
    ax2.set_xlabel("Accuracy Delta: CG-Lateral minus CG-Direct (pp)")
    ax2.set_xlim(-9.6, 11.4)
    ax2.set_ylim(-0.6, len(rows) - 0.1)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Marginal effect of automated PO/Tabu prompts", loc="left", pad=10)

    save_fig(fig, "fig3_causal_contingency")


def load_trial123_metrics() -> Dict[str, Any]:
    """Load and compute all Trial 1 (early-stop isolation), Trial 2 (160k & 320k
    strict hard-budget comparison), Trial 3a (preregistered ConfirmProspective60 on Qwen3.5-9B),
    and Trial 3b (preregistered ConfirmProspective60 on Qwen3-32B-FP8) statistics
    deterministically from ZIP_TRIAL123 (2,260 rows) and ZIP_TRIAL3B (300 rows)."""
    passes: Dict[str, Dict[str, Dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    total_rows_9b = 0
    with zipfile.ZipFile(ZIP_TRIAL123) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".jsonl"):
                continue
            pname = name.split("/")[0]
            for line in zf.read(name).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                passes[pname][r["arm"]][r["problem_id"]] = r
                total_rows_9b += 1

    total_rows_32b = 0
    with zipfile.ZipFile(ZIP_TRIAL3B) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".jsonl"):
                continue
            pname = name.split("/")[0]
            for line in zf.read(name).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                passes[pname][r["arm"]][r["problem_id"]] = r
                total_rows_32b += 1

    expected = {
        "t12_math80_cap320k": 560,
        "t12_math80_cap160k": 560,
        "t12_lcb60_cap320k": 420,
        "t12_lcb60_cap160k": 420,
        "t3_prospective60_cap320k": 300,
        "t3b_q32b_prospective60_cap320k": 300,
    }
    for pname, exp_n in expected.items():
        got_n = sum(len(m) for m in passes[pname].values())
        assert got_n == exp_n, f"{pname}: expected {exp_n}, got {got_n}"
    assert total_rows_9b == 2260, f"Expected 2260 9B rows, got {total_rows_9b}"
    assert total_rows_32b == 300, f"Expected 300 32B rows, got {total_rows_32b}"
    total_rows = total_rows_9b + total_rows_32b

    def summarize_hard_map(pmap: Dict[str, dict], cap: int, use_early_on: bool = False) -> Dict[str, Any]:
        rows = list(pmap.values())
        n = len(rows)
        if use_early_on:
            k = sum(1 for r in rows if bool(r["paired_early_on"]["correct"]))
            tot_toks = [int(r["paired_early_on"]["budget_snapshot"]["tokens_used"]) for r in rows]
            out_toks = [int(r["paired_early_on"]["budget_snapshot"]["output_tokens_used"]) for r in rows]
            sol_walls = [float(r["paired_early_on"]["early_wall_s"]) for r in rows]
            api_s = [float(r["paired_early_on"]["budget_snapshot"].get("llm_api_s", 0.0)) for r in rows]
            py_s = [float(r["paired_early_on"]["budget_snapshot"].get("python_tool_s", 0.0)) for r in rows]
            pub_s = [float(r["paired_early_on"]["budget_snapshot"].get("public_test_s", 0.0)) for r in rows]
            post_s = [float(r.get("timing_breakdown", {}).get("posthoc_grading_s", 0.0)) for r in rows]
            calls = [int(r["paired_early_on"]["budget_snapshot"].get("calls_used", 0)) for r in rows]
            overshoots = sum(1 for t in tot_toks if t > cap)
        else:
            k = sum(1 for r in rows if bool(r["correct"]))
            tot_toks = [int(r["tokens_used"]) for r in rows]
            out_toks = [int(r["output_tokens_used"]) for r in rows]
            sol_walls = [float(r.get("timing_breakdown", {}).get("solver_wall_s", r["wall_clock_s"])) for r in rows]
            api_s = [float(r.get("timing_breakdown", {}).get("llm_api_s", 0.0)) for r in rows]
            py_s = [float(r.get("timing_breakdown", {}).get("python_tool_s", 0.0)) for r in rows]
            pub_s = [float(r.get("timing_breakdown", {}).get("public_test_s", 0.0)) for r in rows]
            post_s = [float(r.get("timing_breakdown", {}).get("posthoc_grading_s", 0.0)) for r in rows]
            calls = [int(r["calls_used"]) for r in rows]
            overshoots = sum(1 for t in tot_toks if t > cap)
        lo, hi = wilson_ci(k, n)
        return {
            "n": n,
            "k": k,
            "acc": round(100.0 * k / n, 2),
            "wilson_lo": round(lo, 1),
            "wilson_hi": round(hi, 1),
            "calls": round(sum(calls) / n, 2),
            "tot_tok": round(sum(tot_toks) / n, 1),
            "out_tok": round(sum(out_toks) / n, 1),
            "max_tot_tok": max(tot_toks),
            "solver_wall_s_raw": sum(sol_walls) / n,
            "solver_wall_s": round(sum(sol_walls) / n, 1),
            "llm_api_s_raw": sum(api_s) / n,
            "llm_api_s": round(sum(api_s) / n, 1),
            "python_tool_s": round(sum(py_s) / n, 2),
            "public_test_s": round(sum(pub_s) / n, 2),
            "posthoc_grading_s": round(sum(post_s) / n, 2),
            "overshoots": overshoots,
        }

    def early_on_bool_map(pmap: Dict[str, dict]) -> Dict[str, dict]:
        return {pid: {"correct": bool(r["paired_early_on"]["correct"])} for pid, r in pmap.items()}

    # --- Trial 1: Pure Early-Stop Isolation (paired shared Wave 1, 320k hard) ---
    trial1: Dict[str, Any] = {}
    for variant, arm_key in [("cg_direct", "cg_direct_paired_gate"), ("cg_lateral", "cg_lateral_paired_gate")]:
        m_map = passes["t12_math80_cap320k"][arm_key]
        l_map = passes["t12_lcb60_cap320k"][arm_key]
        p_map = {f"m::{pid}": r for pid, r in m_map.items()}
        p_map.update({f"l::{pid}": r for pid, r in l_map.items()})
        trial1[variant] = {}
        for skey, cur in [("math80", m_map), ("lcb60", l_map), ("pooled140", p_map)]:
            on_s = summarize_hard_map(cur, 320000, use_early_on=True)
            off_s = summarize_hard_map(cur, 320000, use_early_on=False)
            mcn = mcnemar_exact(early_on_bool_map(cur), cur)
            early_stops = sum(1 for r in cur.values() if bool(r["paired_early_on"]["would_early_stop"]))
            on0_off1 = sum(1 for r in cur.values() if (not r["paired_early_on"]["correct"]) and r["correct"])
            on1_off0 = sum(1 for r in cur.values() if r["paired_early_on"]["correct"] and (not r["correct"]))
            trial1[variant][skey] = {
                "early_on": on_s,
                "early_off": off_s,
                "mcnemar_on_vs_off": mcn,
                "would_early_stop": early_stops,
                "false_consensus_escapes": on0_off1,
                "wave2_regressions_avoided": on1_off0,
                "tok_save_pct": round(100.0 * (1.0 - on_s["tot_tok"] / off_s["tot_tok"]), 1),
                "out_save_pct": round(100.0 * (1.0 - on_s["out_tok"] / off_s["out_tok"]), 1),
                "wall_save_pct": round(100.0 * (1.0 - on_s["solver_wall_s"] / off_s["solver_wall_s"]), 1),
            }

    # --- Trial 2: Strictly Budget-Matched 7-arm Comparison (160k & 320k) ---
    arm_order_t2 = [
        "cg_direct_hard",
        "cg_lateral_hard",
        "maj8_hard",
        "adaptive_consistency",
        "wave44_simple",
        "ams_adapter_hard",
        "ams_adapter_wide",
    ]

    def build_t2_cap(cap: int) -> Dict[str, Any]:
        mp = f"t12_math80_cap{cap // 1000}k"
        lp = f"t12_lcb60_cap{cap // 1000}k"
        out: Dict[str, Any] = {"math80": {"arms": {}, "mcnemar": {}}, "lcb60": {"arms": {}, "mcnemar": {}}, "pooled140": {"arms": {}, "mcnemar": {}}}
        bmaps: Dict[str, Dict[str, Dict[str, dict]]] = {"math80": {}, "lcb60": {}, "pooled140": {}}

        for a in arm_order_t2:
            if cap == 320000 and a == "cg_direct_hard":
                mm, lm, ue = passes[mp]["cg_direct_paired_gate"], passes[lp]["cg_direct_paired_gate"], True
            elif cap == 320000 and a == "cg_lateral_hard":
                mm, lm, ue = passes[mp]["cg_lateral_paired_gate"], passes[lp]["cg_lateral_paired_gate"], True
            else:
                mm, lm, ue = passes[mp][a], passes[lp][a], False
            pm = {f"m::{pid}": r for pid, r in mm.items()}
            pm.update({f"l::{pid}": r for pid, r in lm.items()})
            out["math80"]["arms"][a] = summarize_hard_map(mm, cap, use_early_on=ue)
            out["lcb60"]["arms"][a] = summarize_hard_map(lm, cap, use_early_on=ue)
            out["pooled140"]["arms"][a] = summarize_hard_map(pm, cap, use_early_on=ue)
            bmaps["math80"][a] = early_on_bool_map(mm) if ue else mm
            bmaps["lcb60"][a] = early_on_bool_map(lm) if ue else lm
            bmaps["pooled140"][a] = early_on_bool_map(pm) if ue else pm

        prim_keys = ["cg_dir_vs_adapt", "cg_dir_vs_wave44", "cg_dir_vs_ams_hard", "cg_dir_vs_ams_wide"]
        for skey in ("math80", "lcb60", "pooled140"):
            bm = bmaps[skey]
            mcn = {
                "cg_dir_vs_adapt": mcnemar_exact(bm["cg_direct_hard"], bm["adaptive_consistency"]),
                "cg_dir_vs_wave44": mcnemar_exact(bm["cg_direct_hard"], bm["wave44_simple"]),
                "cg_dir_vs_ams_hard": mcnemar_exact(bm["cg_direct_hard"], bm["ams_adapter_hard"]),
                "cg_dir_vs_ams_wide": mcnemar_exact(bm["cg_direct_hard"], bm["ams_adapter_wide"]),
                "cg_dir_vs_maj8": mcnemar_exact(bm["cg_direct_hard"], bm["maj8_hard"]),
                "cg_lat_vs_cg_dir": mcnemar_exact(bm["cg_lateral_hard"], bm["cg_direct_hard"]),
                "cg_lat_vs_ams_hard": mcnemar_exact(bm["cg_lateral_hard"], bm["ams_adapter_hard"]),
            }
            adj = holm_bonferroni([mcn[k]["p"] for k in prim_keys])
            for k, pa in zip(prim_keys, adj):
                mcn[k]["p_holm"] = pa
            out[skey]["mcnemar"] = mcn
        return out

    trial2 = {"cap160k": build_t2_cap(160000), "cap320k": build_t2_cap(320000)}

    # --- Trial 3a & 3b: Preregistered ConfirmProspective60 (N=60, 320k hard) ---
    arm_order_t3 = ["cg_direct_hard", "cg_lateral_hard", "adaptive_consistency", "wave44_simple", "ams_adapter_hard"]

    def build_prospective_summary(raw_pass: Dict[str, Dict[str, dict]]) -> Dict[str, Any]:
        arms_out = {a: summarize_hard_map(raw_pass[a], 320000) for a in arm_order_t3}
        by_comp: Dict[str, Dict[str, Any]] = {}
        for comp in ("brumo_2025", "hmmt_nov_2025"):
            by_comp[comp] = {}
            for a in arm_order_t3:
                sub = {pid: r for pid, r in raw_pass[a].items() if r["benchmark"] == comp}
                by_comp[comp][a] = summarize_hard_map(sub, 320000)
        mcn = {
            "cg_dir_vs_adapt": mcnemar_exact(raw_pass["cg_direct_hard"], raw_pass["adaptive_consistency"]),
            "cg_dir_vs_ams_hard": mcnemar_exact(raw_pass["cg_direct_hard"], raw_pass["ams_adapter_hard"]),
            "cg_dir_vs_wave44": mcnemar_exact(raw_pass["cg_direct_hard"], raw_pass["wave44_simple"]),
            "cg_lat_vs_cg_dir": mcnemar_exact(raw_pass["cg_lateral_hard"], raw_pass["cg_direct_hard"]),
            "cg_lat_vs_ams_hard": mcnemar_exact(raw_pass["cg_lateral_hard"], raw_pass["ams_adapter_hard"]),
            "cg_lat_vs_adapt": mcnemar_exact(raw_pass["cg_lateral_hard"], raw_pass["adaptive_consistency"]),
        }
        sec3 = ["cg_dir_vs_ams_hard", "cg_dir_vs_wave44", "cg_lat_vs_cg_dir"]
        adj3 = holm_bonferroni([mcn[k]["p"] for k in sec3])
        for k, pa in zip(sec3, adj3):
            mcn[k]["p_holm"] = pa
        return {"arms": arms_out, "by_comp": by_comp, "mcnemar": mcn}

    t3_summary = build_prospective_summary(passes["t3_prospective60_cap320k"])
    t3b_summary = build_prospective_summary(passes["t3b_q32b_prospective60_cap320k"])

    # Overshoot audit across all 2,560 rows
    overshoot_list = []
    for pname, amap in passes.items():
        cap = 160000 if "160k" in pname else 320000
        for a, pmap in amap.items():
            for pid, r in pmap.items():
                if int(r["tokens_used"]) > cap:
                    overshoot_list.append({
                        "pass": pname, "arm": a, "problem_id": pid,
                        "tokens_used": int(r["tokens_used"]), "cap": cap,
                        "excess_tokens": int(r["tokens_used"]) - cap,
                    })

    return {
        "total_rows": total_rows,
        "total_rows_9b": total_rows_9b,
        "total_rows_32b": total_rows_32b,
        "overshoots_total": len(overshoot_list),
        "overshoot_details": overshoot_list,
        "trial1": trial1,
        "trial2": trial2,
        "trial3": t3_summary,
        "trial3b": t3b_summary,
    }


def make_fig4_hard_budget_prospective(metrics: Dict[str, Any]) -> None:
    """Two-panel editorial figure for Sections 4.2 and 4.3:
    (a) Strictly budget-matched 160k vs 320k scaling across MathArena80 and LiveCodeBench60 (7 arms);
    (b) Preregistered ConfirmProspective60 accuracy vs. mean solver wall-clock latency (5 arms)."""
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(wspace=0.26)

    t2 = metrics["trial123"]["trial2"]
    t3 = metrics["trial123"]["trial3"]["arms"]

    # --- Panel A: Grouped accuracy at 160k and 320k hard caps (Math80 vs LCB60) ---
    arm_meta = [
        ("maj8_hard", "Maj@8", "#64748B"),
        ("adaptive_consistency", "Adaptive-Cons.", "#7C3AED"),
        ("wave44_simple", "Wave44-Simple", "#94A3B8"),
        ("ams_adapter_hard", "AMS-Hard", "#D97706"),
        ("ams_adapter_wide", "AMS-Wide", "#F59E0B"),
        ("cg_direct_hard", "CG-Direct", "#0F766E"),
        ("cg_lateral_hard", "CG-Lateral", "#1D4ED8"),
    ]
    groups = [
        ("cap160k", "math80", "MathArena80\n160k Hard"),
        ("cap320k", "math80", "MathArena80\n320k Hard"),
        ("cap160k", "lcb60", "LiveCodeBench60\n160k Hard"),
        ("cap320k", "lcb60", "LiveCodeBench60\n320k Hard"),
    ]
    x = np.arange(len(groups), dtype=float)
    x[2:] += 0.25  # visual gap between Math and Coding
    width = 0.115

    ax1.axvline(1.625, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
    for idx, (akey, albl, acol) in enumerate(arm_meta):
        vals = [t2[cap][dom]["arms"][akey]["acc"] for cap, dom, _ in groups]
        offsets = x + (idx - 3) * width
        bars = ax1.bar(
            offsets, vals, width=width * 0.90, color=acol, label=albl,
            edgecolor="white", linewidth=0.45, zorder=3,
        )
        for bar, v in zip(bars, vals):
            if akey in ("cg_direct_hard", "cg_lateral_hard", "ams_adapter_hard", "adaptive_consistency"):
                bold = akey in ("cg_direct_hard", "cg_lateral_hard")
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0, v + 0.9, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.4,
                    fontweight="bold" if bold else "normal",
                    color="#0F172A" if bold else "#475569", rotation=90,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[2] for g in groups], fontsize=8.1)
    ax1.set_ylabel("Solve Accuracy (%)")
    ax1.set_ylim(0, 56.5)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Hard-budget scaling: 160k vs. 320k caps (9B, N = 140)", loc="left", pad=10)
    ax1.legend(loc="upper left", ncol=4, fontsize=7.2, columnspacing=0.8, handlelength=1.1)

    # --- Panel B: ConfirmProspective60 (N=60, 320k hard, 0 overshoots) ---
    p_arms = [
        ("wave44_simple", "Wave44-Simple", "#94A3B8", (14, -22)),
        ("cg_lateral_hard", "CG-Lateral", "#1D4ED8", (-94, 4)),
        ("cg_direct_hard", "CG-Direct", "#0F766E", (-26, 20)),
        ("ams_adapter_hard", "AMS-Hard", "#D97706", (-52, 16)),
        ("adaptive_consistency", "Adaptive-Cons.", "#7C3AED", (-98, -32)),
    ]
    # Empirical Pareto frontier: Wave44-Simple -> CG-Lateral -> CG-Direct
    front = ["wave44_simple", "cg_lateral_hard", "cg_direct_hard"]
    ax2.plot(
        [t3[a]["solver_wall_s"] for a in front],
        [t3[a]["acc"] for a in front],
        linestyle="--", color="#94A3B8", linewidth=1.2, zorder=2,
    )
    for akey, albl, acol, (dx, dy) in p_arms:
        d = t3[akey]
        size = (d["tot_tok"] / 1000.0) * 1.45
        bold = akey in ("cg_direct_hard", "cg_lateral_hard")
        ax2.scatter(
            d["solver_wall_s"], d["acc"], s=size, color=acol,
            edgecolors="#0F172A" if bold else "white",
            linewidths=1.4 if bold else 0.9, zorder=4,
        )
        ax2.annotate(
            f"{albl}\n{d['acc']:.1f}% ({d['k']}/60)\n{d['solver_wall_s']:.0f}s, {d['tot_tok']/1000:.0f}k tok",
            (d["solver_wall_s"], d["acc"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if bold else "normal",
            color="#0F172A" if bold else "#334155",
            arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.7),
        )

    ax2.set_xlabel("Mean Solver Wall-Clock Time per Problem (s)")
    ax2.set_ylabel("Solve Accuracy (%, N = 60)")
    ax2.set_xlim(220, 1180)
    ax2.set_ylim(62.5, 84.5)
    ax2.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Prospective ConfirmProspective60 (320k hard, 0 ov.)", loc="left", pad=10)

    save_fig(fig, "fig4_hard_budget_prospective")


# ---------------------------------------------------------------------------
# LaTeX macro and table generation
# ---------------------------------------------------------------------------

def write_val_macros(metrics: Dict[str, Any]) -> None:
    s = metrics["suites"]
    p280 = metrics["pooled"]["all_280"]["arms"]
    m280 = metrics["pooled"]["all_280"]["mcnemar"]
    h280 = metrics["holm"]["all_280"]
    p220 = metrics["pooled"]["math_220"]["arms"]
    m220 = metrics["pooled"]["math_220"]["mcnemar"]
    h220 = metrics["holm"]["math_220"]
    p140m = metrics["pooled"]["math_140_9b"]["arms"]
    m140m = metrics["pooled"]["math_140_9b"]["mcnemar"]
    f140 = metrics["pooled"]["factorial_140"]["arms"]
    mf140 = metrics["pooled"]["factorial_140"]["mcnemar"]
    hf140 = metrics["holm"]["factorial_140"]
    cf58 = metrics["confirm58_dedup"]["arms"]
    hc60 = metrics["holm"]["confirm60_9b"]
    cl198 = metrics["clustered_198"]
    cl138 = metrics["clustered_math_138"]
    arx = metrics["arxiv"]

    def pct_save(a: float, b: float) -> str:
        return f"{100.0 * (1.0 - a / b):.1f}\\%"

    def pct_diff(a: float, b: float) -> str:
        return f"{100.0 * (a / b - 1.0):+.1f}\\%"

    def pct_inc(a: float, b: float) -> str:
        return f"{100.0 * (a / b - 1.0):.1f}\\%"

    def fmt_ci(d: Dict[str, Any]) -> str:
        return f"[{d['ci_lo_pp']:+.1f}, {d['ci_hi_pp']:+.1f}]"

    max_tok_all = max(p280[a]["max_tot_tok"] for a in p280)
    max_tok_fmt = f"{max_tok_all:,}".replace(",", "{,}")
    ams_turns_fmt = f"{arx['gpt61_partial']['ams_turns_on_same_slice']:,.1f}".replace(",", "{,}")
    fact_inter = round(
        (f140["lateral_v22"]["acc"] - f140["lateral_v22_no_prov"]["acc"])
        - (f140["lateral_v2"]["acc"] - f140["lateral_no_po_no_taboo"]["acc"]),
        1,
    )

    lines = [
        "% Auto-generated by paper/build_paper_assets.py -- DO NOT EDIT MANUALLY",
        f"\\newcommand{{\\ValNTotal}}{{280}}",
        f"\\newcommand{{\\ValNMathAll}}{{220}}",
        f"\\newcommand{{\\ValNMathNineB}}{{140}}",
        f"\\newcommand{{\\ValNFactorial}}{{140}}",
        # Pooled N=280 accuracies & counts
        f"\\newcommand{{\\ValPoolPassAcc}}{{{p280['naive_pass1']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValPoolPassK}}{{{p280['naive_pass1']['k']}}}",
        f"\\newcommand{{\\ValPoolMajAcc}}{{{p280['naive_maj_k']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValPoolMajK}}{{{p280['naive_maj_k']['k']}}}",
        f"\\newcommand{{\\ValPoolAmsAcc}}{{{p280['ams_adapter_patched']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValPoolAmsK}}{{{p280['ams_adapter_patched']['k']}}}",
        f"\\newcommand{{\\ValPoolCGDirAcc}}{{{p280['lateral_v22_no_prov']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValPoolCGDirK}}{{{p280['lateral_v22_no_prov']['k']}}}",
        f"\\newcommand{{\\ValPoolCGLatAcc}}{{{p280['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValPoolCGLatK}}{{{p280['lateral_v22']['k']}}}",
        # Pooled N=280 deltas, raw p, and Holm p
        f"\\newcommand{{\\ValPoolCGDirVsAmsPP}}{{{m280['cg_dir_vs_ams']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValPoolCGDirVsAmsP}}{{{fmt_p(m280['cg_dir_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValPoolCGDirVsAmsPHolm}}{{{fmt_p(h280['cg_dir_vs_ams'])}}}",
        f"\\newcommand{{\\ValPoolCGDirVsMajPP}}{{{m280['cg_dir_vs_maj']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValPoolCGDirVsMajP}}{{{fmt_p(m280['cg_dir_vs_maj']['p'])}}}",
        f"\\newcommand{{\\ValPoolCGDirVsMajPHolm}}{{{fmt_p(h280['cg_dir_vs_maj'])}}}",
        f"\\newcommand{{\\ValPoolCGDirVsPassPP}}{{{m280['cg_dir_vs_pass']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValPoolCGLatVsAmsPP}}{{{m280['cg_lat_vs_ams']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValPoolCGLatVsAmsP}}{{{fmt_p(m280['cg_lat_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValPoolCGLatVsAmsPHolm}}{{{fmt_p(h280['cg_lat_vs_ams'])}}}",
        f"\\newcommand{{\\ValPoolCGLatVsMajPP}}{{{m280['cg_lat_vs_maj']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValPoolCGLatVsMajP}}{{{fmt_p(m280['cg_lat_vs_maj']['p'])}}}",
        f"\\newcommand{{\\ValPoolCGLatVsMajPHolm}}{{{fmt_p(h280['cg_lat_vs_maj'])}}}",
        f"\\newcommand{{\\ValPoolCGLatVsPassPHolm}}{{{fmt_p(h280['cg_lat_vs_pass'])}}}",
        f"\\newcommand{{\\ValPoolCGDirVsPassPHolm}}{{{fmt_p(h280['cg_dir_vs_pass'])}}}",
        f"\\newcommand{{\\ValPoolCGLatVsCGDirPP}}{{{m280['cg_lat_vs_cg_dir']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValPoolCGLatVsCGDirP}}{{{fmt_p(m280['cg_lat_vs_cg_dir']['p'])}}}",
        # Compute & latency trade-offs on Pooled N=280 (signed & unsigned magnitude)
        f"\\newcommand{{\\ValPoolCGLatWallSaveAms}}{{{pct_save(p280['lateral_v22']['wall_s'], p280['ams_adapter_patched']['wall_s'])}}}",
        f"\\newcommand{{\\ValPoolCGDirWallSaveAms}}{{{pct_save(p280['lateral_v22_no_prov']['wall_s'], p280['ams_adapter_patched']['wall_s'])}}}",
        f"\\newcommand{{\\ValPoolCGLatOutVsAmsPct}}{{{pct_diff(p280['lateral_v22']['out_tok'], p280['ams_adapter_patched']['out_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGDirOutVsAmsPct}}{{{pct_diff(p280['lateral_v22_no_prov']['out_tok'], p280['ams_adapter_patched']['out_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGLatOutVsAmsAbs}}{{{pct_inc(p280['lateral_v22']['out_tok'], p280['ams_adapter_patched']['out_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGDirOutVsAmsAbs}}{{{pct_inc(p280['lateral_v22_no_prov']['out_tok'], p280['ams_adapter_patched']['out_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGLatTokSaveMaj}}{{{pct_save(p280['lateral_v22']['out_tok'], p280['naive_maj_k']['out_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGDirTokSaveMaj}}{{{pct_save(p280['lateral_v22_no_prov']['out_tok'], p280['naive_maj_k']['out_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGLatWallVsMajPct}}{{{pct_diff(p280['lateral_v22']['wall_s'], p280['naive_maj_k']['wall_s'])}}}",
        f"\\newcommand{{\\ValPoolCGDirWallVsMajPct}}{{{pct_diff(p280['lateral_v22_no_prov']['wall_s'], p280['naive_maj_k']['wall_s'])}}}",
        f"\\newcommand{{\\ValPoolCGLatWallVsMajAbs}}{{{pct_inc(p280['lateral_v22']['wall_s'], p280['naive_maj_k']['wall_s'])}}}",
        f"\\newcommand{{\\ValPoolCGDirWallVsMajAbs}}{{{pct_inc(p280['lateral_v22_no_prov']['wall_s'], p280['naive_maj_k']['wall_s'])}}}",
        f"\\newcommand{{\\ValPoolCGLatTotVsMajPct}}{{{pct_diff(p280['lateral_v22']['tot_tok'], p280['naive_maj_k']['tot_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGDirTotVsMajPct}}{{{pct_diff(p280['lateral_v22_no_prov']['tot_tok'], p280['naive_maj_k']['tot_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGLatTotVsMajAbs}}{{{pct_inc(p280['lateral_v22']['tot_tok'], p280['naive_maj_k']['tot_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGDirTotVsMajAbs}}{{{pct_inc(p280['lateral_v22_no_prov']['tot_tok'], p280['naive_maj_k']['tot_tok'])}}}",
        f"\\newcommand{{\\ValPoolCGLatTokSaveCGDir}}{{{pct_save(p280['lateral_v22']['out_tok'], p280['lateral_v22_no_prov']['out_tok'])}}}",
        # Budget overshoot counts (>320k total tokens)
        f"\\newcommand{{\\ValOverCGDir}}{{{p280['lateral_v22_no_prov']['overshoot_320k']}}}",
        f"\\newcommand{{\\ValOverCGLat}}{{{p280['lateral_v22']['overshoot_320k']}}}",
        f"\\newcommand{{\\ValOverAms}}{{{p280['ams_adapter_patched']['overshoot_320k']}}}",
        f"\\newcommand{{\\ValOverMaj}}{{{p280['naive_maj_k']['overshoot_320k']}}}",
        f"\\newcommand{{\\ValMaxTokObserved}}{{{max_tok_fmt}}}",
        # Pooled Math N=220
        f"\\newcommand{{\\ValMathAllCGLatAcc}}{{{p220['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValMathAllCGLatK}}{{{p220['lateral_v22']['k']}}}",
        f"\\newcommand{{\\ValMathAllAmsAcc}}{{{p220['ams_adapter_patched']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValMathAllAmsK}}{{{p220['ams_adapter_patched']['k']}}}",
        f"\\newcommand{{\\ValMathAllMajAcc}}{{{p220['naive_maj_k']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValMathAllCGLatVsAmsPP}}{{{m220['cg_lat_vs_ams']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValMathAllCGLatVsAmsP}}{{{fmt_p(m220['cg_lat_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValMathAllCGLatVsAmsPHolm}}{{{fmt_p(h220['cg_lat_vs_ams'])}}}",
        f"\\newcommand{{\\ValMathAllCGDirVsAmsP}}{{{fmt_p(m220['cg_dir_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValMathAllCGDirVsAmsPHolm}}{{{fmt_p(h220['cg_dir_vs_ams'])}}}",
        f"\\newcommand{{\\ValMathAllCGLatVsMajP}}{{{fmt_p(m220['cg_lat_vs_maj']['p'])}}}",
        # Qwen3.5-9B Math N=140
        f"\\newcommand{{\\ValMathNineCGLatAcc}}{{{p140m['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValMathNineCGLatK}}{{{p140m['lateral_v22']['k']}}}",
        f"\\newcommand{{\\ValMathNineCGDirAcc}}{{{p140m['lateral_v22_no_prov']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValMathNineAmsAcc}}{{{p140m['ams_adapter_patched']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValMathNineCGLatVsAmsPP}}{{{m140m['cg_lat_vs_ams']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValMathNineCGLatVsAmsP}}{{{fmt_p(m140m['cg_lat_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValMathNineCGLatVsCGDirP}}{{{fmt_p(m140m['cg_lat_vs_cg_dir']['p'])}}}",
        f"\\newcommand{{\\ValMathNineAmsEasyK}}{{{metrics['math80_9b_pass1_correct_ams_k']}}}",
        # Individual suite highlights & nominal p-values
        f"\\newcommand{{\\ValMathEightZeroNineCGLatVsCGDirP}}{{{fmt_p(metrics['suite_mcnemar']['math80_9b']['cg_lat_vs_cg_dir']['p'])}}}",
        f"\\newcommand{{\\ValConfirmCGLatAcc}}{{{s['confirm60_9b']['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValConfirmCGDirAcc}}{{{s['confirm60_9b']['lateral_v22_no_prov']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValConfirmAmsAcc}}{{{s['confirm60_9b']['ams_adapter_patched']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValConfirmMajAcc}}{{{s['confirm60_9b']['naive_maj_k']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValConfirmCGLatVsAmsP}}{{{fmt_p(metrics['suite_mcnemar']['confirm60_9b']['cg_lat_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValConfirmCGLatVsAmsPHolm}}{{{fmt_p(hc60['cg_lat_vs_ams'])}}}",
        f"\\newcommand{{\\ValConfirmCGLatVsCGDirP}}{{{fmt_p(metrics['suite_mcnemar']['confirm60_9b']['cg_lat_vs_cg_dir']['p'])}}}",
        f"\\newcommand{{\\ValConfirmDedupCGLatK}}{{{cf58['lateral_v22']['k']}}}",
        f"\\newcommand{{\\ValConfirmDedupAmsK}}{{{cf58['ams_adapter_patched']['k']}}}",
        f"\\newcommand{{\\ValLcbCGDirAcc}}{{{s['lcb60_9b']['lateral_v22_no_prov']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValLcbCGLatAcc}}{{{s['lcb60_9b']['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValLcbAmsAcc}}{{{s['lcb60_9b']['ams_adapter_patched']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValLcbCGLatVsCGDirP}}{{{fmt_p(metrics['suite_mcnemar']['lcb60_9b']['cg_lat_vs_cg_dir']['p'])}}}",
        f"\\newcommand{{\\ValQThreeTwoPassAcc}}{{{s['math80_32b']['naive_pass1']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValQThreeTwoCGDirAcc}}{{{s['math80_32b']['lateral_v22_no_prov']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValQThreeTwoCGLatAcc}}{{{s['math80_32b']['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValQThreeTwoAmsAcc}}{{{s['math80_32b']['ams_adapter_patched']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValQThreeTwoMajAcc}}{{{s['math80_32b']['naive_maj_k']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValQThreeTwoCGLatVsCGDirP}}{{{fmt_p(metrics['suite_mcnemar']['math80_32b']['cg_lat_vs_cg_dir']['p'])}}}",
        # Primary deduplicated N=278 / 198-problem clustered inference + N=218 / 138-problem math clustered
        f"\\newcommand{{\\ValClustCGDirVsAmsPP}}{{{100.0 * cl198['cg_dir_vs_ams']['net_diff'] / cl198['cg_dir_vs_ams']['n_evals']:+.1f}}}",
        f"\\newcommand{{\\ValClustCGDirVsAmsCI}}{{{fmt_ci(cl198['cg_dir_vs_ams'])}}}",
        f"\\newcommand{{\\ValClustCGDirVsAmsP}}{{{fmt_p(cl198['cg_dir_vs_ams']['p_clustered'])}}}",
        f"\\newcommand{{\\ValClustCGDirVsAmsPHolm}}{{{fmt_p(cl198['cg_dir_vs_ams']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustCGDirVsMajPP}}{{{100.0 * cl198['cg_dir_vs_maj']['net_diff'] / cl198['cg_dir_vs_maj']['n_evals']:+.1f}}}",
        f"\\newcommand{{\\ValClustCGDirVsMajCI}}{{{fmt_ci(cl198['cg_dir_vs_maj'])}}}",
        f"\\newcommand{{\\ValClustCGDirVsMajPHolm}}{{{fmt_p(cl198['cg_dir_vs_maj']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustCGLatVsAmsPP}}{{{100.0 * cl198['cg_lat_vs_ams']['net_diff'] / cl198['cg_lat_vs_ams']['n_evals']:+.1f}}}",
        f"\\newcommand{{\\ValClustCGLatVsAmsCI}}{{{fmt_ci(cl198['cg_lat_vs_ams'])}}}",
        f"\\newcommand{{\\ValClustCGLatVsAmsP}}{{{fmt_p(cl198['cg_lat_vs_ams']['p_clustered'])}}}",
        f"\\newcommand{{\\ValClustCGLatVsAmsPHolm}}{{{fmt_p(cl198['cg_lat_vs_ams']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustCGLatVsMajPP}}{{{100.0 * cl198['cg_lat_vs_maj']['net_diff'] / cl198['cg_lat_vs_maj']['n_evals']:+.1f}}}",
        f"\\newcommand{{\\ValClustCGLatVsMajCI}}{{{fmt_ci(cl198['cg_lat_vs_maj'])}}}",
        f"\\newcommand{{\\ValClustCGLatVsMajPHolm}}{{{fmt_p(cl198['cg_lat_vs_maj']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustMathCGDirK}}{{{metrics['pooled']['math_218']['arms']['lateral_v22_no_prov']['k']}}}",
        f"\\newcommand{{\\ValClustMathCGLatK}}{{{metrics['pooled']['math_218']['arms']['lateral_v22']['k']}}}",
        f"\\newcommand{{\\ValClustMathAmsK}}{{{metrics['pooled']['math_218']['arms']['ams_adapter_patched']['k']}}}",
        f"\\newcommand{{\\ValClustMathMajK}}{{{metrics['pooled']['math_218']['arms']['naive_maj_k']['k']}}}",
        f"\\newcommand{{\\ValClustMathCGDirAcc}}{{{metrics['pooled']['math_218']['arms']['lateral_v22_no_prov']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValClustMathCGLatAcc}}{{{metrics['pooled']['math_218']['arms']['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValClustMathAmsAcc}}{{{metrics['pooled']['math_218']['arms']['ams_adapter_patched']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValClustMathMajAcc}}{{{metrics['pooled']['math_218']['arms']['naive_maj_k']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValClustMathCGDirVsAmsPHolm}}{{{fmt_p(cl138['cg_dir_vs_ams']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustMathCGLatVsAmsPHolm}}{{{fmt_p(cl138['cg_lat_vs_ams']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustMathCGDirVsMajPHolm}}{{{fmt_p(cl138['cg_dir_vs_maj']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustMathCGLatVsMajPHolm}}{{{fmt_p(cl138['cg_lat_vs_maj']['p_holm'])}}}",
        f"\\newcommand{{\\ValClustMathCGLatVsAmsCI}}{{{fmt_ci(cl138['cg_lat_vs_ams'])}}}",
        # Paired 95% CIs on subgroups (CG-Lateral minus CG-Direct)
        f"\\newcommand{{\\ValMathEightZeroNineLDCI}}{{{fmt_ci(metrics['suite_mcnemar']['math80_9b']['cg_lat_vs_cg_dir'])}}}",
        f"\\newcommand{{\\ValConfirmLDCI}}{{{fmt_ci(metrics['suite_mcnemar']['confirm60_9b']['cg_lat_vs_cg_dir'])}}}",
        f"\\newcommand{{\\ValMathNineLDCI}}{{{fmt_ci(m140m['cg_lat_vs_cg_dir'])}}}",
        f"\\newcommand{{\\ValQThreeTwoLDCI}}{{{fmt_ci(metrics['suite_mcnemar']['math80_32b']['cg_lat_vs_cg_dir'])}}}",
        f"\\newcommand{{\\ValLcbLDCI}}{{{fmt_ci(metrics['suite_mcnemar']['lcb60_9b']['cg_lat_vs_cg_dir'])}}}",
        # Paired 2x2 architectural comparison N=140
        f"\\newcommand{{\\ValFactUngDirAcc}}{{{f140['lateral_no_po_no_taboo']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValFactUngLatAcc}}{{{f140['lateral_v2']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValFactCGDirAcc}}{{{f140['lateral_v22_no_prov']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValFactCGLatAcc}}{{{f140['lateral_v22']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValFactGateLiftPP}}{{{mf140['cg_dir_vs_ung_dir']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValFactGateLiftCI}}{{{fmt_ci(mf140['cg_dir_vs_ung_dir'])}}}",
        f"\\newcommand{{\\ValFactGateLiftP}}{{{fmt_p(mf140['cg_dir_vs_ung_dir']['p'])}}}",
        f"\\newcommand{{\\ValFactGateLiftPHolm}}{{{fmt_p(hf140['cg_dir_vs_ung_dir'])}}}",
        f"\\newcommand{{\\ValFactUngLatVsUngDirPP}}{{{mf140['ung_lat_vs_ung_dir']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValFactUngLatVsUngDirCI}}{{{fmt_ci(mf140['ung_lat_vs_ung_dir'])}}}",
        f"\\newcommand{{\\ValFactUngLatVsUngDirP}}{{{fmt_p(mf140['ung_lat_vs_ung_dir']['p'])}}}",
        f"\\newcommand{{\\ValFactCGLatVsUngLatPP}}{{{mf140['cg_lat_vs_ung_lat']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValFactCGLatVsUngLatCI}}{{{fmt_ci(mf140['cg_lat_vs_ung_lat'])}}}",
        f"\\newcommand{{\\ValFactCGLatVsUngLatP}}{{{fmt_p(mf140['cg_lat_vs_ung_lat']['p'])}}}",
        f"\\newcommand{{\\ValFactCGLatVsUngLatPHolm}}{{{fmt_p(hf140['cg_lat_vs_ung_lat'])}}}",
        f"\\newcommand{{\\ValFactCGLatVsCGDirCI}}{{{fmt_ci(mf140['cg_lat_vs_cg_dir'])}}}",
        f"\\newcommand{{\\ValFactCGLatVsCGDirP}}{{{fmt_p(mf140['cg_lat_vs_cg_dir']['p'])}}}",
        f"\\newcommand{{\\ValFactInteractionPP}}{{{fact_inter:+.1f}}}",
        f"\\newcommand{{\\ValFactCriticUngPct}}{{{f140['lateral_v2']['critic_share_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValFactCriticCGPct}}{{{f140['lateral_v22']['critic_share_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValFactCGLatRegress}}{{{f140['lateral_v22']['w1_ok_fin_fail']}}}",
        f"\\newcommand{{\\ValFactCGDirRegress}}{{{f140['lateral_v22_no_prov']['w1_ok_fin_fail']}}}",
        # ArXivMath diagnostics
        f"\\newcommand{{\\ValArxivSonnetAmsRight}}{{{arx['sonnet55']['ams_prover']['right']}}}",
        f"\\newcommand{{\\ValArxivSonnetLatRight}}{{{arx['sonnet55']['lateral_v2']['right']}}}",
        f"\\newcommand{{\\ValArxivGptPartialN}}{{{arx['gpt61_partial']['n_lateral']}}}",
        f"\\newcommand{{\\ValArxivGptPartialEarly}}{{{arx['gpt61_partial']['early_stopped_wrong']}}}",
        f"\\newcommand{{\\ValArxivGptStrongEarly}}{{{arx['gpt61_partial']['strong_early_wrong']}}}",
        f"\\newcommand{{\\ValArxivGptModEarly}}{{{arx['gpt61_partial']['moderate_early_wrong']}}}",
        f"\\newcommand{{\\ValArxivGptPartialUsd}}{{\\${arx['gpt61_partial']['mean_usd']:.2f}}}",
        f"\\newcommand{{\\ValArxivGptAmsSolved}}{{{arx['gpt61_partial']['ams_solved_on_same_slice']}}}",
        f"\\newcommand{{\\ValArxivGptAmsUsd}}{{\\${arx['gpt61_partial']['ams_usd_on_same_slice']:.2f}}}",
        f"\\newcommand{{\\ValArxivGptAmsTurns}}{{{ams_turns_fmt}}}",
        # Archive hashes (short 12-char)
        f"\\newcommand{{\\ValShaSuiteOne}}{{\\texttt{{{metrics['archives']['suite1_zip_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaSuiteTwo}}{{\\texttt{{{metrics['archives']['suite2_zip_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaTrialOneTwoThree}}{{\\texttt{{{metrics['archives']['trial123_zip_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaTrialThreeB}}{{\\texttt{{{metrics['archives']['trial3b_zip_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaProspectiveDataset}}{{\\texttt{{{metrics['archives']['prospective60_dataset_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaHaiku}}{{\\texttt{{{metrics['archives']['haiku_zip_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaSonnet}}{{\\texttt{{{metrics['archives']['sonnet_zip_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaGptSlice}}{{\\texttt{{{metrics['archives']['gpt61_results_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaGold}}{{\\texttt{{{metrics['archives']['gold_arxiv_sha256'][:12]}}}}}",
        f"\\newcommand{{\\ValShaPrereg}}{{\\texttt{{{metrics['archives']['prereg_doc_sha256'][:12]}}}}}",
    ]

    # Append Trial 1-3 (+ 3b) strict hard-budget macros (2,560 rows: 2,260 Qwen3.5-9B + 300 Qwen3-32B-FP8)
    t123 = metrics["trial123"]
    t1d = t123["trial1"]["cg_direct"]
    t1l = t123["trial1"]["cg_lateral"]
    t2_160 = t123["trial2"]["cap160k"]
    t2_320 = t123["trial2"]["cap320k"]
    t3 = t123["trial3"]
    t3b = t123["trial3b"]

    lines.extend([
        "% Trial 1-3 (+ 3b) strict hard-budget macros (2,560 evaluations: 2,260 Qwen3.5-9B + 300 Qwen3-32B-FP8)",
        f"\\newcommand{{\\ValNHardBudgetTotal}}{{2{{,}}560}}",
        f"\\newcommand{{\\ValNHardBudgetNineB}}{{2{{,}}260}}",
        f"\\newcommand{{\\ValNHardBudgetThreeTwoB}}{{300}}",
        f"\\newcommand{{\\ValHardBudgetOvershoots}}{{{t123['overshoots_total']}}}",
        # Trial 1: Pure early-stop isolation (320k hard, shared Wave 1)
        f"\\newcommand{{\\ValTOneDirPoolOnAcc}}{{{t1d['pooled140']['early_on']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirPoolOnK}}{{{t1d['pooled140']['early_on']['k']}}}",
        f"\\newcommand{{\\ValTOneDirPoolOffAcc}}{{{t1d['pooled140']['early_off']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirPoolOffK}}{{{t1d['pooled140']['early_off']['k']}}}",
        f"\\newcommand{{\\ValTOneDirPoolDeltaPP}}{{{t1d['pooled140']['mcnemar_on_vs_off']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTOneDirPoolP}}{{{fmt_p(t1d['pooled140']['mcnemar_on_vs_off']['p'])}}}",
        f"\\newcommand{{\\ValTOneDirPoolTokSave}}{{{t1d['pooled140']['tok_save_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirPoolWallSave}}{{{t1d['pooled140']['wall_save_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirPoolStops}}{{{t1d['pooled140']['would_early_stop']}}}",
        f"\\newcommand{{\\ValTOneDirLcbOnAcc}}{{{t1d['lcb60']['early_on']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirLcbOffAcc}}{{{t1d['lcb60']['early_off']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirLcbTokSave}}{{{t1d['lcb60']['tok_save_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirLcbWallSave}}{{{t1d['lcb60']['wall_save_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneDirLcbRegAvoid}}{{{t1d['lcb60']['wave2_regressions_avoided']}}}",
        f"\\newcommand{{\\ValTOneDirMathTokSave}}{{{t1d['math80']['tok_save_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneLatPoolOnAcc}}{{{t1l['pooled140']['early_on']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneLatPoolOffAcc}}{{{t1l['pooled140']['early_off']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneLatPoolTokSave}}{{{t1l['pooled140']['tok_save_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneLatPoolWallSave}}{{{t1l['pooled140']['wall_save_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ValTOneLatPoolStops}}{{{t1l['pooled140']['would_early_stop']}}}",
        f"\\newcommand{{\\ValTOneLatPoolP}}{{{fmt_p(t1l['pooled140']['mcnemar_on_vs_off']['p'])}}}",
        # Trial 2: Strictly budget-matched 320k & 160k highlights
        f"\\newcommand{{\\ValTTwoMathThreeCGDirAcc}}{{{t2_320['math80']['arms']['cg_direct_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathThreeCGDirK}}{{{t2_320['math80']['arms']['cg_direct_hard']['k']}}}",
        f"\\newcommand{{\\ValTTwoMathThreeCGLatAcc}}{{{t2_320['math80']['arms']['cg_lateral_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathThreeAdaptAcc}}{{{t2_320['math80']['arms']['adaptive_consistency']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathThreeAmsHardAcc}}{{{t2_320['math80']['arms']['ams_adapter_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathThreeAmsWideAcc}}{{{t2_320['math80']['arms']['ams_adapter_wide']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathThreeMajAcc}}{{{t2_320['math80']['arms']['maj8_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathThreeWaveAcc}}{{{t2_320['math80']['arms']['wave44_simple']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathOneCGLatAcc}}{{{t2_160['math80']['arms']['cg_lateral_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathOneCGDirAcc}}{{{t2_160['math80']['arms']['cg_direct_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathOneAdaptAcc}}{{{t2_160['math80']['arms']['adaptive_consistency']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathOneAmsHardAcc}}{{{t2_160['math80']['arms']['ams_adapter_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoMathOneCGLatWall}}{{{t2_160['math80']['arms']['cg_lateral_hard']['solver_wall_s']:.0f}\\,s}}",
        f"\\newcommand{{\\ValTTwoMathOneAdaptWall}}{{{t2_160['math80']['arms']['adaptive_consistency']['solver_wall_s']:.0f}\\,s}}",
        f"\\newcommand{{\\ValTTwoLcbThreeMajAcc}}{{{t2_320['lcb60']['arms']['maj8_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbThreeCGDirAcc}}{{{t2_320['lcb60']['arms']['cg_direct_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbThreeAdaptAcc}}{{{t2_320['lcb60']['arms']['adaptive_consistency']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbThreeCGLatAcc}}{{{t2_320['lcb60']['arms']['cg_lateral_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbThreeAmsHardAcc}}{{{t2_320['lcb60']['arms']['ams_adapter_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbOneAmsHardAcc}}{{{t2_160['lcb60']['arms']['ams_adapter_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbOneAmsWideAcc}}{{{t2_160['lcb60']['arms']['ams_adapter_wide']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbOneCGDirAcc}}{{{t2_160['lcb60']['arms']['cg_direct_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbOneCGLatAcc}}{{{t2_160['lcb60']['arms']['cg_lateral_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbOneAdaptAcc}}{{{t2_160['lcb60']['arms']['adaptive_consistency']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoPoolThreeCGDirAcc}}{{{t2_320['pooled140']['arms']['cg_direct_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoPoolThreeCGLatAcc}}{{{t2_320['pooled140']['arms']['cg_lateral_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoPoolThreeMajAcc}}{{{t2_320['pooled140']['arms']['maj8_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoPoolThreeWaveAcc}}{{{t2_320['pooled140']['arms']['wave44_simple']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoPoolThreeAdaptAcc}}{{{t2_320['pooled140']['arms']['adaptive_consistency']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoPoolThreeAmsHardAcc}}{{{t2_320['pooled140']['arms']['ams_adapter_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoPoolThreeAmsWideAcc}}{{{t2_320['pooled140']['arms']['ams_adapter_wide']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTTwoLcbOneCGDirVsAmsHardPHolm}}{{{fmt_p(t2_160['lcb60']['mcnemar']['cg_dir_vs_ams_hard']['p_holm'])}}}",
        f"\\newcommand{{\\ValTTwoLcbOneCGDirVsAmsWidePHolm}}{{{fmt_p(t2_160['lcb60']['mcnemar']['cg_dir_vs_ams_wide']['p_holm'])}}}",
        f"\\newcommand{{\\ValTTwoPoolThreeCGDirVsAmsHardP}}{{{fmt_p(t2_320['pooled140']['mcnemar']['cg_dir_vs_ams_hard']['p'])}}}",
        f"\\newcommand{{\\ValTTwoPoolThreeCGDirVsAdaptP}}{{{fmt_p(t2_320['pooled140']['mcnemar']['cg_dir_vs_adapt']['p'])}}}",
        # Trial 3: Preregistered ConfirmProspective60 (N=60, 320k hard, 0 overshoots)
        f"\\newcommand{{\\ValTThreeCGDirAcc}}{{{t3['arms']['cg_direct_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeCGDirK}}{{{t3['arms']['cg_direct_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeCGDirWall}}{{{t3['arms']['cg_direct_hard']['solver_wall_s']:.1f}\\,s}}",
        f"\\newcommand{{\\ValTThreeCGLatAcc}}{{{t3['arms']['cg_lateral_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeCGLatK}}{{{t3['arms']['cg_lateral_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeCGLatWall}}{{{t3['arms']['cg_lateral_hard']['solver_wall_s']:.1f}\\,s}}",
        f"\\newcommand{{\\ValTThreeAdaptAcc}}{{{t3['arms']['adaptive_consistency']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeAdaptK}}{{{t3['arms']['adaptive_consistency']['k']}}}",
        f"\\newcommand{{\\ValTThreeAdaptWall}}{{{t3['arms']['adaptive_consistency']['solver_wall_s']:.1f}\\,s}}",
        f"\\newcommand{{\\ValTThreeWaveAcc}}{{{t3['arms']['wave44_simple']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeWaveK}}{{{t3['arms']['wave44_simple']['k']}}}",
        f"\\newcommand{{\\ValTThreeWaveWall}}{{{t3['arms']['wave44_simple']['solver_wall_s']:.1f}\\,s}}",
        f"\\newcommand{{\\ValTThreeAmsHardAcc}}{{{t3['arms']['ams_adapter_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeAmsHardK}}{{{t3['arms']['ams_adapter_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeAmsHardWall}}{{{t3['arms']['ams_adapter_hard']['solver_wall_s']:.1f}\\,s}}",
        f"\\newcommand{{\\ValTThreeCGDirVsAmsPP}}{{{t3['mcnemar']['cg_dir_vs_ams_hard']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTThreeCGLatVsAmsPP}}{{{t3['mcnemar']['cg_lat_vs_ams_hard']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTThreeCGDirVsAmsCI}}{{{fmt_ci(t3['mcnemar']['cg_dir_vs_ams_hard'])}}}",
        f"\\newcommand{{\\ValTThreeCGDirVsAmsP}}{{{fmt_p(t3['mcnemar']['cg_dir_vs_ams_hard']['p'])}}}",
        f"\\newcommand{{\\ValTThreeCGDirVsAmsPHolm}}{{{fmt_p(t3['mcnemar']['cg_dir_vs_ams_hard']['p_holm'])}}}",
        f"\\newcommand{{\\ValTThreeCGDirVsAdaptP}}{{{fmt_p(t3['mcnemar']['cg_dir_vs_adapt']['p'])}}}",
        f"\\newcommand{{\\ValTThreeCGDirVsAdaptCI}}{{{fmt_ci(t3['mcnemar']['cg_dir_vs_adapt'])}}}",
        f"\\newcommand{{\\ValTThreeCGDirBrumoK}}{{{t3['by_comp']['brumo_2025']['cg_direct_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeAdaptBrumoK}}{{{t3['by_comp']['brumo_2025']['adaptive_consistency']['k']}}}",
        f"\\newcommand{{\\ValTThreeAmsBrumoK}}{{{t3['by_comp']['brumo_2025']['ams_adapter_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeCGDirHmmtK}}{{{t3['by_comp']['hmmt_nov_2025']['cg_direct_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeAmsHmmtK}}{{{t3['by_comp']['hmmt_nov_2025']['ams_adapter_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeAdaptHmmtK}}{{{t3['by_comp']['hmmt_nov_2025']['adaptive_consistency']['k']}}}",
        f"\\newcommand{{\\ValTThreeWallRatioAdapt}}{{{t3['arms']['adaptive_consistency']['solver_wall_s'] / t3['arms']['cg_direct_hard']['solver_wall_s']:.1f}$\\times$}}",
        f"\\newcommand{{\\ValTThreeCGLatWallRatioAdapt}}{{{t3['arms']['adaptive_consistency']['solver_wall_s'] / t3['arms']['cg_lateral_hard']['solver_wall_s']:.1f}$\\times$}}",
        # Trial 3b: Preregistered ConfirmProspective60 on Qwen3-32B-FP8 (N=60, 320k hard, 0 overshoots)
        f"\\newcommand{{\\ValTThreeBCGDirAcc}}{{{t3b['arms']['cg_direct_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeBCGDirK}}{{{t3b['arms']['cg_direct_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBCGDirWall}}{{{t3b['arms']['cg_direct_hard']['solver_wall_s_raw']:.0f}\\,s}}",
        f"\\newcommand{{\\ValTThreeBCGLatAcc}}{{{t3b['arms']['cg_lateral_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeBCGLatK}}{{{t3b['arms']['cg_lateral_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBCGLatWall}}{{{t3b['arms']['cg_lateral_hard']['solver_wall_s_raw']:.0f}\\,s}}",
        f"\\newcommand{{\\ValTThreeBAdaptAcc}}{{{t3b['arms']['adaptive_consistency']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeBAdaptK}}{{{t3b['arms']['adaptive_consistency']['k']}}}",
        f"\\newcommand{{\\ValTThreeBAdaptWall}}{{{t3b['arms']['adaptive_consistency']['solver_wall_s_raw']:.0f}\\,s}}",
        f"\\newcommand{{\\ValTThreeBWaveAcc}}{{{t3b['arms']['wave44_simple']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeBWaveK}}{{{t3b['arms']['wave44_simple']['k']}}}",
        f"\\newcommand{{\\ValTThreeBWaveWall}}{{{t3b['arms']['wave44_simple']['solver_wall_s_raw']:.0f}\\,s}}",
        f"\\newcommand{{\\ValTThreeBAmsHardAcc}}{{{t3b['arms']['ams_adapter_hard']['acc']:.1f}\\%}}",
        f"\\newcommand{{\\ValTThreeBAmsHardK}}{{{t3b['arms']['ams_adapter_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBAmsHardWall}}{{{t3b['arms']['ams_adapter_hard']['solver_wall_s_raw']:.0f}\\,s}}",
        f"\\newcommand{{\\ValTThreeBCGDirVsAdaptPP}}{{{t3b['mcnemar']['cg_dir_vs_adapt']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTThreeBCGDirVsAdaptCI}}{{{fmt_ci(t3b['mcnemar']['cg_dir_vs_adapt'])}}}",
        f"\\newcommand{{\\ValTThreeBCGDirVsAdaptP}}{{{fmt_p(t3b['mcnemar']['cg_dir_vs_adapt']['p'])}}}",
        f"\\newcommand{{\\ValTThreeBCGLatVsAdaptPP}}{{{t3b['mcnemar']['cg_lat_vs_adapt']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTThreeBCGLatVsAdaptP}}{{{fmt_p(t3b['mcnemar']['cg_lat_vs_adapt']['p'])}}}",
        f"\\newcommand{{\\ValTThreeBCGDirVsAmsPP}}{{{t3b['mcnemar']['cg_dir_vs_ams_hard']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTThreeBCGDirVsAmsCI}}{{{fmt_ci(t3b['mcnemar']['cg_dir_vs_ams_hard'])}}}",
        f"\\newcommand{{\\ValTThreeBCGDirVsAmsP}}{{{fmt_p(t3b['mcnemar']['cg_dir_vs_ams_hard']['p'])}}}",
        f"\\newcommand{{\\ValTThreeBCGDirVsAmsPHolm}}{{{fmt_p(t3b['mcnemar']['cg_dir_vs_ams_hard']['p_holm'])}}}",
        f"\\newcommand{{\\ValTThreeBCGLatVsCGDirP}}{{{fmt_p(t3b['mcnemar']['cg_lat_vs_cg_dir']['p'])}}}",
        f"\\newcommand{{\\ValTThreeBCGDirBrumoK}}{{{t3b['by_comp']['brumo_2025']['cg_direct_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBCGLatBrumoK}}{{{t3b['by_comp']['brumo_2025']['cg_lateral_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBAdaptBrumoK}}{{{t3b['by_comp']['brumo_2025']['adaptive_consistency']['k']}}}",
        f"\\newcommand{{\\ValTThreeBAmsBrumoK}}{{{t3b['by_comp']['brumo_2025']['ams_adapter_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBWaveBrumoK}}{{{t3b['by_comp']['brumo_2025']['wave44_simple']['k']}}}",
        f"\\newcommand{{\\ValTThreeBCGDirHmmtK}}{{{t3b['by_comp']['hmmt_nov_2025']['cg_direct_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBCGLatHmmtK}}{{{t3b['by_comp']['hmmt_nov_2025']['cg_lateral_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBAdaptHmmtK}}{{{t3b['by_comp']['hmmt_nov_2025']['adaptive_consistency']['k']}}}",
        f"\\newcommand{{\\ValTThreeBAmsHmmtK}}{{{t3b['by_comp']['hmmt_nov_2025']['ams_adapter_hard']['k']}}}",
        f"\\newcommand{{\\ValTThreeBWaveHmmtK}}{{{t3b['by_comp']['hmmt_nov_2025']['wave44_simple']['k']}}}",
        f"\\newcommand{{\\ValTThreeBWallRatioAdapt}}{{{t3b['arms']['adaptive_consistency']['solver_wall_s'] / t3b['arms']['cg_direct_hard']['solver_wall_s']:.1f}$\\times$}}",
        f"\\newcommand{{\\ValTThreeBCGLatWallRatioAdapt}}{{{t3b['arms']['adaptive_consistency']['solver_wall_s'] / t3b['arms']['cg_lateral_hard']['solver_wall_s']:.1f}$\\times$}}",
        f"\\newcommand{{\\ValTThreeBWallRatioAms}}{{{t3b['arms']['ams_adapter_hard']['solver_wall_s'] / t3b['arms']['cg_direct_hard']['solver_wall_s']:.1f}$\\times$}}",
        f"\\newcommand{{\\ValTThreeBCGLatWallRatioAms}}{{{t3b['arms']['ams_adapter_hard']['solver_wall_s'] / t3b['arms']['cg_lateral_hard']['solver_wall_s']:.1f}$\\times$}}",
    ])
    t2 = metrics["trial123"]["trial2"]
    lines.extend([
        # Post-freeze Block 1 (Confirm60 + MathArena-32B, N=140) & Block 2 Maj@8 / Wave44-Simple contrasts (B4, M1, M2, M3)
        f"\\newcommand{{\\ValPostFreezeCGDirVsMajP}}{{{fmt_p(metrics['pooled']['post_freeze_140']['mcnemar']['cg_dir_vs_maj']['p'])}}}",
        f"\\newcommand{{\\ValPostFreezeCGDirVsAmsP}}{{{fmt_p(metrics['pooled']['post_freeze_140']['mcnemar']['cg_dir_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValPostFreezeCGLatVsAmsP}}{{{fmt_p(metrics['pooled']['post_freeze_140']['mcnemar']['cg_lat_vs_ams']['p'])}}}",
        f"\\newcommand{{\\ValTTwoOnePoolCGDirVsMajPP}}{{{t2['cap160k']['pooled140']['mcnemar']['cg_dir_vs_maj8']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTTwoOnePoolCGDirVsMajP}}{{{fmt_p(t2['cap160k']['pooled140']['mcnemar']['cg_dir_vs_maj8']['p'])}}}",
        f"\\newcommand{{\\ValTTwoThreePoolCGDirVsMajPP}}{{{t2['cap320k']['pooled140']['mcnemar']['cg_dir_vs_maj8']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTTwoThreePoolCGDirVsMajP}}{{{fmt_p(t2['cap320k']['pooled140']['mcnemar']['cg_dir_vs_maj8']['p'])}}}",
        f"\\newcommand{{\\ValTTwoOnePoolCGDirVsWavePP}}{{{t2['cap160k']['pooled140']['mcnemar']['cg_dir_vs_wave44']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTTwoOnePoolCGDirVsWaveP}}{{{fmt_p(t2['cap160k']['pooled140']['mcnemar']['cg_dir_vs_wave44']['p'])}}}",
        f"\\newcommand{{\\ValTTwoThreePoolCGDirVsWavePP}}{{{t2['cap320k']['pooled140']['mcnemar']['cg_dir_vs_wave44']['delta_pp']:+.1f}}}",
        f"\\newcommand{{\\ValTTwoThreePoolCGDirVsWaveP}}{{{fmt_p(t2['cap320k']['pooled140']['mcnemar']['cg_dir_vs_wave44']['p'])}}}",
        f"\\newcommand{{\\ValWallRatioMin}}{{{min(t2['cap160k']['lcb60']['arms']['adaptive_consistency']['solver_wall_s'] / t2['cap160k']['lcb60']['arms']['cg_lateral_hard']['solver_wall_s'], t2['cap160k']['lcb60']['arms']['adaptive_consistency']['solver_wall_s'] / t2['cap160k']['lcb60']['arms']['cg_direct_hard']['solver_wall_s']):.1f}$\\times$}}",
        # Curated 28-instance Zenodo portfolio macros (100% computed from ZENODO_28_RECORDS)
        f"\\newcommand{{\\ValNZenodoTotal}}{{{len(ZENODO_28_RECORDS)}}}",
        f"\\newcommand{{\\ValNZenodoClosed}}{{{sum(1 for r in ZENODO_28_RECORDS if r[4] == 'Closed')}}}",
        f"\\newcommand{{\\ValNZenodoSubcase}}{{{sum(1 for r in ZENODO_28_RECORDS if r[4] == 'Subcase')}}}",
        f"\\newcommand{{\\ValNZenodoPureLean}}{{{sum(1 for r in ZENODO_28_RECORDS if '*' not in r[9])}}}",
        f"\\newcommand{{\\ValNZenodoLeanFull}}{{{sum(1 for r in ZENODO_28_RECORDS if r[8] == 'Full')}}}",
        f"\\newcommand{{\\ValNZenodoLeanCore}}{{{sum(1 for r in ZENODO_28_RECORDS if r[8] == 'Core')}}}",
        f"\\newcommand{{\\ValNZenodoLeanAxiom}}{{{sum(1 for r in ZENODO_28_RECORDS if r[8] == 'Axiom')}}}",
        f"\\newcommand{{\\ValNZenodoDomains}}{{{len({r[1] for r in ZENODO_28_RECORDS})}}}",
        f"\\newcommand{{\\ValNZenodoAlphaEvolve}}{{{sum(1 for r in ZENODO_28_RECORDS if r[3] == 'AlphaEvolve')}}}",
        f"\\newcommand{{\\ValNZenodoFrontierMath}}{{{sum(1 for r in ZENODO_28_RECORDS if r[3] == 'FrontierMath')}}}",
        f"\\newcommand{{\\ValNZenodoCoveringLit}}{{{sum(1 for r in ZENODO_28_RECORDS if r[3] == 'Covering lit.')}}}",
        f"\\newcommand{{\\ValNZenodoClassical}}{{{sum(1 for r in ZENODO_28_RECORDS if r[3] == 'Classical')}}}",
        f"\\newcommand{{\\ValNZenodoPOStar}}{{{sum(1 for r in ZENODO_28_RECORDS if r[7] == 'Yes*')}}}",
        f"\\newcommand{{\\ValNZenodoPONo}}{{{sum(1 for r in ZENODO_28_RECORDS if r[7] == 'No')}}}",
        f"\\newcommand{{\\ValZenodoWallMedian}}{{{float(np.median([r[5] for r in ZENODO_28_RECORDS])):.1f}\\,h}}",
        f"\\newcommand{{\\ValZenodoWallMin}}{{{min(r[5] for r in ZENODO_28_RECORDS):.1f}\\,h}}",
        f"\\newcommand{{\\ValZenodoWallMax}}{{{max(r[5] for r in ZENODO_28_RECORDS):.1f}\\,h}}",
    ])
    (TABLES_DIR / "val_metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(metrics: Dict[str, Any], raw_data: Dict[str, Dict[str, Dict[str, dict]]], lcb_diff: Dict[str, str]) -> None:
    s = metrics["suites"]
    p280 = metrics["pooled"]["all_280"]["arms"]
    p220 = metrics["pooled"]["math_220"]["arms"]

    # 1. Compact headline table for Section 4
    def cell(d: dict, bold: bool = False) -> str:
        txt = f"{d['acc']:.1f}\\% ({d['k']}/{d['n']})"
        return f"\\textbf{{{txt}}}" if bold else txt

    rows_main = [
        ("MathArena (\\texttt{Qwen3.5-9B})", 80, s["math80_9b"]),
        ("Confirm60 (\\texttt{Qwen3.5-9B})", 60, s["confirm60_9b"]),
        ("LiveCodeBench v6 (\\texttt{Qwen3.5-9B})", 60, s["lcb60_9b"]),
        ("MathArena (\\texttt{Qwen3-32B-FP8})", 80, s["math80_32b"]),
    ]
    t1 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Headline solve accuracy across all four testbeds and the pooled evaluation ($N=280$). Bold entries mark the best accuracy in each row. Complete confidence intervals, token counts, latencies, and exact McNemar $p$-values are reported in Appendix~\\ref{app:tables}.}",
        "\\label{tab:headline}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "Testbed (Model) & $N$ & \\texttt{Pass@1} & \\texttt{Maj@8} & \\texttt{AMS-Adapter} & \\texttt{CG-Direct} & \\texttt{CG-Lateral} \\\\",
        "\\midrule",
    ]
    arms5 = ["naive_pass1", "naive_maj_k", "ams_adapter_patched", "lateral_v22_no_prov", "lateral_v22"]
    for label, n, dmap in rows_main:
        best_acc = max(dmap[a]["acc"] for a in arms5)
        cells = " & ".join(cell(dmap[a], bold=(dmap[a]["acc"] == best_acc)) for a in arms5)
        t1.append(f"{label} & {n} & {cells} \\\\")
    t1.append("\\midrule")
    for label, n, dmap in (
        ("Pooled Math (3 suites)", 220, p220),
        ("\\textbf{Pooled All Suites}", 280, p280),
    ):
        best_acc = max(dmap[a]["acc"] for a in arms5)
        cells = " & ".join(cell(dmap[a], bold=(dmap[a]["acc"] == best_acc)) for a in arms5)
        t1.append(f"{label} & {n} & {cells} \\\\")
    t1 += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (TABLES_DIR / "tab_headline_main.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # 2. Appendix A1: Full breakdown table
    t2 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Complete computational results across all four testbeds and pooled aggregates, including 95\\% Wilson confidence intervals, mean LLM calls, mean output and total tokens (in thousands), and mean wall-clock time per problem (in seconds).}",
        "\\label{tab:app_full280}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "Suite & Method & Solved & Acc. (95\\% CI) & Calls & Out (k) & Tot (k) & Wall (s) \\\\",
        "\\midrule",
    ]
    suite_order = [
        ("MathArena (9B, $N=80$)", s["math80_9b"]),
        ("Confirm60 (9B, $N=60$)", s["confirm60_9b"]),
        ("LiveCodeBench (9B, $N=60$)", s["lcb60_9b"]),
        ("MathArena (32B, $N=80$)", s["math80_32b"]),
        ("Pooled Math ($N=220$)", p220),
        ("Pooled All ($N=280$)", p280),
    ]
    for si, (sname, dmap) in enumerate(suite_order):
        for ai, a in enumerate(arms5):
            d = dmap[a]
            first = sname if ai == 0 else ""
            t2.append(
                f"{first} & \\texttt{{{ARM_LABEL[a]}}} & {d['k']}/{d['n']} & "
                f"{d['acc']:.2f}\\% [{d['ci_lo']:.1f}, {d['ci_hi']:.1f}] & "
                f"{d['calls']:.2f} & {d['out_tok']/1000:.1f} & {d['tot_tok']/1000:.1f} & {d['wall_s']:.0f} \\\\"
            )
        if si < len(suite_order) - 1:
            t2.append("\\midrule")
    t2 += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (TABLES_DIR / "tab_app_full280.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # 3. Appendix A2: Complete Primary Clustered + Unclustered McNemar + Paired 95% CI Matrix
    t3 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Complete statistical inference matrix with 95\\% paired bootstrap confidence intervals (20{,}000 draws; problem-level bootstrap for clustered rows). Top two blocks report deduplicated problem-clustered sign-flip permutation tests (100{,}000 Monte Carlo permutations; minimum observable floor $10^{-5}$), dropping the two near-duplicate AIME items and clustering the 80 MathArena problems across checkpoints ($N=278$ / 198 distinct problems; math $N=218$ / 138 distinct problems). Remaining blocks report exact two-sided McNemar tests, including the post-freeze Block~1 slice (Confirm60 + checkpoint-transfer MathArena-32B, $N=140$). Holm--Bonferroni ($p_{\\text{Holm}}$) adjusts within each comparison family.}",
        "\\label{tab:app_mcnemar}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lllrrrrr@{}}",
        "\\toprule",
        "Scope ($N$) & Method A & Method B & Discordant / Net & $\\Delta$ (pp) & 95\\% CI (pp) & $p$-value & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    def fmt_mc_p(p: float) -> str:
        if p <= 1.0001e-5:
            return "$\\le 10^{-5}$"
        return fmt_p(p)
    # Primary clustered blocks first (all 8 rows for 278/198 and all 8 rows for 218/138)
    for cl_scope, cl_map in (
        ("Primary Clustered (278 / 198 prob.)", metrics["clustered_198"]),
        ("Clustered Math (218 / 138 prob.)", metrics["clustered_math_138"]),
    ):
        cl_items = [
            ("cg_dir_vs_pass", "CG-Direct", "Pass@1"),
            ("cg_dir_vs_maj", "CG-Direct", "Maj@8"),
            ("cg_dir_vs_ams", "CG-Direct", "AMS-Adapter"),
            ("cg_dir_vs_cg_lat", "CG-Direct", "CG-Lateral"),
            ("cg_lat_vs_pass", "CG-Lateral", "Pass@1"),
            ("cg_lat_vs_maj", "CG-Lateral", "Maj@8"),
            ("cg_lat_vs_ams", "CG-Lateral", "AMS-Adapter"),
            ("cg_lat_vs_cg_dir", "CG-Lateral", "CG-Direct"),
        ]
        for ii, (k, ma, mb) in enumerate(cl_items):
            cobj = cl_map[k]
            sc = cl_scope if ii == 0 else ""
            t3.append(
                f"{sc} & \\texttt{{{ma}}} & \\texttt{{{mb}}} & net {cobj['net_diff']:+d} ({cobj['nonzero_clusters']} cl.) & "
                f"{cobj['delta_pp']:+.2f} & [{cobj['ci_lo_pp']:+.1f}, {cobj['ci_hi_pp']:+.1f}] & "
                f"{fmt_mc_p(cobj['p_clustered'])} & {fmt_mc_p(cobj['p_holm'])} \\\\"
            )
        t3.append("\\midrule")

    families = [
        ("Post-Freeze Block 1 (140: C60+M32B)", metrics["pooled"]["post_freeze_140"]["mcnemar"], [
            ("cg_dir_vs_pass", "CG-Direct", "Pass@1"),
            ("cg_dir_vs_maj", "CG-Direct", "Maj@8"),
            ("cg_dir_vs_ams", "CG-Direct", "AMS-Adapter"),
            ("cg_lat_vs_maj", "CG-Lateral", "Maj@8"),
            ("cg_lat_vs_ams", "CG-Lateral", "AMS-Adapter"),
        ]),
        ("Post-Freeze Dedup (138: C58+M32B)", metrics["pooled"]["post_freeze_138"]["mcnemar"], [
            ("cg_dir_vs_pass", "CG-Direct", "Pass@1"),
            ("cg_dir_vs_maj", "CG-Direct", "Maj@8"),
            ("cg_dir_vs_ams", "CG-Direct", "AMS-Adapter"),
            ("cg_lat_vs_maj", "CG-Lateral", "Maj@8"),
            ("cg_lat_vs_ams", "CG-Lateral", "AMS-Adapter"),
        ]),
        ("Unclustered Pooled All (280)", metrics["pooled"]["all_280"]["mcnemar"], [
            ("cg_dir_vs_pass", "CG-Direct", "Pass@1"),
            ("cg_dir_vs_maj", "CG-Direct", "Maj@8"),
            ("cg_dir_vs_ams", "CG-Direct", "AMS-Adapter"),
            ("cg_dir_vs_cg_lat", "CG-Direct", "CG-Lateral"),
        ]),
        ("Unclustered Pooled All (280)", metrics["pooled"]["all_280"]["mcnemar"], [
            ("cg_lat_vs_pass", "CG-Lateral", "Pass@1"),
            ("cg_lat_vs_maj", "CG-Lateral", "Maj@8"),
            ("cg_lat_vs_ams", "CG-Lateral", "AMS-Adapter"),
            ("cg_lat_vs_cg_dir", "CG-Lateral", "CG-Direct"),
        ]),
        ("Math 9B (140)", metrics["pooled"]["math_140_9b"]["mcnemar"], [
            ("cg_dir_vs_pass", "CG-Direct", "Pass@1"),
            ("cg_dir_vs_maj", "CG-Direct", "Maj@8"),
            ("cg_dir_vs_ams", "CG-Direct", "AMS-Adapter"),
            ("cg_dir_vs_cg_lat", "CG-Direct", "CG-Lateral"),
        ]),
        ("Math 9B (140)", metrics["pooled"]["math_140_9b"]["mcnemar"], [
            ("cg_lat_vs_pass", "CG-Lateral", "Pass@1"),
            ("cg_lat_vs_maj", "CG-Lateral", "Maj@8"),
            ("cg_lat_vs_ams", "CG-Lateral", "AMS-Adapter"),
            ("cg_lat_vs_cg_dir", "CG-Lateral", "CG-Direct"),
        ]),
        ("Factorial 9B (140, 4 simple effects)", metrics["pooled"]["factorial_140"]["mcnemar"], [
            ("cg_dir_vs_ung_dir", "CG-Direct", "Ungated-Direct"),
            ("cg_lat_vs_ung_lat", "CG-Lateral", "Ungated-Lateral"),
            ("ung_lat_vs_ung_dir", "Ungated-Lateral", "Ungated-Direct"),
            ("cg_lat_vs_cg_dir", "CG-Lateral", "CG-Direct"),
        ]),
    ]
    for scope, mmap, items in families:
        p_adj = holm_bonferroni([mmap[k]["p"] for k, _, _ in items])
        for ii, ((k, ma, mb), pa) in enumerate(zip(items, p_adj)):
            m = mmap[k]
            sc = scope if ii == 0 else ""
            t3.append(
                f"{sc} & \\texttt{{{ma}}} & \\texttt{{{mb}}} & +{m['a_only']}/-{m['b_only']} & "
                f"{m['delta_pp']:+.2f} & [{m['ci_lo_pp']:+.1f}, {m['ci_hi_pp']:+.1f}] & {fmt_p(m['p'])} & {fmt_p(pa)} \\\\"
            )
        t3.append("\\midrule")

    # Exploratory per-suite contrasts
    exp_rows = [
        ("Exploratory: MathArena 9B (80)", "CG-Lateral", "AMS-Adapter", metrics["suite_mcnemar"]["math80_9b"]["cg_lat_vs_ams"], None),
        ("", "CG-Lateral", "CG-Direct", metrics["suite_mcnemar"]["math80_9b"]["cg_lat_vs_cg_dir"], None),
        ("Exploratory: Confirm60 (60)", "CG-Direct", "Maj@8", metrics["suite_mcnemar"]["confirm60_9b"]["cg_dir_vs_maj"], None),
        ("", "CG-Direct", "AMS-Adapter", metrics["suite_mcnemar"]["confirm60_9b"]["cg_dir_vs_ams"], None),
        ("", "CG-Lateral", "AMS-Adapter", metrics["suite_mcnemar"]["confirm60_9b"]["cg_lat_vs_ams"], metrics["holm"]["confirm60_9b"]["cg_lat_vs_ams"]),
        ("", "CG-Lateral", "CG-Direct", metrics["suite_mcnemar"]["confirm60_9b"]["cg_lat_vs_cg_dir"], metrics["holm"]["confirm60_9b"]["cg_lat_vs_cg_dir"]),
        ("Exploratory: Confirm58 dedup (58)", "CG-Lateral", "AMS-Adapter", metrics["confirm58_dedup"]["mcnemar"]["cg_lat_vs_ams"], metrics["holm"]["confirm58_dedup"]["cg_lat_vs_ams"]),
        ("Exploratory: LCB v6 9B (60)", "CG-Direct", "AMS-Adapter", metrics["suite_mcnemar"]["lcb60_9b"]["cg_dir_vs_ams"], None),
        ("", "CG-Lateral", "CG-Direct", metrics["suite_mcnemar"]["lcb60_9b"]["cg_lat_vs_cg_dir"], None),
        ("Exploratory: MathArena 32B (80)", "CG-Direct", "AMS-Adapter", metrics["suite_mcnemar"]["math80_32b"]["cg_dir_vs_ams"], None),
        ("", "CG-Lateral", "CG-Direct", metrics["suite_mcnemar"]["math80_32b"]["cg_lat_vs_cg_dir"], None),
    ]
    for sc, ma, mb, m, ph in exp_rows:
        ph_str = fmt_p(ph) if ph is not None else "--"
        t3.append(
            f"{sc} & \\texttt{{{ma}}} & \\texttt{{{mb}}} & +{m['a_only']}/-{m['b_only']} & "
            f"{m['delta_pp']:+.2f} & [{m['ci_lo_pp']:+.1f}, {m['ci_hi_pp']:+.1f}] & {fmt_p(m['p'])} & {ph_str} \\\\"
        )
    t3 += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (TABLES_DIR / "tab_app_mcnemar.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # 4. Appendix A3: Exact 2x2 factorial + sub-benchmark / difficulty splits
    f140 = metrics["pooled"]["factorial_140"]["arms"]
    t4 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Paired $2\\times 2$ architectural factorial (\\texttt{Qwen3.5-9B}, $N=140$: MathArena $N=80$ + LiveCodeBench $N=60$) and sub-benchmark/outcome stratifications across all suites. Note that Confirm60 AIME comprises 30 \\texttt{aime\\_2026} plus 2 near-duplicate \\texttt{aime\\_2026\\_I} items (deduplicated Confirm58 yields 49/58 for \\texttt{CG-Lateral} vs.\\ 40/58 for \\texttt{AMS-Adapter}).}",
        "\\label{tab:app_factorial_splits}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Slice ($N$) & \\texttt{Pass@1} & \\texttt{Maj@8} & \\texttt{AMS} & \\texttt{Ung-Dir} & \\texttt{Ung-Lat} & \\texttt{CG-Dir} & \\texttt{CG-Lat} \\\\",
        "\\midrule",
    ]
    def slice_row(label: str, suite_key: str, pids: List[str], has_ung: bool = True) -> str:
        n = len(pids)
        order = ["naive_pass1", "naive_maj_k", "ams_adapter_patched", "lateral_no_po_no_taboo", "lateral_v2", "lateral_v22_no_prov", "lateral_v22"]
        cols = []
        for a in order:
            if (not has_ung) and a in ("lateral_no_po_no_taboo", "lateral_v2"):
                cols.append("--")
                continue
            k = sum(1 for p in pids if raw_data[suite_key][a][p]["correct"])
            cols.append(f"{k}/{n} ({100*k/n:.0f}\\%)")
        return f"{label} ({n}) & " + " & ".join(cols) + " \\\\"

    m9_pids = sorted(raw_data["math80_9b"]["naive_pass1"].keys())
    m9_apex = [p for p in m9_pids if "hmmt" not in raw_data["math80_9b"]["naive_pass1"][p].get("sub_benchmark", p)]
    m9_hmmt = [p for p in m9_pids if p not in m9_apex]
    m9_easy = [p for p in m9_pids if raw_data["math80_9b"]["naive_pass1"][p]["correct"]]
    m9_hard = [p for p in m9_pids if not raw_data["math80_9b"]["naive_pass1"][p]["correct"]]

    c9_pids = sorted(raw_data["lcb60_9b"]["naive_pass1"].keys())
    c9_med = [p for p in c9_pids if lcb_diff.get(p) == "medium"]
    c9_hard = [p for p in c9_pids if lcb_diff.get(p) == "hard"]

    cf_pids = sorted(raw_data["confirm60_9b"]["naive_pass1"].keys())
    cf_aime = [p for p in cf_pids if "aime" in raw_data["confirm60_9b"]["naive_pass1"][p].get("sub_benchmark", p).lower()]
    cf_cmimc = [p for p in cf_pids if p not in cf_aime]

    m32_pids = sorted(raw_data["math80_32b"]["naive_pass1"].keys())
    m32_apex = [p for p in m32_pids if "hmmt" not in raw_data["math80_32b"]["naive_pass1"][p].get("sub_benchmark", p)]
    m32_hmmt = [p for p in m32_pids if p not in m32_apex]

    # Top row: 2x2 factorial pooled 140
    t4.append(
        f"Factorial Pooled (140) & {f140['naive_pass1']['k']}/140 ({f140['naive_pass1']['acc']:.1f}\\%) & "
        f"{f140['naive_maj_k']['k']}/140 ({f140['naive_maj_k']['acc']:.1f}\\%) & "
        f"{f140['ams_adapter_patched']['k']}/140 ({f140['ams_adapter_patched']['acc']:.1f}\\%) & "
        f"{f140['lateral_no_po_no_taboo']['k']}/140 ({f140['lateral_no_po_no_taboo']['acc']:.1f}\\%) & "
        f"{f140['lateral_v2']['k']}/140 ({f140['lateral_v2']['acc']:.1f}\\%) & "
        f"{f140['lateral_v22_no_prov']['k']}/140 ({f140['lateral_v22_no_prov']['acc']:.1f}\\%) & "
        f"{f140['lateral_v22']['k']}/140 ({f140['lateral_v22']['acc']:.1f}\\%) \\\\"
    )
    t4.append("\\midrule")
    t4.append(slice_row("9B Math: APEX Shortlist", "math80_9b", m9_apex, True))
    t4.append(slice_row("9B Math: HMMT Feb 2026", "math80_9b", m9_hmmt, True))
    t4.append(slice_row("9B Math: Pass@1 correct", "math80_9b", m9_easy, True))
    t4.append(slice_row("9B Math: Pass@1 incorrect", "math80_9b", m9_hard, True))
    t4.append("\\midrule")
    t4.append(slice_row("9B Code: LCB Medium", "lcb60_9b", c9_med, True))
    t4.append(slice_row("9B Code: LCB Hard", "lcb60_9b", c9_hard, True))
    t4.append("\\midrule")
    t4.append(slice_row("9B Confirm: AIME 2026 (30+2)", "confirm60_9b", cf_aime, False))
    t4.append(slice_row("9B Confirm: CMIMC 2025", "confirm60_9b", cf_cmimc, False))
    t4.append("\\midrule")
    t4.append(slice_row("32B Math: APEX Shortlist", "math80_32b", m32_apex, False))
    t4.append(slice_row("32B Math: HMMT Feb 2026", "math80_32b", m32_hmmt, False))
    t4 += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (TABLES_DIR / "tab_app_factorial_splits.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # 5. Appendix A4: Bounded ArXivMath Frontier Diagnostic
    arx = metrics["arxiv"]
    s5 = arx["sonnet55"]
    h5 = arx["haiku55"]
    gp = arx["gpt61_partial"]
    t5 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Bounded diagnostic experiments on the 23 \\texttt{ArXivMath} research problems from \\cite{lattimer2026ams} alongside the published higher-budget AMS cost curve on \\texttt{gpt-6.1-sol} (where ``Solved'' denotes a correct final answer together with a proof accepted by an LLM judge). Local \\texttt{claude-haiku-5-5} and \\texttt{claude-sonnet-5-5} runs use the verbatim AMS LLM-judge protocol and the local \\texttt{ams\\_prover} arm (distinct from vLLM \\texttt{AMS-Adapter}); the early-stopped 8-problem \\texttt{gpt-6.1-sol} slice is graded deterministically against locked gold and paired against published AMS on the exact same 8 problems.}",
        "\\label{tab:app_frontier_arxiv}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrr@{}}",
        "\\toprule",
        "Model / Regime & Method & $N$ & Right Ans. & Solved & Mean Cost \\\\",
        "\\midrule",
        "\\texttt{gpt-6.1-sol} (AMS published) & Lone Run 1 & 23 & 5/23 (21.7\\%) & 4/23 (17.4\\%) & \\$0.70 \\\\",
        "\\texttt{gpt-6.1-sol} (AMS published) & Lone Best-of-$k$ & 23 & 9/23 (39.1\\%) & 8/23 (34.8\\%) & \\$3.87 \\\\",
        "\\texttt{gpt-6.1-sol} (AMS published) & One Team of 4 & 23 & 14/23 (60.9\\%) & 13/23 (56.5\\%) & \\$12.07 \\\\",
        "\\texttt{gpt-6.1-sol} (AMS published) & Full AMS Prover (1,879 turns) & 23 & 18/23 (78.3\\%) & 18/23 (78.3\\%) & \\$33.78 \\\\",
        "\\midrule",
        f"\\texttt{{claude-haiku-5-5}} ($\\le 10$ calls) & \\texttt{{Naive}} / \\texttt{{ams\\_prover}} / \\texttt{{Ungated-Lat}} & 23 & {h5['naive']['right']} / {h5['ams_prover']['right']} / {h5['lateral_v2']['right']} & {h5['naive']['solved']} / {h5['ams_prover']['solved']} / {h5['lateral_v2']['solved']} & \\${h5['naive']['usd']:.2f}--\\${h5['ams_prover']['usd']:.2f} \\\\",
        f"\\texttt{{claude-sonnet-5-5}} ($\\le 10$ calls) & \\texttt{{Naive}} ($k=4$) & 23 & {s5['naive']['right']}/23 ({s5['naive']['right_pct']:.1f}\\%) & {s5['naive']['solved']}/23 ({s5['naive']['solved_pct']:.1f}\\%) & \\${s5['naive']['usd']:.2f} \\\\",
        f"\\texttt{{claude-sonnet-5-5}} ($\\le 10$ calls) & Local \\texttt{{ams\\_prover}} & 23 & {s5['ams_prover']['right']}/23 ({s5['ams_prover']['right_pct']:.1f}\\%) & {s5['ams_prover']['solved']}/23 ({s5['ams_prover']['solved_pct']:.1f}\\%) & \\${s5['ams_prover']['usd']:.2f} \\\\",
        f"\\texttt{{claude-sonnet-5-5}} ($\\le 10$ calls) & \\texttt{{Ungated-Lateral}} & 23 & {s5['lateral_v2']['right']}/23 ({s5['lateral_v2']['right_pct']:.1f}\\%) & {s5['lateral_v2']['solved']}/23 ({s5['lateral_v2']['solved_pct']:.1f}\\%) & \\${s5['lateral_v2']['usd']:.2f} \\\\",
        "\\midrule",
        f"\\texttt{{gpt-6.1-sol}} (AMS, same 8-prob.\\ slice) & Full AMS Prover ({gp['ams_turns_on_same_slice']:,.1f} API resp.) & {gp['n_lateral']} & {gp['ams_solved_on_same_slice']}/{gp['n_lateral']} ({100*gp['ams_solved_on_same_slice']/max(1,gp['n_lateral']):.1f}\\%) & {gp['ams_solved_on_same_slice']}/{gp['n_lateral']} ({100*gp['ams_solved_on_same_slice']/max(1,gp['n_lateral']):.1f}\\%) & \\${gp['ams_usd_on_same_slice']:.2f} \\\\",
        f"\\texttt{{gpt-6.1-sol}} ($\\le 11$ calls, 8-prob.\\ slice) & \\texttt{{CG-Lateral}} ({gp['strong_early_wrong']} strong + {gp['moderate_early_wrong']} mod.\\ early stops) & {gp['n_lateral']} & {gp['right_lateral']}/{gp['n_lateral']} ({100*gp['right_lateral']/max(1,gp['n_lateral']):.1f}\\%) & -- (proof not graded) & \\${gp['mean_usd']:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    (TABLES_DIR / "tab_app_frontier_arxiv.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")

    # 6. Appendix A5: Trial 1 Pure Early-Stop Isolation (Shared Wave 1, 320k Hard)
    t1 = metrics["trial123"]["trial1"]
    t6 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Pure early-stop isolation (\\texttt{Qwen3.5-9B}, strict 320{,}000-token hard cap, zero overshoots). Each problem shares the exact same Wave-1 trajectory between Early-ON and forced-continuation Early-OFF. Escapes count problems where Early-ON was wrong and Wave~2 recovered; regressions avoided count problems where Early-ON was right and Wave~2 degraded the answer.}",
        "\\label{tab:app_trial1_earlystop}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrr@{}}",
        "\\toprule",
        "Variant & Benchmark & Early-ON & Early-OFF & $\\Delta$ (pp) & Stops & Esc./Reg. & Tok. Save & Wall Save & Exact $p$ \\\\",
        "\\midrule",
    ]
    for vkey, vlbl in [("cg_direct", "\\texttt{CG-Direct}"), ("cg_lateral", "\\texttt{CG-Lateral}")]:
        for skey, slbl, n_s in [("math80", "MathArena80 ($N=80$)", 80), ("lcb60", "LiveCodeBench60 ($N=60$)", 60), ("pooled140", "\\textbf{Pooled ($N=140$)}", 140)]:
            d = t1[vkey][skey]
            on_s, off_s, mc = d["early_on"], d["early_off"], d["mcnemar_on_vs_off"]
            t6.append(
                f"{vlbl} & {slbl} & {on_s['k']}/{n_s} ({on_s['acc']:.1f}\\%) & {off_s['k']}/{n_s} ({off_s['acc']:.1f}\\%) & "
                f"{mc['delta_pp']:+.1f} & {d['would_early_stop']}/{n_s} & {d['false_consensus_escapes']}/{d['wave2_regressions_avoided']} & "
                f"{d['tok_save_pct']:.1f}\\% & {d['wall_save_pct']:.1f}\\% & {fmt_p(mc['p'])} \\\\"
            )
        if vkey == "cg_direct":
            t6.append("\\midrule")
    t6.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}"])
    (TABLES_DIR / "tab_app_trial1_earlystop.tex").write_text("\n".join(t6) + "\n", encoding="utf-8")

    # 7. Appendix A6: Trial 2 Strictly Budget-Matched 160k & 320k Comparison (7 Arms)
    t2 = metrics["trial123"]["trial2"]
    t2_labels = [
        ("cg_direct_hard", "\\texttt{CG-Direct}"),
        ("cg_lateral_hard", "\\texttt{CG-Lateral}"),
        ("maj8_hard", "\\texttt{Maj@8}"),
        ("adaptive_consistency", "\\texttt{Adaptive-Cons.}"),
        ("wave44_simple", "\\texttt{Wave44-Simple}"),
        ("ams_adapter_hard", "\\texttt{AMS-Hard}"),
        ("ams_adapter_wide", "\\texttt{AMS-Wide}"),
    ]
    t7 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Matched equal-token hard-budget comparison (\\texttt{Qwen3.5-9B}, 160k and 320k hard caps across MathArena80 and LiveCodeBench60, $1{,}960$ total evaluations; 320k \\texttt{CG-Direct} and \\texttt{CG-Lateral} reuse the Early-ON outcomes from Table~\\ref{tab:app_trial1_earlystop}). Decomposed solver wall-clock time excludes post-hoc grading ($0.0$\\,s on math; $5.8$--$14.2$\\,s on 160k coding and $10.4$--$19.3$\\,s on 320k coding). Pooled ($N=140$) exact McNemar contrasts for \\texttt{CG-Direct} under matched caps show no statistically significant accuracy separation from \\texttt{Maj@8} (160k: $+2.1$\\,pp, 95\\% CI $[-4.3, +8.6]$, $p=0.6636$; 320k: $+0.7$\\,pp, CI $[-5.0, +7.1]$, $p=1.0000$) or from \\texttt{Wave44-Simple} (160k: $+4.3$\\,pp, $p=0.2632$, $p_{\\mathrm{Holm}}=1.0000$; 320k: $+2.9$\\,pp, $p=0.5235$, $p_{\\mathrm{Holm}}=1.0000$). Across all $1{,}960$ runs, only one micro-overshoot occurred (\\texttt{Wave44-Simple} on \\texttt{apex\\_18} at 160k: $160{,}525$ tokens, $+0.33\\%$).}",
        "\\label{tab:app_hard_budget}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "Cap / Suite & Method & Solved (Acc.) & Tot.\\ Tok. & Out.\\ Tok. & Solver Wall & LLM API & Py/Pub \\\\",
        "\\midrule",
    ]
    blocks = [
        ("cap160k", "math80", "160k / Math80 (80)"),
        ("cap320k", "math80", "320k / Math80 (80)"),
        ("cap160k", "lcb60", "160k / LCB60 (60)"),
        ("cap320k", "lcb60", "320k / LCB60 (60)"),
    ]
    for bi, (ckey, dkey, blbl) in enumerate(blocks):
        arms_m = t2[ckey][dkey]["arms"]
        n_s = 80 if dkey == "math80" else 60
        for ai, (akey, albl) in enumerate(t2_labels):
            d = arms_m[akey]
            lead = blbl if ai == 0 else ""
            pypub = f"{d['python_tool_s']:.1f}/{d['public_test_s']:.1f}\\,s"
            t7.append(
                f"{lead} & {albl} & {d['k']}/{n_s} ({d['acc']:.1f}\\%) & {d['tot_tok']/1000:.1f}k & "
                f"{d['out_tok']/1000:.1f}k & {d['solver_wall_s']:.0f}\\,s & {d['llm_api_s']:.0f}\\,s & {pypub} \\\\"
            )
        if bi < len(blocks) - 1:
            t7.append("\\midrule")
    t7.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}"])
    (TABLES_DIR / "tab_app_hard_budget.tex").write_text("\n".join(t7) + "\n", encoding="utf-8")

    # 7b. Appendix A6b: Exact McNemar & Holm-Bonferroni Matrix for Trial 2 Primary Contrasts + Exploratory Maj@8
    t7b = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Exact two-sided paired McNemar contrasts for Trial~2 (Table~\\ref{tab:app_hard_budget}, \\texttt{Qwen3.5-9B} at 160k and 320k caps). Each cell reports the four pre-specified primary contrasts for \\texttt{CG-Direct} (Holm--Bonferroni adjusted within each 4-test family) plus the exploratory contrast against \\texttt{Maj@8} (unadjusted). No primary contrast is statistically significant ($p_{\\mathrm{Holm}} \\ge 0.2812$ across all cells; $p_{\\mathrm{Holm}} = 1.0000$ against \\texttt{Wave44-Simple} in every cell).}",
        "\\label{tab:app_trial2_mcnemar}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrr@{}}",
        "\\toprule",
        "Cap / Scope ($N$) & Contrast (\\texttt{CG-Direct} vs.) & Discordant & $\\Delta$ (pp) & 95\\% CI (pp) & Exact $p$ & $p_{\\mathrm{Holm}}$ \\\\",
        "\\midrule",
    ]
    t2_c_order = [
        ("cg_dir_vs_adapt", "\\texttt{Adaptive-Cons.} (prim.)", True),
        ("cg_dir_vs_wave44", "\\texttt{Wave44-Simple} (prim.)", True),
        ("cg_dir_vs_ams_hard", "\\texttt{AMS-Hard} (prim.)", True),
        ("cg_dir_vs_ams_wide", "\\texttt{AMS-Wide} (prim.)", True),
        ("cg_dir_vs_maj8", "\\texttt{Maj@8} (expl.)", False),
    ]
    t2_blocks_m = [
        ("cap160k", "math80", "160k / Math80 (80)"),
        ("cap160k", "lcb60", "160k / LCB60 (60)"),
        ("cap160k", "pooled140", "160k / Pooled (140)"),
        ("cap320k", "math80", "320k / Math80 (80)"),
        ("cap320k", "lcb60", "320k / LCB60 (60)"),
        ("cap320k", "pooled140", "320k / Pooled (140)"),
    ]
    for bi, (ckey, skey, slbl) in enumerate(t2_blocks_m):
        mmap = t2[ckey][skey]["mcnemar"]
        for ci, (mk, mlbl, is_prim) in enumerate(t2_c_order):
            m = mmap[mk]
            lead = slbl if ci == 0 else ""
            ph_s = fmt_p(m["p_holm"]) if is_prim else "--"
            t7b.append(
                f"{lead} & {mlbl} & +{m['a_only']}/-{m['b_only']} & {m['delta_pp']:+.2f} & "
                f"[{m['ci_lo_pp']:+.1f}, {m['ci_hi_pp']:+.1f}] & {fmt_p(m['p'])} & {ph_s} \\\\"
            )
        if bi < len(t2_blocks_m) - 1:
            t7b.append("\\midrule")
    t7b.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}"])
    (TABLES_DIR / "tab_app_trial2_mcnemar.tex").write_text("\n".join(t7b) + "\n", encoding="utf-8")

    # 8. Appendix A7: Trial 3a & 3b Preregistered ConfirmProspective60 (N=60 x 2 models, 320k Hard, 0 Overshoots)
    t3 = metrics["trial123"]["trial3"]
    t3b = metrics["trial123"]["trial3b"]
    t3_labels = [
        ("cg_direct_hard", "\\texttt{CG-Direct}"),
        ("cg_lateral_hard", "\\texttt{CG-Lateral}"),
        ("adaptive_consistency", "\\texttt{Adaptive-Cons.}"),
        ("wave44_simple", "\\texttt{Wave44-Simple}"),
        ("ams_adapter_hard", "\\texttt{AMS-Hard}"),
    ]
    t8 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Pre-specified prospective replication on \\texttt{ConfirmProspective60} across \\texttt{Qwen3.5-9B} (Panel~A, 300 runs) and \\texttt{Qwen3-32B-FP8} (Panel~B, 300 runs; 600 runs total, strict 320{,}000-token hard cap, zero overshoots): 30 problems from \\nolinkurl{MathArena/brumo_2025} and 30 from \\nolinkurl{MathArena/hmmt_nov_2025}. Exact McNemar contrasts versus \\texttt{CG-Direct} (primary: \\texttt{Adaptive-Cons.}; 3-test Holm secondary family: \\texttt{AMS-Hard}, \\texttt{Wave44-Simple}, \\texttt{CG-Lateral}).}",
        "\\label{tab:app_prospective60}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Method & Pooled ($N=60$) & BRUMO (30) & HMMT Nov (30) & Tot.\\ Tok. & Solver Wall & LLM API & vs.\\ \\texttt{CG-Direct} ($p$ / $p_{\\mathrm{Holm}}$) \\\\",
        "\\midrule",
    ]
    for panel_idx, (panel_title, tcur) in enumerate([
        ("\\multicolumn{8}{@{}l}{\\textbf{Panel A: \\texttt{Qwen3.5-9B} (300 runs, 320k hard cap, 0 overshoots)}} \\\\", t3),
        ("\\multicolumn{8}{@{}l}{\\textbf{Panel B: \\texttt{Qwen3-32B-FP8} (300 runs, 320k hard cap, 0 overshoots)}} \\\\", t3b),
    ]):
        if panel_idx > 0:
            t8.append("\\midrule")
        t8.append(panel_title)
        t8.append("\\midrule")
        vs_map = {
            "cg_direct_hard": "--",
            "cg_lateral_hard": f"{fmt_p(tcur['mcnemar']['cg_lat_vs_cg_dir']['p'])} / {fmt_p(tcur['mcnemar']['cg_lat_vs_cg_dir']['p_holm'])}",
            "adaptive_consistency": f"{fmt_p(tcur['mcnemar']['cg_dir_vs_adapt']['p'])} (prim.)",
            "wave44_simple": f"{fmt_p(tcur['mcnemar']['cg_dir_vs_wave44']['p'])} / {fmt_p(tcur['mcnemar']['cg_dir_vs_wave44']['p_holm'])}",
            "ams_adapter_hard": f"{fmt_p(tcur['mcnemar']['cg_dir_vs_ams_hard']['p'])} / {fmt_p(tcur['mcnemar']['cg_dir_vs_ams_hard']['p_holm'])}",
        }
        for akey, albl in t3_labels:
            d = tcur["arms"][akey]
            b = tcur["by_comp"]["brumo_2025"][akey]
            h = tcur["by_comp"]["hmmt_nov_2025"][akey]
            t8.append(
                f"{albl} & {d['k']}/60 ({d['acc']:.1f}\\%) & {b['k']}/30 ({b['acc']:.1f}\\%) & {h['k']}/30 ({h['acc']:.1f}\\%) & "
                f"{d['tot_tok']/1000:.1f}k & {d['solver_wall_s_raw']:.0f}\\,s & {d['llm_api_s_raw']:.0f}\\,s & {vs_map[akey]} \\\\"
            )
    t8.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}"])
    (TABLES_DIR / "tab_app_prospective60.tex").write_text("\n".join(t8) + "\n", encoding="utf-8")

    # 9. Section 4 Domain Summary Table of the 28 Curated Benchmark-Library Instances
    dom_order = [
        ("Covering \\& Hadwiger Geom.", "Disk covering (square $n=8,9,10$; triangle $7,8$; pentagon $6,7$; hexagon $8,9$) and exact Hadwiger simplices $\\Gamma_{n+3}(S^n)$, $\\Gamma_7(S^3)=7/11$"),
        ("Polyhedral \\& Comb.\\ Opt.", "Hirsch bounds $\\Delta(4,13)\\le 9$ and $\\Delta(4,14)\\le 10$, Seymour dyadic ($\\le 5, \\le 7$), Conforti--Cornu\\'ejols (rank $\\le 3$)"),
        ("Extremal Combinatorics", "Frankl height-5 and 3-set $h(D_T)\\le 3$, Tuza $\\Delta(T(G))\\le 5$, Tutte 3-flow (shores $\\le 11$), Earth--Moon ($i_3(G)\\le 1$)"),
        ("Discrete \\& Convex Geometry", "Packing unit regular hexagons ($n=6,7$) and Szemer\\'edi--Trotter point--line incidence lower bounds (AlphaEvolve repository)"),
        ("Math.\\ Physics \\& Biology", "Static vacuum Einstein $\\Lambda>0$ (cubic reduction), conformally hyperbolic AdS Penrose ($\\Lambda=-3$), dual-site phosphorylation"),
        ("Analysis \\& Poly.\\ Ineq.", "Primal Smale mean value conjecture at $d=6$ (exact $\\mathbb{Q}$-SOS) and Rudin polynomials on $\\mathbb{S}^d$ (AlphaEvolve repository)"),
    ]
    n_tot = len(ZENODO_28_RECORDS)
    n_comp = sum(1 for r in ZENODO_28_RECORDS if r[4] == "Closed")
    n_part = sum(1 for r in ZENODO_28_RECORDS if r[4] == "Subcase")
    n_po = sum(1 for r in ZENODO_28_RECORDS if r[7] == "Yes*")
    med_h = float(np.median([r[5] for r in ZENODO_28_RECORDS]))
    t9 = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Domain breakdown of the {n_tot} curated open-problem instances archived on Zenodo under the open-research \\texttt{{CG-Lateral}} protocol ({n_comp} fully closed instances, {n_part} proved subcases/regimes of broader open conjectures; median active wall-clock {med_h:.1f}\\,h excluding unattended idle gaps $>1.5$\\,h; \\texttt{{PO}} contributed on {n_po}/{n_tot} instances). Full per-instance telemetry and DOIs appear in Table~\\ref{{tab:app_zenodo28}}.}}",
        "\\label{tab:zenodo_domains}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lcccp{9.6cm}@{}}",
        "\\toprule",
        "Mathematical Domain & Instances & Closed / Subcase & \\texttt{PO}* & Representative Certified Results \\\\",
        "\\midrule",
    ]
    total_check = 0
    for dname, summary in dom_order:
        rows_d = [r for r in ZENODO_28_RECORDS if r[1] == dname]
        cnt = len(rows_d)
        c_cnt = sum(1 for r in rows_d if r[4] == "Closed")
        p_cnt = sum(1 for r in rows_d if r[4] == "Subcase")
        po_cnt = sum(1 for r in rows_d if r[7] == "Yes*")
        total_check += cnt
        t9.append(f"{dname} & {cnt} & {c_cnt} / {p_cnt} & {po_cnt} & {summary} \\\\")
    assert total_check == n_tot, f"Domain count mismatch: {total_check} vs {n_tot}"
    t9.extend([
        "\\midrule",
        f"\\textbf{{Total Curated Portfolio}} & \\textbf{{{n_tot}}} & \\textbf{{{n_comp} / {n_part}}} & \\textbf{{{n_po}}} & All {n_tot} archived with Lean~4 kernel checks (7 Full pure + 1 Full Mathlib, 18 Core, 2 Axiom) \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ])
    (TABLES_DIR / "tab_zenodo_domains.tex").write_text("\n".join(t9) + "\n", encoding="utf-8")

    # 10. Appendix A: Complete 28-Instance Public Zenodo Catalog with Telemetry, Lean Scope & PO Base Rate (Closed first)
    t10 = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Per-instance telemetry for all {n_tot} curated public Zenodo preprints, ordered with fully closed instances first (all DOIs carry the prefix \\texttt{{10.5281/zenodo.}}; v2 revisions appear on Records~12, 15, 17, 27, and~28; ``0-split'' on Records~7--9 denotes zero interval-subdivision splits needed). \\emph{{Status}} distinguishes fully closed open instances (\\emph{{Closed}}: {n_comp}, Records~1--13) from complete proofs of challenging open subcases, auxiliary bounds, or sharpened constants on broader conjectures (\\emph{{Subcase}}: {n_part}, Records~14--28). \\emph{{Active Wall}} sums consecutive artifact-timestamp intervals $\\le 1.5$\\,h per instance, excluding unattended idle gaps $> 1.5$\\,h. \\emph{{Audits (Models)}} reports cross-family referee/audit rounds and all frontier model families participating across generation and auditing (G = Google Gemini, A = Anthropic Claude, O = OpenAI GPT; e.g., on Record~3, G led generation while A and O executed the 4 audit rounds). \\emph{{\\texttt{{PO}}}} marks author-logged observational attribution of whether a fresh or directly carried-over agent-generated provocation preceded the key reformulation (\\texttt{{Yes*}}: {n_po}/{n_tot}, including direct carry-over of the $n=8$ corner-reach pivot on Record~2) or no new provocation was used (\\texttt{{No}}: {n_tot - n_po}/{n_tot}, including Record~3). \\emph{{Scope}} states what Lean~4 checks: \\emph{{Full}} = complete discrete/combinatorial statement (7 Pure Lean~4.36.0 records plus Record~15, which imports Mathlib and uses \\texttt{{native\\_decide}}), \\emph{{Core}} = finite/algebraic certificate core in Pure Lean~4 without Mathlib $\\mathbb{{R}}$ (18 records; continuous bridge proved in the accompanying manuscript), \\emph{{Axiom}} = axiomatic 3-sphere interface linked to SAT unsatisfiability (2 records). \\emph{{Thms}} reports public compiled Lean~4 theorems matching the Zenodo archives (all 27 records other than Record~15 use zero-dependency Pure Lean~4.36.0, \\texttt{{0 sorry}}, \\texttt{{leanchecker}}-verified; *Record~15 imports Mathlib across 14 modules, 108 theorems, 279 lemmas, 8{{,}}974 lines, using \\texttt{{native\\_decide}} in \\texttt{{Case2Certificate.lean}}; $^{{\\dagger}}$Records~14 and~24 pair Pure Lean~4.36.0 with a standalone Python RUP checker for binary DRAT proofs).}}",
        "\\label{tab:app_zenodo28}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}rlllrrcllrr@{}}",
        "\\toprule",
        "\\# & Domain & Problem Instance & Library & Status & Active Wall & Audits (Models) & \\texttt{PO} & Scope & Thms & Zenodo ID \\\\",
        "\\midrule",
    ]
    prev_status = None
    for idx, dom, title, src, status, wall_h, aud, po_tag, lscope, thms, doi_id in ZENODO_28_RECORDS:
        if prev_status is not None and status != prev_status:
            t10.append("\\midrule")
        prev_status = status
        t10.append(
            f"{idx} & {dom} & {title} & {src} & {status} & {wall_h:.1f}\\,h & {aud} & {po_tag} & {lscope} & {thms} & \\texttt{{{doi_id}}} \\\\"
        )
    t10.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}"])
    (TABLES_DIR / "tab_app_zenodo28.tex").write_text("\n".join(t10) + "\n", encoding="utf-8")

    # 11. Appendix A2: Ten Excluded Exploratory Zenodo Preprints (Selection Transparency)
    t11 = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Ten additional Zenodo preprints archived during broader exploratory runs and deliberately excluded from the 28-instance curated portfolio (Section~\\ref{sec:discovery}), listed for selection transparency (all DOIs carry the prefix \\texttt{10.5281/zenodo.}).}",
        "\\label{tab:app_excluded10}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}rllll@{}}",
        "\\toprule",
        "\\# & Problem / Preprint Topic & Library & Zenodo ID & Exclusion Reason \\\\",
        "\\midrule",
    ]
    for eidx, etitle, esrc, edoi, ereason in EXCLUDED_10_RECORDS:
        t11.append(f"{eidx} & {etitle} & {esrc} & \\texttt{{{edoi}}} & {ereason} \\\\")
    t11.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}"])
    (TABLES_DIR / "tab_app_excluded10.tex").write_text("\n".join(t11) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    raw, lcb_diff = load_all_upscale()
    arms5 = ["naive_pass1", "naive_maj_k", "ams_adapter_patched", "lateral_v22_no_prov", "lateral_v22"]
    arms7 = ["naive_pass1", "naive_maj_k", "ams_adapter_patched", "lateral_no_po_no_taboo", "lateral_v2", "lateral_v22_no_prov", "lateral_v22"]

    suites_summary = {}
    suite_mcn = {}
    for skey in ("math80_9b", "confirm60_9b", "lcb60_9b", "math80_32b"):
        suites_summary[skey] = {arm: summarize_arm_map(raw[skey][arm]) for arm in raw[skey]}
        suite_mcn[skey] = {
            "cg_lat_vs_pass": mcnemar_exact(raw[skey]["lateral_v22"], raw[skey]["naive_pass1"]),
            "cg_dir_vs_pass": mcnemar_exact(raw[skey]["lateral_v22_no_prov"], raw[skey]["naive_pass1"]),
            "cg_lat_vs_ams": mcnemar_exact(raw[skey]["lateral_v22"], raw[skey]["ams_adapter_patched"]),
            "cg_dir_vs_ams": mcnemar_exact(raw[skey]["lateral_v22_no_prov"], raw[skey]["ams_adapter_patched"]),
            "cg_lat_vs_maj": mcnemar_exact(raw[skey]["lateral_v22"], raw[skey]["naive_maj_k"]),
            "cg_dir_vs_maj": mcnemar_exact(raw[skey]["lateral_v22_no_prov"], raw[skey]["naive_maj_k"]),
            "cg_lat_vs_cg_dir": mcnemar_exact(raw[skey]["lateral_v22"], raw[skey]["lateral_v22_no_prov"]),
        }

    def build_pooled(skeys: Sequence[str], arm_list: Sequence[str], drop_confirm_dups: bool = False) -> Dict[str, Any]:
        dups = {"aime_2026_I_10", "aime_2026_I_13"} if drop_confirm_dups else set()
        pmap = {a: {} for a in arm_list}
        for sk in skeys:
            for a in arm_list:
                for pid, r in raw[sk][a].items():
                    if sk == "confirm60_9b" and pid in dups:
                        continue
                    pmap[a][f"{sk}::{pid}"] = r
        arms_out = {a: summarize_arm_map(pmap[a]) for a in arm_list}
        mcn = {
            "cg_dir_vs_pass": mcnemar_exact(pmap["lateral_v22_no_prov"], pmap["naive_pass1"]),
            "cg_dir_vs_maj": mcnemar_exact(pmap["lateral_v22_no_prov"], pmap["naive_maj_k"]),
            "cg_dir_vs_ams": mcnemar_exact(pmap["lateral_v22_no_prov"], pmap["ams_adapter_patched"]),
            "cg_dir_vs_cg_lat": mcnemar_exact(pmap["lateral_v22_no_prov"], pmap["lateral_v22"]),
            "cg_lat_vs_pass": mcnemar_exact(pmap["lateral_v22"], pmap["naive_pass1"]),
            "cg_lat_vs_maj": mcnemar_exact(pmap["lateral_v22"], pmap["naive_maj_k"]),
            "cg_lat_vs_ams": mcnemar_exact(pmap["lateral_v22"], pmap["ams_adapter_patched"]),
            "cg_lat_vs_cg_dir": mcnemar_exact(pmap["lateral_v22"], pmap["lateral_v22_no_prov"]),
        }
        if "lateral_no_po_no_taboo" in pmap:
            mcn["cg_dir_vs_ung_dir"] = mcnemar_exact(pmap["lateral_v22_no_prov"], pmap["lateral_no_po_no_taboo"])
            mcn["cg_lat_vs_ung_dir"] = mcnemar_exact(pmap["lateral_v22"], pmap["lateral_no_po_no_taboo"])
            mcn["cg_lat_vs_ung_lat"] = mcnemar_exact(pmap["lateral_v22"], pmap["lateral_v2"])
            mcn["ung_lat_vs_ung_dir"] = mcnemar_exact(pmap["lateral_v2"], pmap["lateral_no_po_no_taboo"])
        return {"arms": arms_out, "mcnemar": mcn}

    pooled_all_280 = build_pooled(["math80_9b", "confirm60_9b", "lcb60_9b", "math80_32b"], arms5)
    pooled_all_278 = build_pooled(["math80_9b", "confirm60_9b", "lcb60_9b", "math80_32b"], arms5, drop_confirm_dups=True)
    pooled_math_220 = build_pooled(["math80_9b", "confirm60_9b", "math80_32b"], arms5)
    pooled_math_218 = build_pooled(["math80_9b", "confirm60_9b", "math80_32b"], arms5, drop_confirm_dups=True)
    pooled_math_140 = build_pooled(["math80_9b", "confirm60_9b"], arms5)
    pooled_post_freeze_140 = build_pooled(["confirm60_9b", "math80_32b"], arms5)
    pooled_post_freeze_138 = build_pooled(["confirm60_9b", "math80_32b"], arms5, drop_confirm_dups=True)
    pooled_fact_140 = build_pooled(["math80_9b", "lcb60_9b"], arms7)
    confirm58_dedup = build_pooled(["confirm60_9b"], arms5, drop_confirm_dups=True)

    # Problem-clustered sign-flip sensitivity test (N=278 deduplicated / 198 distinct problems)
    cl_pairs = [
        ("cg_dir_vs_pass", "lateral_v22_no_prov", "naive_pass1"),
        ("cg_dir_vs_maj", "lateral_v22_no_prov", "naive_maj_k"),
        ("cg_dir_vs_ams", "lateral_v22_no_prov", "ams_adapter_patched"),
        ("cg_dir_vs_cg_lat", "lateral_v22_no_prov", "lateral_v22"),
        ("cg_lat_vs_pass", "lateral_v22", "naive_pass1"),
        ("cg_lat_vs_maj", "lateral_v22", "naive_maj_k"),
        ("cg_lat_vs_ams", "lateral_v22", "ams_adapter_patched"),
        ("cg_lat_vs_cg_dir", "lateral_v22", "lateral_v22_no_prov"),
    ]
    clustered_198 = {k: clustered_sign_flip_p(raw, a, b, suites=("math80_9b", "confirm60_9b", "lcb60_9b", "math80_32b"), drop_confirm_dups=True) for k, a, b in cl_pairs}
    clustered_math_138 = {k: clustered_sign_flip_p(raw, a, b, suites=("math80_9b", "confirm60_9b", "math80_32b"), drop_confirm_dups=True) for k, a, b in cl_pairs}
    for cl_dict in (clustered_198, clustered_math_138):
        for fam in (
            ["cg_dir_vs_pass", "cg_dir_vs_maj", "cg_dir_vs_ams", "cg_dir_vs_cg_lat"],
            ["cg_lat_vs_pass", "cg_lat_vs_maj", "cg_lat_vs_ams", "cg_lat_vs_cg_dir"],
        ):
            adj = holm_bonferroni([cl_dict[k]["p_clustered"] for k in fam])
            for k, pa in zip(fam, adj):
                cl_dict[k]["p_holm"] = pa

    def holm_dict(mmap: Dict[str, Any], keys: Sequence[str]) -> Dict[str, float]:
        adj = holm_bonferroni([mmap[k]["p"] for k in keys])
        return dict(zip(keys, adj))

    holm_all = {}
    holm_all.update(holm_dict(pooled_all_280["mcnemar"], ["cg_dir_vs_pass", "cg_dir_vs_maj", "cg_dir_vs_ams", "cg_dir_vs_cg_lat"]))
    holm_all.update(holm_dict(pooled_all_280["mcnemar"], ["cg_lat_vs_pass", "cg_lat_vs_maj", "cg_lat_vs_ams", "cg_lat_vs_cg_dir"]))
    holm_math = {}
    holm_math.update(holm_dict(pooled_math_220["mcnemar"], ["cg_dir_vs_pass", "cg_dir_vs_maj", "cg_dir_vs_ams", "cg_dir_vs_cg_lat"]))
    holm_math.update(holm_dict(pooled_math_220["mcnemar"], ["cg_lat_vs_pass", "cg_lat_vs_maj", "cg_lat_vs_ams", "cg_lat_vs_cg_dir"]))
    holm_fact = holm_dict(pooled_fact_140["mcnemar"], ["cg_dir_vs_ung_dir", "cg_lat_vs_ung_lat", "ung_lat_vs_ung_dir", "cg_lat_vs_cg_dir"])
    holm_c60 = holm_dict(suite_mcn["confirm60_9b"], ["cg_lat_vs_pass", "cg_lat_vs_maj", "cg_lat_vs_ams", "cg_lat_vs_cg_dir"])
    holm_c58 = holm_dict(confirm58_dedup["mcnemar"], ["cg_lat_vs_pass", "cg_lat_vs_maj", "cg_lat_vs_ams", "cg_lat_vs_cg_dir"])

    m9_easy_pids = [p for p, r in raw["math80_9b"]["naive_pass1"].items() if r["correct"]]
    math80_9b_pass1_correct_ams_k = sum(1 for p in m9_easy_pids if raw["math80_9b"]["ams_adapter_patched"][p]["correct"])

    metrics = {
        "archives": {
            "suite1_zip_sha256": sha256_file(ZIP_SUITE1),
            "suite2_zip_sha256": sha256_file(ZIP_SUITE2),
            "trial123_zip_sha256": sha256_file(ZIP_TRIAL123),
            "trial3b_zip_sha256": sha256_file(ZIP_TRIAL3B),
            "prospective60_dataset_sha256": sha256_file(DATASET_PROSPECTIVE60),
            "haiku_zip_sha256": sha256_file(ZIP_HAIKU),
            "sonnet_zip_sha256": sha256_file(ZIP_SONNET),
            "gpt61_results_sha256": sha256_file(GPT61_RESULTS),
            "gold_arxiv_sha256": sha256_file(GOLD_ARXIV),
            "prereg_doc_sha256": sha256_file(PREREG_DOC),
        },
        "suites": suites_summary,
        "suite_mcnemar": suite_mcn,
        "pooled": {
            "all_280": pooled_all_280,
            "all_278": pooled_all_278,
            "math_220": pooled_math_220,
            "math_218": pooled_math_218,
            "math_140_9b": pooled_math_140,
            "post_freeze_140": pooled_post_freeze_140,
            "post_freeze_138": pooled_post_freeze_138,
            "factorial_140": pooled_fact_140,
        },
        "confirm58_dedup": confirm58_dedup,
        "clustered_198": clustered_198,
        "clustered_math_138": clustered_math_138,
        "holm": {
            "all_280": holm_all,
            "math_220": holm_math,
            "factorial_140": holm_fact,
            "confirm60_9b": holm_c60,
            "confirm58_dedup": holm_c58,
        },
        "math80_9b_pass1_correct_ams_k": math80_9b_pass1_correct_ams_k,
        "arxiv": load_arxiv_diagnostics(),
        "trial123": load_trial123_metrics(),
    }

    (PAPER_DIR / "paper_metrics_verified.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_val_macros(metrics)
    write_tables(metrics, raw, lcb_diff)
    make_fig1_glance(metrics)
    make_fig2_architecture()
    make_fig3_causal_contingency(metrics)
    make_fig4_hard_budget_prospective(metrics)

    print("BUILD PAPER ASSETS COMPLETE (EXIT 0).")
    print("Pooled N=280:", {a: f"{metrics['pooled']['all_280']['arms'][a]['k']}/280 ({metrics['pooled']['all_280']['arms'][a]['acc']}%)" for a in arms5})
    print("Generated tables:", sorted(p.name for p in TABLES_DIR.glob("*.tex")))
    print("Generated figures:", sorted(p.name for p in FIGS_DIR.glob("*.pdf")))


if __name__ == "__main__":
    main()
