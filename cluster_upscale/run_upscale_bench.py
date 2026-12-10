"""Upscale Blackwell 96 GB sharded benchmark runner (self-managed local vLLM server).

Guarantees:
  - Strict zero-leak separation: strips `gold_answer` and `private_test_cases` into a
    clean `public_problem` dict BEFORE passing to any experimental arm.
  - Exact matched model weights, local Python sandbox, and BudgetTracker caps across all arms.
  - Crash-resumable append-only `results.jsonl` per shard.
  - Deterministic post-hoc grading (`grade_math` or `grade_lcb`) + `shard_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from graders import grade_lcb, grade_math
from lateral_arms import ARM_REGISTRY
from vllm_client import VLLMClient


def _find_free_port(start: int = 8100, end: int = 8900) -> int:
    for p in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return 8000


def _wait_vllm_ready(url: str, proc: subprocess.Popen, timeout_s: int = 600) -> None:
    t0 = time.monotonic()
    health_url = url.rstrip("/") + "/health"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"vLLM server did not become healthy at {health_url} within {timeout_s}s")


def start_vllm_server(
    model_path: str,
    served_name: str,
    port: int,
    *,
    vllm_bin: str,
    dtype: str = "bfloat16",
    quantization: str = "",
    max_model_len: int = 32768,
    gpu_mem_util: float = 0.90,
    language_model_only: bool = False,
    reasoning_parser: str = "qwen3",
    tool_call_parser: str = "qwen3_coder",
    log_path: Path,
) -> subprocess.Popen:
    cmd = [
        vllm_bin,
        "serve",
        model_path,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        tool_call_parser,
    ]
    if reasoning_parser:
        cmd += ["--reasoning-parser", reasoning_parser]
    if language_model_only:
        cmd += ["--language-model-only"]
    if quantization:
        cmd += ["--quantization", quantization]

    print(f"[vllm] launching: {' '.join(cmd)}", flush=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    proc._log_handle = log_f  # type: ignore[attr-defined]
    return proc


def stop_vllm_server(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        fh = getattr(proc, "_log_handle", None)
        if fh:
            fh.close()
    except Exception:
        pass


def strip_private_fields(rec: Dict[str, Any], domain: str) -> Dict[str, Any]:
    """Strictly remove all gold answers / private hidden tests before solver invocation."""
    if domain == "math":
        return {
            "problem_id": rec["problem_id"],
            "benchmark": rec.get("benchmark", ""),
            "statement": rec["statement"],
        }
    return {
        "problem_id": rec["problem_id"],
        "benchmark": rec.get("benchmark", ""),
        "question_id": rec.get("question_id", ""),
        "question_title": rec.get("question_title", ""),
        "question_content": rec["question_content"],
        "starter_code": rec.get("starter_code", ""),
        "difficulty": rec.get("difficulty", ""),
        "platform": rec.get("platform", ""),
        "public_test_cases": rec.get("public_test_cases") or [],
        "metadata": rec.get("metadata", "{}"),
    }


def load_completed_keys(results_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not results_path.exists():
        return done
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "problem_id" in obj and "arm" in obj:
                    done.add((str(obj["problem_id"]), str(obj["arm"])))
            except Exception:
                continue
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-path", type=Path, required=True)
    ap.add_argument("--domain", choices=["math", "coding"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--served-model", type=str, default="qwen-local")
    ap.add_argument("--vllm-url", type=str, default="")
    ap.add_argument("--vllm-bin", type=str, default=str(Path(sys.executable).parent / "vllm"))
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--quantization", type=str, default="")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument("--reasoning-parser", type=str, default="qwen3")
    ap.add_argument("--tool-call-parser", type=str, default="qwen3_coder")
    ap.add_argument("--arms", type=str, default="naive_pass1,naive_maj_k,ams_official,lateral_v2,lateral_no_po_no_taboo")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-benchmark", type=str, default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-calls", type=int, default=12)
    ap.add_argument("--naive-k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=160000)
    ap.add_argument("--per-call-max-tokens", type=int, default=8192)
    ap.add_argument("--strict-budget", action="store_true", help="Enforce hard per-request token reservation (zero overshoot).")
    ap.add_argument("--tool-policy", choices=["local_python", "none"], default="local_python")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_REGISTRY:
            raise ValueError(f"Unknown arm: {a}")

    # Load full dataset & apply deterministic shard split
    all_rows = [json.loads(ln) for ln in args.dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.only_benchmark:
        all_rows = [r for r in all_rows if r.get("benchmark") == args.only_benchmark]
    shard_rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard_idx]
    if args.limit > 0:
        shard_rows = shard_rows[: args.limit]
    print(f"[bench] dataset={args.dataset_path.name} domain={args.domain} shard={args.shard_idx}/{args.num_shards} n={len(shard_rows)} arms={arms}", flush=True)

    results_path = args.out_dir / f"results_shard{args.shard_idx}.jsonl"
    done_keys = load_completed_keys(results_path)
    print(f"[bench] already completed pairs in shard: {len(done_keys)}", flush=True)

    vllm_proc: Optional[subprocess.Popen] = None
    vllm_url = args.vllm_url.strip()

    try:
        if not vllm_url:
            port = _find_free_port(8100 + args.shard_idx * 10, 8900)
            vllm_url = f"http://127.0.0.1:{port}"
            vllm_proc = start_vllm_server(
                args.model_path,
                args.served_model,
                port,
                vllm_bin=args.vllm_bin,
                dtype=args.dtype,
                quantization=args.quantization,
                max_model_len=args.max_model_len,
                language_model_only=args.language_model_only,
                reasoning_parser=args.reasoning_parser,
                tool_call_parser=args.tool_call_parser,
                log_path=args.out_dir / f"vllm_shard{args.shard_idx}.log",
            )
            _wait_vllm_ready(vllm_url, vllm_proc, timeout_s=600)
            print(f"[vllm] READY at {vllm_url}", flush=True)

        client = VLLMClient(
            model=args.served_model,
            base_url=vllm_url.rstrip("/") + "/v1",
            tool_policy=args.tool_policy,
            max_tokens=args.per_call_max_tokens,
            max_concurrency=max(8, args.workers * 4),
        )

        write_lock = threading.Lock()
        jobs = [(rec, arm) for rec in shard_rows for arm in arms if (str(rec["problem_id"]), arm) not in done_keys]
        print(f"[bench] pending (problem, arm) pairs: {len(jobs)}", flush=True)

        def _execute_pair(rec: Dict[str, Any], arm: str) -> Dict[str, Any]:
            t0 = time.monotonic()
            pub_prob = strip_private_fields(rec, args.domain)
            fn = ARM_REGISTRY[arm]
            if arm == "naive_pass1":
                res = fn(client, pub_prob, domain=args.domain, max_tokens=min(args.max_tokens, 40_000))
            elif arm == "naive_maj_k":
                res = fn(client, pub_prob, domain=args.domain, k=args.naive_k, max_tokens=args.max_tokens, strict_budget=args.strict_budget)
            elif arm in ("cg_direct_paired_gate", "cg_lateral_paired_gate", "cg_direct_hard", "cg_lateral_hard", "adaptive_consistency", "wave44_simple", "maj8_hard", "ams_adapter_hard", "ams_adapter_wide"):
                res = fn(client, pub_prob, domain=args.domain, max_calls=args.max_calls, max_tokens=args.max_tokens, strict_budget=True)
            else:
                res = fn(client, pub_prob, domain=args.domain, max_calls=args.max_calls, max_tokens=args.max_tokens)
            solver_wall_s = time.monotonic() - t0

            # Strict POST-HOC deterministic grading (timed separately from solver wall-clock)
            tg0 = time.monotonic()
            if args.domain == "math":
                g_final = grade_math(rec["gold_answer"], res.get("final_answer"))
                g_w1 = grade_math(rec["gold_answer"], res.get("wave1_answer"))
            else:
                g_final = grade_lcb(rec, res.get("final_answer"))
                g_w1 = grade_lcb(rec, res.get("wave1_answer"))

            paired_early = res.get("paired_early_on")
            paired_early_graded: Optional[Dict[str, Any]] = None
            if isinstance(paired_early, dict):
                if args.domain == "math":
                    g_eo = grade_math(rec["gold_answer"], paired_early.get("answer"))
                else:
                    g_eo = grade_lcb(rec, paired_early.get("answer"))
                paired_early_graded = dict(paired_early)
                paired_early_graded["correct"] = g_eo.correct
                paired_early_graded["grade"] = g_eo.to_dict()
            grading_s = time.monotonic() - tg0
            total_wall_s = time.monotonic() - t0

            bsnap = res.get("budget_snapshot") or {}
            timing_breakdown = {
                "total_wall_s": round(total_wall_s, 3),
                "solver_wall_s": round(solver_wall_s, 3),
                "llm_api_s": bsnap.get("llm_api_s", 0.0),
                "python_tool_s": bsnap.get("python_tool_s", 0.0),
                "public_test_s": bsnap.get("public_test_s", 0.0),
                "posthoc_grading_s": round(grading_s, 3),
                "api_requests_count": bsnap.get("api_requests_count", 0),
                "overshoot": bool(bsnap.get("overshoot", False)),
                "strict_budget": bool(bsnap.get("strict_budget", args.strict_budget)),
            }

            row = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "problem_id": rec["problem_id"],
                "benchmark": rec.get("benchmark", ""),
                "domain": args.domain,
                "model": args.served_model,
                "arm": arm,
                "shard_idx": args.shard_idx,
                "correct": g_final.correct,
                "verified_solved": bool(g_final.correct and res.get("verified_stop", False)),
                "wave1_correct": g_w1.correct,
                "grade_final": g_final.to_dict(),
                "grade_wave1": g_w1.to_dict(),
                "verified_stop": bool(res.get("verified_stop", False)),
                "calls_used": res.get("calls_used", 0),
                "tokens_used": res.get("tokens_used", 0),
                "output_tokens_used": res.get("output_tokens_used", 0),
                "reasoning_tokens_used": res.get("reasoning_tokens_used", 0),
                "synthetic_usd": res.get("synthetic_usd", 0.0),
                "wave1_calls": res.get("wave1_calls", 0),
                "wave1_tokens": res.get("wave1_tokens", 0),
                "wall_clock_s": round(total_wall_s, 2),
                "timing_breakdown": timing_breakdown,
                "final_answer_preview": str(res.get("final_answer") or "")[:400],
                "diagnostics": res.get("diagnostics", {}),
            }
            if paired_early_graded is not None:
                row["paired_early_on"] = paired_early_graded
            with write_lock:
                with results_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
            print(
                f"[done] {rec['problem_id']} | {arm:22s} | ok={int(g_final.correct)} w1={int(g_w1.correct)} "
                f"| calls={row['calls_used']:2d} tok={row['tokens_used']:6d} | {row['wall_clock_s']:.1f}s",
                flush=True,
            )
            return row

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_execute_pair, rec, arm) for rec, arm in jobs]
            for fut in as_completed(futs):
                fut.result()

        # Write compact per-shard summary
        all_done = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_arm: Dict[str, List[Dict[str, Any]]] = {}
        for r in all_done:
            by_arm.setdefault(r["arm"], []).append(r)
        summary = {}
        for arm, rows in sorted(by_arm.items()):
            n = len(rows)
            k = sum(1 for r in rows if r["correct"])
            kw1 = sum(1 for r in rows if r["wave1_correct"])
            summary[arm] = {
                "n": n,
                "correct": k,
                "acc_pct": round(100.0 * k / n, 2) if n else 0.0,
                "wave1_acc_pct": round(100.0 * kw1 / n, 2) if n else 0.0,
                "mean_calls": round(sum(r["calls_used"] for r in rows) / n, 2) if n else 0.0,
                "mean_tokens": round(sum(r["tokens_used"] for r in rows) / n, 1) if n else 0.0,
                "mean_output_tokens": round(sum(r["output_tokens_used"] for r in rows) / n, 1) if n else 0.0,
                "mean_wall_s": round(sum(r["wall_clock_s"] for r in rows) / n, 1) if n else 0.0,
            }
        (args.out_dir / f"shard{args.shard_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("=== SHARD SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        stop_vllm_server(vllm_proc)


if __name__ == "__main__":
    main()
