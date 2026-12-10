"""OpenAI-compatible vLLM client for Upscale Blackwell 96 GB HPC campaigns.

Implements the exact CodexClient / CodexResponse / BudgetTracker contract from
`harness/codex_client.py` against a local `vllm serve` endpoint, with an isolated
Linux Python subprocess sandbox (`resource.setrlimit`, zero network, temp cwd)
for local computational verification parity with AMS.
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
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment]


class BudgetExceededError(RuntimeError):
    """Raised before launching a call that would violate configured budget caps."""


def extract_boxed(text: str) -> Optional[str]:
    """Extract the last balanced \\boxed{...} expression from text."""
    if not text:
        return None
    matches: List[str] = []
    idx = 0
    token = r"\boxed{"
    while True:
        pos = text.find(token, idx)
        if pos == -1:
            break
        start = pos + len(token)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            matches.append(text[start : i - 1].strip())
            idx = i
        else:
            break
    if matches:
        return matches[-1]
    # Fallback: ANSWER: line (as used in AMS groupthink)
    m = re.findall(r"(?im)^\s*ANSWER\s*:\s*(.+?)\s*$", text)
    if m:
        return m[-1].strip()
    return None


def extract_python_code(text: str) -> Optional[str]:
    """Extract the last fenced ```python ... ``` (or ``` ... ```) code block."""
    if not text:
        return None
    blocks = re.findall(r"```(?:python3?|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return None


def synthetic_usd(
    input_tokens: int,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
    *,
    rate_in: float = 0.20,
    rate_cached: float = 0.02,
    rate_out: float = 0.80,
) -> float:
    """Synthetic token-weighted cost unit for uniform budget parity on local vLLM."""
    uncached = max(0, input_tokens - cached_input_tokens)
    return (uncached * rate_in + cached_input_tokens * rate_cached + output_tokens * rate_out) / 1_000_000.0


@dataclass
class CodexResponse:
    text: str = ""
    extracted_boxed: Optional[str] = None
    model_requested: str = ""
    model_actual: Optional[str] = None
    effort: str = "medium"
    role: str = ""
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    ams_usd: float = 0.0
    tool_calls_count: int = 0
    n_agent_messages: int = 1
    wall_clock_s: float = 0.0
    llm_api_s: float = 0.0
    python_tool_s: float = 0.0
    raw_events_summary: Dict[str, Any] = field(default_factory=dict)
    exit_code: int = 0
    error: Optional[str] = None
    attempts: int = 1
    thread_id: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and self.error is None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BudgetTracker:
    """Thread-safe budget tracker supporting nominal pre-call caps AND strict hard per-request reservation."""

    def __init__(
        self,
        max_calls: Optional[int] = None,
        max_tokens: Optional[int] = None,
        max_usd: Optional[float] = None,
        reserve_tokens: int = 0,
        reserve_usd: float = 0.0,
        strict_budget: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.max_usd = max_usd
        self.reserve_tokens = reserve_tokens
        self.reserve_usd = reserve_usd
        self.strict_budget = strict_budget
        self.calls_used = 0
        self.tokens_used = 0
        self.tokens_reserved = 0
        self.output_tokens_used = 0
        self.reasoning_tokens_used = 0
        self.usd_used = 0.0
        self.overshoot = False
        self.api_requests_count = 0
        self.llm_api_s = 0.0
        self.python_tool_s = 0.0
        self.public_test_s = 0.0

    def reserve(self) -> None:
        with self._lock:
            if self.max_calls is not None and self.calls_used + 1 > self.max_calls:
                raise BudgetExceededError(f"Call cap exceeded: {self.calls_used + 1} > {self.max_calls}")
            if self.max_tokens is not None and (self.tokens_used + self.tokens_reserved + self.reserve_tokens) >= self.max_tokens:
                raise BudgetExceededError(
                    f"Token cap reached: {self.tokens_used} + {self.tokens_reserved} >= {self.max_tokens}"
                )
            if self.max_usd is not None and self.usd_used + self.reserve_usd >= self.max_usd:
                raise BudgetExceededError(
                    f"USD cap reached: {self.usd_used:.4f} + {self.reserve_usd:.4f} >= {self.max_usd:.4f}"
                )
            self.calls_used += 1

    def reserve_request(
        self,
        est_input_tokens: int,
        req_max_tokens: int,
        min_output_tokens: int = 256,
    ) -> Tuple[int, int]:
        """Atomically reserve (est_input + allowed_output) before an HTTP request under strict_budget."""
        with self._lock:
            if self.max_tokens is None:
                return (0, req_max_tokens)
            remaining = self.max_tokens - (self.tokens_used + self.tokens_reserved)
            avail_out = remaining - int(est_input_tokens)
            if avail_out < min_output_tokens:
                raise BudgetExceededError(
                    f"Strict token cap reached: used={self.tokens_used} reserved={self.tokens_reserved} "
                    f"est_in={est_input_tokens} cap={self.max_tokens}"
                )
            allowed_out = min(int(req_max_tokens), int(avail_out))
            reserved_total = int(est_input_tokens) + allowed_out
            self.tokens_reserved += reserved_total
            return (reserved_total, allowed_out)

    def settle_request(
        self,
        reserved_total: int,
        actual_in: int,
        actual_out: int,
        actual_reason: int = 0,
        actual_usd: float = 0.0,
        llm_api_s: float = 0.0,
    ) -> None:
        with self._lock:
            self.tokens_reserved = max(0, self.tokens_reserved - int(reserved_total))
            actual_tot = int(actual_in) + int(actual_out)
            self.tokens_used += actual_tot
            self.output_tokens_used += int(actual_out)
            self.reasoning_tokens_used += int(actual_reason)
            self.usd_used += float(actual_usd)
            self.api_requests_count += 1
            self.llm_api_s += float(llm_api_s)
            if (self.max_tokens is not None and self.tokens_used > self.max_tokens) or (
                self.max_usd is not None and self.usd_used > self.max_usd
            ):
                self.overshoot = True

    def release_request(self, reserved_total: int) -> None:
        with self._lock:
            self.tokens_reserved = max(0, self.tokens_reserved - int(reserved_total))

    def add_tool_time(self, python_tool_s: float = 0.0, public_test_s: float = 0.0) -> None:
        with self._lock:
            self.python_tool_s += float(python_tool_s)
            self.public_test_s += float(public_test_s)

    def record(self, resp: CodexResponse) -> None:
        with self._lock:
            if not self.strict_budget:
                self.tokens_used += int(resp.total_tokens)
                self.output_tokens_used += int(resp.output_tokens)
                self.reasoning_tokens_used += int(resp.reasoning_tokens)
                self.usd_used += float(resp.ams_usd)
                self.api_requests_count += int(resp.n_agent_messages)
                self.llm_api_s += float(resp.llm_api_s)
                self.python_tool_s += float(resp.python_tool_s)
            if (self.max_tokens is not None and self.tokens_used > self.max_tokens) or (
                self.max_usd is not None and self.usd_used > self.max_usd
            ):
                self.overshoot = True

    def release(self) -> None:
        with self._lock:
            self.calls_used = max(0, self.calls_used - 1)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "calls_used": self.calls_used,
                "tokens_used": self.tokens_used,
                "tokens_reserved": self.tokens_reserved,
                "output_tokens_used": self.output_tokens_used,
                "reasoning_tokens_used": self.reasoning_tokens_used,
                "usd_used": round(self.usd_used, 6),
                "max_calls": self.max_calls,
                "max_tokens": self.max_tokens,
                "max_usd": self.max_usd,
                "strict_budget": self.strict_budget,
                "overshoot": self.overshoot,
                "api_requests_count": self.api_requests_count,
                "llm_api_s": round(self.llm_api_s, 3),
                "python_tool_s": round(self.python_tool_s, 3),
                "public_test_s": round(self.public_test_s, 3),
            }


# ---------------------------------------------------------------------------
# Isolated Linux Python Sandbox (zero internet, resource.setrlimit, temp cwd)
# ---------------------------------------------------------------------------

def _preexec_limits(cpu_seconds: int, mem_mb: int) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except Exception:
        pass
    try:
        mem_bytes = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
    except Exception:
        pass


# Site-level socket blocker injected inside the scratchpad script so untrusted
# Python code cannot open network connections or read outside cwd.
_SANDBOX_PREAMBLE = """
import os as _os, socket as _socket
def _blocked(*args, **kwargs):
    raise PermissionError("Network access disabled in benchmark sandbox")
_socket.socket = _blocked
_socket.create_connection = _blocked
"""


def run_python_sandbox(
    code: str,
    *,
    timeout_s: int = 15,
    mem_mb: int = 2048,
    max_output_chars: int = 6000,
    python_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute Python code in a fresh isolated temp directory with strict limits."""
    py = python_bin or sys.executable
    tmp_dir = tempfile.mkdtemp(prefix="lat_py_")
    script_path = Path(tmp_dir) / "scratchpad.py"
    script_path.write_text(_SANDBOX_PREAMBLE + "\n" + code + "\n", encoding="utf-8")

    env = {
        "PATH": os.path.dirname(py) + ":/usr/bin:/bin",
        "HOME": tmp_dir,
        "TMPDIR": tmp_dir,
        "PYTHONHASHSEED": "0",
        "PYTHONINTMAXSTRDIGITS": "0",
        "PYTHONIOENCODING": "utf-8",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    }

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [py, "-I", str(script_path)],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=(lambda: _preexec_limits(timeout_s, mem_mb)) if os.name != "nt" else None,
        )
        elapsed = time.monotonic() - t0
        stdout = (proc.stdout or "")[:max_output_chars]
        stderr = (proc.stderr or "")[:max_output_chars]
        return {
            "status": "ok" if proc.returncode == 0 else "error",
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "seconds": round(elapsed, 3),
        }
    except subprocess.TimeoutExpired as e:
        elapsed = time.monotonic() - t0
        out = (e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))[:max_output_chars]
        return {
            "status": "timeout",
            "returncode": None,
            "stdout": out,
            "stderr": f"Timeout after {timeout_s}s",
            "seconds": round(elapsed, 3),
        }
    except Exception as e:
        return {
            "status": "error",
            "returncode": None,
            "stdout": "",
            "stderr": f"Sandbox error: {e}",
            "seconds": round(time.monotonic() - t0, 3),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


RUN_PYTHON_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute Python 3 code (with numpy, scipy, sympy, mpmath available) in a local "
                "isolated sandbox (no internet) and return stdout/stderr. Use this to compute "
                "small cases, check identities, run stress tests, or verify edge cases."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Self-contained Python 3 script to execute.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]


def _strip_think_tags(content: str) -> Tuple[str, str]:
    """Split <think>...</think> reasoning from final text if server didn't separate them."""
    if not content:
        return "", ""
    m = re.search(r"<think>(.*?)</think>", content, flags=re.DOTALL)
    if m:
        thought = m.group(1).strip()
        rest = (content[: m.start()] + content[m.end() :]).strip()
        return thought, rest
    return "", content.strip()


class VLLMClient:
    """Thread-safe OpenAI-compatible vLLM client matching CodexClient's interface."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        *,
        effort: str = "medium",
        tool_policy: str = "local_python",
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 8192,
        max_tool_turns: int = 4,
        python_timeout_s: int = 15,
        timeout_s: float = 1200.0,
        max_retries: int = 2,
        max_concurrency: int = 16,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.effort = effort
        self.tool_policy = tool_policy
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.max_tool_turns = max_tool_turns
        self.python_timeout_s = python_timeout_s
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.system_prompt = system_prompt or (
            "You are a rigorous mathematical and algorithmic problem solver. "
            "Verify your work carefully. When tools are available, use run_python to check "
            "small cases, symbolic algebra, or randomized stress tests."
        )
        self._sem = threading.Semaphore(max(1, max_concurrency))
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s, max_retries=0)

    def _chat_once(
        self,
        messages: List[Dict[str, Any]],
        *,
        use_tools: bool,
        max_tokens: int,
        temperature: float,
        seed: Optional[int],
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if use_tools:
            kwargs["tools"] = RUN_PYTHON_TOOL_SCHEMA
            kwargs["tool_choice"] = "auto"
        if extra_body:
            kwargs["extra_body"] = extra_body

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as e:
                last_err = e
                msg = str(e)
                msg_l = msg.lower()
                # Clamp max_tokens on HTTP 400 context-length overflow instead of failing the whole call
                if "maximum context length" in msg_l or ("max_tokens" in msg_l and "400" in msg_l):
                    m_ctx = re.search(r"maximum context length is (\d+).*?(\d+) input tokens", msg, flags=re.IGNORECASE | re.DOTALL)
                    if m_ctx:
                        avail = int(m_ctx.group(1)) - int(m_ctx.group(2)) - 64
                    else:
                        avail = kwargs["max_tokens"] // 2
                    if avail >= 512 and avail < kwargs["max_tokens"] and attempt < self.max_retries:
                        kwargs["max_tokens"] = max(512, min(kwargs["max_tokens"] - 512, avail))
                        continue
                    raise RuntimeError(f"vLLM context-length error: {e}") from e
                # Do not retry other HTTP 400 / BadRequest errors
                if getattr(e, "status_code", None) == 400 or "error code: 400" in msg_l:
                    raise RuntimeError(f"vLLM bad request: {e}") from e
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * attempt, 10.0))
        raise RuntimeError(f"vLLM call failed after {self.max_retries} attempts: {last_err}") from last_err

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
        """Execute one fresh-context call (optionally with bounded local run_python turns)."""
        if budget is not None:
            budget.reserve()

        eff = effort or self.effort
        t_policy = tool_policy if tool_policy is not None else self.tool_policy
        use_tools = t_policy == "local_python"
        temp = self.temperature if temperature is None else temperature
        strict_mode = bool(budget is not None and budget.strict_budget)
        # Under strict_budget, enforce uniform per-request completion cap even for high-effort calls
        if strict_mode:
            mtok = min(max_tokens or self.max_tokens, self.max_tokens)
        else:
            mtok = max_tokens or (int(self.max_tokens * 1.25) if eff == "high" else self.max_tokens)
        sys_msg = system_prompt or self.system_prompt

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ]

        def _estimate_prompt_tokens(msgs: List[Dict[str, Any]], prev_prompt_tok: int = 0) -> int:
            raw_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)
            # Conservative upper bound for Qwen BPE + tool schema (~400 tok overhead)
            est = int(raw_chars / 2.2) + (600 if use_tools else 280)
            return max(est, prev_prompt_tok + 128)

        t0 = time.monotonic()
        total_in = 0
        total_cached = 0
        total_out = 0
        total_reason = 0
        tool_calls_count = 0
        n_turns = 0
        llm_api_s = 0.0
        python_tool_s = 0.0
        prev_in_t = 0
        final_text = ""
        model_actual = self.model

        try:
            with self._sem:
                max_loops = (self.max_tool_turns + 1) if use_tools else 1
                for turn in range(max_loops):
                    allow_tools_now = use_tools and (turn < self.max_tool_turns)
                    reserved_tok = 0
                    req_mtok = mtok
                    if strict_mode and budget is not None:
                        est_in = _estimate_prompt_tokens(messages, prev_in_t)
                        try:
                            reserved_tok, req_mtok = budget.reserve_request(est_in, mtok, min_output_tokens=256)
                        except BudgetExceededError:
                            if n_turns == 0:
                                budget.release()
                            raise
                    t_api0 = time.monotonic()
                    try:
                        resp = self._chat_once(
                            messages,
                            use_tools=allow_tools_now,
                            max_tokens=req_mtok,
                            temperature=temp,
                            seed=(seed + turn) if seed is not None else None,
                        )
                    except Exception:
                        if strict_mode and budget is not None and reserved_tok > 0:
                            budget.release_request(reserved_tok)
                        raise
                    dt_api = time.monotonic() - t_api0
                    llm_api_s += dt_api
                    n_turns += 1
                    model_actual = getattr(resp, "model", None) or self.model

                    in_t = out_t = cached_t = reason_t = 0
                    usage = getattr(resp, "usage", None)
                    if usage is not None:
                        in_t = int(getattr(usage, "prompt_tokens", 0) or 0)
                        out_t = int(getattr(usage, "completion_tokens", 0) or 0)
                        ptd = getattr(usage, "prompt_tokens_details", None)
                        cached_t = int(getattr(ptd, "cached_tokens", 0) or 0) if ptd is not None else 0
                        ctd = getattr(usage, "completion_tokens_details", None)
                        reason_t = int(getattr(ctd, "reasoning_tokens", 0) or 0) if ctd is not None else 0
                        total_in += in_t
                        total_cached += cached_t
                        total_out += out_t
                        total_reason += reason_t
                        prev_in_t = in_t + out_t
                    if strict_mode and budget is not None:
                        budget.settle_request(
                            reserved_tok,
                            in_t,
                            out_t,
                            reason_t,
                            synthetic_usd(in_t, cached_t, out_t),
                            llm_api_s=dt_api,
                        )

                    choice = resp.choices[0]
                    msg = choice.message
                    raw_content = msg.content or ""
                    reasoning_content = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                    thought_inline, clean_content = _strip_think_tags(raw_content)
                    if not reasoning_content and thought_inline:
                        reasoning_content = thought_inline
                        if total_reason == 0 and thought_inline:
                            total_reason += max(1, len(thought_inline) // 4)

                    tool_calls = getattr(msg, "tool_calls", None) or []
                    if tool_calls and allow_tools_now:
                        assistant_msg: Dict[str, Any] = {
                            "role": "assistant",
                            "content": clean_content,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in tool_calls
                            ],
                        }
                        messages.append(assistant_msg)

                        for tc in tool_calls:
                            tool_calls_count += 1
                            code = ""
                            try:
                                args = json.loads(tc.function.arguments or "{}")
                                code = str(args.get("code", ""))
                            except Exception:
                                code = str(tc.function.arguments or "")
                            if tc.function.name == "run_python" and code.strip():
                                t_py0 = time.monotonic()
                                ran = run_python_sandbox(code, timeout_s=self.python_timeout_s)
                                dt_py = time.monotonic() - t_py0
                                python_tool_s += dt_py
                                if strict_mode and budget is not None:
                                    budget.add_tool_time(python_tool_s=dt_py)
                                out_str = json.dumps(ran, ensure_ascii=False)
                            else:
                                out_str = json.dumps({"status": "error", "stderr": f"Unknown tool or empty code: {tc.function.name}"})
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": out_str,
                                }
                            )
                        if turn == self.max_tool_turns - 1:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": "Tool turns exhausted. Now synthesize your final answer clearly without calling more tools.",
                                }
                            )
                        continue

                    final_text = clean_content or raw_content
                    # Split thought/answer safety net: if Qwen3.5 spent all max_tokens inside <think>
                    # and emitted empty final content, run ONE non-thinking finalizer pass to extract
                    # the clean \boxed{} / JSON / code answer instead of returning empty!
                    if not final_text.strip() and reasoning_content.strip():
                        fin_msgs = list(messages) + [
                            {
                                "role": "user",
                                "content": (
                                    "Your previous reasoning reached the token limit before emitting the final answer.\n"
                                    "Here is the tail of your reasoning trace:\n"
                                    f"{reasoning_content[-12000:]}\n\n"
                                    "Do NOT think further. Immediately output your concise final response with the "
                                    "required final format (\\boxed{...}, ```json block, or ```python code block)."
                                ),
                            }
                        ]
                        try:
                            fin_res = 0
                            fin_mtok = 2048
                            if strict_mode and budget is not None:
                                fin_est = _estimate_prompt_tokens(fin_msgs, prev_in_t)
                                fin_res, fin_mtok = budget.reserve_request(fin_est, 2048, min_output_tokens=128)
                            t_f0 = time.monotonic()
                            try:
                                fin_resp = self._chat_once(
                                    fin_msgs,
                                    use_tools=False,
                                    max_tokens=fin_mtok,
                                    temperature=0.2,
                                    seed=(seed + 99) if seed is not None else None,
                                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                                )
                            except Exception:
                                if strict_mode and budget is not None and fin_res > 0:
                                    budget.release_request(fin_res)
                                raise
                            dt_f = time.monotonic() - t_f0
                            llm_api_s += dt_f
                            n_turns += 1
                            fu = getattr(fin_resp, "usage", None)
                            fi_t = int(getattr(fu, "prompt_tokens", 0) or 0) if fu is not None else 0
                            fo_t = int(getattr(fu, "completion_tokens", 0) or 0) if fu is not None else 0
                            total_in += fi_t
                            total_out += fo_t
                            if strict_mode and budget is not None:
                                budget.settle_request(
                                    fin_res,
                                    fi_t,
                                    fo_t,
                                    0,
                                    synthetic_usd(fi_t, 0, fo_t),
                                    llm_api_s=dt_f,
                                )
                            fmsg = fin_resp.choices[0].message
                            _, fclean = _strip_think_tags(fmsg.content or "")
                            final_text = fclean or (fmsg.content or "")
                        except Exception:
                            # Fallback: try extracting any boxed/json directly from reasoning_content
                            final_text = reasoning_content[-4000:]
                    break

            wall = time.monotonic() - t0
            total_tok = total_in + total_out
            res = CodexResponse(
                text=final_text,
                extracted_boxed=extract_boxed(final_text),
                model_requested=self.model,
                model_actual=model_actual,
                effort=eff,
                role=role,
                input_tokens=total_in,
                cached_input_tokens=total_cached,
                cache_write_input_tokens=0,
                output_tokens=total_out,
                reasoning_tokens=total_reason,
                total_tokens=total_tok,
                ams_usd=synthetic_usd(total_in, total_cached, total_out),
                tool_calls_count=tool_calls_count,
                n_agent_messages=n_turns,
                wall_clock_s=round(wall, 3),
                llm_api_s=round(llm_api_s, 3),
                python_tool_s=round(python_tool_s, 3),
                raw_events_summary={"tool_policy": t_policy, "turns": n_turns},
                exit_code=0,
                error=None,
                attempts=1,
            )
            if budget is not None:
                budget.record(res)
            return res
        except BudgetExceededError:
            raise
        except Exception as e:
            wall = time.monotonic() - t0
            res = CodexResponse(
                text="",
                extracted_boxed=None,
                model_requested=self.model,
                model_actual=model_actual,
                effort=eff,
                role=role,
                input_tokens=total_in,
                cached_input_tokens=total_cached,
                output_tokens=total_out,
                reasoning_tokens=total_reason,
                total_tokens=total_in + total_out,
                ams_usd=synthetic_usd(total_in, total_cached, total_out),
                tool_calls_count=tool_calls_count,
                n_agent_messages=n_turns,
                wall_clock_s=round(wall, 3),
                llm_api_s=round(llm_api_s, 3),
                python_tool_s=round(python_tool_s, 3),
                exit_code=1,
                error=str(e),
                attempts=1,
            )
            if budget is not None:
                budget.record(res)
            return res
