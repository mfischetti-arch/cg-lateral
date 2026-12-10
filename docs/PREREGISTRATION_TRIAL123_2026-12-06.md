# Preregistration Protocol — Upscale Trials 1, 2, and 3 (2026-12-06)

**Status:** LOCKED BEFORE ANY TRIAL 1–3 UPSCALE RUN  
**Base Model:** `Qwen/Qwen3.5-9B` (HuggingFace commit `c2022362`, `bfloat16`, `--max-model-len 65536`, `--language-model-only`, `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`)  
**Hardware:** Upscale HPC NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM), vLLM with `--enable-prefix-caching`, isolated Linux Python sandbox (15 s/script, zero network).  
**Hard Budget Enforcement (`--strict-budget`):** Thread-safe atomic per-request token reservation (`est_input + allowed_output`) checked BEFORE every single HTTP call (including parallel waves, Python tool turns, and finalizer turns), with uniform per-request completion cap (`<= 16,384` tokens, no `1.25x` boost on `high` effort). Target invariant: **`0` token overshoots (`tokens_used <= max_tokens` on 100% of runs)**.  
**Decomposed Timing (`timing_breakdown`):** Every JSONL record logs separately `total_wall_s`, `solver_wall_s`, `llm_api_s`, `python_tool_s`, `public_test_s`, `posthoc_grading_s`, and `api_requests_count`.

---

## Trial 1 — Pure Early-Stop Gate Isolation (Shared Wave 1)

- **Datasets:** `MathArena` (`math_n80.jsonl`, `N = 80`) + `LiveCodeBench v6` (`lcb_v6_n60.jsonl`, `N = 60`) → pooled `N = 140`.
- **Arms:** `cg_direct_paired_gate` and `cg_lateral_paired_gate`.
  - Each arm executes Wave 1 (4 parallel solvers) + Consensus Gate verification ONCE under identical seeds, prompts, and arm-independent blind-judge shuffle (`{pid}:w1:shared`, `{pid}:w2:shared`), records the exact **Early-Stop ON** outcome (`paired_early_on`), and continues forcibly into Wave 2 + Cross-Wave Arbitration to record the exact **Early-Stop OFF** outcome (`final_answer`), both under hard cap **`320,000` tokens**, **`<= 11` role invocations**, **`<= 8` solvers**.
- **Hardened Gate Guards (Astra #5):** Failed/unparseable strong-consensus auditor responses fall through to Wave 2 (never default-pass); moderate coding early-stop verifies the leader's own `S5 >= 7.0`.
- **Primary Metrics & Inference:**
  1. Paired accuracy delta `(Early-Stop ON) - (Early-Stop OFF)` with exact two-sided McNemar test + 95% paired bootstrap CI (20,000 draws);
  2. Token savings, decomposed latency savings, and exact breakdown on early-stopped problems: false-consensus escapes (ON wrong → OFF right) vs. Wave-2 regressions (ON right → OFF wrong).

---

## Trial 2 — Strictly Budget-Matched Accuracy–Cost Curve & Adaptive Baselines

- **Datasets:** Same `N = 140` (`MathArena80` + `LiveCodeBench v6 N=60`).
- **Two Hard Token Caps:** **`160,000`** and **`320,000`** total input+output tokens (`0` overshoot), `<= 12` role invocations (`<= 11` for CG arms, `<= 8` for Maj@8 / Adaptive-Consistency / Wave44), `<= 16,384` max tokens/request, `<= 4` Python tool turns + finalizer.
- **Arms (7 configurations at both caps; Trial-1 `320k` `paired_early_on` outcomes reused for `cg_direct_hard` / `cg_lateral_hard` at `320k`):**
  1. `cg_direct_hard` (at `320k`: exact `paired_early_on` from `cg_direct_paired_gate`; at `160k`: dedicated run)
  2. `cg_lateral_hard` (at `320k`: exact `paired_early_on` from `cg_lateral_paired_gate`; at `160k`: dedicated run)
  3. `maj8_hard` (8 independent parallel solvers, majority vote / max public tests)
  4. `adaptive_consistency` (Aggarwal et al., EMNLP 2023; `min_k = 3`, `max_k = 8`, Dirichlet prior `alpha0 = 1.0`, stopping threshold **`0.95`**, public-test pass profile on coding)
  5. `wave44_simple` (4+4 parallel `Direct` solvers, zero judge/auditor; early-stop after Wave 1 on math `>= 3/4` identical keys or coding `>= 2/4` passing all public tests)
  6. `ams_adapter_hard` (current bounded AMS-inspired allocation: 1 seed + 1 CFVS + 2 rollouts + up to 3 verification cycles)
  7. `ams_adapter_wide` (alternative wide AMS allocation: 6 exploratory role calls [1 seed + 1 CFVS + 4 parallel rollouts] + 2 full 3-call Proof-Team + Verifier cycles = 12 roles)
- **Primary Holm–Bonferroni Family (4 tests per cap, `N = 140`):** `CG-Direct` vs. `{Adaptive-Consistency, wave44_simple, ams_adapter_hard, ams_adapter_wide}` (exact two-sided paired McNemar + 95% paired bootstrap CIs).

---

## Trial 3 — Prospective Out-of-Sample Replication (`ConfirmProspective60`)

- **Dataset File:** `cluster_upscale/confirm_prospective_n60.jsonl`
- **SHA-256:** `ac173136182bbdb4ba436f517491da1196d7acbe99fc5266c7b67d119f1a3954`
- **Composition (60 problems, verified `0` internal duplicates, `0` overlap with `MathArena80`, `Confirm60`, `ArXivMath`):**
  - `MathArena/hmmt_nov_2025` (30 problems: `hmmt_nov_2025_1` .. `hmmt_nov_2025_30`)
  - `MathArena/brumo_2025` (30 problems: `brumo_2025_1` .. `brumo_2025_30`)
  - *Provenance note:* Selected exclusively from official machine-readable HuggingFace `MathArena` releases to prevent PDF/OCR transcription defects (such as the two near-duplicates discovered in `aime_2026_I`).
- **Arms (`320,000` hard token cap, `--strict-budget`):**
  - `cg_direct_hard`, `cg_lateral_hard`, `adaptive_consistency`, `wave44_simple`, `ams_adapter_hard`.
- **Pre-Specified Primary Contrast:** `CG-Direct` vs. `Adaptive-Consistency` (exact two-sided paired McNemar + 95% paired bootstrap CI).
- **Secondary Holm Family (3 tests):** `CG-Direct` vs. `{AMS-Adapter-Hard, wave44_simple, CG-Lateral}`, reported both pooled (`N = 60`) and per competition (`HMMT Nov 2025` [30], `BRUMO 2025` [30]).

---

## Trial 3b Addendum (2026-12-06 12:15 CET — Locked Before Trial 3b Launch)

- **Purpose:** Verify whether the prospective out-of-sample ranking under strictly enforced hard token budgets (`0` overshoot) replicates at the larger 32B scale without confounding model-family download/parser risk.
- **Base Model:** `Qwen/Qwen3-32B-FP8` (already staged on Upscale at `/mnt/projects/dei/test/u0327/lateral_paper/models/Qwen3-32B-FP8`, HuggingFace commit `aa55da1e`, native `e4m3` FP8, `--dtype auto`, `--max-model-len 40960`, `--reasoning-parser qwen3`, `--tool-call-parser hermes`).
- **Dataset:** Identical locked `cluster_upscale/confirm_prospective_n60.jsonl` (`SHA256 = ac173136182bbdb4ba436f517491da1196d7acbe99fc5266c7b67d119f1a3954`, `30 HMMT Nov 2025 + 30 BRUMO 2025`).
- **Arms & Hard Budget:** `cg_direct_hard`, `cg_lateral_hard`, `adaptive_consistency`, `wave44_simple`, `ams_adapter_hard` under `320,000` hard token cap (`--strict-budget`, `<= 12` role invocations, `<= 16,384` tokens/request, target `0` overshoots).
- **Pre-Specified Primary Contrast:** `CG-Direct` vs. `Adaptive-Consistency` (exact two-sided paired McNemar + 95% paired bootstrap CI).
- **Secondary Holm Family (3 tests):** `CG-Direct` vs. `{AMS-Adapter-Hard, wave44_simple, CG-Lateral}`, reported both pooled (`N = 60`) and per competition (`HMMT Nov 2025` [30], `BRUMO 2025` [30]).
