---
name: cg-lateral
description: Consensus-Gated Lateral Prompting (CG-Lateral, v2.7) with full open-research conjecture, interactive formal-prover, and Stall-Gated iterative optimization extensions. Pairs diverse parallel solving (direct, stall-gated de Bono PO / pheromone provocation on frontier ultra-hard math, orthogonal paradigm lenses, heterogeneous cross-family generation, and computational small-N mimic pre-filtering) with a zero-call hardened consensus gate (Direct-First, PO-as-Plan-B), counterexample-only fresh-context auditing, strict Hard Answer Quarantine vs. Conditional Method Tabu (Glover 1989) + Stall-Type Gate (Conceptual Stall vs. Formalization/API Friction) + Progress/Stall Gate (Stall-Gated Lateral), Wave-2 Black-Hole Escape, and long-horizon open-conjecture anchors (pre-launch anti-scoop gate, quorum-tagged CERTIFIED_LEDGER.md, mid-flight parallel dual cross-family audits with asymmetric AND/OR quorum, graded [0,10]^5 lexicographic scoring + Lemma Value, Two-Wave Plateau Escape, interactive formal-kernel loop with incremental lemma checkpointing + pure Lean 4 bundled-inline kernel lock, max-only effort + zero-retry timeout & QUOTA_ALERT guards, star triage, and preprint release hygiene).
---

# Consensus-Gated Lateral Prompting (`CG-Lateral`, v2.7)

## 1. Core Principle and Domain Contingency (`Direct-First, PO-as-Plan-B`)

Standard multi-agent verification pipelines spend too much of their test-time budget on sequential critique and let conservative reviewers overturn valid solutions for minor stylistic omissions or proof gaps—while lone solvers collapse into familiar "idea basins." **`CG-Lateral`** fixes both failure modes simultaneously:

1. **Reallocate budget from critique to diverse solving:** devote up to **8 solver slots** across two waves and only **1–3 verification calls**, gated by zero-call consensus measurement.
2. **Never overturn consensus without an explicit counterexample:** a reviewer may quarantine a candidate answer or claim **only** by producing a concrete executable counterexample, logical contradiction, or failing test case.
3. **Domain- and model-scale contingency rule (`Direct-First, PO-as-Plan-B` + Frontier `PO` Preservation):**
   - **Compact models & bounded routine tasks (`CG-Direct` / `no-prov`):** Controlled open-weight ablations (evaluated under protocol v2.2; v2.5–v2.6 add the Stall-Type and Progress/Stall gates below) show that 4-wide parallel waves with early stopping cut solver latency relative to sequential `Adaptive-Consistency`, whereas static automated `PO` templates show no statistically significant average lift on 9B/32B checkpoints. Use **`CG-Direct` (`no-prov`)** as the clean default on **compact models** and **bounded routine coding or easy-to-medium competition problems**, where unconditional paradoxical cues can dilute Wave-1 consensus or act as context noise.
   - **Hypothesized frontier regime on ultra-hard mathematics, research theorems, and open conjectures (`PO` enabled under stall gating):** On frontier models tackling hard open mathematical conjectures, keep stall-gated `PO`, orthogonal lenses, Tabu-Escape, and Seed Incubation enabled as escape operators governed by the **Stall-Type Gate (§3.1)** so `PO` attacks genuine conceptual stalls without sabotaging near-complete formal compiler repair. *(Note: whether stall-gated `PO` yields positive causal lift above a model-capability threshold remains a qualitative hypothesis awaiting controlled frontier ablation.)*
   - **Open research conjectures (`pass@1 = 0%`):** Do **not** early-stop on raw solver agreement (shallow solvers can converge on the same false attractor); use the long-horizon research extension in **§6** below while preserving strict §3 Hard Quarantine vs. Method Tabu + §3.1 Stall-Type Gate separation and counterexample-only auditing.

---

### 1.1 Mandatory PO record for all uses

Before interpreting any provocation, save the original sentence verbatim as specified in §6.2. Follow the same rule for every new PO in later waves and in isolated agent briefs. Preserve the record even when the candidate is rejected.

## 2. Wave 1 — Diverse Parallel Exploration & Zero-Call Hardened Consensus Gate

Launch **4 independent parallel solvers** (each equipped with local Python verification when available; zero cross-talk during generation):

- **Slot 1 (`Direct-1`):** Rigorous direct derivation; verify intermediate calculations and boundary cases computationally.
- **Slot 2 (`Direct-2`):** Independent direct derivation with a distinct random seed to measure natural convergence.
- **Slot 3 (`Blind PO + Orthogonal Lens`):** Suspend the textbook framing using a de Bono Provocation Operation (`PO`) metaphor and an orthogonal paradigm lens (e.g., conserved invariants/parity obstructions, generating functions/duality, exact small-$N$ reverse-engineering, or probabilistic/symmetry reinterpretation). *(In `no-prov` mode: standard independent solver.)*
- **Slot 4 (`Computational Mimic Pre-Filter`):** Before theorizing, write a clean script to exhaustively solve tiny/reduced instances, enumerate boundary cases, expose near-miss traps, and generalize from exact evidence. *(In `no-prov` mode: standard independent solver.)*

### Zero-Call Hardened Consensus Gate (0 LLM calls)

Normalize candidate answers (exact symbolic/numeric equivalence for math; public-test pass count for code) and branch into one of three verification tiers:

| Consensus Tier | Trigger Condition | Verification Budget (≤ 1 call) | Hardened Early-Stop Rule |
|---|---|---|---|
| **Strong** | $\ge 3/4$ identical answers (math) or $\ge 2$ passing all public tests (code) | **1 Fresh-Context Counterexample-Only Auditor** (`no fork`, high effort) | **STOP immediately** (5 total calls) **only** when parseable JSON returns no explicit counterexample or failing test case. On refutation or malformed/unparseable auditor output, do **not** treat as unrefuted: proceed directly to Wave 2 within the strict $C_{\max}=11$ call budget (an optional single retry is permitted only in interactive uncapped runs). |
| **Moderate** | $2/4$ agreeing answers (math) or $1$ passing all public tests (code) | **1 Combined Adversarial Falsifier + Blind Comparative Judge** (shuffled anonymous labels `Cand-A..D`) | **STOP** on math if the consensus leader is unrefuted, endorsed by the judge, and achieves `Soundness >= 7/10`; on code, if the public-test leader passes all public tests, is unrefuted, and its own score reaches `Soundness >= 7/10` (higher = sounder; distinct from the lower-is-better severity vector in §6.4). |
| **Split / Stall** | All answers disagree or none pass public tests | **Skip Judge & Auditor.** Run **1 diagnostic Adversarial Falsifier** only to extract concrete counterexamples and broken assumptions. | **Proceed directly to Wave 2.** |

---

## 3. Core Discipline: Hard Answer Quarantine vs. Method Tabu (Glover 1989)

Echoing Fred Glover's *Tabu Search* (*ORSA Journal on Computing*, 1(3):190–206, 1989) — where short-term tabu memory forbids revisiting stalled moves while aspiration criteria protect strong solutions — do **not** inherit the "no-retry trap" of discarding a candidate answer or theorem claim merely because its first proof draft has a gap:

- **Hard Answer/Claim Quarantine (strict ban):** Permitted **only** when a falsifier or auditor produces a concrete executable counterexample, logical contradiction, or failing test case.
- **Open Unrefuted Claims + Method Tabu (soft framing ban):** When a wave stalls or leaves an unproved proof gap **without** a counterexample, keep the candidate answer/claim **open** for independent verification or closure, while extracting the **top 7 recurring conceptual framing terms/strategies** into a prompt-level **Method Tabu List** that forbids reusing the stalled framing or coordinate system.

### 3.1 Stall-Type Gate: Conceptual Stall vs. Formalization/API Friction

Before applying `Method Tabu` or discarding a Wave-1 draft, explicitly classify the failure mode:

- **Formalization / Compilation / API Friction** *(sound mathematical proof skeleton exists; failures are local compiler, type, tactic, or library-API mismatches — e.g., Lean 4 / Mathlib identifier or `simp` errors with $\ge 2$ compiling helper lemmas)*:
  - **NEVER** apply `Method Tabu` to discard a near-complete valid proof, and **NEVER** put valid library/Mathlib API identifiers into the Method Tabu List.
  - Route primary Wave-2 slots to **Direct Interactive Compiler Repair** building directly on `CERTIFIED_LEDGER`, while keeping parallel **`PO` Simplification** slots active to search for a shorter, library-native proof architecture *without* banning working mathematical steps.
- **Conceptual / Mathematical Stall** *(no valid proof skeleton exists, a core structural bridge is unproved, an `Anti-Prover` produced an executable counterexample, or **2 consecutive interactive repair cycles made zero error/sorry reduction**)*:
  - Trigger full **`PO` (enabled under stall gating on frontier models) + Conceptual-Only `Method Tabu`** (forbidding ONLY the stalled mathematical strategy/representation, never library APIs) + **`Two-Stage Seed Incubation`** + **`Anti-Prover`** + **Cross-Family Crossover**.

### 3.2 Progress/Stall Gate & Conditional Method Tabu (Iterative Optimization & Construction Search)

In iterative numerical/combinatorial construction search with an exact scalar evaluator (e.g., extremal bounds, packing, additive combinatorics), **unconditional zero-seed lateral divergence imposes a "blind-divergence tax"**: allocating half the solver budget to clean-slate lateral exploration *even when an incumbent paradigm is still improving rapidly* loses to direct iterative refinement, whereas lateral `Anti-Prover + Hybrid Crossover` wins decisively whenever direct refinement plateaus. Restore the zero-call **"CG" Gate** via **Stall-Gated Lateral**:

1. **Direct-First + Single Parallel Orthogonal Hedge (Round 1):** exploit/upgrade immediately on one branch (free to scale a strong Wave-1 paradigm or replace a weak one immediately, with verified Wave-1 payloads as a safety floor) while running **one** parallel clean-slate `PO` + OR/exact-solver hedge to seed `CERTIFIED_LEDGER` diversity at minimal opportunity cost.
2. **Zero-Call Progress/Stall Gate (0 LLM calls):** after each round, compute relative improvement $\text{rel\_gain} = \Delta / \max(|\text{prev\_score}|, 10^{-12})$ against threshold $\tau$ (default $\tau = 5 \times 10^{-5}$):
   - **`PROGRESSING` ($\text{rel\_gain} \ge \tau$):** pair **Momentum Exploitation** on the winning paradigm with a parallel **`Anti-Prover` Bottleneck Breaker** attacking the active verifier diagnostics.
   - **`STALLED` ($\text{rel\_gain} < \tau$):** trigger full **Black-Hole Escape** (`Two-Stage PO Escape` clean-slate + `Anti-Prover` global obstruction breaker).
3. **Conditional Method Tabu (Glover Aspiration Rule):** place an algorithmic family into `Method Tabu` **ONLY** after it actually fails or saturates ($\text{rel\_gain} < \tau$), **NEVER** while it is still making strong progress.
4. **Safety-Floor Monotonicity:** exploitation, `Anti-Prover`, and hybrid crossover slots receive read-only access to top verified ledger payloads as a monotonic safety floor, while pure `PO` escape slots remain clean-slate to prevent cognitive anchoring.

---

## 4. Wave 2 — Black-Hole Escape (4 Parallel Solvers → 8 Total Shots)

When Wave 1 does not early-stop, launch **4 parallel escape solvers** fed with the concise failure diagnosis (never raw unscreened Wave-1 monologues; `Anti-Prover` also receives the Wave-1 leading answer/claim, and `Crossover-PO` receives up to 2 anonymized Wave-1 sketches):

1. **`Tabu-Escape`:** Strictly forbidden at the prompt level from using the top-7 dominant framing terms of Wave 1 (Method Tabu only — never banning unrefuted claims); must attack from an alien representation or reduction and check small cases computationally.
2. **`Seed-Incubation` (Two-Stage):** First invent a compact abstract mechanism inspired by a fresh `PO` cue and orthogonal lens; only then map that mechanism onto the problem and test it computationally.
3. **`Anti-Prover` (Counter-Model & Gap Closer):** Receives the Wave-1 leading answer / open unrefuted claim and **first assumes it is WRONG**, actively searching for a counterexample or missed edge case. If disproved, records the counterexample for Hard Quarantine and derives the true answer; if every adversarial check confirms it, closes the missing proof gap via an independent derivation (never banning an unrefuted answer).
4. **`Crossover-PO`:** Receives up to 2 anonymized Wave-1 sketches (role names stripped) plus the failure report; salvages only verified sub-insights and eliminates documented bugs through an inverted framing.

*(In `no-prov` mode, replace Slots 1–4 with 4 independent clean-slate retries informed by the diagnostic failure report.)*

---

## 5. Cross-Wave Consensus-Protected Arbitration (1–2 Calls)

Pool all valid candidates across **Waves 1 and 2** (up to 8 solver shots) and select the final answer:

1. **Filter / Demote:** Demote any answer key in the verified `broken_keys` Hard Quarantine set strictly below all unrefuted candidates (retained only as a last-resort fallback if every candidate is refuted).
2. **Blind Comparative Falsifier + Judge (1 call):** Anonymize and randomly permute up to 4 top distinct candidates (`Cand-A..D`). Test edge cases, record any newly verified counterexamples, assign a higher-is-better `Soundness` score in `[0, 10]`, and pick `best_label`.
3. **Domain-Aware Consensus-Protected Ranking:**
   - **Mathematics / oracle-free reasoning:** Rank surviving candidates lexicographically by: (i) unrefuted status (`key not in all_broken`), (ii) strong cross-wave consensus ($\ge 3$ votes, ordered by vote count), (iii) moderate consensus ($\ge 2$ votes), (iv) blind judge endorsement (`best_label` with `Soundness >= 7.0`), and (v) raw `Soundness` score and vote count.
   - **Coding / executable-test domains:** Filter first to candidates achieving the maximum public-test / constraint pass count, exclude labels flagged by the Wave-2 Falsifier+Judge (falling back to all only if every label is flagged), and rank by blind judge endorsement (`best_label`), `Soundness`, and Wave-2 preference (no 3-identical-code vote requirement).
4. **Final Fresh-Context Counterexample-Only Audit (1 call, `no fork`):** Independently audit the top finalist from scratch with zero prior conversation history. Within the strict $C_{\max}=11$ bounded protocol, no extra retry call is added on malformed auditor output (an optional single retry applies only in uncapped interactive sessions). Fall back to the runner-up **only** if an explicit counterexample refutes the finalist (and a runner-up exists; if only one candidate exists, return it flagged as refuted).

---

## 6. Extension to Open Research Conjectures (`pass@1 = 0%`)

For genuinely open mathematical conjectures, optimization searches, or multi-wave proof programs where binary solving remains `0%` across waves, disable shallow early stopping and pair the `CG-Lateral` principles above (§§1, 3, 4) with the following long-horizon research anchors:

### 6.0 Pre-Launch Anti-Scoop Gate (Mandatory Before Spending Tokens)

Before committing solver waves to any open conjecture or finite threshold, screen live public theorem, preprint, and formalization indexes:
- Check public automated-math repositories (e.g., `github.com/openai/math/CONTENTS.md`, `anthropics/formal-math`), recent arXiv preprints, and Zenodo records for both the main target and any intermediate sub-claims.
- Immediately skip or pivot away from scooped targets (`BARRIER_IDENTIFIED` / already proved in public indexes) before launching expensive waves; record the verified anti-scoop check alongside the target statement.

### 6.1 Shared Anchors: Certified Ledger, Hard Quarantine vs. Unrefuted Claims, and Mimic Pre-Filter

State the exact target claim, quantifiers, hypotheses, verified literature frontier, best attempt, and first unsupported inference. Keep the best candidate argument covering the **whole** claim separate from verified lemmas, counterexamples, and their domains. Maintain two compact shared anchors from Wave 1 onward:

- **Cumulative Quorum-Tagged DLT `CERTIFIED_LEDGER.md` (1–2 pages, append-only across waves):**
  - **Quorum Provenance Tags:** stamp every entry with its verification state — `[Single-Audited]`, `[Double-Certified: Family A + Family B]`, `[Hard-Quarantined: Executable CEX]`, or `[Open Unrefuted]` — so downstream waves know exactly which stones are bedrock vs. provisional.
  - **Verified Lemmas:** record verified theorems/lemmas with exact hypotheses and provenance IDs so new drafts cite them instead of re-deriving settled premises (keeping each working branch surgical, target **12–20 KB**).
  - **Open Unrefuted Claims (Gap Only — NEVER Banned):** promising theorems/bounds whose first draft had a gap without a counterexample; passed to `Anti-Prover` and `Crossover` for fresh-paradigm closure while their old framing enters **Method Tabu**.
  - **Hard Quarantine (Counterexample-Verified ONLY):** sub-claims or buggy estimators explicitly refuted by an executable Python counterexample or logical contradiction; strictly forbidden unpatched (never quarantine an unrefuted theorem merely because one estimator or auxiliary clause failed).
- **Master Consolidation Gate (before final sign-off):** once every piece of a proof chain is individually certified, assemble **ONE 100% self-contained master manuscript** (zero external project imports, discarding obsolete machinery such as oversized LPs or floating-point sweeps whenever a tighter pure-integer or 1-page combinatorial proof has emerged) and verify it end-to-end with a fast exact-arithmetic script before requesting final double certification.
- **Mimic / Counter-Test Pre-Filter:** list known near-miss objects, relaxations, or trivializing models sharing superficial invariants with the target. Require every proposed mechanism or open lemma to state explicitly how it escapes those mimics and why it is non-vacuous.

### 6.2 Record the original provocation and its descendants

Apply this rule whenever a PO is used, including routine tasks with an active PO, both waves, delegated work and follow-up experiments *(note: in the accompanying paper's 28-instance case series, all cues were agent-generated with zero human-authored mathematical hints)*. Include it in every PO agent's brief. A direct attempt that uses no PO needs no invented one.

1. **Original words, before interpretation.** Give the PO a stable ID and immediately save its exact wording in the original language, on a separate line in quotation marks. Record the source (researcher, agent or prior artifact), date, wave and task. Preserve the researcher's words verbatim. When creating a PO, write one short provocative sentence first. A word from a failed attempt can be its seed. A method name or a technical summary alone does not count as the sentence. Keep the original unchanged. Give a reformulation its own ID linked to the parent.
2. **Alternative interpretations, before testing.** Record at least two distinct readings and how their predictions or proposed actions differ. Mark the one chosen and retain the discarded alternatives with a short reason for each. If the session stops early, leave the original in place and mark the remaining fields pending.
3. **Creative movement and check.** State briefly which usual assumption the provocation challenges, the change in representation or decision it suggests, and the invariant or condition that would make that change sound. Record a concrete prediction, the cheapest discriminating check and what would rule the idea out. Keep the problem's objective and constraints fixed. Describe the proposed move and its test in a few reproducible sentences.
4. **Descendants, including indirect ones.** Append dated links from PO ID and reading to the subsequent idea, lemma, code, test, negative result or eventual application. Record predicted and observed outcomes separately, including the baseline. Credit the intervention actually tested. A failed implementation may still have inspired a useful successor. Distinguish documented direct descent, documented indirect influence, and a merely thematic resemblance. Cite the source for each claimed link. Keep competing origins when applicable.

Use a single project record in the existing research journal or `CERTIFIED_LEDGER.md`. Otherwise use `PO_LEDGER.md` in the project. During blind generation, checkpoint privately per agent and merge only after independent submissions. If disk access is unavailable, emit the record in the deliverable for the coordinator to save. Keep unverified ideas separate from certified claims. No additional reviewer or model call is required.

For earlier work with no verbatim source, write **original unavailable**. Label any later wording **retrospective reconstruction** with its author and date. Never present that wording as an original quotation or infer influence from a common application alone.

```text
PO ID | date | source | task/wave | parent ID if any
Original (save first)  “...”
Reading A             ...  [chosen or set aside, why]
Reading B             ...  [chosen or set aside, why]
Movement              assumption challenged → technical change → validity condition
Test                  prediction | baseline | rejection criterion
Descendants           date | reading → artifact | evidence of link | observed outcome
```

At handoff, check that each PO has a retrievable original or an explicit missing-source marker, that rejected readings remain accessible, and that each reported descendant points back to its source. Carry promising unresolved questions into the next wave only after the blind phase.

### 6.3 Balanced Multi-Agent Wave Portfolios & Black-Hole Escape Protocols

When running multi-agent waves (4–6 parallel branches), balance exploitation, exploration, and refutation:
- **Structural Crossover (~50–60%, 2–3 branches):** weld verified lemmas across top prior branches along concrete contact points identified by the blind judge.
- **Radical Nonsense / Blind `PO` (~30–40%, 1–2 branches):** **zero nudging toward the incumbent** — supply only the fixed target, mimic pre-filter, primary sources, and a fresh concrete `PO` cue + orthogonal lens.
- **Anti-Prover / Counter-Model (1 branch, mandatory at a plateau):** actively try to build a model satisfying every lemma in `CERTIFIED_LEDGER.md` while violating the target claim, OR close an Open Unrefuted Claim if every adversarial test confirms it.

When even Blind `PO` branches collapse back into the same dominant framing ("black-hole" loop), trigger an explicit **Black-Hole Escape Wave**:
- **Tabu Prompting (Method Tabu & Source Isolation):** strip away the incumbent draft; present only a **≤ 10-line bare first-principles statement** plus the accumulated **Method Tabu List** of forbidden framing terms/coordinates, forcing an attack from an alien mathematical discipline.
- **Two-Stage Seed Incubation:** decouple divergence from formalization — first generate **5–15 compact half-page alien seeds**, screen them fast computationally against extremal mimics, and promote only the **1–3 strongest surviving seeds** to full proof + verification.
- **Pheromone + Free-Association `PO` Slot (~15–20% dedicated escape slot):** even when using strong frontier models on open conjectures, retain 1 dedicated lateral/pheromone slot per wave: orthogonal `PO` jumps do not fire on every wave, yet supply rare structural breakthroughs (e.g., dual-poset inversions or jet-scheme reductions) unreachable by direct continuation alone.
- **Heterogeneous Two-Family Generation & Cross-Audit:** do not limit cross-family diversity to auditing alone — pair two genuinely distinct frontier model families (e.g., distinct frontier model families across Anthropic, Google Gemini, and OpenAI) across complementary *generation* slots in parallel waves (pairing a systematic engineering / solver-certificate family on dense case-locks with a minimal-proof combinatorial family on structural escapes), and cross-audit each family's output with the other to break cognitive monoculture.
- **Reverse-Engineering from Solved Base Cases:** isolate the **exact single step** where the proved lower-case / literature-frontier theorem relies on its extra hypothesis, and invent substitutes strictly for that broken link.

### 6.4 Graded Lexicographic Vector `(S5, S4, S3, S2, S1) ∈ [0, 10]^5` & Two-Wave Plateau Rule

Use a graded lexicographic vector `(S5, S4, S3, S2, S1)` (step `0.5`; **`0.0` strictly reserved for zero issues**; lower = closer to valid proof) alongside orthogonal **`Lemma Value ∈ [0, 10]`**:

| Coordinate | Scale `0.0 – 10.0` (lower = closer to valid proof) | Observable anchoring rubric |
|---|---|---|
| **`S5`** *(Hard gate)* | False, circular, unexecuted, or vacuous defect | `0`: zero false steps & non-vacuous open lemma; `1–3`: excisable false auxiliary sub-claim; `4–6`: load-bearing false step with explicit counterexample & repair path; `7–10`: circular argument, vacuous open lemma, unexecuted computational claim, or fatal core fallacy. |
| **`S4`** *(Smooth descent)* | Missing structural bridge (**sum of 5 axes `0..2` each**) | **(a) Mimic escape (`0..2`):** `2` fails on known mimics → `0` separates all mimics & non-vacuous.<br>**(b) Logical strength (`0..2`):** `2` logically equivalent (`\iff`) to full target → `1` strictly weaker / margin inequality → `0` follows from known inputs.<br>**(c) Localization (`0..2`):** `2` global/existential → `1` bounded level/finite family → `0` single explicit object/functional.<br>**(d) Base cases closed (`0..2`):** `2` none → `1` low heights/regimes proved unconditionally → `0` uniform/inductive.<br>**(e) Input purity (`0..2`):** `2` unverified external assumptions → `1` auxiliary project lemmas → `0` pure primary axioms only. |
| **`S3`** | Unproved local lemma on the actual object | `0`: none; `1–3`: 1 concrete local lemma verified numerically on edge cases; `4–6`: multiple local gaps or unverified boundary cases; `7–10`: major missing local construction. |
| **`S2`** | Bounded/external unchecked dependency | `0`: self-contained from primary sources; `1–3`: 1 bounded check/citation to inline; `4–10`: multiple unverified scripts or external references. |
| **`S1`** | Notation, sign, constant, or citation slip | `0`: spotless; `+0.5–1.0` per minor 1-line fix (capped at `10`). |

- **Lexicographic selection + Crossover Pool Preservation:** compare `(S5, S4, S3, S2, S1)` lexicographically from `S5` down to `S1`; keep high-`Lemma Value` branches in the crossover pool even when their `S4` is higher than the incumbent's. Always anonymize and shuffle (`Cand-A..F`) before comparative judging, and extract top 2–3 cross-branch contact points for Wave `W+1`.
- **Two-Wave Plateau Rule:** if `S4` fails to drop by `≥ 0.5` across **2 consecutive waves** — OR if `S4(b)` (`Logical strength`) stays pinned at `2.0` across 2 consecutive waves — stop blind repetition and trigger a **Black-Hole Escape Wave**, an **Anti-Prover** probe, a **literature/axiomatic shift**, or an honest **human checkpoint**.

### 6.5 Verification Locks, Pure Lean 4 Kernel Audit, and Operational Guards

Enforce three independent locks before releasing any theorem:
1. **Adversarial Falsifier (per wave):** attacks every claim, hunts executable Python counterexamples, enforces the mimic pre-filter, and requires every verification script to include: (i) at least one negative/boundary control violating a hypothesis, (ii) higher-order cancellation checks on non-degenerate finite models, and (iii) primary-definition brute-force checks rather than hardcoded formulas.
2. **Mid-Flight Parallel Dual Cross-Family Audits + Aggregator Loop (`no fork`, counterexample-only discipline):** on milestone candidates (not only at the end of a campaign), run **two** distinct frontier model families in parallel from scratch in brand-new contexts (`no fork`, full proof/code/stdout **inline**), governed by an **Asymmetric Quorum Rule**:
   - **`AND`-gate (strict consensus):** award `(0, 0, 0, 0, 0)` and frontier breakthrough certification ONLY when **both** independent cross-family referees return clean approval on ONE single self-contained master manuscript (zero external imports, zero prompt truncation).
   - **`OR`-gate (rapid harvesting):** a single executable counterexample from *either* family immediately isolates a broken sub-claim or estimator; meanwhile, distinct families catch *complementary* defects and contribute *complementary* proof simplifications. Aggregate both reports into `CERTIFIED_LEDGER.md` before dispatching the next wave.
   - **`Single-subscription fallback (one provider only):`** bounded tasks (§§1–5) already run natively on a single model (`no fork` fresh context + role/prompt diversity). On open conjectures (§6) when only one subscription is available, pair **intra-provider models** (flagship + sibling reasoning tier within the same provider) across parallel generation, `Anti-Prover`, and intermediate screening to partially break monoculture, **without downgrading the final gate**: always run the final hostile counterexample-only audit (`no fork`) on the **strongest available flagship model (`max` effort)**, requiring it to write its own independent verifier from scratch without importing the prover's code; use the sibling model only as an extra lens, never as the sole replacement for a flagship referee. Compensate for the lack of a second family primarily via **deterministic external oracles** (exact-integer/rational Python written from scratch + pure Lean 4 `lake build` & `leanchecker -v`) and, optionally, 1–2 one-off pay-as-you-go cross-family API calls on the final master manuscript.
3. **Formal Kernel Lock — Interactive Prover Discipline & Pure Lean 4 Bundled-Inline Audit:** whenever formalizing algebraic, combinatorial, or certificate-reduction proofs, enforce both an interactive proving loop and an independent kernel lock:
   - **Never run formal-kernel benchmarks (`Lean 4`, `Coq`, `Isabelle`) in blind 1-shot pure-text mode:** forcing frontier models to mentally type-check long proofs against `Mathlib` without compiler feedback causes silent `600 s` thinking timeouts and repetitive API-name guessing rather than mathematical discovery.
   - **Mandatory in-turn compiler + read-only library search:** equip every formal solver slot with interactive local compiler checking (`lake env lean`, using fast targeted `import Mathlib.<Submodule>` during drafting when full `import Mathlib` is slow) and fast read-only local library search (grep over `Mathlib` / project headers) so exact lemma signatures are checked in seconds. An **independent outer Comparator** must still re-verify the final submission verbatim against the immutable original header, theorem signature, forbidden-token gate, and `#print axioms`.
   - **On-disk incremental lemma-by-lemma checkpointing:** instruct solvers to write and compile small modular `lemma`s incrementally into a workspace scratch file (`work.lean`) so every compiling lemma is immediately harvested into `CERTIFIED_LEDGER.lean` even if a turn or wall-clock cap fires (zero lost work on timeout).
   - **Pure Lean 4 end-to-end verification:** for standalone theorem preprints, target **zero-dependency pure Lean 4** verified end-to-end by `lake build`, `lake env leanchecker -v`, and `#print axioms` (zero `sorry`, `admit`, `native_decide`, custom axioms, or floating-point arithmetic).
   - **Bundled-inline sandbox pattern:** when an isolated cross-family audit sandbox denies workspace read access, bundle all Lean source files (`lakefile.toml`, `lean-toolchain`, `lake-manifest.json`, `.lean` modules) and the full `.tex` manuscript **inline** in the audit prompt so the auditor materializes and builds them locally in an isolated scratch directory.
   - **Unambiguous axiom prompt wording:** specify *"a subset of (containing ONLY axioms from) `[propext, Classical.choice, Quot.sound]` — using all three standard axioms is completely allowed"* (never write *"strictly a subset"*, which hyper-literal auditors can misread as proper subset $\subsetneq$).
4. **`max`-Only Effort, Exact-Arithmetic Hygiene, and Operational Guards:**
   - **Effort, concurrency & zero-retry timeout guard:** use `high` for fast screening and **`max`** (never wasteful `ultra` tiers) for frontier proof generation, Lean formalization, and final cross-family audits; cap local parallel workers to protect machine responsiveness; set **`max_retries = 0` on long wall-clock timeouts** (never burn `3×` quota retrying a silent `600 s` thinking timeout — rely on incremental on-disk checkpointing instead).
   - **Exact-arithmetic verifier hygiene:** keep per-script verification runtimes fast (`< 30–60 s`), guard scripts against `python -O` (`if not __debug__: raise RuntimeError(...)`), raise prompt limits so manuscripts/scripts are never truncated, and replace floating-point finite sweeps with exact integer/rational arithmetic (`math.isqrt`, `fractions.Fraction`, `SymPy`, DRAT/RUP).
   - **Context & PDF guard:** never dump huge PDFs/logs into context; extract only exact target pages/lines; spawn fresh worker contexts per wave.
   - **Process safety guard:** never kill global image names (`taskkill /IM python.exe`, `Stop-Process -Name python`, `pkill python`, `killall`) when parallel workers share the machine; enforce timeouts inside Python or terminate only explicitly owned child PIDs.
   - **Stall watchdog & `QUOTA_ALERT.md` guardrail:** detect parked/silent workers (`> 25 min`), monitor remaining provider quota before launching new waves, and write a shared `QUOTA_ALERT.md` sentinel that halts new launches and alerts the researcher immediately whenever quota approaches exhaustion.

### 6.6 Star Triage, Preprint Release Hygiene, and Handoff

- **5-Star Readiness Triage:** maintain a live scoreboard rating each active track on a `0–5⭐` scale. Promote tracks reaching **`≥ 4.5⭐`** (complete verified theorem, `0`-scoop confirmed) straight to manuscript + pure Lean 4 + `2/2` cross-family sign-off + public archive; pause tracks stuck at **`< 2.5⭐`** or `2/2 BARRIER_IDENTIFIED` promptly to preserve compute for live leads.
- **Preprint Packaging & Release Hygiene:**
  - Compile LaTeX with 2 passes of `pdflatex` requiring **`0` Overfull `\hbox` and `0` warnings**; keep no stale `__pycache__` or `.lake/` artifacts in release bundles.
  - Title manuscripts starting with **`A proof of ...`** whenever mathematically accurate for the exact proven scope (zero overclaim).
  - Include a transparent final section crediting AI assistance and the `CG-Lateral` workflow (`M. Fischetti, doi:10.13140/RG.2.2.35781.90085`), without unnecessary journal-boilerplate liability clauses for open preprint archives.
  - Ship a clean, SHA-256-verified **4-file archive bundle** (`paper.pdf`, `paper.tex`, standalone exact verifier `.py`, clean pure Lean 4 source `.zip`), releasing publicly only after all three locks (manuscript `2/2`, verifier `EXIT 0`, Lean 4 kernel + audit, anti-scoop) are closed.
- **Handoff:** retain the PO record and descendant links (§6.2), predicted vs. observed outcomes, incumbent `(S5..S1)` (with `S4(a–e)`), `Lemma Value`, star rating, `CERTIFIED_LEDGER.md` pointer (separating Verified Lemmas, Open Unrefuted Claims + Method Tabu, and Hard Quarantine), and the single next test that could change the verdict.
