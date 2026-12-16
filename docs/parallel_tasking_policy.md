# Parallel Tasking & Model-Routing Policy

Established December 8, 2026. This policy governs how work in **NHL xGoal Control** is decomposed for parallel execution, delegated to the cheapest capable agent model, and reviewed at a high level by a stronger model.

## 1. Model Cost Ladder

| Tier | Subagent `Model` | Role Profile |
| --- | --- | --- |
| **L1 (Cheapest)** | `flash_lite` | Mechanical, boilerplate, well-specified scripts, descriptive audits, doc/repo hygiene, fixture generation |
| **L2 (Standard)** | `flash` | Well-scoped Python modules, vectorized math/data transforms, unit tests, visual QA plots, DuckDB queries |
| **L3 (High)** | `inherit` | Coordinator, shared contract design, complex tightly-coupled modeling, high-level architecture & code review |
| **L4 (Premium)** | `pro` | High-stakes scientific/mathematical review, leakage & causal/statistical audits, hard numerical debugging |

## 2. Complexity-to-Model Routing Matrix

Every delegated task is classified before launch. Always assign the **cheapest capable executor** and pair it with a **strictly stronger reviewer** matched to task risk:

| Task Complexity | Examples in This Project | Executor | Reviewer | Review Depth |
| --- | --- | --- | --- | --- |
| **T1 — Mechanical / Descriptive** | Archiving superseded docs, CLI wiring, Parquet schema/summary audit scripts with explicit specs, simple plot layout tweaks | `flash_lite` | `flash` | Automated checks + brief spec/output check |
| **T2 — Standard Engineering** | Hypothetical-shot scoring wrapper (`hypothetical.py`), rink grid/mask utilities, DuckDB aggregation queries, Streamlit views, unit test suites | `flash` | `inherit` | High-level contract, edge-case, and test-sufficiency review |
| **T3 — Complex Modeling / Physics / ML** | Causal velocity filter + probabilistic TTI ice control (`C_i`, `C_A`), leakage-free conditional-choice `F_i` training pipeline, counterfactual diagnostics | `flash` (from tight spec) or `inherit` (if exploratory) | `pro` (or `inherit` if standard) | High-level math, physics, data-leakage, and experimental-design review |
| **T4 — Architecture & Research Policy** | Defining shared cross-module contracts, revising roadmap milestones, final portfolio decision memo | `inherit` (coordinator) | `pro` (only for high-stakes scientific sign-off) | Executive/methodological critique only |

## 3. High-Level Review Rules (Cost Discipline)

To prevent expensive models from burning tokens on low-value work:

1. **Automated gates run before any review.** Executors must run `pytest` and `ruff check` (plus any numerical/schema assertions) and fix all mechanical failures before requesting review. Expensive reviewers never debug syntax, lint, or formatting.
2. **Review from structured handoff briefs, not full line-by-line reads.** Every executor returns a compact handoff summary containing:
   - Files created/modified and public function signatures;
   - Key modeling/edge-case assumptions and invariants enforced;
   - Test results and summary metrics/diagnostics (e.g., runtime, row counts, tolerance checks).
3. **High-level review checklist.** Reviewers evaluate only:
   - *Contract adherence:* Does the interface match shared schemas/coordinates?
   - *Scientific & leakage integrity:* Any future-frame leakage, coordinate mirroring bugs, invalid denominators, or hidden assumptions?
   - *Test sufficiency:* Do tests actually catch the failure modes that matter (not just happy paths)?
   - *Spot-checks only:* Open source lines only for core mathematical kernels or flagged anomalies.
4. **Feedback goes back to the cheaper executor.** Reviewers return concise, numbered action items; the original executor applies fixes and re-runs tests. Reviewers do not rewrite code directly unless an executor fails twice.

## 4. Parallelism & Isolation Guardrails

1. **Lock shared contracts before fan-out.** Any shared schema, coordinate convention (`x_att`, `y_att`), or grid definition must be specified explicitly in the task briefs before launching parallel workers.
2. **Strict disjoint file ownership.** No two parallel tasks may write to the same module, test file, or output directory. Read-only inputs (e.g., Step 2 `data/nhl/pilot-20242025/analysis/*.parquet`) may be shared freely.
3. **Protected files remain immutable.** `src/ice_control/xg/_upstream.py`, `src/ice_control/xg/features.py`, and `models/statsyuk/*` must never be edited by downstream tasks (verified by SHA-256 manifest checks).
4. **Concurrency cap.** Run **2–4 parallel tasks** per wave so integration stays clean. After each wave, the coordinator integrates outputs and runs a single full-repo `pytest` + `ruff check`.
5. **Escalation rule.** If a `flash_lite` or `flash` executor hits an ambiguous scientific decision or fails the same verification gate twice, pause and escalate one tier rather than retrying blindly.
