# NHL Ice Control, Expected Threat, and Goal Buildup

Requirements draft v0.2 · October 13, 2026

Current implementation guide: [NHL xGoal control roadmap](C:/Users/Sean/Documents/Projects/ice-control/nhl_implementation_roadmap.md). Sean selected the [Statsyuk xGoals model](https://github.com/tannermanett/Statsyuk-xGoals-Model) for this project. The roadmap defines implementation milestones and research questions; it supersedes the additional-dataset/xT portions retained below.

## Scope revision under discussion

Sean has rejected Big Data Cup as too small and unsuitable for named NHL team analysis. The requirement to train possession-based xT on that dataset is withdrawn. Sections below describing that source, xT training, xT acceptance criteria, and externally trained xT integration are retained temporarily as revision history and are **superseded**, not implementation requirements.

The proposed replacement is **xG-weighted ice control**, using NHL shot-outcome data for shot quality and the goal clips for player positions. Sean prefers a player-aware measure of valuable controlled ice. The exact weighting definition remains under discussion:

- Spatial baseline: integrate team control at each rink location against the xG of a hypothetical shot from that location. Report both valuable-space amount and average shot quality of controlled space; their denominators differ.
- Player-aware candidate: evaluate hypothetical shot quality at each attacker's current position and combine it with a documented opportunity/access weight. Weighting an entire player's control surface by current-position xG is a separate exploratory index with important spatial limitations.
- Potential extension: integrate player-specific control, puck-delivery feasibility, and hypothetical shot quality at each target location. This captures movement into shooting positions but adds assumptions beyond an xG model.

All replacement measures are positioning/opportunity indices unless the access and shot-occurrence components can be independently calibrated. A conventional public xG model does not automatically model every defender's or goalie's exact position. Goal-only tracking cannot train or validate those additional positional effects against non-goal NHL shots.

For implementation, distinguish observed-shot xG scores from an executable model capable of scoring hypothetical shots. [MoneyPuck's downloads](https://moneypuck.com/data.htm) provide non-goal shots and xG scores for noncommercial use with attribution; those scores alone are not a callable model for arbitrary positions. Its [model description](https://moneypuck.com/about.htm) identifies event context and shot characteristics that must be specified or marginalized for hypothetical shots.

The rest of this draft will be consolidated after the metric definition is settled. Existing requirements for NHL ingestion, control surfaces, valid shot-outcome evaluation, goal-conditioned interpretation, reproducibility, and the local review application remain applicable.

## 1. Objective and decisions

Build a reproducible hockey analytics project that describes space control and scoring threat in the buildup to NHL goals, scores the goal-producing shot, and compares teams and players within the observed goal sequences. The intended portfolio audience is data science and machine learning hiring teams.

Confirmed by Sean:

- Use the linked NHL goal-tracking archive as the main analysis dataset.
- Calculate ice control, expected threat (xT), and expected goals (xG), with team summaries and player contribution analysis.
- Replace the additional possession-event dataset and xT training with an xG-based measure of valuable controlled ice; the precise player-aware formula is under discussion.
- Use free tools. No required paid subscriptions, API inference, cloud compute, or expiring trials.
- Build on intermediate Python, good SQL, and strong theoretical ML knowledge; develop practical software delivery skills.

Proposed defaults below are requirements for discussion, not decisions already approved by Sean. This document is separate from the older Big Data Cup takeaway requirements in this folder.

## 2. Questions the project must answer

1. How much of the rink and offensive zone does each team control immediately before a goal-producing shot?
2. How does possession threat evolve in the preceding seconds, and what is its value at shot release?
3. What was the predicted probability that the shot would score, using information available at release?
4. Which teams have the highest average control and threat in their goals scored and goals conceded?
5. Which players account for the most controlled area and valuable space, and which movements increase those quantities in goal buildups?
6. How sensitive are those conclusions to measurement error, model assumptions, and the source used to train xT?

The user decision is which goal sequences, player movements, and team patterns merit closer tactical review. Rankings must link to inspectable examples and explain their evidence limits.

## 3. Data and feasibility

### NHL analysis and xG data

The upstream project documents goal-only position clips at 10 Hz and also produces a table of shot attempts from play-by-play. Reuse its processing logic rather than recreate acquisition. [Pipeline README](https://github.com/eker3777/nhl-tracking-pipeline)

The raw archive documentation lists 2023–24, 2024–25, and 2025–26 regular seasons, raw play-by-play and shift data, and checksum manifests. Download the archive rather than scrape again. Start development on 2024–25 and expand analysis to all audited seasons. [Archive documentation](https://github.com/eker3777/nhl-tracking-pipeline/blob/main/docs/RAW_ARCHIVE.md)

Build the continuous tracking table explicitly: the upstream pipeline makes it opt-in. Its schema contains frame/entity records and inferred release flags; the compact player-distance table is insufficient for control surfaces. [Schema](https://github.com/eker3777/nhl-tracking-pipeline/blob/main/docs/SCHEMA.md)

Zenodo metadata could not be retrieved during this review. Before ingestion, verify the exact record files, checksums, citation, and data reuse terms directly against the [Zenodo record](https://zenodo.org/records/21608977). Do not treat the upstream code's MIT license as a license for NHL data.

### Additional xT training data

Recommended candidate: [Big Data Cup 2026 official dataset](https://github.com/bigdatacup/Big-Data-Cup-2026), with files distributed through its [Data release](https://github.com/bigdatacup/Big-Data-Cup-2026/releases/tag/Data). Its event definitions include successful and unsuccessful passes, unsuccessful shots, goals, possession recoveries, and turnovers. Its documented identifiers and coordinate orientation differ from the NHL source. [Dataset documentation](https://github.com/bigdatacup/Big-Data-Cup-2026)

The public user agreement permits sharing research provided it is not used for profit. Keep this a noncommercial portfolio project with attribution, and document permitted distribution of data and derived artifacts before publication. [Source agreement](https://github.com/bigdatacup/Big-Data-Cup-2026/blob/main/legal.md)

Data qualification is a required milestone: audit game count, possession completeness, spatial coverage, outcome counts, tracking alignment, and usable train/test groups. Public accessibility does not establish sufficient sample size. If the candidate fails, document the failure and investigate another free hockey event source; do not quietly replace xT with a goal-only proxy.

### Interpretation limits

- NHL tracking analyses are conditional on a goal occurring. They cannot establish which team controls the most ice in all play, overall player quality, or causal player impact.
- An xG model requires both goals and non-goal shots. Tracking features observed only for goals cannot enter a calibrated NHL shot-outcome model.
- xT trained outside the NHL is a transferred estimate. NHL calibration must be assessed independently; unsupported regions must be flagged.
- The claim that this is the only fine-grained source is not a project assumption. Public hockey tracking exists elsewhere, although its competition, coverage, and quality differ.

## 4. Time and population definitions

Primary scoring time is the inferred shot release, t = 0, using the latest valid frame at or before release. Preserve a separate goal-crossing time. Control and threat at the actual goal instant may be displayed as descriptive secondary outputs; xG remains the probability assessed before the shot outcome.

Default buildup window: the final five seconds before release. Use native frames to estimate motion, and initially score surfaces every 0.5 seconds plus the release frame. Store the actual observed duration. Clips shorter than five seconds retain snapshot results but are excluded from the primary full-window player comparison.

Evaluate regulation and overtime separately. Primary comparative rankings use 5-on-5 goals with both goalies present; retain power-play, short-handed, overtime, and empty-net events in separate strata. Exclude shootouts. Every play-by-play goal must appear in the event inventory, including goals with unavailable metrics and an explicit reason.

The release detector uses the known scorer retrospectively. Document this outcome-assisted alignment separately from leakage in predictive features. Manually review difficult releases, including tips and rebounds. Repeat selected results at adjacent frames to measure timing sensitivity.

## 5. Functional requirements

### R1 — Reproducible ingestion and quality audit

- Preserve raw files and record checksums, source versions, upstream commit, configuration, and run identifier.
- Maintain separate adapters for NHL and xT training data, with source-qualified player/team IDs. Do not join anonymized identities across sources.
- Normalize units, rink orientation, clocks, event ordering, and nullable identifiers. Preserve original fields for audit.
- Check roster membership against shifts and tracking at release; handle missing shift feeds using upstream fallback logic.
- Detect missing entities, duplicate keys, impossible motion, frame gaps, and coordinates outside the playable rink. Preserve exclusions.
- Estimate velocity with trailing observations only; do not smooth through release using future frames. Avoid interpolation across long gaps, substitutions, or stoppages.
- Validate coordinate direction visually and numerically. The upstream methods describe a reversed sprite y-axis and attack-oriented coordinates; use these transformations consistently. [Methods](https://github.com/eker3777/nhl-tracking-pipeline/blob/main/docs/METHODS.md)

### R2 — Ice control

Define C_i(z,t) as player i's modeled probability of controlling a puck delivered to rink location z from its current location, given the current frame. Team control C_A is the sum of its player contributions. Specify puck arrival, reaction delay, time to intercept, and control acquisition; preserve any residual probability if numerical integration does not converge.

Compare a nearest-player geometric baseline against a probabilistic time-to-intercept model inspired by soccer pitch control. Hockey adaptation must address skating velocity and acceleration, boards, puck travel, and goalie behavior. Do not reuse soccer parameters as validated hockey constants. [Spearman's methodological reference](https://static.hudl.com/craft/downloads/SSAC2018_Beyond_Expected_Goals.pdf?mtime=20180327111214)

Use a configurable rink grid with a mask for rounded corners. Proposed initial resolution is five feet; compare a finer grid on a sample. Keep goalies in control calculations with a separately documented policy and report skater rankings separately. Missing essential entities make the frame unavailable for primary control summaries.

Required frame outputs:

- Individual and team control surfaces.
- Area-weighted mean control over the playable rink and offensive zone.
- Control at the puck location, clearly separated from area control.
- Control within a documented slot polygon as a secondary summary.
- Model configuration, convergence status, and frame quality.

Primary validation uses successful and failed reception/recovery outcomes in the additional dataset if reliable alignment can be established. Otherwise label control probabilities as uncalibrated model estimates. Compare with the geometric baseline and report parameter sensitivity rather than optimize against NHL goal outcomes alone.

### R3 — Expected goals

Initial target: P(goal | an unblocked shot attempt and pre-shot information). Eligible training attempts are goals, saved shots, and misses; blocked attempts are excluded from this target and audited separately. Define deduplication, missing coordinates, and special situations explicitly.

Use features available for both goal and non-goal attempts: distance, angle, shot type, manpower, and validated pre-shot event context. Never use the shot outcome, eventual assists, score after the goal, or goal-only tracking. Rebound features must use preceding events only.

Compare regularized logistic regression with one tree-based model. Use chronological, game-grouped partitions; perform preprocessing, selection, and calibration inside training/validation partitions. Score evaluation-season goals with a model not trained on their games. A rolling season scheme may be used, with grouped out-of-fold estimates for the earliest season if needed; record the method per prediction.

Report log loss, Brier score, calibration plots, discrimination, and errors by situation. Evaluate on all eligible held-out attempts, not only goals. [Brier score documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)

Tracking-enhanced xG is a separate research comparison only if the additional source provides adequate synchronized positive and negative shot examples. It must carry its training-domain label and must not be presented as validated NHL xG.

### R4 — Possession-based xT

Define the initial xT target as the probability of a goal on the next shot before the possession is lost or play stops. The first shot terminates this target, including a miss or save; a later rebound begins a new target sequence. This explicit horizon keeps the first version reproducible.

Construct possessions from the additional dataset, including unsuccessful actions and losses. Unresolved sequence boundaries must be flagged and excluded from the primary training set. Confirm whether carries can be derived reliably; do not invent absent events.

Fit a coarse spatial Markov baseline:

V(z) = s(z) g(z) + sum over z' of M(z,z') V(z').

Here s is the probability the next decision is a shot; g is its scoring probability; M is the unconditional probability of retaining possession and moving to z'. Possession loss and stoppage have zero value. The shot and retained-movement probabilities must sum to at most one. Use smoothing and an explicit convergence or absorption check.

Estimate shot conversion from adequate training-domain outcomes. If a separately trained shot model supplies g, identify its source and test its transfer rather than assume compatibility. Tune grid size and smoothing on grouped validation data. Report support counts, bootstrap uncertainty, convergence, and held-out possession calibration against a simple baseline. This adapts the original location-value xT concept to a documented hockey horizon. [Original xT explanation](https://karun.in/blog/expected-threat.html)

Apply V at the puck's pre-release location to produce possession xT. If possession side is ambiguous, return unavailable rather than automatically assign the eventual scoring team. xT at a location describes the state before the shoot/move decision; it differs from xG conditional on the chosen shot.

For NHL transfer, assess feature and location overlap, compare available shot probabilities, and clearly label every result as externally trained. Full NHL possession calibration requires independent NHL possessions with reliable labels; goal clips cannot provide it. Lack of that validation limits interpretation but does not prevent displaying exploratory transferred estimates.

### R5 — Valuable space and player attribution

Keep possession xT separate from the spatial positioning measure:

W_A(t) = sum over grid cells z of a(z) C_A(z,t) V(z) / sum a(z).

This is the area-weighted xT value of space controlled by team A. It is an opportunity index, not a calibrated scoring probability: actual possession and pass selection are not modeled by this integration.

Required additive player components are the same area integrals using C_i. Their sums must reproduce team area control and W_A. Produce release values, time-weighted buildup averages, and changes from the start of the observed window. Control at the puck is a separate player metric.

Also evaluate a player-removal diagnostic on a reviewable subset: recompute team control and W_A with each skater removed, preserving all other inputs. Label differences as model marginal contributions, not the causal effect of replacing the player. Removal effects overlap and must not be summed as if additive. Attribute movement-specific changes only through a defined comparison that holds teammate/opponent positions and puck context fixed; raw temporal changes alone do not isolate a player's movement effect.

Rank skaters by mean per qualifying full-window sequence and total contribution; include sequence counts and observed seconds. Separate goals for and against, team tenure, and manpower strata. Defensive summaries use the opposing attack's xT surface to quantify valuable space denied; do not interpret own-goal-oriented value as defensive prevention. Do not divide goal-only contributions by full-season ice time and present them as overall impact.

### R6 — Team aggregation

For each team, season, and situation, provide means of release control, possession xT, W_A, and xG, separately for goals scored and conceded. Provide optional goal-instant descriptive control and W_A under distinct names.

Use one eligible goal as one observation for release means, not one player row or frame. Show all-goal counts, usable counts per metric, coverage, medians, and intervals resampled at game level. A shared-complete cohort must be available when comparing metrics with different missingness. Every chart must state its population, time anchor, and denominator.

### R7 — Review application and exports

Provide a local dashboard with goal selection, rink playback, control and value surfaces, a buildup timeline, team summaries, and player summaries. Allow filters for season, team, situation, timing, quality, and model version. Explain probability versus opportunity index and link rankings to example goals.

Export Parquet plus compact CSV summaries. Required tables: goal inventory/audit; normalized tracking; shot attempts and xG predictions; training possessions/actions; xT cells and support; frame metrics; player-sequence contributions; team summaries; player summaries; model/run metadata. Store dense surfaces only for selected examples or compute/cache them on demand, rather than materialize every cell of every frame without a storage estimate.

## 6. Free tools and portfolio evidence

The core workflow must run locally on existing hardware. These choices prioritize reviewable ML work and development habits; the career relevance is a recommendation based on Sean's September 29 assessment, not a new job-posting survey.

| Tool / practice | Role in project | Evidence to produce |
| --- | --- | --- |
| Python, NumPy, SciPy, scikit-learn | Motion, numerical control model, ML baselines | Explainable modules and benchmark report |
| DuckDB SQL and Parquet | Joins, cohorts, aggregation, efficient local analysis | Auditable queries, denominators, measured runtime |
| Local MLflow | Track models, parameters, metrics, and artifacts | Reproduce a selected experiment by run ID |
| Git branches and pull requests | Reviewable incremental development | Small changes with problem statements and validation |
| pytest and Ruff | Consequential correctness checks and code quality | Tests that detect leakage, wrong geometry, and duplicate aggregation |
| Streamlit and Plotly | Local exploratory product | A reviewer can inspect a goal and understand a ranking |
| Standard GitHub Actions runners for a public repository | Automated small-sample checks | A passing workflow without full-data downloads or training |

DuckDB's clients are MIT licensed; MLflow supports open-source self-hosting; Streamlit is Apache licensed. GitHub documents free Actions use for public repositories; verify runner eligibility and avoid paid runners or services. [DuckDB](https://www.duckdb.org/docs/lts/clients/overview), [MLflow](https://mlflow.org/docs/latest/self-hosting/), [Streamlit license](https://github.com/streamlit/streamlit/blob/develop/LICENSE), [GitHub Actions](https://github.com/features/actions)

Version dependencies and separate configuration from analysis. Notebooks may support exploration but must not be the only way to reproduce results. Spark, Databricks, containers, and an API service are optional extensions only when a measured bottleneck or target-role need justifies them. Avoid making infrastructure breadth a prerequisite for a completed analysis.

## 7. Acceptance criteria

| ID | Evidence required for completion |
| --- | --- |
| A1 | One documented command rebuilds a small example from verified inputs; another scores the selected analysis cohort without manual notebook state. |
| A2 | Goal inventory reconciles with source play-by-play, with exactly one status per goal and metric-specific exclusion counts. |
| A3 | Unit and fixture checks catch flipped coordinates, future-frame velocity use, cross-game joins, and invalid roster membership. Review at least 30 stratified clips, including tips, rebounds, overtime, and empty nets. |
| A4 | Control probabilities are bounded and team/player contributions reconcile within a documented numerical tolerance; symmetry, missing-player, and convergence cases behave as specified. |
| A5 | xG evaluation includes negative shots, protected game/time splits, calibration and baseline comparison. Failed improvement is reported honestly. |
| A6 | xT training includes unsuccessful possessions; transitions, termination rules, smoothing, support, and convergence are inspectable. External validation and NHL transfer limits are reported separately. |
| A7 | Hand-calculated examples verify player integrals, time weighting, and team denominators. Removal differences are visibly distinguished from additive contributions. |
| A8 | Rankings show sample counts, coverage, situation, uncertainty, and links to examples; they cannot be mistaken for all-play causal rankings. |
| A9 | A fresh setup runs the dashboard and example workflow. Runtime, memory, and output storage are measured on the actual machine. |
| A10 | A concise model/data card and decision memo explain findings, failure modes, supported tactical use, and what additional data would change the conclusion. |

Numeric performance and coverage thresholds should be set after the initial audit, before final model comparison. Do not choose thresholds after inspecting held-out results. Use a small legally distributable or synthetic fixture in continuous integration; real data validation remains a separate documented check.

## 8. Milestones and scope control

1. **Data qualification and geometry:** verify archive and additional data, demonstrate one goal, reconcile clocks and rosters, produce the audit. Stop and revise the source plan if xT data are inadequate.
2. **Reproducible baselines:** build shot-outcome xG and coarse xT, protected splits, geometric control baseline, and initial tests.
3. **Motion and attribution:** add probabilistic ice control, player components, sensitivity checks, and externally trained threat integration.
4. **Team/player summaries and review app:** produce the goal explorer, documented denominators, intervals, and linked examples.
5. **Portfolio release:** clean setup, small CI workflow, model cards, benchmark results, and a short presentation demonstrating one finding and one limitation.

The earlier career report recorded 5–8 hours weekly for learning and job search combined. Treat that as a provisional constraint; these are completion milestones, not a promised calendar. Complete a small cohort through all stages before scaling to every season. The separate xT dataset remains part of the initial scope even if data qualification exposes a need to change source.

## 9. Decisions still to refine together

- Whether the proposed five-second release-centered window and separate 5-on-5 primary ranking match the intended hockey question.
- Whether both additive valuable-space shares and player-removal diagnostics are needed for the first complete analysis.
- Current weekly project budget and intended portfolio completion date.
- Hardware memory/storage and any existing xG assets suitable for reuse after an independent audit.
- Additional dataset sufficiency, legal distribution details, and defensible NHL transfer claims after profiling.

## 10. Career context used

This draft uses the chat **Assess career paths and skill gaps** and its [upskilling report](C:/Users/Sean/Documents/Codex/2026-09-29/i-w/outputs/upskilling-priorities-report.md). It emphasizes independent Python execution, Git, meaningful tests, reproducibility, predictive benchmarking, and a user decision. The hockey project develops those skills; it does not by itself demonstrate production ML operations or live experimentation experience.
