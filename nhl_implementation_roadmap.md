# Implementation roadmap: NHL xGoal control

Draft v1.2 · December 8, 2026

> **Revision v1.2 changes:** Step 3 (Statsyuk observed-shot validation) is skipped by project decision—the exported Statsyuk compatibility model (`statsyuk-24aad466db6c-compat-v1`) is accepted as-is. Remaining steps are restructured to: (1) parallelize Steps 4, 5, and Step 7's feasibility audit via a shared rink-grid contract; (2) precompute/cache standardized spatial xG surfaces early to avoid row-wise Python bottlenecks; (3) enforce causal velocity smoothing and explicit goalie policies in Step 5; (4) move full-season 2024–25 scaling ahead of learned $F_i$ training and team/player rankings; and (5) split Step 7 into a pilot heuristic/label-audit phase (7a) and a full-season learned model phase (7b) to address goal-clip conditioning and $\pm 1\text{ s}$ PBP clock uncertainty. See [the parallel tasking policy](docs/parallel_tasking_policy.md) for agent delegation and review rules.

## Project direction

Use [Statsyuk's xGoals model](https://github.com/tannermanett/Statsyuk-xGoals-Model) for shot quality, NHL goal-recreation clips for player/puck positions, and NHL play-by-play for game context and evaluation shots. Big Data Cup and possession-based xT training are excluded. The main research output is a player-aware index of accessible shooting opportunities, supported by an xG-weighted controlled-space baseline.

This roadmap is the current implementation guide. It supersedes the additional-dataset/xT work described in the earlier requirements draft. Metric formulas below are proposed definitions to validate, not claims that the new measures are already calibrated.

## Verified starting point

Reviewed the repository README, file inventory, dependency list, and executable notebook source. Selected revision: `24aad466db6cfee6fe73b2d52f78a9a85ef126d0`. No model was loaded or executed during roadmap preparation.

The repository contains `pipeline.ipynb`, `requirement.txt`, a fitted `xgb_combined_gpu_random.pkl`, and `data/xg_table.csv.gz`. It documents an XGBoost shot model and an MIT code license. [Repository](https://github.com/tannermanett/Statsyuk-xGoals-Model)

Important implementation findings from the [notebook source](https://github.com/tannermanett/Statsyuk-xGoals-Model/blob/main/pipeline.ipynb):

- Features include shot geometry, forward status, prior-event time/location differences, derived movement, spatial zones, period/time, home-minus-away score buckets, and four shot-type indicators.
- `situation_code` is required during cleaning but is not explicitly included in the feature matrix. The matrix also contains no explicit empty-net or full-player-position inputs. Keep strength and empty-net analyses separate; the model cannot directly condition on those fields through this matrix.
- Coordinate cleaning flips a shot when its x coordinate is negative. Prior-event coordinates are not flipped alongside it in that function. Audit how this affects relative-motion features before changing anything.
- A hypothetical shot anywhere on the rink cannot use x-sign flipping as a substitute for the team's known attack direction. It could place a distant defensive-zone player near the wrong net.
- Zero elapsed time can produce non-finite movement features; missing inputs are often filled with zero. Establish which cases exist and whether zero means missing or a physical value.
- Categorical columns are created from the current batch. Scoring must use the fitted artifact's exact feature names and order, rather than infer them anew.
- Score buckets are home-team-relative. Preserve this in the compatibility adapter; a shooter-relative correction is a different feature specification.
- The notebook reserves listed seasons as holdouts by membership, rather than explicitly restricting training to earlier seasons, and uses shuffled shot-level cross-validation. Verify the actual training seasons/games before describing predictions as out of sample.
- GPU training is hard-coded in the inspected function; a CPU switch described by the README is not present in that source. CPU inference must be checked, and any retraining must use a version-compatible CPU configuration.

These are audit questions, not evidence that the fitted model is unusable. Reproduce first; correct and compare in a separately named version when warranted.

## Metric family to implement

Keep four concepts distinct:

| Output | Definition | Intended interpretation |
| --- | --- | --- |
| Observed-shot xG | Statsyuk probability for the actual shot with observed pre-shot features | Estimated shot quality |
| Player-position xG, q_i(t) | Statsyuk score for a hypothetical shot at attacker i's current position, under documented hypothetical context | Shooting quality if that player could shoot there |
| xG-weighted space control, B_A(t) | Area-weighted integral of team control C_A(z,t) times hypothetical-shot xG q(z,t), divided by fixed region area | Valuable-space index |
| Accessible shooting opportunity, O_A(t) | Sum of player-position xG q_i(t) times opportunity/access weight F_i(t) | Player-aware opportunity index |

For the spatial baseline also report B's numerator divided by controlled area: average quality of controlled space. A fixed-area denominator measures amount of valuable control; a controlled-area denominator measures its average quality. Do not substitute one for the other in rankings.

F_i will be investigated as a learned probability of player i taking the next shot attempt within a stated horizon, using pre-goal tracking and aligned play-by-play. Its training population is observed goal buildups, not all NHL play. Player outcomes must be mutually exclusive, with separate outcomes for an opponent shot and no shot within the horizon. Keep a geometric/access heuristic as the baseline. Do not silently multiply several dependent estimates of the same interception/pressure effect. A scoring-probability interpretation would also require suitable conditional shot-quality estimates; current-position q_i times a future-shot probability remains an opportunity index.

Player-position xG times that player's entire controlled area is an optional comparison, not the primary metric: it assigns current-position shot quality to space at other locations. Full tracking-aware xG, with all player positions as predictors, is outside the initial scope because representative NHL tracking for non-goal shots is unavailable.

## Step 1 — Make the selected model reproducible

**Implementation status: completed October 13, 2026.** The CPU adapter and
stable export reproduce features and probabilities exactly on 570 source
shots; all ten rounded notebook preview scores match, and 13 tests pass.
See [setup and scoring instructions](README.md), the
[model card](docs/statsyuk_model_card.md), and
[verification report](models/statsyuk/verification.json). The source population
includes blocked shots and no missed-shot events. Exact historical training
membership is undocumented, and upstream preprocessing quirks are preserved
in this compatibility version. Target interpretation and calibration remain
research questions for the next stages.

**Build:** Pin the Statsyuk revision and artifact checksum. Recover its Python/XGBoost environment, inspect the fitted feature schema, and create a batch scoring adapter. Extract preprocessing from the notebook into importable functions. Keep a compatibility mode that reproduces the original feature construction. Verify CPU inference without making paid compute necessary. Preserve license and attribution.

After verifying the trusted artifact in its compatible environment, export the XGBoost model to JSON/UBJSON and save preprocessing, schema, and environment separately. Pickled memory snapshots are version-sensitive; stable model IO is the preferred reusable format. [XGBoost model IO guidance](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html)

**Research questions:** What shot population and seasons trained this exact artifact? Is its target all attempts, unblocked attempts, or shots on goal? Which raw columns generate each feature? Can its saved predictions be reproduced? Are preprocessing ambiguities material to predictions?

**Completion evidence:** A model card, exact feature contract, artifact manifest, and predictions matching the original workflow on a fixed sample within numerical tolerance. Any mismatch is explained. Do not begin hypothetical scoring before compatibility is established.

## Step 2 — Build the NHL data foundation

**Implementation status: completed October 13, 2026.** The reproducible pilot
contains 30 games, 203 goals, and 366,715 tracking rows. All pilot goals receive
quality statuses, with 30 detailed review panels and coverage summaries.
Pre-event scores, shooting-team attribution, release alignment, and timing
uncertainty are audited. See [the data foundation guide](docs/nhl_data_foundation.md).
Geometry inspection is complete; exact true release times are not independently
verified by video, and flagged or unavailable goals remain excluded from the
automatic ready cohort.

**Build:** Reuse the upstream tracking pipeline, explicitly generating continuous tracking, shots, shifts, and completeness audits. Use archived data for covered seasons and API access only for genuinely missing context. Normalize identifiers, clocks, units, attack direction, and event order. Preserve raw inputs and provenance. Define a small development cohort spanning ordinary goals, tips, rebounds, rushes, power plays, and overtime.

**Research questions:** How complete are goal clips and release detections? Do player IDs and rosters agree at release? Are play-by-play shot times and sprite times aligned? Are prior-event and score fields genuinely pre-shot? Which shots have reliable outcome labels and coordinates?

**Completion evidence:** One status row for every goal, measured coverage by situation/team/season, and a visual/numerical audit of at least 30 stratified clips. Geometry must remain consistent for both teams; maintain source coordinates and team-oriented coordinates separately. [Upstream methods](https://github.com/eker3777/nhl-tracking-pipeline/blob/main/docs/METHODS.md)

## Step 3 — Validate Statsyuk on observed NHL shots

**Implementation status: skipped by decision (December 8, 2026).** The pinned, CPU-exported Statsyuk compatibility artifact (`statsyuk-24aad466db6c-compat-v1`) is accepted as-is for both observed-shot scoring and downstream hypothetical-shot scoring. Full held-out calibration and retraining are removed from scope.

**Retained operational constraints:**
- Do not modify `src/ice_control/xg/_upstream.py` or `src/ice_control/xg/features.py` (protected by `models/statsyuk/manifest.json` checksums).
- Retain the observed-shot target and preprocessing caveats documented in [the model card](docs/statsyuk_model_card.md) (blocked shots included, no missed shots, home-relative score buckets, unmirrored prior events) when reporting downstream indices.
- Build hypothetical scoring as a separate module that feeds already attack-oriented coordinates directly to the exported UBJSON booster without invoking observed-shot x-sign mirroring.

## Step 4 — Define hypothetical shots and player-position xG

**Implementation status: completed December 8, 2026.** Vectorized hypothetical scoring (`src/ice_control/xg/hypothetical.py`) reproduces positive-`x` features/predictions to `atol=1e-12` without touching Step 1 checksums, masks `x_att < 0` and behind-net zones, marginalizes predictions across empirical shot-type weights (`n=1,707`), and scores the 5-ft offensive-zone grid in `15 ms` (10k points in `0.33 s`). Sensitivity on 152 ready goals (`666` eligible attackers) confirmed `is_forward` has 0 splits in `model.ubj`, while `frame_context` diverges substantially from `neutral_marginalized` (Spearman `0.893`, max diff `0.352`). See [the hypothetical xG policy](docs/hypothetical_xg_policy.md).

**Build:** Add a separate, vectorized hypothetical-shot interface (`src/ice_control/xg/hypothetical.py`) backed by the exported UBJSON booster, leaving Step 1's observed-shot adapter untouched. Define a shared canonical rink-grid and zone-mask contract (playable rounded 200 × 85 ft rink, offensive zone `x_att >= 25`, slot polygon, behind-net `x_att > 89` mask, and defensive-half `x_att < 0` exclusion so off-puck players are never mirrored onto the wrong net).

Use a **standardized neutral context policy** as the primary default (fixed neutral prior-event defaults, standardized game state, shot-type marginalization by averaging *predictions*—never feature vectors—across documented weights), enabling precomputed/cached spatial $q(z)$ lookup grids for fast Step 6 and Step 10 execution. Keep frame-based prior-event context and shooter-position (`is_forward`) toggles as bounded sensitivity checks rather than equal primary complexity.

**Research questions:** Which shot-type weights are appropriate (global vs. location-conditioned)? Should all attackers share a common `is_forward` standard or use roster position? How sensitive are player rankings to standardized neutral context vs. frame-based prior-event context? What does Statsyuk output near the goal line and outside observed shot support?

**Completion evidence:** A written hypothetical-feature policy, vectorized scoring benchmarks, precomputed offensive-zone $q(z)$ heatmaps, support/mask flags, sensitivity comparisons on pilot players, and visual QA overlays on selected review goals. Preserve observed-shot xG separately; never leak the eventual goal's shot type, future pass, or outcome-assisted features to off-puck players.

## Step 5 — Estimate motion and unweighted ice control

**Implementation status: completed December 8, 2026.** Implemented masked canonical rink grid (`src/ice_control/control/grid.py`, 0 cell disagreements with Step 4 at 5 ft and 2 ft), strictly causal trailing velocity estimation (`motion.py`, `0` clamped rows across 273k ready rows), and vectorized geometric + probabilistic TTI control (`model.py`, `152/152` release frames converged within `1e-4` at `17.8 ms/frame`, 5 ft vs. 2 ft OZ mean abs diff `0.0025`). Confirmed goalie `include` vs. `exclude` shifts slot control by `-0.073` and documented that open-ice TTI `C_attack_puck` (`0.506` at release) reflects reaction-coast arrival rather than stick possession.

*(Can execute in parallel with Step 4 once the shared rink-grid contract is agreed.)*

**Build:** Estimate player and puck velocities using **strictly trailing observations** with a causal smoothing filter (e.g., 0.3–0.5 s trailing window), explicit reset across `nonuniform_frame_timestamps` gaps, and physical speed bounds/flags to handle 10 Hz jitter. Implement a nearest-player geometric (Voronoi) baseline, then a vectorized probabilistic time-to-intercept (TTI) model with configurable reaction delay, skating speed/acceleration, puck travel speed, and an explicit **goalie policy** (default: goalies restricted to crease / excluded from open-ice outfield control, with sensitivity comparison). Generate player contributions $C_i$ and team control $C_A$ on the shared masked rink grid (5 ft initial resolution, 2 ft convergence check on a sample).

**Research questions:** How noisy are 10 Hz velocities before and after causal smoothing? How sensitive are control surfaces to skating/reaction/puck-speed parameters and goalie handling? Does TTI improve tactical plausibility over the geometric baseline?

**Completion evidence:** Velocity noise diagnostics on the pilot, bounded/reconciled probabilities ($\sum_i C_i \le 1$, explicit residual/convergence tracking), synthetic interception and symmetry unit tests, grid-resolution convergence check, and visual QA panels on the 30 review goals. Present control as model-based and uncalibrated.

## Step 6 — Build the xG-weighted spatial baseline

**Implementation status: completed December 8, 2026.** Implemented [baseline.py](src/ice_control/spatial/baseline.py) combining cached Step 4 $q(z)$ with Step 5 $C_A, C_i$ over shootable OZ, slot, and home plate across all 152 ready pilot goals at release and over the 5-s buildup (1,669 frames, max player-to-team additivity error `8.3e-17`, 6 QA overlays generated). Pilot findings confirm fixed-area amount ($B_A$) and average quality of controlled space ($\bar{q}_A$) are orthogonal under TTI (`r = -0.043`; power plays dominate amount while compact 5v5/SH rushes dominate average quality), and $B_A$ correlates weakly with `max_attacker_qi` (`r = 0.109`). See [the spatial baseline report](docs/spatial_baseline.md).

**Build:** Combine Step 5's $C_A(z,t)$ and $C_i(z,t)$ with Step 4's cached hypothetical-shot surface $q(z,t)$ on the shared masked grid. Produce valuable-space amount ($B_A$), average quality of controlled space ($B_A$ numerator divided by controlled area), and danger-weighted control share over the offensive zone (`x_att >= 25`) and secondary slot polygon. Reconcile additive player $B_i$ components with team totals and extend the Step 2 visual QA panels to display $q(z)$, $C_A$, and $C_A \cdot q$ overlays.

For defensive interpretation, use the attacking opponent's goal orientation and xG surface. Opponent high-value space allowed is the same baseline viewed from the defending team; it is not proof of a defender's causal contribution.

**Research questions:** Does weighting change rankings beyond unweighted control and $q_i$ alone? Are amount and average-quality rankings materially different? Which dangerous controlled regions are unreachable by the puck?

**Completion evidence:** Hand-checked discrete integrals, exact player-to-team additivity tests, runtime/memory benchmark on the 30-game pilot, and review panels highlighting where $B_A$ succeeds and where puck-reachability blind spots appear.

## Step 7 — Build the preferred player-aware opportunity metric

Split into two gated phases to manage goal-clip conditioning, $\pm 1\text{ s}$ PBP clock uncertainty, and pilot sample size (152 ready goals in 30 games is insufficient for training and validating a multiclass ML model):

### Step 7a — Pilot feasibility audit & geometric access heuristic
**Implementation status: completed December 8, 2026.**
- *Feasibility audit:* On 152 ready pilot goals (`2,660` 0.5-s pre-release anchors), `99.3%` have $\ge 5\text{ s}$ buildup (median `9.0 s`), `29.6%` (`45/152`) contain a strict-window intermediate shot (`32.2%` / `62` shots in $\pm 1\text{ s}$ expanded window, only `6` opponent shots), and clock-ambiguous boundary anchors confirm both the need for larger cohorts before Step 7b and a factorized $F_i$ evaluation. See [the opportunity feasibility audit](docs/opportunity_feasibility_audit.md).
- *Geometric access heuristic ($F_i^{\text{heur}}, O_A^{\text{heur}}$):* Implemented [heuristic.py](src/ice_control/opportunity/heuristic.py) separating skater-proximity possession from passing-lane/shot-lane clearance and marking pressure (`sum(F_i) + F_other = 1.0`, zero leakage, all 6 canonical scenarios verified). Across 152 ready pilot goals, mean $O_A^{\text{heur}}$ ramps cleanly from `0.0059` (`-5.0 s`) to `0.0495` (`0.0 s`); at `-2.0 s` and `-1.0 s`, $F_i^{\text{heur}}$ beats `dist_to_puck_only` on retrospective shooter Top-1/MRR while `q_i_only` still outperforms both—confirming strong headroom for learned $F_i^{\text{ML}}$. See [the opportunity heuristic report](docs/opportunity_heuristic.md).

**Build:** Audit the 30-game pilot before writing ML training code: quantify usable pre-release clip durations ($\ge 5\text{ s}$ coverage), intermediate non-goal and opponent shot counts inside clips, and the share of horizon labels affected by $\pm 1\text{ s}$ PBP clock uncertainty across 1 s, 2 s, and 3 s horizons. Implement a deterministic geometric/kinematic access heuristic $F_i^{\text{heur}}$ (distinguishing puck carrier vs. potential receivers via passing-lane clearance, defender pressure, and distance decay) and pair it with $q_i(t)$ to produce an end-to-end prototype of $O_A(t)$ on the pilot.

### Step 7b — Full-season scaling & learned opportunity model $F_i$
**Implementation status: completed December 9, 2026 (full 2024–25 season).**
- *Full-season scaling:* Vectorized [scale.py](src/ice_control/nhl/scale.py) (`normalize_tracking_fast` **250× faster**, `audit_goals_fast` **15× faster**, 0 parity mismatches vs. Step 2) extracted and audited the full 2024–25 season into `data/nhl/season-20242025/` (`1,312` games, `7,901` goals: `5,844 ready` / `2,011 review` / `46 unavailable`, `14,287,503` tracking rows, `156,114` non-shootout shot attempts, `0` score mismatches, median puck-PBP release error `1.94 ft`, `38.9 min`, `294.4 MB` analysis Parquet after `--cleanup-raw`). See [the season scaling report](docs/nhl_season_scaling.md) and [full-season telemetry](outputs/nhl_scale/season_20242025_full.json).
- *Learned $F_i^{\text{ML}}$ (full season):* Trained and evaluated on all `5,842` clean goals (`93,293` clean anchors at `H = 2.0 s`, `511` opponent shots; `779` train / `260` val / `259` held-out chronological test games, `19.6 min`, saved to `outputs/opportunity_model_season/`). On held-out late-season games (`20,002` anchors, 1,000-game-bootstrap 95% CIs): `factorized_tree` achieves Cond LL **`1.1790`** `[1.143, 1.217]`, Top-1 **`50.8%`** `[49.0%, 52.8%]`, MRR **`0.700`**, Joint LL `0.8005`, Shot-Occ ECE **`0.0069`** (5.2× better calibration than the 100-game cohort), and `unified_tree` achieves Joint LL **`0.7901`** (`Top-1 49.3%`, $F_i$ ECE **`0.0027`**)—decisively outperforming `heuristic` (`36.8%`), `dist_to_puck_only` (`35.0%`), `q_i_only` (`34.5%`), and `uniform` (`20.1%`). See [the opportunity model report](docs/opportunity_model.md) and [the portfolio decision memo](docs/portfolio_decision_memo.md).

**Prerequisite:** Scale Step 2 extraction and audit from the 30-game pilot to the full cached 2024–25 season (1,312 games, ~7,901 goals) with measured runtime/memory benchmarks.

**Build:** Using the full-season audited cohort, train $F_i^{\text{ML}}$ on chronologically game-split pre-release anchors (keeping all frames of a goal in one partition, plus held-out-team evaluation). To guard against goal-clip truncation bias (where clip start mostly yields `no_shot` and clip end always yields the eventual goal), explicitly evaluate a **factorized formulation**—$P(\text{any shot in } H) \times P(\text{shooter}=i \mid \text{shot in } H)$—alongside a unified conditional-choice model with mutually exclusive `attacker_i` / `opponent_shot` / `no_shot` outcomes. Compare regularized multinomial/conditional logistic regression and one tree-based model against distance-only, possession-only, and Step 7a heuristic baselines. Sample or weight anchors per goal so long clips do not dominate. Strictly exclude scorer IDs, eventual outcome, seconds-to-goal, future frames, and post-shot score from predictors; use trailing-only motion features.

**Completion evidence:** Step 7a feasibility report and decision on horizon/factorization; protected game/time splits; multiclass log loss/Brier/calibration and candidate-shooter ranking metrics (top-1/top-3/MRR) vs. baselines; reviewed examples covering puck carrier, open receiver, marked receiver, blocked lane, loose puck, and behind-net play; and explicit goal-buildup-conditioned interpretation.

## Step 8 — Attribute player contributions and defensive effects

**Implementation status: completed December 9, 2026.** Implemented [buildup.py](src/ice_control/attribution/buildup.py) (trapezoidal time-integrated and duration-normalized additive attribution for $B_i$ and $O_i$ with mid-buildup line-change zero-padding, pluggable `opportunity_fn`, and full-window vs. truncated-clip flags; max additivity error $\le 5.6 \times 10^{-17}$ across 469 `bench-100g` goals) and [counterfactuals.py](src/ice_control/attribution/counterfactuals.py) (attacker frozen movement with self/spillover split, defender removal, and constant-manpower defender repositioning across 31 targeted review/outlier goals). Constant-manpower repositioning (`+0.0057` slot $B$) accounts for roughly half of naive defender removal's slot effect (`+0.0105`), quantifying the manpower-change diagnostic artifact. See [the player attribution report](docs/player_attribution.md).

**Build:** Compute full-cohort additive components for the spatial baseline ($B_i$) and opportunity index ($F_i q_i$) at shot release and as duration-normalized buildup means (proposed final 5 s window, retaining actual observed duration and separating truncated clips).

Scope expensive **model counterfactual diagnostics** (single-player frozen trajectory vs. actual movement; defender repositioning/removal) to a targeted review cohort (the 30 review goals plus selected top/bottom outlier plays) rather than all season frames.

**Completion evidence:** Hand-verified additive sums, rank sensitivity across window lengths/policies, and explainable example decompositions. Label counterfactuals explicitly as model diagnostics, never identified causal effects.

## Step 9 — Aggregate teams and players with honest denominators

**Implementation status: completed December 9, 2026 (full 2024–25 season).** Implemented [tables.py](src/ice_control/aggregation/tables.py) and [run_aggregation.py](scripts/run_aggregation.py) enforcing 1-goal = 1-observation team denominators, separate `goals_for` / `goals_against`, 6 mutually exclusive strata (`5v5_goalies` primary + flagged `all_situations`), authoritative roster-based team-tenure separation, common-complete cohort auditing, explicit exclusion/coverage counts, minimum-support display flags, and game-level cluster bootstrap 95% CIs (`population_label = "observed_goal_buildups_only"`). Executed on the full 2024–25 season (`data/nhl/season-20242025` → `outputs/aggregation_season/`, `4m 51s`): `5,844 / 7,901` ready goals (`74.0%`, `3,852` `5v5_goalies` across `1,235` games, `68,277` player-goal rows, `440` team-stratum rows, `8,363` player-tenure rows, `100%` common-complete). See [the aggregation methodology](docs/aggregation_methodology.md).

**Build:** Run DuckDB/Parquet aggregations over the full audited 2024–25 season (and optional additional archive seasons if runtime permits). Aggregate each eligible goal once for team release means. Report goals scored and conceded separately across season, manpower, and empty-net strata (primary comparison: 5-on-5 with both goalies present). Player summaries report mean per qualifying buildup, totals, sample counts, observed seconds, and separated team tenures, with game-level bootstrap intervals and explicit exclusion counts.

**Completion evidence:** Hand-verified denominators, common-complete cohorts, game-resampled uncertainty intervals, minimum-support display thresholds, and explicit "in observed goal buildups" labeling throughout.

## Step 10 — Deliver the review application and portfolio case

**Implementation status: completed December 9, 2026.**
- *Interactive Goal Explorer:* Implemented zero-extra-dependency offline HTML5/Canvas app ([builder.py](src/ice_control/explorer/builder.py), [build_goal_explorer.py](scripts/build_goal_explorer.py)) generating `outputs/explorer/index.html` (`2.93 MB`, `16.6 s` build) with 23 review goals (`250` pre-release frames), cached 219-cell $q(z)$, toggleable $C_A$/$C_A \cdot q$ overlays, passing-lane vectors, counterfactual diagnostics, full-season 2024–25 team/player leaderboards (`440` / `8,363` rows), and full-season Step 7b benchmarks.
- *CI & Documentation:* Added pure-synthetic end-to-end [test_ci_smoke.py](tests/test_ci_smoke.py), free-tier [.github/workflows/ci.yml](.github/workflows/ci.yml), updated [README.md](README.md), and published [the portfolio decision memo & consolidated model/data card](docs/portfolio_decision_memo.md).

**Build:** Build a local Streamlit + Plotly goal explorer over cached/on-demand Parquet outputs: rink playback, $q(z)$ and $C_A$/$B_A$ surfaces, receiver $F_i q_i$ annotations, and buildup timelines linked directly from team/player leaderboards. Expose model versions, assumptions, timing uncertainty, and exclusions. Initialize/maintain Git workflow hygiene, archive superseded Big Data Cup drafts, and add a small synthetic-fixture GitHub Actions CI check (`pytest` + `ruff`).

**Completion evidence:** Fresh local reproduction of the example workflow and dashboard, measured runtime/memory report, updated model/data cards, and a short decision memo detailing one supported tactical finding, one failure mode, and the next most valuable data acquisition.

## Build order, parallelism, and effort control

1. **Parallel foundation sprint (now):** Run **Step 4** (hypothetical xG & $q(z)$), **Step 5** (causal motion & unweighted ice control), and **Step 7a** (pilot horizon/label feasibility audit) in parallel against a locked shared rink-grid contract and Step 2's read-only pilot Parquets.
2. **Spatial baseline & pilot QA:** Integrate Steps 4 and 5 into **Step 6** ($B_A$ baseline + visual QA overlays) and complete Step 7a's heuristic $O_A^{\text{heur}}$ prototype on the 30-game pilot.
3. **Scale to full 2024–25 season:** Benchmark and extract the full cached 2024–25 archive (~7,901 goals) before training learned $F_i$ or building rankings.
4. **Learned opportunity model & attribution:** Complete **Step 7b** ($F_i^{\text{ML}}$), **Step 8** (full-cohort additive attribution + targeted counterfactuals), **Step 9** (DuckDB team/player aggregation), and **Step 10** (Streamlit review app & portfolio release).

Delegate work using [the parallel tasking policy](docs/parallel_tasking_policy.md). Maintain a research decision log recording each assumption, sensitivity result, and metric version.

## Required decisions before the first full analysis

1. Shared canonical rink-grid resolution, offensive-zone/slot masks, and behind-net/defensive-half exclusion rules (Step 4 & Step 5).
2. Hypothetical shot-type weights, `is_forward` standardization, and neutral prior-event policy for $q_i$ and $q(z)$ (Step 4).
3. Causal velocity smoothing window, skating/reaction/puck-speed parameters, and goalie exclusion policy for $C_i$/$C_A$ (Step 5).
4. Opportunity prediction horizon, $\pm 1\text{ s}$ clock-ambiguity handling, and factorized vs. unified $F_i$ formulation (Step 7a → 7b).
5. Buildup window length, comparison strata, and minimum sample thresholds for rankings (Steps 8–9).

Resolve these using the milestone evidence, record them before final ranking comparisons, and retain sensitivity results rather than selecting a definition because its leaderboard looks appealing.
