# Honest-Denominator Team & Player Aggregation Methodology (Step 9)

Implemented in [tables.py](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/aggregation/tables.py), executed by [run_aggregation.py](file:///c:/Users/Sean/Documents/Projects/ice-control/scripts/run_aggregation.py), and verified in [test_aggregation.py](file:///c:/Users/Sean/Documents/Projects/ice-control/tests/test_aggregation.py).

---

## 1. Goal-Conditioned Population & Interpretation Limits

Every exported table and summary carries `population_label = "observed_goal_buildups_only"`.

- **What these numbers measure:** Spatial ice-control ($B_{\text{attack}}$, $\overline{q}_{\text{ctrl}}$, $C_{\text{attack}}$) and geometric opportunity ($O_A^{\text{heur}}$, $F_A^{\text{heur}}$; player-level $B_i$, $C_i$, $O_i^{\text{heur}}$, $F_i^{\text{heur}}$, $q_i^{\text{heur}}$) evaluated **at shot release** across **observed goal clips only**.
- **What they do NOT measure:** Because non-goal possessions and non-goal shifts are absent from the tracking archive, these summaries **never** compute or imply full-season per-60 rates, all-play shot-suppression rates, or unconditional defensive quality.
- **One goal = one observation:** Team summary means weight every goal equally (`1 row per (game_id, event_id)`), never by the number of tracked skaters or frames in a clip. Duplicate `(game_id, event_id)` keys raise `ValueError`.
- **Roles separated:** Team tables report `role = "goals_for"` (`shooting_team_id`) and `role = "goals_against"` (the conceding team: `away_team_id` when `shooting_team_id == home_team_id`, else `home_team_id`) separately. Player tables separate `role = "attacking_buildup"` from `role = "defending_buildup"`.

---

## 2. Explicit Strength & Context Strata

`classify_goal_stratum(goal_audit)` assigns each goal to one mutually exclusive stratum:

1. `empty_net`: `empty_net == True`
2. `overtime`: `period_type == "OT"` and `empty_net == False`
3. `5v5_goalies`: `situation == "even_strength"`, `empty_net == False`, `period_type == "REG"`, and `situation_code == "1551"` (separating regulation 5v5 with both goalies from 4v4 / 3v3 OT)
4. `other_even_strength`: non-5v5 even strength in regulation (e.g., 4v4 `1441`)
5. `power_play`: `situation == "power_play"` and `empty_net == False` (non-OT)
6. `short_handed`: `situation == "short_handed"` and `empty_net == False` (non-OT)

**Primary comparison stratum:** `5v5_goalies`. A pooled `all_situations` summary is also emitted and explicitly flagged with `is_unstratified = True`.

---

## 3. Coverage, Exclusions, Common-Complete Cohorts & Minimum Support

- **Explicit denominators:** Every team/stratum row reports `all_goals_count` (all goals in `goal_audit.parquet`), `ready_goals_count` (`quality_status == "ready"`), `metric_usable_count` (ready goals with finite values across all compared metrics), `excluded_goals_count = all_goals_count - metric_usable_count`, and `coverage_fraction = metric_usable_count / all_goals_count`.
- **Common-complete cohort (`build_common_complete_cohort`):** Filters `goal_metrics` to goals where every compared metric is finite and returns an explicit `exclusion_report` (`input_goals`, `complete_goals`, `excluded_goals`, `excluded_by_metric`).
- **Minimum support flags:** Rather than silently dropping small-sample teams or players, `meets_min_support` flags rows meeting `--min-team-goals` (default `5` on the 100-game benchmark; `10` recommended for full-season) or `--min-player-goals` (default `3`; `5` recommended for full-season).

---

## 4. Traded-Player Tenure Separation

`aggregate_players` joins `player_name`, `position_code`, and `team_id` from `rosters.parquet` on `(game_id, player_id)` and groups strictly by `(season, player_id, team_id, role, stratum)`. A player who appears for multiple clubs across the season (e.g., after a trade) retains separate tenure rows per `team_id` and is never merged across teams.

---

## 5. Game-Level Cluster Bootstrap Uncertainty (`cluster_bootstrap_ci`)

Multiple goals within the same game share game-state, opponent, and venue correlation. Treating goals as i.i.d. observations would understate uncertainty. `cluster_bootstrap_ci` resamples unique `game_id` clusters with replacement (`n_boot = 500`, `alpha = 0.05`, deterministic `seed = 2026`) and returns `mean`, `median`, `ci_low`, `ci_high`, `n_obs`, and `n_clusters`:

- When `n_clusters < 2` (e.g., all observed goals for a player occurred in 1 game), `ci_low` and `ci_high` are emitted as `NaN` rather than fabricating zero-variance bounds.
- When all observations are identical `v` with `n_clusters >= 2`, bounds collapse cleanly to `[v, v]`.

---

## 6. 100-Game Benchmark (`data/nhl/bench-100g-20242025`)

- **Total / Ready / Excluded:** `623` total goals across `100` games (`469 ready`, `152 review`, `2 unavailable`, `154` excluded; `75.28%` overall coverage; `469 / 469` complete in `common_complete_cohort`).
- **Stratum breakdown (`all_goals / ready_goals / coverage`):**
  - `5v5_goalies`: `418 / 312` (`74.64%`, `91` usable games)
  - `power_play`: `120 / 104` (`86.67%`, `67` usable games)
  - `short_handed`: `16 / 8` (`50.00%`, `8` usable games)
  - `empty_net`: `43 / 30` (`69.77%`, `27` usable games)
  - `overtime`: `17 / 7` (`41.18%`, `7` usable games)
  - `other_even_strength`: `9 / 8` (`88.89%`, `7` usable games)
- **Outputs (`outputs/aggregation/`):**
  - [goal_release_metrics.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/goal_release_metrics.parquet)
  - [team_summary.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/team_summary.parquet) & [team_summary.csv](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/team_summary.csv)
  - [player_summary.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/player_summary.parquet) & [player_summary.csv](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/player_summary.csv)
  - [stratum_coverage.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/stratum_coverage.parquet) & [stratum_coverage.csv](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/stratum_coverage.csv)
  - [aggregation_summary.json](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/aggregation/aggregation_summary.json)
