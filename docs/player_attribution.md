# Step 8: Additive Player Attribution & Targeted Counterfactual Diagnostics

Implemented in [src/ice_control/attribution/](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/attribution/__init__.py) ([buildup.py](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/attribution/buildup.py), [counterfactuals.py](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/attribution/counterfactuals.py)), executed via [run_attribution.py](file:///c:/Users/Sean/Documents/Projects/ice-control/scripts/run_attribution.py), and tested in [test_attribution.py](file:///c:/Users/Sean/Documents/Projects/ice-control/tests/test_attribution.py).

---

## 1. Two Strictly Separated Method Families

| Family | Module | Additive? | Causal? | Units & Primary Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Additive Buildup Attribution** | `buildup.py` | **Yes** (`atol = 1e-11` at every frame & goal mean) | Observational decomposition of model surfaces | `integral_*`: index-seconds (`np.trapezoid`); **`mean_*`**: duration-normalized mean (primary comparison metric) |
| **Targeted Model Counterfactuals** | `counterfactuals.py` | **No** (single-entity perturbations are non-additive) | **No** (`model_counterfactual_diagnostic` only) | Single-frame deltas at release (`t = 0.0 s`) under fixed teammates/defenders/puck |

Never sum counterfactual deltas across players as if they partition team `O_attack` or `B_attack`, and never interpret `model_counterfactual_diagnostic` rows as identified causal effects.

---

## 2. Additive Buildup Attribution (`buildup.py`)

### Time Window, Integration & Line-Change Handling
- **Pre-release isolation:** Strictly filters `seconds_to_shot <= 0.0` in `[-window_s, 0.0]` (default `window_s = 5.0 s`, `sample_step_s = 0.5 s`), keeping only valid scorable frames (`1` finite puck row and `>= 1` valid player row).
- **Trapezoidal integration & duration normalization (`trapezoidal_integral_and_mean`):**
  - On multi-frame buildups (`observed_window_seconds = t_max - t_min > 0`), integrates each metric over sorted `seconds_to_shot` via `np.trapezoid`, giving `integral_B_i_<R>` and `integral_O_i` (units: index-seconds), then divides by `observed_window_seconds` for `mean_B_i_<R>` and `mean_O_i`.
  - On single-frame clips (`observed_window_seconds == 0`), `integral_* = 0.0` and `mean_*` falls back cleanly to the single-frame value (no division by zero).
  - **Line changes & exact additivity:** Players entering or leaving mid-buildup are zero-padded on the goal's sorted sampled timestamp grid before integration, while `player_observed_seconds` records each player's trapezoidal tracked span. Because trapezoidal integration is linear on the common grid, attacking-skater shares sum identically to team totals (`mean_B_attack_<R>`, `mean_O_attack`) at every frame and in duration-normalized goal means (`max error <= 5.55e-17`).
- **Release & buildup delta:** Retains `release_B_i_<R>`, `release_O_i`, `release_F_i`, `release_q_i` at `t = 0.0` and `delta = release - window_start`.
- **Truncated-clip separation:** Clips with `observed_window_seconds >= window_s - 0.5` are flagged `is_full_window = True` (`window_cohort = "full_window"`); shorter clips (including clips whose earliest frames lacked valid puck tracking) are retained with `is_full_window = False` (`window_cohort = "truncated_clip"`).
- **Pluggable opportunity scorer:** `score_buildup_frames` and `compute_buildup_attribution` accept an optional `opportunity_fn(frame, scorer) -> OpportunityResult` so Step 7b's learned $F_i^{\text{ML}}$ can swap in without changing attribution code.

### Cohort Results (`goalie_policy="exclude"`, TTI 5-ft grid)

| Cohort | Ready Goals | Sampled Frames | Player-Goal Rows (Attacker Rows) | Full `5s` Window / Truncated | Max Additivity Error (`frame_B` / `frame_O` / `mean_B` / `mean_O`) | Runtime (Load+Vel / Score / Agg+Sens / Total) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `pilot-20242025` | `152` | `1,669` | `1,841` (`796`) | `151` / `1` (`min = 3.5 s`) | `5.55e-17` / `0.0` / `2.78e-17` / `6.94e-18` | `1.3 s` / `89.7 s` (`53.8 ms/fr`) / `34.0 s` / `125.0 s` |
| `bench-100g-20242025` | `469` | `5,146` | `5,633` (`2,415`) | `464` / `5` (`min = 3.0 s`) | `5.55e-17` / `0.0` / `2.78e-17` / `1.04e-17` | `4.1 s` / `296.4 s` (`57.6 ms/fr`) / `81.5 s` / `382.0 s` |

*(In `bench-100g-20242025`, 5 ready goals lack puck coordinates at the start of `[-5.0, -3.1] s` and are cleanly retained with `observed_window_seconds` of `3.0–4.1 s` under `truncated_clip`.)*

---

## 3. Window-Length & Release vs. Buildup-Mean Rank Stability

From `compute_rank_sensitivity` (`2.0 s`, `3.0 s`, `5.0 s` buildup means vs. `release` at `t = 0.0 s`):

| Cohort & Comparison Level | Metric | `release` vs `2s` | `release` vs `5s` | `2s` vs `3s` | `3s` vs `5s` | `2s` vs `5s` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Pilot** Goal ($n=152$) | `O_attack` | `0.727` | `0.546` | `0.971` | `0.928` | `0.857` |
| **Pilot** Player-Goal ($n=774$) | `O_i` | `0.728` | `0.618` | `0.969` | `0.959` | `0.907` |
| **Pilot** Player Mean ($\ge 5$ bu, $n=29$) | `O_i` | `0.523` | `0.480` | `0.978` | `0.976` | `0.949` |
| **Bench-100g** Goal ($n=469$) | `O_attack` | `0.709` | `0.517` | `0.957` | `0.917` | `0.827` |
| **Bench-100g** Player-Goal ($n=2,361$) | `O_i` | `0.730` | `0.616` | `0.965` | `0.944` | `0.890` |
| **Bench-100g** Player Mean ($\ge 5$ bu, $n=211$) | `O_i` | `0.828` | `0.742` | `0.981` | `0.972` | `0.939` |
| **Bench-100g** Player Mean ($\ge 5$ bu, $n=211$) | `B_i_shootable_oz` | `0.894` | `0.770` | `0.983` | `0.967` | `0.921` |

- **Buildup means are highly stable across `2 s`–`5 s` windows** ($\rho = 0.89$–`0.98` for `O_i` across player-goal and player-cohort rankings; top-10 overlap `0.90` on `bench-100g` between `2 s`, `3 s`, and `5 s`).
- **Release snapshots reorder players materially vs. buildup means** ($\rho = 0.742$ for `release` vs. `5 s` player-cohort `O_i` on `bench-100g`; top-10 overlap `0.50`), confirming that multi-second buildup integration captures off-puck territorial and lane evolution missed at the instant of shot release.

---

## 4. Targeted Model Counterfactual Diagnostics (`counterfactuals.py`)

Evaluated on **31 targeted pilot goals** (`23` `selected_for_review` + `ready` goals unioned with the top-5 and bottom-5 `release_O_attack` outliers; total counterfactual runtime `28.3 s`):

1. **`attacker_frozen_movement_diagnostic` (`t_anchor = -2.0 s`, `150/152` attackers with valid anchor):**
   - Holding teammates, defenders, goalies, and puck fixed at `t = 0.0 s` while freezing only attacker $i$ at $p_i(-2.0\text{ s})$ with zero velocity:
   - Mean displacement `23.3 ft` (median `21.8 ft`, p90 `43.2 ft`).
   - Mean `delta_team_O_movement = +0.00953` (`p90 = +0.03724`), decomposing into `delta_self_O_movement = +0.00890` and `delta_teammate_O_spillover = +0.00063` (`p10 = -0.00125`, `p90 = +0.00520`).
   - Spatial control deltas: mean `delta_team_B_oz_movement = +0.00128`, mean `delta_team_B_slot_movement = +0.00652`.
   - *Top explainable example (`2024020480/1158`, Dylan Strome):* Skating `38.1 ft` from `(-)` blue-line edge to the high slot generated `delta_team_O_movement = +0.1252` (`self = +0.1252`, `spillover = -0.0001`) and `delta_team_B_slot_movement = +0.0396`.
2. **`defender_removal_diagnostic` (`t = 0.0 s`, `155` defending skater evaluations; caveat: `manpower_change_model_diagnostic_not_causal`):**
   - Removing one defender increases opponent opportunity by mean `opp_O_prevented_by_presence = +0.00454` (`p90 = +0.01882`), `opp_B_oz_prevented = +0.00329`, and `opp_B_slot_prevented = +0.01053`.
3. **`defender_repositioning_diagnostic` (`baseline_mode = "frozen_earlier"`, `t_anchor = -2.0 s`, `155/155` anchors available; caveat: `constant_manpower_reposition_model_diagnostic_not_causal_non_additive`):**
   - Holding manpower constant by freezing defender $d$ at $p_d(-2.0\text{ s})$ with zero velocity (mean displacement `23.5 ft`) yields mean `delta_opp_O_reposition = +0.00383` (`p90 = +0.00949`), `delta_opp_B_oz_reposition = +0.00111`, and `delta_opp_B_slot_reposition = +0.00571`.
   - Comparing removal vs. constant-manpower repositioning shows that roughly half of removal's `opp_B_slot_prevented` (`0.01053` vs. `0.00571`) reflects artificial manpower reduction rather than the defender's `t = -2s -> 0s` movement.
   - *Top explainable example (`2024020955/158`, Brent Burns):* Closing `34.1 ft` into the slot shooter yields `opp_O_prevented = +0.0981` under both diagnostics, while `opp_B_slot_prevented` shifts from `+0.0180` (removal) to `+0.0168` (constant-manpower repositioning).

Visual before/after decompositions are saved in [example_decompositions.png](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/example_decompositions.png).

---

## 5. Generated Artifacts

- [pilot_player_attribution.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/pilot_player_attribution.parquet)
- [bench100_player_attribution.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/bench100_player_attribution.parquet)
- [review_attacker_movement_cf.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/review_attacker_movement_cf.parquet)
- [review_defender_removal_cf.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/review_defender_removal_cf.parquet)
- [review_defender_reposition_cf.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/review_defender_reposition_cf.parquet)
- [attribution_summary.json](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/attribution_summary.json)
- [example_decompositions.png](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/attribution/example_decompositions.png)
