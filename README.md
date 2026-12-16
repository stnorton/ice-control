# NHL xGoal control

All implementation steps are complete! Steps 1–2 established the data foundation and Statsyuk scoring adapter. Step 3 was skipped by project decision (Statsyuk model accepted as-is; no model retraining or probability recalibration performed). Steps 4–9 implemented hypothetical xG, ice control (TTI & geometric), spatial baseline, opportunity scoring, buildup attribution, and game-cluster bootstrap aggregations across the 30-game pilot, 100-game strided benchmark, and full 2024–25 NHL season of 1,312 games / 7,901 goals / 5,844 ready goals. Step 10 provides a local interactive goal explorer and robust CI smoke testing.

See [the implementation roadmap](nhl_implementation_roadmap.md) and detailed methodology reports under `docs/`:
- [Data Foundation](docs/nhl_data_foundation.md)
- [Season Scaling](docs/nhl_season_scaling.md)
- [Hypothetical xG Policy](docs/hypothetical_xg_policy.md)
- [Spatial Baseline](docs/spatial_baseline.md)
- [Opportunity Feasibility Audit](docs/opportunity_feasibility_audit.md)
- [Opportunity Heuristic](docs/opportunity_heuristic.md)
- [Opportunity Model](docs/opportunity_model.md)
- [Player Attribution](docs/player_attribution.md)
- [Aggregation Methodology](docs/aggregation_methodology.md)
- [Statsyuk Model Card](docs/statsyuk_model_card.md)
- [Portfolio Decision Memo & Consolidated Model/Data Card](docs/portfolio_decision_memo.md)
- [Statistical Metrics Guide](docs/metrics_statistical_guide.md)
- [Intuitive Metrics Guide](docs/metrics_intuitive_guide.md)
- [Collider Weighting Investigation](docs/collider_weighting_investigation.md)
- [Parallel Tasking Policy](docs/parallel_tasking_policy.md)

## Run the full pipeline

Use Python 3.12. Tested on Windows with Python 3.12.1. From this project folder, run these PowerShell commands in order:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src scripts tests
```

### Full Pipeline Command Reference

- **Step 1 (Statsyuk & Scoring):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\prepare_statsyuk.py
  .\.venv\Scripts\python.exe scripts\score_shots.py outputs\statsyuk\reference_sample.csv outputs\statsyuk\scored_sample.csv
  ```
- **Step 2 & Full-Season Scaling:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\prepare_nhl.py
  .\.venv\Scripts\python.exe scripts\prepare_nhl_season.py
  ```
- **Step 4 (Hypothetical xG):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_hypothetical_xg.py
  ```
- **Step 5 (Ice Control - TTI & Geometric):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_ice_control.py
  ```
- **Step 6 (Spatial Baseline):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_spatial_baseline.py
  ```
- **Step 7 (Opportunity Horizon & Heuristic / Model):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\audit_opportunity_horizon.py
  .\.venv\Scripts\python.exe scripts\run_opportunity_heuristic.py
  .\.venv\Scripts\python.exe scripts\train_opportunity_model.py
  ```
- **Step 8 (Attribution):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_attribution.py
  ```
- **Step 9 (Aggregation & Bootstrap CIs):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_aggregation.py
  ```
- **Wave 5A Pipeline (All-Play Context, ML Opportunity, & Collider Weighting):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\build_allplay_context.py
  .\.venv\Scripts\python.exe scripts\score_season_ml_opportunity.py
  .\.venv\Scripts\python.exe scripts\investigate_collider_weighting.py
  ```
- **Wave 6 (Executive 0–100 Strength Ratings):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\build_strength_ratings.py
  ```
- **Step 10 (Interactive Goal Explorer v3 & CI):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\build_goal_explorer.py
  ```
  *(Open `outputs/explorer/index.html` locally in any modern browser — features the 6-tab Goal Explorer v3 opening directly on the **Overview & Strength** executive landing page with the 2×2 Power Matrix, Scouting Cards, and 0–100 NHL Percentile Scorecard, plus Team/Skater diagnostics, live OOF $F_i^{\text{ML}}/O_i^{\text{ML}}$, weighted metrics, and built-in Statistical & Intuitive Metric Guide tabs.)*

## Goal-Conditioned Interpretation & Caveats

> [!IMPORTANT]
> **Observed Buildup Scope & Non-Causal Metrics**
> All tracking clips and analytical metrics evaluated in this repository condition strictly on **observed NHL goal buildups** (population label: `observed_goal_buildups_only`). There is no representative non-goal tracking baseline in the dataset.
> 
> Consequently:
> - **$B$, $O$, $B_i$, $O_i$, and $F_i$** reflect contributions to *observed goal sequences*, not unconditional all-play player ratings, full-season per-60 rates, or causal interventions.
> - Metrics must not be interpreted as causal player value or all-play defensive shutdowns.
> - Step 3 (Statsyuk model validation and calibration) was skipped by project decision; the compatibility artifact is accepted as-is.

## Score an observed-shot CSV

```powershell
.\.venv\Scripts\python.exe scripts\score_shots.py outputs\statsyuk\reference_sample.csv outputs\statsyuk\scored_sample.csv
```

Other inputs use the same command. Run from the project root or pass
`--model-dir` explicitly. CSV and gzip-compressed CSV inputs are supported.

Required columns:

- `xCoord`, `yCoord`: the source's absolute rink coordinates in feet, before
  the original shot-sign mirror. Do not pass already oriented arbitrary player
  coordinates as if they were observed shots.
- `period_number`, `time_in_period`: period and elapsed period time as `mm:ss`.
- `prev_event_period`, `prev_event_time`, `prev_event_x`, `prev_event_y`:
  preceding-event context, using the source semantics.
- `is_forward`, `homeScore`, `awayScore`, `shotType`: shooter and game context.

`shot_made` is optional and never affects inference. Preserve source IDs in
additional columns; they are carried through unchanged. Required columns must
exist, although null context is permitted under the original behavior and
flagged. Do not invent zeros to fill a missing source mapping.

Outputs append `xg`, `xg_status`, `xg_flags`, and `xg_model_id`. Missing or out-of-
bounds coordinates and infinite features get no prediction, with an explicit
status. All original rows and their order are retained. Unknown shot types and
missing context are visible in flags. These adapter exclusions do not modify
the original model or the valid-row feature calculations.

## Evidence and limitations

- Exact feature and prediction parity on 570 real source rows.
- All ten recorded notebook preview predictions matched at displayed precision.
- Single-row and batch scoring produce identical results.
- Hand-calculated geometry, outcome-independence, invalid input, and checksum
  tests protect the interface.
- The source table mixes blocked shots, shots on goal, and goals; it contains
  no missed-shot events. Its current row count differs from notebook logs.
- Missing score values become the original `up2+` bucket; negative-x shots
  mirror without mirroring preceding events. Both quirks are preserved.
- Exact artifact training games are not recorded. Probability calibration on
  the intended target population is still roadmap Step 3 (skipped by decision; Statsyuk model accepted as-is).

See [the model card](docs/statsyuk_model_card.md),
[feature contract](models/statsyuk/feature_contract.json),
[verification report](models/statsyuk/verification.json), and
[third-party notice](THIRD_PARTY_NOTICES.md).

## Build and inspect the NHL pilot

After installing the updated lock file:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_nhl.py
.\.venv\Scripts\python.exe scripts\check_nhl_pilot.py
```

Use `--offline` on preparation after the pinned inputs are cached. First download
is approximately 230 MB; only selected games are extracted. Outputs are under
`data/nhl/pilot-20242025/analysis/`. Open `review/index.html` for 30 annotated goal
panels, `goal_audit.csv` for all pilot goals, and `summary.json` for measured
coverage. Mapping scores are an inference smoke test; xG calibration remains
the next research stage (skipped by decision).
