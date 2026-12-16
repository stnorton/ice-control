# NHL 2024–25 Season Scaling Pipeline & Benchmark

Implemented December 8, 2026 in [`scale.py`](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/nhl/scale.py) and [`prepare_nhl_season.py`](file:///c:/Users/Sean/Documents/Projects/ice-control/scripts/prepare_nhl_season.py).

## Architecture & Vectorization

The Step 2 pilot builder (`pipeline.py` / `audit.py`) incurred two quadratic/scanning bottlenecks at season scale:

1. **`normalize_tracking_fast(tracking, timeline)`** replaces `audit.normalize_tracking`'s inner Python loop (`events.loc[events.period.eq(...) & events.period_seconds.lt(...)]`) with:
   - Pre-indexed `(game_id, period)` NumPy arrays from `timeline` (chronologically ordered by `sequence`).
   - Run-length slicing over contiguous `(game_id, period)` blocks (with `groupby` fallback for shuffled inputs) and vectorized `np.searchsorted(ev_sec, sec_slice, side="left") - 1` (explicitly masking `NaN` timestamps) to select the last strictly earlier play-by-play event.
2. **`audit_goals_fast(goal_inventory, tracking, upstream_audit, shifts, rosters, review_keys=set())`** replaces per-goal DataFrame scans with:
   - Pre-indexed `(game_id, period)` NumPy shift arrays (`start_abs_seconds`, `end_abs_seconds`, `player_id`) plus per-game `shift_sources`.
   - Pre-indexed `(game_id, event_id)` zero-copy tracking slices and dictionary lookups for `upstream_audit` and `rosters`.
3. **`build_season_cohort(...)`** runs checksum-verified ZIP extraction (`archive.extract_member` against `manifest-20242025.jsonl`), deterministic chronological uniform stride selection (`select_season_games`) or full-season extraction (`max_games=0`), upstream Parquet generation, `normalize_tracking_fast`, `audit_goals_fast`, and Parquet serialization (skipping Step 3 `StatsyukScorer` by default via `include_statsyuk_scores=False`), with optional `--cleanup-raw`.

## Parity & Speedup Results (30-Game Pilot)

Verified on both synthetic edge-case fixtures and the immutable 30-game pilot (`203` goals, `366,715` tracking rows) in [`test_nhl_scale.py`](file:///c:/Users/Sean/Documents/Projects/ice-control/tests/test_nhl_scale.py):

| Operation | Original (`audit.py`) | Fast (`scale.py`) | Speedup | Parity Mismatches |
| --- | --- | --- | --- | --- |
| `normalize_tracking` | 12.646 s | 0.0506 s | **249.7×** | 0 / 55 columns |
| `audit_goals` | 4.342 s | 0.2927 s | **14.8×** | 0 / 90 `goal_audit` cols; 0 / 8 `release_roster_audit` cols |

## 100-Game Benchmark & Full-Season Projection

Executed offline against the pinned 2024–25 archive (`1,312` games, `7,901` goals):

```powershell
.\.venv\Scripts\python.exe scripts\prepare_nhl_season.py `
  --work-dir data\nhl\bench-100g-20242025 `
  --max-games 100 `
  --offline `
  --cleanup-raw `
  --benchmark-json outputs\nhl_scale\bench_100g_20242025.json
```

### Measured 100-Game Results (`data/nhl/bench-100g-20242025`)

- **Cohort:** 100 games (`chronological_uniform_stride`), 623 goals (`469 ready`, `152 review`, `2 unavailable`), `1,133,242` tracking rows, `11,946` non-shootout shot attempts (`57` shootout attempts excluded).
- **Quality metrics:** `one_row_per_goal_reconciles = true`, median puck-to-PBP error `1.930 ft` (`92.1%` within 10 ft), `0` score-reconciliation mismatches.
- **Stage timings:**
  - `extract_seconds`: `20.578 s`
  - `upstream_build_seconds`: `127.984 s` (74.9% of total)
  - `events_seconds`: `4.672 s`
  - `normalize_tracking_seconds`: `7.266 s` (`0.1416 s` pure `normalize_tracking_fast` compute + Parquet read & GC)
  - `audit_goals_seconds`: `4.734 s`
  - `write_parquet_seconds`: `2.969 s`
  - **`total_seconds`: `170.922 s` (2.85 min)**
- **Storage & memory:**
  - `raw_dir_mb`: `181.57 MB` (deleted after processing via `--cleanup-raw`)
  - `processed_dir_mb`: `34.91 MB`
  - `analysis_dir_mb`: `24.49 MB` (`tracking.parquet`: `23.56 MB`)
  - `peak_memory_mb`: `2,333.92 MB`

### Full 1,312-Game Projection & Decision

Scaling linearly from 100 games (`623` goals) to `1,312` games (`7,901` goals; `12.68×` by goals, `13.12×` by games):

- **Projected wall-clock time:** **36.1–37.4 minutes** (`2,168–2,243 s`)
- **Projected retained disk (`processed/` + `analysis/`):** **753–779 MB** (`~0.75 GB`, within the 2 GB disk budget)
- **Decision:** Because projected wall-clock time exceeds the 6-minute execution budget (dominated by upstream `build_processed.py` JSON parsing and tracking streaming), the full 1,312-game build was **not** executed during this task. `data/nhl/bench-100g-20242025` is retained, and [`season_20242025_benchmark.json`](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/nhl_scale/season_20242025_benchmark.json) records the full telemetry.

## Running the Full 2024–25 Season Build

```powershell
.\.venv\Scripts\python.exe scripts\prepare_nhl_season.py `
  --work-dir data\nhl\season-20242025 `
  --max-games 0 `
  --offline `
  --cleanup-raw `
  --benchmark-json outputs\nhl_scale\season_20242025_full.json
```
