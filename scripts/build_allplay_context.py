"""Build full-season all-play PBP + 5v5 shift-context tables (Wave 5A Task 1)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.aggregation.allplay import (  # noqa: E402
    CONTEXT_POPULATION_LABEL,
    build_player_allplay_5v5,
    build_team_allplay_5v5,
    compute_5v5_stints_and_toi,
    score_all_shot_attempts,
)


def _json_clean(value: Any) -> Any:
    """Recursively convert non-finite floats and numpy scalars for strict JSON output."""
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _json_clean(value.item())
    return value


def _resolve_shifts_path(cohort_dir: Path, season: str | None) -> Path:
    """Resolve the processed shifts Parquet path under ``cohort_dir``."""
    shifts_dir = cohort_dir / "processed" / "shifts"
    if season is not None:
        candidate = shifts_dir / f"{season}.parquet"
        if candidate.exists():
            return candidate
    candidates = sorted(shifts_dir.glob("*.parquet"))
    if not candidates:
        raise FileNotFoundError(f"No shifts parquet found under {shifts_dir}")
    return candidates[0]


def _team_ranking_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize compact team-role ranking records for summary JSON."""
    cols = [
        "team_id",
        "toi_5v5_min",
        "n_games_5v5",
        "allplay_goals_5v5",
        "allplay_shots_source_pop_5v5",
        "goals_per_60_5v5",
        "pbp_xG_total_5v5",
        "pbp_xG_per_60_5v5",
        "pbp_goals_vs_xG",
        "goal_obs_xG_mean",
    ]
    return [
        {
            "team_id": int(r["team_id"]),
            "toi_5v5_min": round(float(r["toi_5v5_min"]), 2),
            "n_games_5v5": int(r["n_games_5v5"]),
            "allplay_goals_5v5": int(r["allplay_goals_5v5"]),
            "allplay_shots_source_pop_5v5": int(r["allplay_shots_source_pop_5v5"]),
            "goals_per_60_5v5": round(float(r["goals_per_60_5v5"]), 4),
            "pbp_xG_total_5v5": round(float(r["pbp_xG_total_5v5"]), 2),
            "pbp_xG_per_60_5v5": round(float(r["pbp_xG_per_60_5v5"]), 4),
            "pbp_goals_vs_xG": round(float(r["pbp_goals_vs_xG"]), 2),
            "goal_obs_xG_mean": round(float(r["goal_obs_xG_mean"]), 4)
            if pd.notna(r["goal_obs_xG_mean"])
            else None,
        }
        for _, r in df[cols].iterrows()
    ]


def build_allplay_context(
    cohort_dir: Path,
    out_dir: Path,
    model_dir: Path = Path("models/statsyuk"),
) -> dict[str, Any]:
    """Run full-season shot scoring, 5v5 shift sweep, and context table generation."""
    t_total_start = time.perf_counter()

    t0 = time.perf_counter()
    shots_path = cohort_dir / "analysis" / "shot_attempts.parquet"
    rosters_path = cohort_dir / "analysis" / "rosters.parquet"
    shots = pd.read_parquet(shots_path)
    rosters = pd.read_parquet(rosters_path)
    season_val = str(shots["season"].iloc[0]) if not shots.empty and "season" in shots.columns else None
    shifts_path = _resolve_shifts_path(cohort_dir, season_val)
    shifts = pd.read_parquet(shifts_path)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    scored_shots, calibration = score_all_shot_attempts(shots, model_dir=model_dir)
    t_score = time.perf_counter() - t1

    t2 = time.perf_counter()
    sweep = compute_5v5_stints_and_toi(scored_shots, shifts, rosters)
    t_sweep = time.perf_counter() - t2

    t3 = time.perf_counter()
    team_df = build_team_allplay_5v5(scored_shots, sweep.team_game_toi)
    player_df = build_player_allplay_5v5(
        scored_shots, sweep.player_game_toi, sweep.shot_on_ice, rosters
    )
    t_agg = time.perf_counter() - t3

    t4 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_shots.to_parquet(out_dir / "shot_attempts_scored.parquet", index=False)
    team_df.to_parquet(out_dir / "team_allplay_5v5.parquet", index=False)
    team_df.to_csv(out_dir / "team_allplay_5v5.csv", index=False)
    player_df.to_parquet(out_dir / "player_allplay_5v5.parquet", index=False)
    player_df.to_csv(out_dir / "player_allplay_5v5.csv", index=False)
    t_write = time.perf_counter() - t4

    t_total = time.perf_counter() - t_total_start

    ga_df = team_df.loc[team_df["role"] == "goals_against"].copy()
    ga_sorted_rate = ga_df.sort_values("goals_per_60_5v5", ascending=True)
    ga_sorted_gsax = ga_df.sort_values("pbp_goals_vs_xG", ascending=False)

    shift_qa = dict(sweep.qa)
    if not ga_df.empty:
        shift_qa["min_team_5v5_min"] = float(ga_df["toi_5v5_min"].min())
        shift_qa["max_team_5v5_min"] = float(ga_df["toi_5v5_min"].max())
    else:
        shift_qa["min_team_5v5_min"] = 0.0
        shift_qa["max_team_5v5_min"] = 0.0

    summary: dict[str, Any] = {
        "context_population_label": CONTEXT_POPULATION_LABEL,
        "cohort_dir": str(cohort_dir),
        "out_dir": str(out_dir),
        "season": season_val,
        "n_games": int(shots["game_id"].nunique()) if not shots.empty else 0,
        "n_teams": int(team_df["team_id"].nunique()) if not team_df.empty else 0,
        "n_team_role_rows": int(len(team_df)),
        "n_player_tenure_role_rows": int(len(player_df)),
        "n_player_tenures": int(
            player_df[["player_id", "team_id"]].drop_duplicates().shape[0]
        )
        if not player_df.empty
        else 0,
        "timings_seconds": {
            "load": round(t_load, 3),
            "score_shots": round(t_score, 3),
            "shift_sweep": round(t_sweep, 3),
            "aggregate_tables": round(t_agg, 3),
            "write_outputs": round(t_write, 3),
            "total": round(t_total, 3),
        },
        "calibration": calibration,
        "shift_sweep_qa": shift_qa,
        "top5_teams_lowest_ga_per_60_5v5": _team_ranking_records(ga_sorted_rate.head(5)),
        "bottom5_teams_highest_ga_per_60_5v5": _team_ranking_records(
            ga_sorted_rate.tail(5).iloc[::-1]
        ),
        "top5_teams_highest_gsax_5v5": _team_ranking_records(ga_sorted_gsax.head(5)),
        "bottom5_teams_lowest_gsax_5v5": _team_ranking_records(
            ga_sorted_gsax.tail(5).iloc[::-1]
        ),
    }

    summary_clean = _json_clean(summary)
    (out_dir / "allplay_summary.json").write_text(
        json.dumps(summary_clean, indent=2), encoding="utf-8"
    )
    return summary_clean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        default=Path("data/nhl/season-20242025"),
        help="Path to NHL season directory containing analysis/ and processed/shifts/",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/allplay_context"),
        help="Output directory for scored shots, 5v5 tables, and summary JSON",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/statsyuk"),
        help="Directory containing exported Statsyuk model artifacts",
    )
    args = parser.parse_args()
    summary = build_allplay_context(args.cohort_dir, args.out_dir, model_dir=args.model_dir)
    cal_5v5 = summary["calibration"]["5v5_goalies"]["statsyuk_source_pop"]
    qa = summary["shift_sweep_qa"]
    print(
        f"Built all-play 5v5 context for {summary['n_games']} games, "
        f"{summary['n_teams']} teams ({summary['n_team_role_rows']} team rows, "
        f"{summary['n_player_tenure_role_rows']} player-tenure rows) "
        f"in {summary['timings_seconds']['total']:.2f}s"
    )
    print(
        f"5v5 source-pop G/xG = {cal_5v5['n_goals']}/{cal_5v5['xg_sum']:.1f} "
        f"(ratio={cal_5v5['calibration_ratio_g_over_xg']:.4f}), "
        f"mean team 5v5 TOI={qa['mean_team_5v5_min']:.1f} min, "
        f"shot match={qa['n_5v5_shots_matched']}/{qa['n_5v5_reg_shots']} "
        f"({qa['shot_shift_match_rate']:.4%})"
    )


if __name__ == "__main__":
    main()
