"""Run honest-denominator team & player aggregation on an NHL cohort (Step 9)."""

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

from ice_control.aggregation import (  # noqa: E402
    POPULATION_LABEL,
    aggregate_players,
    aggregate_teams,
    build_common_complete_cohort,
    build_stratum_coverage,
)
from ice_control.control import (  # noqa: E402
    ControlParams,
    build_rink_grid,
    estimate_velocities,
    tti_control,
)
from ice_control.opportunity import HeuristicParams, score_frame_opportunity  # noqa: E402
from ice_control.spatial import build_grid_xg_weights, compute_frame_spatial_baseline  # noqa: E402
from ice_control.xg.hypothetical import HypotheticalXGScorer  # noqa: E402

GOAL_METRIC_COLS: tuple[str, ...] = (
    "B_attack_shootable_oz",
    "avg_q_controlled_attack_shootable_oz",
    "B_attack_slot",
    "C_attack_shootable_oz",
    "O_attack_heur",
    "F_attack_total_heur",
)

PLAYER_METRIC_COLS: tuple[str, ...] = (
    "B_i_shootable_oz",
    "B_i_slot",
    "C_i_shootable_oz",
    "O_i_heur",
    "F_i_heur",
    "q_i_heur",
)


def _resolve_analysis_dir(cohort_dir: Path) -> Path:
    """Resolve the directory containing goal_audit.parquet, tracking.parquet, rosters.parquet."""
    if (cohort_dir / "analysis" / "goal_audit.parquet").exists():
        return cohort_dir / "analysis"
    if (cohort_dir / "goal_audit.parquet").exists():
        return cohort_dir
    raise FileNotFoundError(f"Could not find goal_audit.parquet under {cohort_dir}")


def compute_cohort_release_metrics(
    cohort_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Score release frames of all ``ready`` goals in ``cohort_dir``.

    Uses strictly causal pre-release velocities (``seconds_to_shot <= 0.0``),
    the 5-ft ``RinkGrid``, ``tti_control(goalie_policy="exclude")``,
    ``compute_frame_spatial_baseline``, and ``score_frame_opportunity``.

    Returns
    -------
    tuple
        ``(goal_audit, rosters, goal_release_metrics, player_release_metrics, timings)``
    """
    analysis_dir = _resolve_analysis_dir(cohort_dir)

    t0 = time.perf_counter()
    goal_audit = pd.read_parquet(analysis_dir / "goal_audit.parquet")
    tracking = pd.read_parquet(analysis_dir / "tracking.parquet")
    rosters = pd.read_parquet(analysis_dir / "rosters.parquet")
    t_load = time.perf_counter() - t0

    ready_goals = goal_audit.loc[goal_audit["quality_status"].astype(str) == "ready"].copy()
    ready_keys = ready_goals[["game_id", "event_id"]]
    pre_release_mask = pd.to_numeric(tracking["seconds_to_shot"], errors="coerce") <= 0.0
    pre_release_tracking = tracking.loc[pre_release_mask].merge(
        ready_keys, on=["game_id", "event_id"], how="inner"
    )

    t1 = time.perf_counter()
    vel_tracking = estimate_velocities(pre_release_tracking)
    release_frames = vel_tracking.loc[vel_tracking["is_shot_frame"].fillna(False)].copy()
    t_vel = time.perf_counter() - t1

    t2 = time.perf_counter()
    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer()
    q_grid = build_grid_xg_weights(
        grid, scorer, policy="neutral_marginalized", is_forward_mode="common_forward"
    )
    ctrl_params = ControlParams(goalie_policy="exclude")
    opp_params = HeuristicParams()
    t_setup = time.perf_counter() - t2

    obs_buildup_map = {
        (int(r.game_id), int(r.event_id)): float(r.observed_buildup_seconds)
        if pd.notna(r.observed_buildup_seconds)
        else 0.0
        for r in ready_goals[["game_id", "event_id", "observed_buildup_seconds"]].itertuples(
            index=False
        )
    }

    t3 = time.perf_counter()
    goal_rows: list[dict[str, Any]] = []
    player_chunks: list[pd.DataFrame] = []

    for (game_id, event_id), frame in release_frames.groupby(["game_id", "event_id"], sort=True):
        gid = int(game_id)
        eid = int(event_id)

        ctrl = tti_control(frame, grid, ctrl_params)
        base = compute_frame_spatial_baseline(ctrl, grid, q_grid)
        opp = score_frame_opportunity(frame, scorer, opp_params)

        goal_rows.append(
            {
                "game_id": gid,
                "event_id": eid,
                "B_attack_shootable_oz": float(base.B_attack_shootable_oz),
                "avg_q_controlled_attack_shootable_oz": float(
                    base.avg_q_controlled_attack_shootable_oz
                ),
                "B_attack_slot": float(base.B_attack_slot),
                "C_attack_shootable_oz": float(base.C_attack_shootable_oz),
                "O_attack_heur": float(opp.O_attack),
                "F_attack_total_heur": float(opp.F_attack_total),
                "max_additivity_error": float(base.max_additivity_error),
                "tti_converged": bool(ctrl.converged),
                "possession_state": str(opp.possession_state),
                "population_label": POPULATION_LABEL,
            }
        )

        p_base = base.player_shares[
            [
                "player_id",
                "entity_id",
                "is_scoring_team",
                "is_goalie",
                "B_i_shootable_oz",
                "B_i_slot",
                "C_i_shootable_oz",
            ]
        ].copy()
        p_opp = opp.player_table[["player_id", "O_i", "F_i", "q_i"]].rename(
            columns={"O_i": "O_i_heur", "F_i": "F_i_heur", "q_i": "q_i_heur"}
        )
        p_merged = p_base.merge(p_opp, on="player_id", how="left", validate="one_to_one")
        p_merged.insert(0, "event_id", eid)
        p_merged.insert(0, "game_id", gid)
        p_merged["observed_buildup_seconds"] = obs_buildup_map.get((gid, eid), 0.0)
        player_chunks.append(p_merged)

    t_score = time.perf_counter() - t3

    goal_release_metrics = pd.DataFrame(goal_rows)
    player_release_metrics = (
        pd.concat(player_chunks, ignore_index=True) if player_chunks else pd.DataFrame()
    )
    timings = {
        "load_parquet_seconds": round(t_load, 4),
        "velocity_estimation_seconds": round(t_vel, 4),
        "grid_and_scorer_setup_seconds": round(t_setup, 4),
        "release_scoring_seconds": round(t_score, 4),
    }
    return goal_audit, rosters, goal_release_metrics, player_release_metrics, timings


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _top_5v5_teams(
    team_summary: pd.DataFrame,
    role: str,
    sort_col: str,
    ascending: bool,
    n: int = 5,
) -> list[dict[str, Any]]:
    sub = team_summary.loc[
        (team_summary["stratum"] == "5v5_goalies")
        & (team_summary["role"] == role)
        & (team_summary["meets_min_support"])
    ].sort_values(sort_col, ascending=ascending)
    records: list[dict[str, Any]] = []
    for row in sub.head(n).itertuples(index=False):
        records.append(
            {
                "team_id": int(row.team_id),
                "role": str(row.role),
                "all_goals_count": int(row.all_goals_count),
                "ready_goals_count": int(row.ready_goals_count),
                "metric_usable_count": int(row.metric_usable_count),
                "excluded_goals_count": int(row.excluded_goals_count),
                "coverage_fraction": float(row.coverage_fraction),
                "n_games": int(row.n_games),
                "B_attack_shootable_oz_mean": float(row.B_attack_shootable_oz_mean),
                "B_attack_shootable_oz_ci_low": float(row.B_attack_shootable_oz_ci_low),
                "B_attack_shootable_oz_ci_high": float(row.B_attack_shootable_oz_ci_high),
                "O_attack_heur_mean": float(row.O_attack_heur_mean),
                "O_attack_heur_ci_low": float(row.O_attack_heur_ci_low),
                "O_attack_heur_ci_high": float(row.O_attack_heur_ci_high),
            }
        )
    return records


def _top_5v5_players(
    player_summary: pd.DataFrame,
    sort_col: str = "O_i_heur_mean",
    n: int = 5,
) -> list[dict[str, Any]]:
    sub = player_summary.loc[
        (player_summary["stratum"] == "5v5_goalies")
        & (player_summary["role"] == "attacking_buildup")
        & (~player_summary["is_goalie"])
        & (player_summary["meets_min_support"])
    ].sort_values(sort_col, ascending=False)
    records: list[dict[str, Any]] = []
    for row in sub.head(n).itertuples(index=False):
        records.append(
            {
                "player_id": int(row.player_id),
                "player_name": str(row.player_name),
                "position_code": str(row.position_code),
                "team_id": int(row.team_id),
                "n_goals": int(row.n_goals),
                "n_games": int(row.n_games),
                "total_observed_seconds": float(row.total_observed_seconds),
                "B_i_shootable_oz_mean": float(row.B_i_shootable_oz_mean),
                "B_i_shootable_oz_ci_low": float(row.B_i_shootable_oz_ci_low),
                "B_i_shootable_oz_ci_high": float(row.B_i_shootable_oz_ci_high),
                "O_i_heur_mean": float(row.O_i_heur_mean),
                "O_i_heur_ci_low": float(row.O_i_heur_ci_low),
                "O_i_heur_ci_high": float(row.O_i_heur_ci_high),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 9 honest-denominator aggregation.")
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        default=ROOT / "data" / "nhl" / "bench-100g-20242025",
        help="Path to prepared NHL cohort directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "aggregation",
        help="Output directory for aggregated tables and JSON summary.",
    )
    parser.add_argument("--min-team-goals", type=int, default=5)
    parser.add_argument("--min-player-goals", type=int, default=3)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    goal_audit, rosters, goal_release_metrics, player_release_metrics, timings = (
        compute_cohort_release_metrics(args.cohort_dir)
    )

    common_goal_metrics, common_report = build_common_complete_cohort(
        goal_release_metrics, GOAL_METRIC_COLS
    )

    t_agg0 = time.perf_counter()
    stratum_coverage = build_stratum_coverage(goal_audit, common_goal_metrics, GOAL_METRIC_COLS)
    team_summary = aggregate_teams(
        goal_audit,
        common_goal_metrics,
        GOAL_METRIC_COLS,
        min_goals=args.min_team_goals,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    player_summary = aggregate_players(
        goal_audit,
        player_release_metrics,
        rosters,
        PLAYER_METRIC_COLS,
        min_goals=args.min_player_goals,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    timings["aggregation_and_bootstrap_seconds"] = round(time.perf_counter() - t_agg0, 4)
    timings["total_runtime_seconds"] = round(time.perf_counter() - t_start, 4)

    goal_release_metrics.to_parquet(args.out_dir / "goal_release_metrics.parquet", index=False)
    team_summary.to_parquet(args.out_dir / "team_summary.parquet", index=False)
    team_summary.to_csv(args.out_dir / "team_summary.csv", index=False)
    player_summary.to_parquet(args.out_dir / "player_summary.parquet", index=False)
    player_summary.to_csv(args.out_dir / "player_summary.csv", index=False)
    stratum_coverage.to_parquet(args.out_dir / "stratum_coverage.parquet", index=False)
    stratum_coverage.to_csv(args.out_dir / "stratum_coverage.csv", index=False)

    status_counts = {
        str(k): int(v) for k, v in goal_audit["quality_status"].astype(str).value_counts().items()
    }
    n_total = int(len(goal_audit))
    n_ready = int(status_counts.get("ready", 0))
    n_usable = int(common_report["complete_goals"])
    summary_payload: dict[str, Any] = {
        "population_label": POPULATION_LABEL,
        "interpretation_warning": (
            "All metrics condition on observed goal buildups only; do NOT interpret as "
            "full-season per-60 rates or all-play defensive quality."
        ),
        "cohort_dir": str(args.cohort_dir),
        "config": {
            "min_team_goals": int(args.min_team_goals),
            "min_player_goals": int(args.min_player_goals),
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
        },
        "goal_counts": {
            "total_goals": n_total,
            "ready_goals": n_ready,
            "excluded_non_ready_goals": n_total - n_ready,
            "metric_usable_goals": n_usable,
            "excluded_total_goals": n_total - n_usable,
            "overall_coverage_fraction": float(n_usable / n_total) if n_total > 0 else 0.0,
            "quality_status_counts": status_counts,
        },
        "common_complete_cohort": common_report,
        "stratum_coverage": stratum_coverage.to_dict(orient="records"),
        "table_row_counts": {
            "goal_release_metrics": int(len(goal_release_metrics)),
            "player_release_metrics": int(len(player_release_metrics)),
            "team_summary": int(len(team_summary)),
            "player_summary": int(len(player_summary)),
            "team_5v5_meets_min_support": int(
                (
                    (team_summary["stratum"] == "5v5_goalies")
                    & team_summary["meets_min_support"]
                ).sum()
            ),
            "player_5v5_meets_min_support": int(
                (
                    (player_summary["stratum"] == "5v5_goalies")
                    & player_summary["meets_min_support"]
                ).sum()
            ),
        },
        "top5_5v5_goals_for_by_B_attack": _top_5v5_teams(
            team_summary, "goals_for", "B_attack_shootable_oz_mean", ascending=False
        ),
        "top5_5v5_goals_against_lowest_B_attack": _top_5v5_teams(
            team_summary, "goals_against", "B_attack_shootable_oz_mean", ascending=True
        ),
        "top5_5v5_attacking_players_by_O_i": _top_5v5_players(
            player_summary, sort_col="O_i_heur_mean"
        ),
        "top5_5v5_attacking_players_by_B_i": _top_5v5_players(
            player_summary, sort_col="B_i_shootable_oz_mean"
        ),
        "runtimes_seconds": timings,
    }

    sanitized_payload = _sanitize_json(summary_payload)
    (args.out_dir / "aggregation_summary.json").write_text(
        json.dumps(sanitized_payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(sanitized_payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
