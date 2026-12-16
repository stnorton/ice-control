"""Full-season 5-fold OOF factorized_tree scoring & team/player summaries."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import traceback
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
)
from ice_control.opportunity.dataset import (  # noqa: E402
    build_opportunity_dataset,
    load_cohort_tables,
)
from ice_control.opportunity.oof import (  # noqa: E402
    GOAL_ML_METRIC_COLS,
    PLAYER_ML_METRIC_COLS,
    compute_rank_correlation_diagnostics,
    fit_oof_factorized_tree,
    score_goals_oof_ml,
    score_review_buildup_oof_ml,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer  # noqa: E402


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None for strict JSON output."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _top_5v5_players(
    player_ml_summary: pd.DataFrame,
    sort_col: str,
    *,
    min_goals: int = 25,
    n: int = 10,
) -> list[dict[str, Any]]:
    sub = player_ml_summary.loc[
        (player_ml_summary["stratum"] == "5v5_goalies")
        & (player_ml_summary["role"] == "attacking_buildup")
        & (~player_ml_summary["is_goalie"])
        & (player_ml_summary["n_goals"] >= min_goals)
    ].sort_values([sort_col, "n_goals", "player_id"], ascending=[False, False, True])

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
                "O_i_ml_mean": float(row.O_i_ml_mean),
                "O_i_ml_ci_low": float(row.O_i_ml_ci_low),
                "O_i_ml_ci_high": float(row.O_i_ml_ci_high),
                "F_i_ml_mean": float(row.F_i_ml_mean),
                "on_ice_O_attack_ml_mean": float(row.on_ice_O_attack_ml_mean),
                "O_i_ml_share_mean": float(row.O_i_ml_share_mean),
                "O_i_ml_pre05_mean": float(row.O_i_ml_pre05_mean),
                "O_i_heur_mean": float(row.O_i_heur_mean),
                "O_i_heur_share_mean": float(row.O_i_heur_share_mean),
            }
        )
    return records


def _top_5v5_teams(
    team_ml_summary: pd.DataFrame,
    role: str,
    sort_col: str,
    *,
    ascending: bool,
    n: int = 10,
) -> list[dict[str, Any]]:
    sub = team_ml_summary.loc[
        (team_ml_summary["stratum"] == "5v5_goalies")
        & (team_ml_summary["role"] == role)
        & (team_ml_summary["meets_min_support"])
    ].sort_values(sort_col, ascending=ascending)

    records: list[dict[str, Any]] = []
    for row in sub.head(n).itertuples(index=False):
        records.append(
            {
                "team_id": int(row.team_id),
                "role": str(row.role),
                "metric_usable_count": int(row.metric_usable_count),
                "n_games": int(row.n_games),
                "O_attack_ml_mean": float(row.O_attack_ml_mean),
                "O_attack_ml_ci_low": float(row.O_attack_ml_ci_low),
                "O_attack_ml_ci_high": float(row.O_attack_ml_ci_high),
                "F_attack_total_ml_mean": float(row.F_attack_total_ml_mean),
                "O_attack_ml_pre05_mean": float(row.O_attack_ml_pre05_mean),
                "O_attack_heur_mean": float(row.O_attack_heur_mean),
            }
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit 5-fold game-grouped OOF factorized_tree and score full-season goals."
    )
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        default=ROOT / "data" / "nhl" / "season-20242025",
        help="Full-season cohort directory containing analysis/*.parquet",
    )
    parser.add_argument(
        "--pilot-dir",
        type=Path,
        default=ROOT / "data" / "nhl" / "pilot-20242025",
        help="Pilot cohort directory containing 23 selected review goals",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "opportunity_oof_season",
        help="Output directory for OOF ML parquets, summaries, and JSON diagnostics",
    )
    parser.add_argument(
        "--baseline-player-summary",
        type=Path,
        default=ROOT / "outputs" / "aggregation_season" / "player_summary.parquet",
        help="Optional Step 9 player_summary.parquet for B_i rank correlation comparison",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agg-seed", type=int, default=2026)
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("Loading season tables...", flush=True)
    ga, tr, sa = load_cohort_tables(args.cohort_dir)
    rosters = pd.read_parquet(Path(args.cohort_dir) / "analysis" / "rosters.parquet")
    scorer = HypotheticalXGScorer()
    t_load = time.perf_counter() - t0
    print(f"Loaded tables in {t_load:.2f}s", flush=True)

    t1 = time.perf_counter()
    dataset = build_opportunity_dataset(ga, tr, sa, horizon_s=2.0, scorer=scorer)
    dataset_audit_counts = dataset.audit_counts
    n_anchors = len(dataset.anchors)
    del tr, sa
    gc.collect()
    t_ds = time.perf_counter() - t1
    print(f"Built dataset ({n_anchors} anchors) in {t_ds:.2f}s", flush=True)

    t2 = time.perf_counter()
    fold_models, game_to_fold_map, oof_metrics = fit_oof_factorized_tree(
        dataset, n_folds=args.n_folds, seed=args.seed
    )
    del dataset
    gc.collect()
    t_oof = time.perf_counter() - t2
    print(f"Fit 5-fold OOF factorized_tree in {t_oof:.2f}s", flush=True)

    t3 = time.perf_counter()
    import pyarrow.parquet as pq

    tr_path = Path(args.cohort_dir) / "analysis" / "tracking.parquet"
    avail_cols = set(pq.read_schema(tr_path).names)
    needed_tr_cols = [
        c
        for c in (
            "game_id",
            "event_id",
            "entity_id",
            "frame_idx",
            "time_stamp",
            "seconds_to_shot",
            "is_shot_frame",
            "entity_type",
            "player_id",
            "is_scoring_team",
            "is_goalie",
            "is_home",
            "x_att",
            "y_att",
            "context_home_score",
            "context_away_score",
            "scoring_team_id",
            "home_team_id",
        )
        if c in avail_cols
    ]
    tr_slim = pd.read_parquet(tr_path, columns=needed_tr_cols)
    goal_ml_df, player_ml_df = score_goals_oof_ml(
        ga,
        tr_slim,
        fold_models,
        game_to_fold_map,
        n_folds=args.n_folds,
        scorer=scorer,
    )
    del tr_slim
    gc.collect()
    t_score = time.perf_counter() - t3
    print(f"Scored {len(goal_ml_df)} goals OOF in {t_score:.2f}s", flush=True)

    t4 = time.perf_counter()
    pilot_ga = pd.read_parquet(Path(args.pilot_dir) / "analysis" / "goal_audit.parquet")
    pilot_tr = pd.read_parquet(Path(args.pilot_dir) / "analysis" / "tracking.parquet")
    review_buildup_df = score_review_buildup_oof_ml(
        pilot_ga,
        pilot_tr,
        fold_models,
        game_to_fold_map,
        n_folds=args.n_folds,
        scorer=scorer,
    )
    t_rev = time.perf_counter() - t4
    print(f"Scored review buildup ({len(review_buildup_df)} rows) in {t_rev:.2f}s", flush=True)

    t5 = time.perf_counter()
    team_ml_summary = aggregate_teams(
        ga,
        goal_ml_df,
        GOAL_ML_METRIC_COLS,
        min_goals=10,
        n_boot=args.n_boot,
        seed=args.agg_seed,
    )
    player_ml_summary = aggregate_players(
        ga,
        player_ml_df,
        rosters,
        PLAYER_ML_METRIC_COLS,
        min_goals=5,
        n_boot=args.n_boot,
        seed=args.agg_seed,
    )
    t_agg = time.perf_counter() - t5
    print(f"Aggregated team/player summaries in {t_agg:.2f}s", flush=True)

    baseline_player_df = (
        pd.read_parquet(args.baseline_player_summary)
        if args.baseline_player_summary.exists()
        else None
    )
    rank_corrs = compute_rank_correlation_diagnostics(
        player_ml_summary,
        baseline_player_df,
        stratum="5v5_goalies",
        min_goals=25,
    )

    # Write Parquet and CSV outputs.
    goal_ml_df.to_parquet(args.out_dir / "goal_ml_opportunity.parquet", index=False)
    player_ml_df.to_parquet(args.out_dir / "player_ml_opportunity.parquet", index=False)
    review_buildup_df.to_parquet(args.out_dir / "review_buildup_ml.parquet", index=False)
    team_ml_summary.to_parquet(args.out_dir / "team_ml_summary.parquet", index=False)
    team_ml_summary.to_csv(args.out_dir / "team_ml_summary.csv", index=False)
    player_ml_summary.to_parquet(args.out_dir / "player_ml_summary.parquet", index=False)
    player_ml_summary.to_csv(args.out_dir / "player_ml_summary.csv", index=False)

    total_s = time.perf_counter() - t_start
    n_ready = int((ga["quality_status"].astype(str) == "ready").sum())
    summary_payload: dict[str, Any] = {
        "population_label": POPULATION_LABEL,
        "cohort_dir": str(args.cohort_dir),
        "pilot_dir": str(args.pilot_dir),
        "config": {
            "n_folds": int(args.n_folds),
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
            "agg_seed": int(args.agg_seed),
            "team_min_goals": 10,
            "player_min_goals": 5,
            "leaderboard_min_goals": 25,
        },
        "dataset_audit_counts": dataset_audit_counts,
        "oof_metrics": oof_metrics,
        "goal_scoring_coverage": {
            "n_ready_goals": n_ready,
            "n_scored_release": int(goal_ml_df["O_attack_ml"].notna().sum()),
            "n_scored_pre05": int(goal_ml_df["O_attack_ml_pre05"].notna().sum()),
            "n_player_release_rows": int(len(player_ml_df)),
            "n_review_buildup_goals": int(
                review_buildup_df[["game_id", "event_id"]].drop_duplicates().shape[0]
            )
            if not review_buildup_df.empty
            else 0,
            "n_review_buildup_frames": int(
                review_buildup_df[["game_id", "event_id", "frame_idx"]].drop_duplicates().shape[0]
            )
            if not review_buildup_df.empty
            else 0,
            "n_review_buildup_player_rows": int(len(review_buildup_df)),
        },
        "top10_5v5_players_by_O_i_ml": _top_5v5_players(
            player_ml_summary, "O_i_ml_mean", min_goals=25, n=10
        ),
        "top10_5v5_players_by_on_ice_O_attack_ml": _top_5v5_players(
            player_ml_summary, "on_ice_O_attack_ml_mean", min_goals=25, n=10
        ),
        "top10_5v5_players_by_O_i_ml_share": _top_5v5_players(
            player_ml_summary, "O_i_ml_share_mean", min_goals=25, n=10
        ),
        "top10_5v5_teams_goals_for_by_O_attack_ml": _top_5v5_teams(
            team_ml_summary, "goals_for", "O_attack_ml_mean", ascending=False, n=10
        ),
        "rank_correlations_5v5_n25": rank_corrs,
        "runtimes_seconds": {
            "load_parquet_s": round(t_load, 4),
            "dataset_build_s": round(t_ds, 4),
            "oof_cv_fit_s": round(t_oof, 4),
            "goal_scoring_s": round(t_score, 4),
            "review_buildup_s": round(t_rev, 4),
            "aggregation_s": round(t_agg, 4),
            "total_s": round(total_s, 4),
        },
    }

    sanitized = _sanitize_json(summary_payload)
    (args.out_dir / "oof_summary.json").write_text(
        json.dumps(sanitized, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Completed 5-fold OOF scoring in {total_s:.2f}s. Saved outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise SystemExit(1)
