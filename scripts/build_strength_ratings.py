"""Build executive 0-100 5v5 relative strength tables and summary JSON (Wave 6 Task 1)."""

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

from ice_control.aggregation.strength import (  # noqa: E402
    build_player_strength_5v5,
    build_team_strength_5v5,
    compute_player_thresholds,
)


def _json_clean(value: Any) -> Any:
    """Recursively convert non-finite floats and numpy scalars for strict JSON output."""
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    if value is pd.NA:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _json_clean(value.item())
    if pd.isna(value):
        return None
    return value


def _team_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize compact team strength records for summary JSON."""
    records: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        records.append(
            {
                "team_id": int(r["team_id"]),
                "team_abbrev": str(r["team_abbrev"]),
                "overall_total_pct": round(float(r["overall_total_pct"]), 2),
                "overall_total_rank": int(r["overall_total_rank"]),
                "overall_skater_pct": round(float(r["overall_skater_pct"]), 2),
                "overall_skater_rank": int(r["overall_skater_rank"]),
                "offense_pct": round(float(r["offense_pct"]), 2),
                "defense_pct": round(float(r["defense_pct"]), 2),
                "goaltending_pct": round(float(r["goaltending_pct"]), 2),
                "finishing_pct": round(float(r["finishing_pct"]), 2),
                "gt_fin_pct": round(float(r["gt_fin_pct"]), 2),
                "gsax": round(float(r["gsax"]), 2),
                "gf_vs_xgf": round(float(r["gf_vs_xgf"]), 2),
                "gf_per_60": round(float(r["gf_per_60"]), 2),
                "ga_per_60": round(float(r["ga_per_60"]), 2),
                "style_badge": str(r["style_badge"]),
                "scouting_blurb": str(r["scouting_blurb"]),
            }
        )
    return records


def _player_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize compact player strength records for summary JSON."""
    records: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        records.append(
            {
                "player_id": int(r["player_id"]),
                "player_name": str(r["player_name"]),
                "position_code": str(r["position_code"]),
                "position_group": str(r["position_group"]),
                "team_id": int(r["team_id"]),
                "team_abbrev": str(r["team_abbrev"]),
                "toi_5v5_min": round(float(r["toi_5v5_min"]), 1),
                "n_goals_total": int(r["n_goals_total"]),
                "confidence_tier": str(r["confidence_tier"]),
                "overall_pct": round(float(r["overall_pct"]), 2),
                "position_rank": int(r["position_rank"]) if pd.notna(r["position_rank"]) else None,
                "finishing_pct": round(float(r["finishing_pct"]), 2)
                if pd.notna(r["finishing_pct"])
                else None,
                "play_driving_pct": round(float(r["play_driving_pct"]), 2)
                if pd.notna(r["play_driving_pct"])
                else None,
                "defense_pct": round(float(r["defense_pct"]), 2)
                if pd.notna(r["defense_pct"])
                else None,
                "role_badge": str(r["role_badge"]),
                "scouting_blurb": str(r["scouting_blurb"]),
            }
        )
    return records


def run_build_strength_ratings(
    *,
    aggregation_dir: Path,
    allplay_dir: Path,
    opportunity_dir: Path,
    weighting_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Load season 5v5 outputs, compute team/player ratings, and write artifacts."""
    t0 = time.perf_counter()

    team_summary = pd.read_parquet(aggregation_dir / "team_summary.parquet")
    player_summary = pd.read_parquet(aggregation_dir / "player_summary.parquet")
    team_allplay = pd.read_parquet(allplay_dir / "team_allplay_5v5.parquet")
    player_allplay = pd.read_parquet(allplay_dir / "player_allplay_5v5.parquet")
    team_ml = pd.read_parquet(opportunity_dir / "team_ml_summary.parquet")
    player_ml = pd.read_parquet(opportunity_dir / "player_ml_summary.parquet")
    team_weighted = pd.read_parquet(weighting_dir / "team_weighted_comparison.parquet")
    player_weighted = pd.read_parquet(weighting_dir / "player_weighted_comparison.parquet")

    team_df = build_team_strength_5v5(
        team_summary, team_allplay, team_ml, team_weighted
    )
    player_df = build_player_strength_5v5(
        player_summary,
        player_allplay,
        player_ml,
        player_weighted,
        team_allplay_5v5=team_allplay,
        allplay_dir=allplay_dir,
    )
    thresholds = player_df.attrs.get("thresholds") or compute_player_thresholds(team_allplay)

    out_dir.mkdir(parents=True, exist_ok=True)
    team_df.to_parquet(out_dir / "team_strength_5v5.parquet", index=False)
    team_df.to_csv(out_dir / "team_strength_5v5.csv", index=False)
    player_df.to_parquet(out_dir / "player_strength_5v5.parquet", index=False)
    player_df.to_csv(out_dir / "player_strength_5v5.csv", index=False)

    top_5_teams = team_df.sort_values("overall_total_pct", ascending=False).head(5)
    bottom_5_teams = team_df.sort_values("overall_total_pct", ascending=True).head(5)
    car_df = team_df[team_df["team_abbrev"] == "CAR"]
    car_record = _team_records(car_df)[0] if not car_df.empty else None

    qual = player_df[player_df["is_qualified"]].copy()
    top_5_forwards = (
        qual[qual["position_group"] == "F"]
        .sort_values("overall_pct", ascending=False)
        .head(5)
    )
    top_5_defensemen = (
        qual[qual["position_group"] == "D"]
        .sort_values("overall_pct", ascending=False)
        .head(5)
    )

    elapsed_sec = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "n_teams": int(len(team_df)),
        "n_skaters_total": int(len(player_df)),
        "n_skaters_qualified": int(player_df["is_qualified"].sum()),
        "n_forwards_qualified": int(
            ((player_df["position_group"] == "F") & player_df["is_qualified"]).sum()
        ),
        "n_defensemen_qualified": int(
            ((player_df["position_group"] == "D") & player_df["is_qualified"]).sum()
        ),
        "confidence_tier_counts": {
            str(k): int(v) for k, v in player_df["confidence_tier"].value_counts().items()
        },
        "thresholds": thresholds,
        "team_style_badge_counts": team_df["style_badge"].value_counts().to_dict(),
        "top_5_teams": _team_records(top_5_teams),
        "bottom_5_teams": _team_records(bottom_5_teams),
        "carolina_check": car_record,
        "top_5_qualified_forwards": _player_records(top_5_forwards),
        "top_5_qualified_defensemen": _player_records(top_5_defensemen),
        "runtime_seconds": round(elapsed_sec, 3),
    }

    with (out_dir / "strength_summary.json").open("w", encoding="utf-8") as f:
        json.dump(_json_clean(summary), f, indent=2)
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building 5v5 relative strength outputs."""
    parser = argparse.ArgumentParser(
        description="Build 0-100 NHL 5v5 relative strength ratings for teams and skaters."
    )
    parser.add_argument("--aggregation-dir", type=Path, default=Path("outputs/aggregation_season"))
    parser.add_argument("--allplay-dir", type=Path, default=Path("outputs/allplay_context"))
    parser.add_argument("--opportunity-dir", type=Path, default=Path("outputs/opportunity_oof_season"))
    parser.add_argument("--weighting-dir", type=Path, default=Path("outputs/collider_weighting"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/strength"))
    args = parser.parse_args(argv)

    summary = run_build_strength_ratings(
        aggregation_dir=args.aggregation_dir,
        allplay_dir=args.allplay_dir,
        opportunity_dir=args.opportunity_dir,
        weighting_dir=args.weighting_dir,
        out_dir=args.out_dir,
    )
    print(
        f"Built strength ratings: {summary['n_teams']} teams, "
        f"{summary['n_skaters_total']} skaters ({summary['n_skaters_qualified']} qualified) "
        f"in {summary['runtime_seconds']:.2f}s -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
