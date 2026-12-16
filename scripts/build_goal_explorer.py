"""CLI to build the self-contained interactive HTML5/Canvas Goal Explorer (Step 10a)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.explorer import build_goal_explorer  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the interactive Goal Explorer."""
    parser = argparse.ArgumentParser(
        description="Build self-contained interactive HTML5/Canvas/JS Goal Explorer."
    )
    parser.add_argument(
        "--pilot-dir",
        default="data/nhl/pilot-20242025",
        help="Cohort directory containing analysis/goal_audit.parquet & tracking.parquet",
    )
    parser.add_argument(
        "--aggregation-dir",
        default="outputs/aggregation_season",
        help="Aggregation outputs directory (team_summary, player_summary, stratum_coverage)",
    )
    parser.add_argument(
        "--attribution-dir",
        default="outputs/attribution",
        help="Attribution directory containing review_*_cf.parquet diagnostics",
    )
    parser.add_argument(
        "--allplay-dir",
        default="outputs/allplay_context",
        help="Optional all-play 5v5 PBP/shifts context directory",
    )
    parser.add_argument(
        "--oof-ml-dir",
        default="outputs/opportunity_oof_season",
        help="Optional full-season OOF ML opportunity directory",
    )
    parser.add_argument(
        "--weighting-dir",
        default="outputs/collider_weighting",
        help="Optional collider weighting comparison directory",
    )
    parser.add_argument(
        "--model-eval-json",
        default="outputs/opportunity_model_season/model_evaluation.json",
        help="Optional Step 7b model_evaluation.json path",
    )
    parser.add_argument(
        "--strength-dir",
        default="outputs/strength",
        help="Optional 5v5 executive strength directory (team_strength_5v5, player_strength_5v5, strength_summary)",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/explorer",
        help="Output directory for index.html and explorer_manifest.json",
    )
    parser.add_argument(
        "--max-goals",
        type=int,
        default=25,
        help="Maximum number of eligible review goals to embed",
    )
    parser.add_argument(
        "--season-label",
        default="2024-25",
        help="Label/id for the primary season (default: 2024-25)",
    )
    parser.add_argument(
        "--season-specs-json",
        default=None,
        help="Optional JSON file listing additional season input directories",
    )
    parser.add_argument(
        "--pending-season",
        action="append",
        default=None,
        help="Repeatable pending/syncing season id (e.g. --pending-season 2026-27)",
    )
    parser.add_argument(
        "--default-season",
        default=None,
        help="Optional season id to select as default on load (overrides --season-label)",
    )
    return parser.parse_args(argv)


def _opt_path(val: str | None) -> str | None:
    return val if val and str(val).strip() else None


def _load_season_specs(
    specs_json: str | None,
) -> tuple[dict[str, dict[str, Any]] | None, list[dict[str, str] | str], str | None]:
    """Load optional extra/pending season definitions and default_season from a JSON file."""
    if not specs_json:
        return None, [], None
    raw = json.loads(Path(specs_json).read_text(encoding="utf-8"))
    extra: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, str] | str] = []
    default_season: str | None = None
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict) or not entry.get("id"):
                continue
            sid = str(entry["id"])
            if entry.get("status") == "pending":
                pending.append(entry)
            else:
                extra[sid] = entry
    elif isinstance(raw, dict):
        if raw.get("default_season"):
            default_season = str(raw["default_season"]).strip() or None
        if "extra_seasons" in raw or "pending_seasons" in raw:
            if isinstance(raw.get("extra_seasons"), dict):
                extra.update(raw["extra_seasons"])
            if isinstance(raw.get("pending_seasons"), list):
                pending.extend(raw["pending_seasons"])
        else:
            for sid, spec in raw.items():
                if isinstance(spec, dict):
                    extra[str(sid)] = spec
    return (extra or None), pending, default_season


def main(argv: list[str] | None = None) -> int:
    """Run the Goal Explorer builder and print manifest summary."""
    args = parse_args(argv)
    extra_seasons, json_pending, json_default = _load_season_specs(_opt_path(args.season_specs_json))
    default_season = _opt_path(args.default_season) or json_default

    pending_seasons: list[dict[str, str] | str] = list(json_pending)
    if args.pending_season is not None:
        pending_seasons.extend(str(s).strip() for s in args.pending_season if str(s).strip())
    elif args.season_specs_json is None and not (ROOT / "outputs" / "strength_20262027").exists():
        pending_seasons.append("2026-27")

    manifest = build_goal_explorer(
        pilot_dir=args.pilot_dir,
        aggregation_dir=_opt_path(args.aggregation_dir),
        attribution_dir=_opt_path(args.attribution_dir),
        allplay_dir=_opt_path(args.allplay_dir),
        oof_ml_dir=_opt_path(args.oof_ml_dir),
        weighting_dir=_opt_path(args.weighting_dir),
        model_eval_json=_opt_path(args.model_eval_json),
        strength_dir=_opt_path(args.strength_dir),
        out_dir=args.out_dir,
        max_goals=args.max_goals,
        season_label=args.season_label,
        extra_seasons=extra_seasons,
        pending_seasons=pending_seasons or None,
        default_season=default_season,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
