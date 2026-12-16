"""Prepare a checksum-verified NHL 2024-25 season (or strided subset) cohort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ice_control.nhl.scale import build_season_cohort  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "data/nhl/season-20242025",
        help="Target working directory for raw/processed/analysis outputs.",
    )
    parser.add_argument(
        "--season",
        default="20242025",
        help="NHL season code (default: 20242025).",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=0,
        help="Number of games via chronological uniform stride (0 = full season).",
    )
    parser.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use locally cached archive and vendor files only (default: True).",
    )
    parser.add_argument(
        "--score-statsyuk",
        action="store_true",
        help="Also run Step 3 Statsyuk mapping smoke scores (disabled by default).",
    )
    parser.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Delete work-dir/raw after verified processing and manifest recording.",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=None,
        help="Optional path to write summary and telemetry JSON.",
    )
    args = parser.parse_args()

    summary = build_season_cohort(
        ROOT,
        args.work_dir,
        season=args.season,
        max_games=args.max_games,
        offline=args.offline,
        include_statsyuk_scores=args.score_statsyuk,
        cleanup_raw=args.cleanup_raw,
    )
    if args.benchmark_json is not None:
        args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
