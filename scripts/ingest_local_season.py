"""Bridge a locally scraped nhl-tracking-pipeline season into ice-control's cohort layout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ice_control.nhl.scale import ingest_local_season  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT / "data/nhl-tracking-pipeline",
        help="Local nhl-tracking-pipeline root containing processed/, audit/, and raw/pbp/.",
    )
    parser.add_argument(
        "--season",
        default="20262027",
        help="NHL season code (default: 20262027).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Target cohort directory (default: data/nhl/season-{season}).",
    )
    parser.add_argument(
        "--score-statsyuk",
        action="store_true",
        help="Also run Step 3 Statsyuk mapping smoke scores (disabled by default).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write summary and telemetry JSON.",
    )
    args = parser.parse_args(argv)

    work_dir = args.work_dir if args.work_dir is not None else ROOT / f"data/nhl/season-{args.season}"
    summary = ingest_local_season(
        ROOT,
        args.source_root,
        work_dir,
        season=args.season,
        include_statsyuk_scores=args.score_statsyuk,
    )
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
