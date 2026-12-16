"""Prepare the audited 2024-25 NHL pilot cohort from pinned archive inputs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ice_control.nhl.pipeline import build_pilot  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--review-goals", type=int, default=30)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data/nhl/pilot-20242025")
    parser.add_argument("--no-review", action="store_true", help="Skip rendering graphics")
    args = parser.parse_args()
    build_pilot(ROOT, args.work_dir, args.review_goals, args.offline, not args.no_review)


if __name__ == "__main__":
    main()
