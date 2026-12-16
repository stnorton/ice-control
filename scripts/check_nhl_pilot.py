"""Verify an existing real NHL pilot's integrity and mapping invariants offline."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ice_control.nhl.archive import digest  # noqa: E402


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data/nhl/pilot-20242025")
    args = parser.parse_args()
    work = args.work_dir
    output = work / "analysis"
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    for file in manifest["verified_extracted_files"]:
        if digest(work / "raw" / file["path"]) != file["sha256"]:
            raise ValueError(f"Raw checksum mismatch: {file['path']}")
    for name, checksum in manifest["outputs"].items():
        if digest(output / name) != checksum:
            raise ValueError(f"Output checksum mismatch: {name}")
    audit = pd.read_parquet(output / "goal_audit.parquet")
    shots = pd.read_parquet(output / "shot_attempts.parquet")
    inputs = pd.read_parquet(output / "statsyuk_inputs.parquet")
    tracking = pd.read_parquet(output / "tracking.parquet")
    timeline = pd.read_parquet(output / "timeline.parquet")
    inventory = pd.read_parquet(output / "season_goal_inventory.parquet")
    require(not audit.duplicated(["game_id", "event_id"]).any(), "Duplicate goal audit key")
    require(
        len(audit) == summary["pilot_goal_count"] == int(shots.shot_made.sum()),
        "Goal counts disagree",
    )
    require(len(inputs) == len(shots) == summary["shot_attempt_count"], "Shot mapping count drift")
    np.testing.assert_array_equal(inputs.homeScore, shots.home_score_pre)
    np.testing.assert_array_equal(inputs.awayScore, shots.away_score_pre)
    require(not timeline.score_details_mismatch.any(), "Pre-goal reconstruction mismatch")
    require(len(inventory) == summary["season_goal_count"], "Season inventory count drift")
    require(int(inventory.in_pilot_game.sum()) == len(audit), "Pilot inventory count drift")
    require(len(tracking) == summary["tracking_rows"], "Tracking row count drift")
    require(
        len(shots) + summary["excluded_shootout_attempts"]
        == summary["upstream_attempt_count_including_shootout"],
        "Attempt exclusion count drift",
    )
    checked = tracking.loc[tracking.flip.notna()]
    np.testing.assert_allclose(checked.x_att, checked.x * checked.flip, atol=0.005, rtol=0)
    np.testing.assert_allclose(checked.y_att, checked.y * checked.flip, atol=0.005, rtol=0)
    selected = manifest["cohort"]["selected_review_goals"]
    require(len(selected) == int(audit.selected_for_review.sum()), "Review cohort count drift")
    require(
        all(
            (output / "review" / f"goal_{r['game_id']}_{r['event_id']}.png").exists()
            for r in selected
        ),
        "Missing review image",
    )
    print(
        f"Verified raw and output hashes, {len(audit)} goals, {len(shots)} attempts, "
        f"{len(tracking)} tracking rows, pre-shot scores, rotation, and {len(selected)} review images."
    )


if __name__ == "__main__":
    main()
