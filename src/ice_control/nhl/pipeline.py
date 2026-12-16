"""One-command archived NHL pilot build, context mapping, and quality report."""

import hashlib
import json
import platform
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ice_control.xg import StatsyukScorer
from ice_control.xg.features import REQUIRED_COLUMNS

from .archive import acquire, checked_bytes, extract_member, load_file_manifest
from .audit import audit_goals, normalize_tracking
from .events import elapsed_seconds, event_tables, goal_tags
from .review import create_review


def select_review_goals(goals, count=30, seed=2026):
    if count <= 0:
        raise ValueError("Review goal count must be positive")
    rows = goals.to_dict("records")
    rows.sort(
        key=lambda g: hashlib.sha256(f"{seed}|{g['game_id']}|{g['event_id']}".encode()).hexdigest()
    )
    selected = {}
    tags = [
        "empty_net",
        "overtime",
        "tip_or_deflection",
        "short_handed",
        "power_play",
        "backhand",
        "slap",
        "wrap-around",
        "rebound_proxy",
        "rush_proxy",
        "shift_html_fallback",
        "even_strength",
    ]
    for tag in tags:
        candidates = [
            r
            for r in rows
            if tag in r["selection_tags"] and (r["game_id"], r["event_id"]) not in selected
        ]
        for row in candidates[:2]:
            if len(selected) >= count:
                break
            selected[(row["game_id"], row["event_id"])] = row
    for row in rows:
        if len(selected) >= count:
            break
        selected.setdefault((row["game_id"], row["event_id"]), row)
    return list(selected.values())


def build_pilot(root, work, count=30, offline=False, make_review=True):
    started = time.monotonic()
    root, work = Path(root).resolve(), Path(work).resolve()
    source = json.loads((root / "config/nhl_source.json").read_text())
    upstream = acquire(root, source, offline)
    season = "20242025"
    archive_path = root / f"data/archives/nhl-tracking-raw-{season}.zip"
    file_manifest = load_file_manifest(root / f"data/archives/manifest-{season}.jsonl")
    inventories, extracted = [], []
    print(
        "Scanning verified season play-by-play for a deterministic stratified cohort.", flush=True
    )
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Archive has duplicate members")
        fallback_games = {
            int(Path(n).name.split("_")[0])
            for n in members
            if n.startswith(f"shifts_html/{season}/")
        }
        for number, name in enumerate(sorted(n for n in members if n.startswith(f"pbp/{season}/"))):
            pbp = json.loads(checked_bytes(archive, name, file_manifest))
            _, shots = event_tables(pbp)
            goals = shots.loc[shots.shot_made.eq(1)].copy()
            goals["selection_tags"] = goals.apply(
                lambda g: goal_tags(g)
                + (["shift_html_fallback"] if g.game_id in fallback_games else []),
                axis=1,
            )
            inventories.append(goals)
            if (number + 1) % 300 == 0:
                print(f"  Scanned {number + 1} games.", flush=True)
        all_goals = pd.concat(
            [frame for frame in inventories if not frame.empty], ignore_index=True
        )
        if all_goals.duplicated(["game_id", "event_id"]).any():
            raise ValueError("Duplicate season goal keys")
        selected = select_review_goals(all_goals, count=count)
        review_keys = {(r["game_id"], r["event_id"]) for r in selected}
        games = sorted({r["game_id"] for r in selected})
        work.mkdir(parents=True, exist_ok=True)
        cohort = {
            "season": season,
            "review_goal_count": count,
            "seed": 2026,
            "selection_method": "Two per tag, then deterministic hash fill; all goals of selected games retained",
            "selected_game_ids": games,
            "selected_review_goals": [
                {"game_id": r["game_id"], "event_id": r["event_id"], "tags": r["selection_tags"]}
                for r in selected
            ],
            "source_revision": source["revision"],
        }
        cohort_path = work / "cohort.json"
        if cohort_path.exists() and json.loads(cohort_path.read_text()) != cohort:
            raise ValueError("Existing pilot cohort differs; choose a new work directory")
        cohort_path.write_text(json.dumps(cohort, indent=2) + "\n")
        for name in sorted(members):
            parts = name.split("/")
            if len(parts) < 3 or parts[1] != season:
                continue
            if parts[0] == "sprites":
                game = int(parts[2])
            elif parts[0] in {"pbp", "shifts", "shifts_html"}:
                game = int(Path(parts[2]).stem.split("_")[0])
            else:
                continue
            if game in games:
                extracted.append(extract_member(archive, name, work / "raw", file_manifest))
    actual_games = sorted(int(p.stem) for p in (work / f"raw/pbp/{season}").glob("*.json"))
    if actual_games != games:
        raise ValueError("Raw folder contains games outside the selected pilot")
    print(
        f"Building all goals in {len(games)} pilot games; {len(review_keys)} selected for review.",
        flush=True,
    )
    lay = upstream.pc.Layout(work)
    positions = upstream.build_players(lay)
    upstream.build_season(lay, season, positions, tracking=True)

    timelines, attempts, rosters = [], [], []
    for path in sorted((work / f"raw/pbp/{season}").glob("*.json")):
        pbp = json.loads(path.read_bytes())
        events, shots = event_tables(pbp)
        timelines.append(events)
        attempts.append(shots)
        for player in pbp.get("rosterSpots", []):
            rosters.append(
                {
                    "game_id": pbp["id"],
                    "player_id": player["playerId"],
                    "team_id": player["teamId"],
                    "position_code": player.get("positionCode"),
                    "sweater_number": player.get("sweaterNumber"),
                    "player_name": f"{player.get('firstName', {}).get('default', '')} "
                    f"{player.get('lastName', {}).get('default', '')}",
                }
            )
    timeline, shots = (
        pd.concat(timelines, ignore_index=True),
        pd.concat(attempts, ignore_index=True),
    )
    roster = pd.DataFrame(rosters)
    if roster.duplicated(["game_id", "player_id"]).any():
        raise ValueError("Duplicate game roster IDs")
    if timeline.duplicated(["game_id", "event_id"]).any():
        raise ValueError("Duplicate timeline keys")
    tracking = pd.read_parquet(lay.tracking(season), dtype_backend="numpy_nullable")
    tracking = normalize_tracking(tracking, timeline)
    shifts = pd.read_parquet(lay.shifts_table(season))
    upstream_audit = pd.read_parquet(lay.completeness(season))
    goals = shots.loc[shots.shot_made.eq(1)].copy()
    goals["selection_tags"] = goals.apply(goal_tags, axis=1)
    audit, membership = audit_goals(goals, tracking, upstream_audit, shifts, roster, review_keys)
    all_goals = all_goals.merge(
        audit[["game_id", "event_id", "quality_status"]],
        on=["game_id", "event_id"],
        how="left",
        validate="one_to_one",
    )
    all_goals["quality_status"] = all_goals.quality_status.fillna("outside_pilot")
    all_goals["in_pilot_game"] = all_goals.game_id.isin(games)
    all_goals["selected_for_review"] = [
        (g, e) in review_keys for g, e in zip(all_goals.game_id, all_goals.event_id, strict=True)
    ]
    quality_by_team = audit.groupby(["season", "shooting_team_id"], dropna=False).agg(
        goal_count=("event_id", "size"), ready_count=("eligible_release_analysis", "sum")
    )
    quality_by_team["ready_fraction"] = quality_by_team.ready_count / quality_by_team.goal_count
    quality_by_team = quality_by_team.reset_index()
    quality_by_situation = audit.groupby(["season", "situation", "empty_net"], dropna=False).agg(
        goal_count=("event_id", "size"), ready_count=("eligible_release_analysis", "sum")
    )
    quality_by_situation["ready_fraction"] = (
        quality_by_situation.ready_count / quality_by_situation.goal_count
    )
    quality_by_situation = quality_by_situation.reset_index()
    release_meta = audit[["game_id", "event_id", "release_time_est", "release_to_goal_seconds"]]
    shots = shots.merge(release_meta, on=["game_id", "event_id"], how="left", validate="one_to_one")
    previous_seconds = shots.prev_event_time.map(elapsed_seconds)
    has_release = shots.release_time_est.notna()
    same_period = shots.period_number.eq(shots.prev_event_period) & previous_seconds.notna()
    shots["prior_context_release_status"] = np.select(
        [
            ~has_release,
            ~same_period,
            previous_seconds.gt(shots.release_time_est + 1),
            previous_seconds.ge(shots.release_time_est - 1),
        ],
        [
            "release_not_available",
            "other_period_or_missing",
            "clearly_after_estimated_release",
            "overlaps_release_uncertainty",
        ],
        default="before_estimated_release",
    )
    shots["model_input_time_anchor"] = "integer_pbp_shot_event_time"
    release_context = tracking.loc[
        tracking.is_shot_frame,
        [
            "game_id",
            "event_id",
            "frame_idx",
            "frame_period_seconds_est",
            "clock_uncertainty_seconds",
            "context_event_id",
            "context_home_score",
            "context_away_score",
            "context_situation_code",
        ],
    ].drop_duplicates()
    release_context = release_context.merge(
        timeline[
            ["game_id", "event_id", "event_type", "period_seconds", "x_coord", "y_coord"]
        ].rename(
            columns={
                "event_id": "context_event_id",
                "event_type": "context_event_type",
                "period_seconds": "context_period_seconds",
                "x_coord": "context_x",
                "y_coord": "context_y",
            }
        ),
        on=["game_id", "context_event_id"],
        how="left",
        validate="many_to_one",
    )
    shots["model_target_compatibility"] = shots.event_type.map(
        {
            "goal": "source_population",
            "shot-on-goal": "source_population",
            "blocked-shot": "source_population_coordinate_caution",
            "missed-shot": "absent_from_source_population",
        }
    )
    input_columns = [
        "game_id",
        "event_id",
        "event_type",
        "shot_made",
        "model_target_compatibility",
        "mapping_flags",
        "prior_context_release_status",
        "model_input_time_anchor",
    ] + list(REQUIRED_COLUMNS)
    inputs = shots[input_columns].copy()
    # Step 2 verifies mapping and inference plumbing, not calibration.
    scored = StatsyukScorer(root / "models/statsyuk").score(inputs)
    scored["interpretation"] = "mapping_smoke_test_not_validated_xg"
    output = work / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("timeline", timeline),
        ("shot_attempts", shots),
        ("rosters", roster),
        ("tracking", tracking),
        ("goal_audit", audit),
        ("release_roster_audit", membership),
        ("release_context", release_context),
        ("statsyuk_inputs", inputs),
        ("statsyuk_mapping_scores", scored),
        ("season_goal_inventory", all_goals),
        ("quality_by_team", quality_by_team),
        ("quality_by_situation", quality_by_situation),
    ]:
        frame.to_parquet(output / f"{name}.parquet", index=False)
    audit.to_csv(output / "goal_audit.csv", index=False)
    inputs.to_csv(output / "statsyuk_inputs.csv", index=False)
    selected_audit = audit.loc[audit.selected_for_review]
    flags = Counter(flag for value in audit.quality_flags for flag in value.split(";") if flag)
    snapshot = tracking.loc[tracking.is_shot_frame & tracking.entity_type.eq("puck")]
    same_keys = len(audit) == len(goals) == len(upstream_audit)
    summary = {
        "season": season,
        "source_revision": source["revision"],
        "archive_doi": source["doi"],
        "scope": "Stratified pilot games; not a league-wide representative sample",
        "season_games_scanned": len(inventories),
        "season_goal_count": len(all_goals),
        "pilot_game_count": len(games),
        "pilot_goal_count": len(goals),
        "selected_review_count": len(selected_audit),
        "tracking_rows": len(tracking),
        "shot_attempt_count": len(shots),
        "upstream_attempt_count_including_shootout": len(pd.read_parquet(lay.shots(season))),
        "excluded_shootout_attempts": int(
            (
                (timeline.event_type.isin({"goal", "shot-on-goal", "missed-shot", "blocked-shot"}))
                & timeline.period_type.eq("SO")
            ).sum()
        ),
        "shot_types": shots.event_type.value_counts().to_dict(),
        "quality_status_counts": audit.quality_status.value_counts().to_dict(),
        "quality_flag_counts": dict(flags),
        "shift_source_counts": shifts.source.value_counts().to_dict(),
        "scoring_status_counts": scored.xg_status.value_counts().to_dict(),
        "mapped_target_counts": shots.model_target_compatibility.value_counts().to_dict(),
        "reported_score_mismatch_events": int(timeline.score_details_mismatch.sum()),
        "goal_prior_context_release_status_counts": shots.loc[
            shots.shot_made.eq(1), "prior_context_release_status"
        ]
        .value_counts()
        .to_dict(),
        "one_row_per_goal_reconciles": same_keys,
        "median_puck_pbp_error_ft": float(audit.puck_pbp_error_ft.median()),
        "median_flipped_y_error_ft": float(audit.flipped_y_pbp_error_ft.median()),
        "puck_location_within_10ft_fraction": float(
            audit.puck_pbp_error_ft.le(10).sum() / audit.puck_pbp_error_ft.notna().sum()
        ),
        "release_puck_rows": len(snapshot),
        "manual_release_validation": "Review graphics generated; exact true release needs independent observation",
        "clock_policy": "PBP goal integer time + frame offset, +/-1 second uncertainty",
        "model_use": "Compatibility mapping smoke test; no Step 3 calibration claim",
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "python": platform.python_version(),
    }
    if not same_keys:
        raise ValueError("Pilot goal counts disagree")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance = {
        "source": source,
        "cohort": cohort,
        "verified_extracted_files": extracted,
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(output.glob("*.parquet"))
        },
    }
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if make_review:
        create_review(audit, tracking, output / "review")
    print(json.dumps(summary, indent=2), flush=True)
    return summary
