"""Release alignment, roster uncertainty, and independent geometry checks."""

import math

import numpy as np
import pandas as pd


def rink_mask(x, y, tolerance=1.0):
    x, y = np.abs(np.asarray(x)), np.abs(np.asarray(y))
    rectangle = (x <= 100 + tolerance) & (y <= 42.5 + tolerance)
    corner = (x > 72) & (y > 14.5)
    rounded = (x - 72) ** 2 + (y - 14.5) ** 2 <= (28 + tolerance) ** 2
    return rectangle & (~corner | rounded)


def shift_membership(shifts, period, time, tolerance=1.0):
    """Use a +/-1s clock interval; report possible and certain on-ice sets.

    Shifts are half-open [start,end). A player exactly on a boundary is uncertain,
    not confidently off ice. Only this period is considered.
    """
    eligible = shifts.loc[shifts.period.eq(period)]
    t = (period - 1) * 1200 + time
    possible = eligible.loc[
        (eligible.start_abs_seconds <= t + tolerance) & (eligible.end_abs_seconds > t - tolerance)
    ]
    certain = eligible.loc[
        (eligible.start_abs_seconds <= t - tolerance) & (eligible.end_abs_seconds > t + tolerance)
    ]
    return set(possible.player_id.astype(int)), set(certain.player_id.astype(int))


def normalize_tracking(tracking, timeline):
    """Add estimated game-clock coordinates and align earlier event context.

    Sprite timestamps are wall-clock ticks, not game clock. Estimate period time
    by anchoring the inferred goal frame to the integer PBP goal time. This is
    retrospective alignment, with one-second source clock uncertainty.
    """
    result = tracking.copy()
    result["frame_period_seconds_est"] = (
        result.abs_game_seconds - (result.period - 1) * 1200 + result.seconds_to_goal
    )
    result["frame_abs_seconds_est"] = result.abs_game_seconds + result.seconds_to_goal
    result["clock_uncertainty_seconds"] = 1.0
    result["post_release"] = result.seconds_to_shot.gt(0)
    result["post_goal"] = result.seconds_to_goal.gt(0)
    result["inside_rink_tolerance"] = rink_mask(result.x, result.y)
    # Context is based only on strictly earlier PBP timestamps. Same-second
    # events cannot reliably be ordered against sub-second frames.
    frames = result[
        ["game_id", "event_id", "frame_idx", "period", "frame_period_seconds_est"]
    ].drop_duplicates()
    contexts = []
    for (game, event), clip in frames.groupby(["game_id", "event_id"], sort=False):
        events = timeline.loc[timeline.game_id.eq(game)]
        for frame in clip.itertuples():
            prior = events.loc[
                events.period.eq(frame.period)
                & events.period_seconds.lt(frame.frame_period_seconds_est)
            ]
            last = prior.iloc[-1] if len(prior) else None
            contexts.append(
                {
                    "game_id": game,
                    "event_id": event,
                    "frame_idx": frame.frame_idx,
                    "context_event_id": None if last is None else last.event_id,
                    "context_home_score": 0 if last is None else last.home_score_post,
                    "context_away_score": 0 if last is None else last.away_score_post,
                    "context_situation_code": None if last is None else last.situation_code,
                }
            )
    return result.merge(
        pd.DataFrame(contexts),
        on=["game_id", "event_id", "frame_idx"],
        how="left",
        validate="many_to_one",
    )


def audit_goals(goal_inventory, tracking, upstream_audit, shifts, rosters, review_keys):
    records, roster_rows = [], []
    grouped = {key: group for key, group in tracking.groupby(["game_id", "event_id"])}
    audits = upstream_audit.set_index(["game_id", "event_id"], verify_integrity=True)
    roster_map = {(r.game_id, r.player_id): r for r in rosters.itertuples()}
    for goal in goal_inventory.itertuples(index=False):
        key = (goal.game_id, goal.event_id)
        record = goal._asdict()
        record["selected_for_review"] = key in review_keys
        issues = []
        clip = grouped.get(key)
        audit = audits.loc[key] if key in audits.index else None
        for column in [
            "sprite_exists",
            "parsed",
            "shot_confidence",
            "shot_method",
            "shotframe_index",
            "goalframe_index",
            "shot_n_contacts",
            "shot_pbp_err_ft",
            "note",
        ]:
            record[column] = None if audit is None else audit.get(column)
        if clip is None or clip.empty:
            issues.append("tracking_missing")
            record.update(
                quality_status="unavailable",
                eligible_release_analysis=False,
                quality_flags=";".join(issues),
            )
            records.append(record)
            continue
        release = clip.loc[clip.is_shot_frame]
        record["tracking_rows"] = len(clip)
        record["frame_count"] = clip.frame_idx.nunique()
        record["post_goal_rows"] = int(clip.post_goal.sum())
        record["post_release_rows"] = int(clip.post_release.sum())
        record["upstream_net_source"] = clip.net_source.iloc[0]
        if pd.isna(clip.net_source.iloc[0]) or clip.net_source.iloc[0] != "pbp":
            issues.append("attack_direction_fallback")
        frame_meta = clip[["frame_idx", "time_stamp"]].drop_duplicates().sort_values("frame_idx")
        gaps = frame_meta.time_stamp.diff() != 1
        record["timestamp_gap_count"] = int(gaps.iloc[1:].sum())
        if record["timestamp_gap_count"]:
            issues.append("nonuniform_frame_timestamps")
        duplicate_players = clip.loc[clip.entity_type.eq("player")].duplicated(
            ["frame_idx", "player_id"], keep=False
        )
        record["duplicate_player_frame_rows"] = int(duplicate_players.sum())
        if duplicate_players.any():
            issues.append("duplicate_player_frame")
        rotation_errors = pd.concat(
            [(clip.x_att - clip.x * clip.flip).abs(), (clip.y_att - clip.y * clip.flip).abs()]
        ).dropna()
        record["coordinate_rotation_max_error"] = (
            float(rotation_errors.max()) if len(rotation_errors) else None
        )
        if not len(rotation_errors):
            issues.append("attack_direction_missing")
        elif record["coordinate_rotation_max_error"] > 0.01:
            issues.append("coordinate_rotation_error")
        if release.empty:
            issues.append("release_missing")
            record.update(
                quality_status="unavailable",
                eligible_release_analysis=False,
                quality_flags=";".join(issues),
            )
            records.append(record)
            continue
        if record["shot_confidence"] != "high":
            issues.append("release_needs_review")
        puck = release.loc[release.entity_type.eq("puck")]
        players = release.loc[release.entity_type.eq("player")]
        scorer = players.loc[players.player_id.eq(goal.shooting_player_id)]
        record["release_puck_count"] = len(puck)
        record["release_player_count"] = players.player_id.nunique()
        record["release_home_skater_count"] = int(
            (players.team_id.eq(goal.home_team_id) & ~players.is_goalie).sum()
        )
        record["release_away_skater_count"] = int(
            (players.team_id.eq(goal.away_team_id) & ~players.is_goalie).sum()
        )
        record["release_goalie_count"] = int(players.is_goalie.sum())
        record["release_time_est"] = float(release.frame_period_seconds_est.iloc[0])
        record["release_to_goal_seconds"] = float(-release.seconds_to_goal.iloc[0])
        record["observed_buildup_seconds"] = float(-clip.seconds_to_shot.min())
        record["full_five_second_buildup"] = record["observed_buildup_seconds"] >= 5
        if record["release_time_est"] < 0:
            issues.append("release_before_period")
        if len(puck) != 1:
            issues.append("release_puck_missing_or_duplicate")
        if len(scorer) != 1:
            issues.append("release_scorer_missing_or_duplicate")
        if len(puck) == 1 and goal.x_coord is not None and not pd.isna(goal.x_coord):
            record["puck_pbp_error_ft"] = math.hypot(
                puck.x.iloc[0] - goal.x_coord, puck.y.iloc[0] - goal.y_coord
            )
            record["flipped_y_pbp_error_ft"] = math.hypot(
                puck.x.iloc[0] - goal.x_coord, -puck.y.iloc[0] - goal.y_coord
            )
            if record["puck_pbp_error_ft"] > 10:
                issues.append("release_location_disagrees")
        if len(scorer) == 1 and goal.x_coord is not None and not pd.isna(goal.x_coord):
            record["scorer_pbp_error_ft"] = math.hypot(
                scorer.x.iloc[0] - goal.x_coord, scorer.y.iloc[0] - goal.y_coord
            )
        outside = int((~release.inside_rink_tolerance).sum())
        record["release_outside_rink_count"] = outside
        if outside:
            issues.append("release_coordinates_outside_rink")
        game_shifts = shifts.loc[shifts.game_id.eq(goal.game_id)]
        if game_shifts.empty:
            possible, certain = set(), set()
            issues.append("shifts_missing")
        else:
            possible, certain = shift_membership(
                game_shifts, goal.period, record["release_time_est"]
            )
        tracked = set(players.player_id.dropna().astype(int))
        record["tracked_not_possible_shift"] = len(tracked - possible)
        record["certain_shift_not_tracked"] = len(certain - tracked)
        record["shift_boundary_uncertain_count"] = len((possible - certain) & tracked)
        record["shift_sources"] = ";".join(sorted(game_shifts.source.unique()))
        if tracked - possible:
            issues.append("tracked_player_outside_shift")
        if certain - tracked:
            issues.append("on_shift_player_missing")
        roster_mismatches = 0
        for player in players.itertuples():
            pid = int(player.player_id)
            roster = roster_map.get((goal.game_id, pid))
            match = roster is not None and roster.team_id == player.team_id
            roster_mismatches += int(not match)
            roster_rows.append(
                {
                    "game_id": goal.game_id,
                    "event_id": goal.event_id,
                    "frame_idx": player.frame_idx,
                    "player_id": pid,
                    "team_id": player.team_id,
                    "roster_team_match": match,
                    "shift_membership": "certain"
                    if pid in certain
                    else "boundary_uncertain"
                    if pid in possible
                    else "outside",
                    "release_time_est": record["release_time_est"],
                }
            )
        record["roster_team_mismatch_count"] = roster_mismatches
        if roster_mismatches:
            issues.append("roster_team_mismatch")
        record["eligible_release_analysis"] = not issues
        record["quality_status"] = "review" if issues else "ready"
        record["quality_flags"] = ";".join(issues)
        records.append(record)
    result = pd.DataFrame(records)
    if result.duplicated(["game_id", "event_id"]).any() or len(result) != len(goal_inventory):
        raise ValueError("Goal audit failed one-row-per-goal reconciliation")
    return result, pd.DataFrame(roster_rows)
