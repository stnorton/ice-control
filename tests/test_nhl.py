"""Consequential NHL mapping, temporal alignment, and immutable-source checks."""

import hashlib
import io
import zipfile

import pandas as pd
import pytest

from ice_control.nhl.archive import extract_member
from ice_control.nhl.audit import audit_goals, normalize_tracking, rink_mask, shift_membership
from ice_control.nhl.events import decode_situation, elapsed_seconds, event_tables
from ice_control.nhl.pipeline import select_review_goals


def play(event_id, kind, clock, order, **details):
    return {
        "eventId": event_id,
        "typeDescKey": kind,
        "timeInPeriod": clock,
        "sortOrder": order,
        "periodDescriptor": {"number": 1, "periodType": "REG"},
        "homeTeamDefendingSide": "left",
        "situationCode": "1551",
        "details": details,
    }


def game(plays):
    return {
        "id": 2024020001,
        "season": 20242025,
        "gameType": 2,
        "homeTeam": {"id": 1},
        "awayTeam": {"id": 2},
        "plays": plays,
        "rosterSpots": [
            {"playerId": 100, "teamId": 1, "positionCode": "C"},
            {"playerId": 200, "teamId": 2, "positionCode": "D"},
        ],
    }


def test_pre_goal_scores_and_previous_event_use_time_not_event_id():
    pbp = game(
        [
            play(999999, "faceoff", "01:00", 1, xCoord=0, yCoord=0),
            play(
                2,
                "goal",
                "01:01",
                2,
                scoringPlayerId=100,
                eventOwnerTeamId=1,
                xCoord=70,
                yCoord=0,
                shotType="wrist",
                homeScore=1,
                awayScore=0,
            ),
            play(
                3,
                "shot-on-goal",
                "01:05",
                3,
                shootingPlayerId=200,
                eventOwnerTeamId=2,
                xCoord=-70,
                yCoord=4,
                shotType="slap",
            ),
        ]
    )
    # Shuffle source list to ensure ordering is explicit.
    pbp["plays"] = pbp["plays"][::-1]
    timeline, shots = event_tables(pbp)
    assert timeline.event_id.tolist() == [999999, 2, 3]
    assert shots.homeScore.tolist() == [0, 1]
    assert shots.awayScore.tolist() == [0, 0]
    assert shots.previous_event_id.tolist() == [999999, 2]
    assert not timeline.score_details_mismatch.any()
    assert shots.iloc[0].is_forward == 1
    assert shots.iloc[1].is_forward == 0


def test_blocked_shot_team_comes_from_shooter_roster():
    _, shots = event_tables(
        game([play(10, "blocked-shot", "01:02", 1, shootingPlayerId=200, eventOwnerTeamId=1)])
    )
    assert shots.shooting_team_id.iloc[0] == 2
    assert shots.event_owner_team_id.iloc[0] == 1
    assert shots.mapping_flags.iloc[0] == ""


def test_missing_blocked_shooter_does_not_invent_shooting_team():
    _, shots = event_tables(
        game([play(10, "blocked-shot", "01:02", 1, shootingPlayerId=300, eventOwnerTeamId=1)])
    )
    assert pd.isna(shots.shooting_team_id.iloc[0])
    assert "shooter_missing_from_roster" in shots.mapping_flags.iloc[0]


def test_shootout_goals_do_not_change_scores_or_shot_population():
    shootout = play(10, "goal", "00:00", 1, scoringPlayerId=100, eventOwnerTeamId=1)
    shootout["periodDescriptor"] = {"number": 5, "periodType": "SO"}
    timeline, shots = event_tables(game([shootout]))
    assert shots.empty
    assert timeline.home_score_post.iloc[0] == 0


def test_same_second_prior_event_is_preserved_without_fabricated_delay():
    _, shots = event_tables(
        game(
            [
                play(1, "faceoff", "01:00", 1),
                play(2, "shot-on-goal", "01:00", 2, shootingPlayerId=100),
            ]
        )
    )
    assert shots.prev_event_time.iloc[0] == shots.time_in_period.iloc[0]


def test_strict_clock_parse():
    assert elapsed_seconds("20:00") == 1200
    assert elapsed_seconds("01:60") is None
    assert elapsed_seconds("-1:30") is None
    assert elapsed_seconds(None) is None


def test_situation_orientation_and_empty_net():
    assert decode_situation("1451", 1, 1) == {"situation": "power_play", "empty_net": False}
    assert decode_situation("1451", 2, 1) == {"situation": "short_handed", "empty_net": False}
    assert decode_situation("0651", 1, 1)["empty_net"] is True
    assert decode_situation(None, 1, 1)["situation"] == "unknown"


def test_shift_boundaries_and_period_isolation():
    shifts = pd.DataFrame(
        {
            "period": [1, 1, 2],
            "player_id": [10, 20, 30],
            "start_abs_seconds": [100, 149, 100],
            "end_abs_seconds": [150, 200, 200],
        }
    )
    possible, certain = shift_membership(shifts, 1, 149.5, tolerance=1)
    assert possible == {10, 20}
    assert certain == set()
    possible, certain = shift_membership(shifts, 1, 160, tolerance=1)
    assert possible == certain == {20}


def test_frame_context_uses_only_strictly_prior_events_and_post_goal_score():
    timeline = pd.DataFrame(
        {
            "game_id": [1, 1],
            "period": [1, 1],
            "period_seconds": [9, 10],
            "event_id": [99, 100],
            "home_score_post": [1, 2],
            "away_score_post": [0, 0],
            "situation_code": ["1551", "1451"],
        }
    )
    tracking = pd.DataFrame(
        {
            "game_id": [1],
            "event_id": [100],
            "frame_idx": [0],
            "period": [1],
            "abs_game_seconds": [10],
            "seconds_to_goal": [-0.5],
            "seconds_to_shot": [0],
            "x": [0],
            "y": [0],
        }
    )
    result = normalize_tracking(tracking, timeline)
    assert result.context_event_id.iloc[0] == 99
    assert result.context_home_score.iloc[0] == 1
    assert result.frame_period_seconds_est.iloc[0] == 9.5
    assert result.clock_uncertainty_seconds.iloc[0] == 1


def test_rounded_rink_mask():
    assert rink_mask([0, 100, 100], [0, 0, 42.5], tolerance=0).tolist() == [True, True, False]


def test_cohort_is_deterministic_and_preserves_rare_categories():
    rows = [{"game_id": i, "event_id": 1, "selection_tags": ["even_strength"]} for i in range(40)]
    rows[37]["selection_tags"] = ["empty_net"]
    frame = pd.DataFrame(rows)
    a = select_review_goals(frame)
    b = select_review_goals(frame.iloc[::-1])
    assert a == b
    assert len(a) == 30
    assert any(r["game_id"] == 37 for r in a)
    assert len({(r["game_id"], r["event_id"]) for r in a}) == 30


def zipped(member, data):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as output:
        output.writestr(member, data)
    buffer.seek(0)
    return zipfile.ZipFile(buffer)


def test_raw_extraction_is_verified_and_immutable(tmp_path):
    member, data = "pbp/20242025/1.json", b'{"id":1}'
    manifest = {member: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
    with zipped(member, data) as archive:
        extract_member(archive, member, tmp_path, manifest)
        extract_member(archive, member, tmp_path, manifest)
        (tmp_path / member).write_bytes(b"changed")
        with pytest.raises(ValueError, match="Immutable"):
            extract_member(archive, member, tmp_path, manifest)


def test_unsafe_archive_path_is_rejected(tmp_path):
    member = "../escape.json"
    with zipped(member, b"x") as archive:
        with pytest.raises(ValueError, match="Unsafe"):
            extract_member(archive, member, tmp_path, {})


def test_publisher_manifest_mismatch_is_rejected(tmp_path):
    member = "pbp/20242025/1.json"
    with zipped(member, b"wrong") as archive:
        with pytest.raises(ValueError, match="checksum"):
            extract_member(archive, member, tmp_path, {member: {"bytes": 5, "sha256": "0" * 64}})


def test_missing_release_and_nullable_direction_keep_goal_in_audit():
    inventory = pd.DataFrame({"game_id": [1], "event_id": [10]})
    tracking = pd.DataFrame(
        {
            "game_id": [1],
            "event_id": [10],
            "frame_idx": [0],
            "time_stamp": [10],
            "is_shot_frame": [False],
            "entity_type": ["player"],
            "player_id": [100],
            "x": [0.0],
            "y": [0.0],
            "x_att": [pd.NA],
            "y_att": [pd.NA],
            "flip": [pd.NA],
            "net_source": [pd.NA],
            "post_goal": [False],
            "post_release": [False],
        }
    )
    upstream = pd.DataFrame({"game_id": [1], "event_id": [10]})
    result, roster = audit_goals(
        inventory, tracking, upstream, pd.DataFrame(), pd.DataFrame(), {(1, 10)}
    )
    assert len(result) == 1
    assert result.quality_status.iloc[0] == "unavailable"
    assert "release_missing" in result.quality_flags.iloc[0]
    assert roster.empty
