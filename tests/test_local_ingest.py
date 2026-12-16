"""Integration and edge-case tests for local nhl-tracking-pipeline season ingestion."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from ice_control.nhl.scale import ingest_local_season

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "ingest_local_season.py"
_SPEC = importlib.util.spec_from_file_location("ingest_local_season_cli", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_CLI_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CLI_MOD)
cli_main = _CLI_MOD.main


def _synthetic_pbp(
    *,
    season: str,
    game_id: int,
    home_id: int,
    away_id: int,
    scorer_id: int,
    goalie_id: int,
    goal_event_id: int,
) -> dict:
    return {
        "id": game_id,
        "season": int(season),
        "gameDate": "2026-10-10",
        "gameType": 2,
        "homeTeam": {"id": home_id, "abbrev": "HOM"},
        "awayTeam": {"id": away_id, "abbrev": "AWY"},
        "rosterSpots": [
            {
                "playerId": scorer_id,
                "teamId": home_id,
                "positionCode": "C",
                "sweaterNumber": 97,
                "firstName": {"default": "Test"},
                "lastName": {"default": "Scorer"},
            },
            {
                "playerId": goalie_id,
                "teamId": away_id,
                "positionCode": "G",
                "sweaterNumber": 30,
                "firstName": {"default": "Test"},
                "lastName": {"default": "Goalie"},
            },
        ],
        "plays": [
            {
                "eventId": goal_event_id - 2,
                "sortOrder": 10,
                "typeDescKey": "faceoff",
                "periodDescriptor": {"number": 1, "periodType": "REG"},
                "timeInPeriod": "00:10",
                "situationCode": "1551",
                "homeTeamDefendingSide": "left",
                "details": {"eventOwnerTeamId": home_id, "xCoord": 0, "yCoord": 0},
            },
            {
                "eventId": goal_event_id - 1,
                "sortOrder": 20,
                "typeDescKey": "shot-on-goal",
                "periodDescriptor": {"number": 1, "periodType": "REG"},
                "timeInPeriod": "01:00",
                "situationCode": "1551",
                "homeTeamDefendingSide": "left",
                "details": {
                    "eventOwnerTeamId": home_id,
                    "shootingPlayerId": scorer_id,
                    "goalieInNetId": goalie_id,
                    "shotType": "wrist",
                    "xCoord": 65,
                    "yCoord": 5,
                },
            },
            {
                "eventId": goal_event_id,
                "sortOrder": 30,
                "typeDescKey": "goal",
                "periodDescriptor": {"number": 1, "periodType": "REG"},
                "timeInPeriod": "01:40",
                "situationCode": "1551",
                "homeTeamDefendingSide": "left",
                "details": {
                    "eventOwnerTeamId": home_id,
                    "scoringPlayerId": scorer_id,
                    "goalieInNetId": goalie_id,
                    "shotType": "wrist",
                    "xCoord": 72,
                    "yCoord": 2,
                    "homeScore": 1,
                    "awayScore": 0,
                },
            },
        ],
    }


def _build_synthetic_source_root(source_root: Path, season: str = "20262027") -> list[int]:
    games = [2026020001, 2026020002]
    extra_unbuilt_game = 2026020003
    pbp_dir = source_root / "raw" / "pbp" / season
    pbp_dir.mkdir(parents=True, exist_ok=True)

    pbp1 = _synthetic_pbp(
        season=season,
        game_id=games[0],
        home_id=10,
        away_id=20,
        scorer_id=1001,
        goalie_id=2001,
        goal_event_id=103,
    )
    pbp2 = _synthetic_pbp(
        season=season,
        game_id=games[1],
        home_id=30,
        away_id=40,
        scorer_id=3001,
        goalie_id=4001,
        goal_event_id=203,
    )
    # Extra raw PBP file simulating an in-progress live scrape not yet committed to processed/.
    pbp_extra = _synthetic_pbp(
        season=season,
        game_id=extra_unbuilt_game,
        home_id=50,
        away_id=60,
        scorer_id=5001,
        goalie_id=6001,
        goal_event_id=303,
    )
    (pbp_dir / f"{games[0]}.json").write_text(json.dumps(pbp1))
    (pbp_dir / f"{games[1]}.json").write_text(json.dumps(pbp2))
    (pbp_dir / f"{extra_unbuilt_game}.json").write_text(json.dumps(pbp_extra))

    for sub in (
        "games",
        "shots",
        "shifts",
        "events",
        "faceoffs",
        "stints",
        "stint_players",
        "tracking",
    ):
        (source_root / "processed" / sub).mkdir(parents=True, exist_ok=True)
    (source_root / "audit").mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "season": season,
                "game_id": games[0],
                "game_date": "2026-10-10",
                "game_type": 2,
                "home_team_id": 10,
                "home_team_abbrev": "HOM",
                "away_team_id": 20,
                "away_team_abbrev": "AWY",
            },
            {
                "season": season,
                "game_id": games[1],
                "game_date": "2026-10-10",
                "game_type": 2,
                "home_team_id": 30,
                "home_team_abbrev": "HOM",
                "away_team_id": 40,
                "away_team_abbrev": "AWY",
            },
        ]
    ).to_parquet(source_root / f"processed/games/{season}.parquet", index=False)

    pd.DataFrame(
        {
            "playerId": [1001, 2001, 3001, 4001],
            "firstName": ["Test"] * 4,
            "lastName": ["Scorer", "Goalie", "Scorer", "Goalie"],
            "positionCode": ["C", "G", "C", "G"],
        }
    ).to_parquet(source_root / "processed/players.parquet", index=False)

    pd.DataFrame(
        [
            {
                "season": season,
                "game_id": games[0],
                "event_id": 102,
                "event_type": "shot-on-goal",
                "period": 1,
                "time_in_period": "01:00",
                "abs_game_seconds": 60,
                "situation_code": "1551",
                "home_team_id": 10,
                "away_team_id": 20,
                "home_team_defending_side": "left",
                "shooting_player_id": 1001.0,
                "scoring_player_id": None,
                "blocking_player_id": None,
                "event_owner_team_id": 10,
                "goalie_in_net_id": 2001.0,
                "shot_type": "wrist",
                "zone_code": "O",
                "x_coord": 65,
                "y_coord": 5,
            },
            {
                "season": season,
                "game_id": games[0],
                "event_id": 103,
                "event_type": "goal",
                "period": 1,
                "time_in_period": "01:40",
                "abs_game_seconds": 100,
                "situation_code": "1551",
                "home_team_id": 10,
                "away_team_id": 20,
                "home_team_defending_side": "left",
                "shooting_player_id": None,
                "scoring_player_id": 1001.0,
                "blocking_player_id": None,
                "event_owner_team_id": 10,
                "goalie_in_net_id": 2001.0,
                "shot_type": "wrist",
                "zone_code": "O",
                "x_coord": 72,
                "y_coord": 2,
            },
            {
                "season": season,
                "game_id": games[1],
                "event_id": 202,
                "event_type": "shot-on-goal",
                "period": 1,
                "time_in_period": "01:00",
                "abs_game_seconds": 60,
                "situation_code": "1551",
                "home_team_id": 30,
                "away_team_id": 40,
                "home_team_defending_side": "left",
                "shooting_player_id": 3001.0,
                "scoring_player_id": None,
                "blocking_player_id": None,
                "event_owner_team_id": 30,
                "goalie_in_net_id": 4001.0,
                "shot_type": "wrist",
                "zone_code": "O",
                "x_coord": 65,
                "y_coord": 5,
            },
            {
                "season": season,
                "game_id": games[1],
                "event_id": 203,
                "event_type": "goal",
                "period": 1,
                "time_in_period": "01:40",
                "abs_game_seconds": 100,
                "situation_code": "1551",
                "home_team_id": 30,
                "away_team_id": 40,
                "home_team_defending_side": "left",
                "shooting_player_id": None,
                "scoring_player_id": 3001.0,
                "blocking_player_id": None,
                "event_owner_team_id": 30,
                "goalie_in_net_id": 4001.0,
                "shot_type": "wrist",
                "zone_code": "O",
                "x_coord": 72,
                "y_coord": 2,
            },
        ]
    ).to_parquet(source_root / f"processed/shots/{season}.parquet", index=False)

    pd.DataFrame(
        [
            {
                "season": season,
                "game_id": gid,
                "player_id": pid,
                "team_id": tid,
                "period": 1,
                "start_time": "00:00",
                "end_time": "03:00",
                "start_abs_seconds": 0,
                "end_abs_seconds": 180,
                "duration_seconds": 180,
                "shift_number": 1,
                "source": "json",
            }
            for gid, pid, tid in [
                (games[0], 1001, 10),
                (games[0], 2001, 20),
                (games[1], 3001, 30),
                (games[1], 4001, 40),
            ]
        ]
    ).to_parquet(source_root / f"processed/shifts/{season}.parquet", index=False)

    # Minimal upstream placeholder tables copied by the bridge
    pd.DataFrame({"game_id": games, "event_id": [103, 203]}).to_parquet(
        source_root / f"processed/events/{season}.parquet", index=False
    )
    pd.DataFrame({"game_id": games, "event_id": [101, 201]}).to_parquet(
        source_root / f"processed/faceoffs/{season}.parquet", index=False
    )
    pd.DataFrame({"game_id": games, "stint_idx": [0, 0]}).to_parquet(
        source_root / f"processed/stints/{season}.parquet", index=False
    )
    pd.DataFrame({"game_id": games, "stint_idx": [0, 0], "player_id": [1001, 3001]}).to_parquet(
        source_root / f"processed/stint_players/{season}.parquet", index=False
    )

    tracking_rows = []
    for gid, home_id, away_id, scorer_id, goalie_id, eid in [
        (games[0], 10, 20, 1001, 2001, 103),
        (games[1], 30, 40, 3001, 4001, 203),
    ]:
        for frame_idx, ts, stg, sts, is_shot, is_goal in [
            (0, 1000, -5.2, -5.0, False, False),
            (1, 1001, -0.2, 0.0, True, False),
            (2, 1002, 0.0, 0.2, False, True),
        ]:
            # Puck
            tracking_rows.append(
                {
                    "season": season,
                    "game_id": gid,
                    "event_id": eid,
                    "period": 1,
                    "time_in_period": "01:40",
                    "abs_game_seconds": 100,
                    "situation_code": "1551",
                    "shot_type": "wrist",
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "scoring_team_id": home_id,
                    "conceding_team_id": away_id,
                    "pbp_scorer_id": scorer_id,
                    "net_x": 89.0,
                    "net_source": "pbp",
                    "flip": 1,
                    "goal_frame_idx": 2,
                    "shot_frame_idx": 1,
                    "frame_idx": frame_idx,
                    "time_stamp": ts,
                    "seconds_to_goal": stg,
                    "seconds_to_shot": sts,
                    "is_goal_frame": is_goal,
                    "is_shot_frame": is_shot,
                    "n_onice": 2,
                    "entity_id": 1,
                    "entity_type": "puck",
                    "player_id": None,
                    "team_id": None,
                    "team_abbrev": None,
                    "sweater_number": None,
                    "position_code": None,
                    "is_goalie": False,
                    "is_scorer": False,
                    "is_assist1": False,
                    "is_assist2": False,
                    "is_scoring_team": False,
                    "is_home": False,
                    "x": 72.0 if is_shot else 89.0,
                    "y": 2.0,
                    "x_att": 72.0 if is_shot else 89.0,
                    "y_att": 2.0,
                    "dist_to_net_ft": 17.0,
                    "angle_to_net_deg": 5.0,
                    "dist_to_puck_ft": 0.0,
                }
            )
            # Scorer & goalie
            for ent_id, pid, tid, pos, is_g, is_sc in [
                (2, scorer_id, home_id, "C", False, True),
                (3, goalie_id, away_id, "G", True, False),
            ]:
                tracking_rows.append(
                    {
                        "season": season,
                        "game_id": gid,
                        "event_id": eid,
                        "period": 1,
                        "time_in_period": "01:40",
                        "abs_game_seconds": 100,
                        "situation_code": "1551",
                        "shot_type": "wrist",
                        "home_team_id": home_id,
                        "away_team_id": away_id,
                        "scoring_team_id": home_id,
                        "conceding_team_id": away_id,
                        "pbp_scorer_id": scorer_id,
                        "net_x": 89.0,
                        "net_source": "pbp",
                        "flip": 1,
                        "goal_frame_idx": 2,
                        "shot_frame_idx": 1,
                        "frame_idx": frame_idx,
                        "time_stamp": ts,
                        "seconds_to_goal": stg,
                        "seconds_to_shot": sts,
                        "is_goal_frame": is_goal,
                        "is_shot_frame": is_shot,
                        "n_onice": 2,
                        "entity_id": ent_id,
                        "entity_type": "player",
                        "player_id": pid,
                        "team_id": tid,
                        "team_abbrev": "HOM" if tid == home_id else "AWY",
                        "sweater_number": 97 if is_sc else 30,
                        "position_code": pos,
                        "is_goalie": is_g,
                        "is_scorer": is_sc,
                        "is_assist1": False,
                        "is_assist2": False,
                        "is_scoring_team": tid == home_id,
                        "is_home": tid == home_id,
                        "x": 70.0 if is_sc else 88.0,
                        "y": 2.0 if is_sc else 0.0,
                        "x_att": 70.0 if is_sc else 88.0,
                        "y_att": 2.0 if is_sc else 0.0,
                        "dist_to_net_ft": 19.0 if is_sc else 1.0,
                        "angle_to_net_deg": 5.0,
                        "dist_to_puck_ft": 2.0 if is_sc else 16.0,
                    }
                )
    pd.DataFrame(tracking_rows).to_parquet(
        source_root / f"processed/tracking/{season}.parquet", index=False
    )

    pd.DataFrame(
        [
            {
                "season": season,
                "game_id": gid,
                "event_id": eid,
                "pbp_scorer_id": scorer_id,
                "scoring_team_id": home_id,
                "home_team_id": home_id,
                "away_team_id": away_id,
                "shot_type": "wrist",
                "situation_code": "1551",
                "period": 1,
                "time_in_period": "01:40",
                "sprite_exists": True,
                "parsed": True,
                "shot_confidence": "high",
                "shot_method": "local-min",
                "shotframe_index": 1,
                "goalframe_index": 2,
                "shot_n_contacts": 1,
                "shot_pbp_err_ft": 0.0,
                "note": "",
            }
            for gid, eid, scorer_id, home_id, away_id in [
                (games[0], 103, 1001, 10, 20),
                (games[1], 203, 3001, 30, 40),
            ]
        ]
    ).to_parquet(source_root / f"audit/completeness_{season}.parquet", index=False)

    return games


def test_ingest_local_season_cli_end_to_end(tmp_path: Path):
    season = "20262027"
    source_root = tmp_path / "nhl-tracking-pipeline"
    work_dir = tmp_path / f"season-{season}"
    games = _build_synthetic_source_root(source_root, season=season)

    cli_main(
        [
            "--source-root",
            str(source_root),
            "--season",
            season,
            "--work-dir",
            str(work_dir),
        ]
    )

    # Staged processed/ and audit/ tables exist
    for rel in (
        f"processed/games/{season}.parquet",
        f"processed/shots/{season}.parquet",
        f"processed/shifts/{season}.parquet",
        f"processed/events/{season}.parquet",
        f"processed/faceoffs/{season}.parquet",
        f"processed/stints/{season}.parquet",
        f"processed/stint_players/{season}.parquet",
        f"processed/tracking/{season}.parquet",
        "processed/players.parquet",
        f"audit/completeness_{season}.parquet",
        "cohort.json",
    ):
        assert (work_dir / rel).exists(), f"Missing staged file: {rel}"

    # All 11 analysis files matching season-20242025/analysis/ exist
    analysis_dir = work_dir / "analysis"
    expected_analysis = {
        "goal_audit.parquet",
        "manifest.json",
        "quality_by_situation.parquet",
        "quality_by_team.parquet",
        "release_context.parquet",
        "release_roster_audit.parquet",
        "rosters.parquet",
        "shot_attempts.parquet",
        "summary.json",
        "timeline.parquet",
        "tracking.parquet",
    }
    assert {p.name for p in analysis_dir.iterdir()} == expected_analysis

    cohort = json.loads((work_dir / "cohort.json").read_text())
    assert cohort["selected_game_ids"] == games
    assert cohort["selected_game_count"] == 2

    summary = json.loads((analysis_dir / "summary.json").read_text())
    assert summary["season"] == season
    assert summary["game_count"] == 2
    assert summary["goal_count"] == 2
    assert summary["one_row_per_goal_reconciles"] is True
    assert summary["quality_status_counts"] == {"ready": 2}

    tracking = pd.read_parquet(analysis_dir / "tracking.parquet")
    goal_audit = pd.read_parquet(analysis_dir / "goal_audit.parquet")
    shot_attempts = pd.read_parquet(analysis_dir / "shot_attempts.parquet")
    timeline = pd.read_parquet(analysis_dir / "timeline.parquet")
    rosters = pd.read_parquet(analysis_dir / "rosters.parquet")

    # Unbuilt extra raw PBP game (2026020003) must NOT leak into ingested tables
    assert sorted(timeline["game_id"].unique().tolist()) == games
    assert sorted(shot_attempts["game_id"].unique().tolist()) == games
    assert sorted(rosters["game_id"].unique().tolist()) == games

    # Normalized tracking columns and context values are populated
    for col in (
        "frame_period_seconds_est",
        "frame_abs_seconds_est",
        "clock_uncertainty_seconds",
        "post_release",
        "post_goal",
        "inside_rink_tolerance",
        "context_event_id",
        "context_home_score",
        "context_away_score",
        "context_situation_code",
    ):
        assert col in tracking.columns
    assert (goal_audit["quality_status"] == "ready").all()
    assert bool(goal_audit["eligible_release_analysis"].all())
    assert set(shot_attempts["model_target_compatibility"]) == {"source_population"}

    # Re-running against the same work_dir is idempotent
    second_summary = ingest_local_season(
        Path(__file__).resolve().parents[1],
        source_root,
        work_dir,
        season=season,
    )
    assert second_summary["goal_count"] == 2
    assert second_summary["quality_status_counts"] == {"ready": 2}


def test_ingest_local_season_missing_table_raises(tmp_path: Path):
    season = "20262027"
    source_root = tmp_path / "empty-source"
    source_root.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Missing required local pipeline table"):
        ingest_local_season(
            Path(__file__).resolve().parents[1],
            source_root,
            tmp_path / "work",
            season=season,
        )
