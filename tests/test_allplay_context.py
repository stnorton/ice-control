"""Tests for all-play PBP scoring and exact 5v5 shift-context integration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ice_control.aggregation.allplay import (
    CONTEXT_POPULATION_LABEL,
    build_player_allplay_5v5,
    build_team_allplay_5v5,
    compute_5v5_stints_and_toi,
    summarize_xg_calibration,
)


def _build_roster_rows(
    game_id: int,
    team_id: int,
    skater_ids: list[int],
    goalie_id: int,
    *,
    prefix: str,
) -> list[dict]:
    rows = [
        {
            "game_id": game_id,
            "player_id": pid,
            "team_id": team_id,
            "position_code": "C",
            "sweater_number": idx + 1,
            "player_name": f"{prefix}_S{idx + 1}",
        }
        for idx, pid in enumerate(skater_ids)
    ]
    rows.append(
        {
            "game_id": game_id,
            "player_id": goalie_id,
            "team_id": team_id,
            "position_code": "G",
            "sweater_number": 30,
            "player_name": f"{prefix}_G",
        }
    )
    return rows


def test_synthetic_shift_sweep_stints_toi_and_shot_mapping() -> None:
    """Verify exact 5v5 stint boundaries, exclusion of 5v4/6v5, TOI, and shot attribution."""
    game_id = 9001
    home_team = 10
    away_team = 20

    h_skaters = [101, 102, 103, 104, 105, 106]
    h_goalie = 199
    a_skaters = [201, 202, 203, 204, 205]
    a_goalie = 299

    rosters = pd.DataFrame(
        _build_roster_rows(game_id, home_team, h_skaters, h_goalie, prefix="H")
        + _build_roster_rows(game_id, away_team, a_skaters, a_goalie, prefix="A")
    )

    # Timeline in period 1 [0, 360]:
    # [0, 120):   5v5 with goalies (H: 101..105 + 199, A: 201..205 + 299) -> 120s
    # [120, 180): 5v4 PP (away skater 205 off) -> excluded
    # [180, 240): 6v5 empty net (home goalie 199 off, home skater 106 on; away 205 back) -> excluded
    # [240, 360): 5v5 with goalies (H: 101..104,106 + 199, A: 201..205 + 299) -> 120s
    # Total 5v5 TOI = 240s = 4.0 min per team.
    shift_rows = [
        # Home goalies & skaters
        (h_goalie, home_team, 0, 180),
        (h_goalie, home_team, 240, 360),
        (101, home_team, 0, 360),
        (102, home_team, 0, 360),
        (103, home_team, 0, 360),
        (104, home_team, 0, 360),
        (105, home_team, 0, 180),
        (106, home_team, 180, 360),
        # Away goalie & skaters
        (a_goalie, away_team, 0, 360),
        (201, away_team, 0, 360),
        (202, away_team, 0, 360),
        (203, away_team, 0, 360),
        (204, away_team, 0, 360),
        (205, away_team, 0, 120),
        (205, away_team, 180, 360),
        # Zero-duration shift that must be ignored
        (105, home_team, 240, 240),
    ]
    shifts = pd.DataFrame(
        [
            {
                "game_id": game_id,
                "player_id": pid,
                "team_id": tid,
                "period": 1,
                "start_abs_seconds": s,
                "end_abs_seconds": e,
            }
            for pid, tid, s, e in shift_rows
        ]
    )

    shots = pd.DataFrame(
        [
            # 5v5 shot inside [0, 120) -> 105 on ice, 106 NOT on ice
            {
                "season": "20242025",
                "game_id": game_id,
                "event_id": 1,
                "period": 1,
                "period_type": "REG",
                "abs_game_seconds": 60,
                "home_team_id": home_team,
                "away_team_id": away_team,
                "shooting_team_id": home_team,
                "event_type": "shot-on-goal",
                "shot_made": 0,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "xg": 0.08,
                "xg_status": "ok",
            },
            # 5v4 PP shot at t=150 -> NOT in 5v5_goalies stratum
            {
                "season": "20242025",
                "game_id": game_id,
                "event_id": 2,
                "period": 1,
                "period_type": "REG",
                "abs_game_seconds": 150,
                "home_team_id": home_team,
                "away_team_id": away_team,
                "shooting_team_id": home_team,
                "event_type": "goal",
                "shot_made": 1,
                "situation": "power_play",
                "situation_code": "1541",
                "empty_net": False,
                "xg": 0.25,
                "xg_status": "ok",
            },
            # 5v5 shot right at boundary t=360 (end of stint [240, 360)) -> fallback t-0.5 finds [240, 360)
            {
                "season": "20242025",
                "game_id": game_id,
                "event_id": 3,
                "period": 1,
                "period_type": "REG",
                "abs_game_seconds": 360,
                "home_team_id": home_team,
                "away_team_id": away_team,
                "shooting_team_id": away_team,
                "event_type": "goal",
                "shot_made": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "xg": 0.12,
                "xg_status": "ok",
            },
        ]
    )

    sweep = compute_5v5_stints_and_toi(shots, shifts, rosters)
    assert sweep.qa["n_5v5_stints"] == 2
    assert sweep.qa["total_5v5_stint_seconds"] == pytest.approx(240.0)
    assert sweep.qa["n_5v5_reg_shots"] == 2
    assert sweep.qa["n_5v5_shots_matched"] == 2
    assert sweep.qa["shot_shift_match_rate"] == pytest.approx(1.0)

    # Team TOI: 240s each
    t_toi = sweep.team_game_toi.set_index("team_id")["toi_5v5_seconds"].to_dict()
    assert t_toi[home_team] == pytest.approx(240.0)
    assert t_toi[away_team] == pytest.approx(240.0)

    # Player TOI: 105 and 106 each have 120s; 101..104, 199, and 205 (on ice in both 5v5 stints) have 240s
    p_toi = sweep.player_game_toi.set_index("player_id")["toi_5v5_seconds"].to_dict()
    assert p_toi[101] == pytest.approx(240.0)
    assert p_toi[105] == pytest.approx(120.0)
    assert p_toi[106] == pytest.approx(120.0)
    assert p_toi[h_goalie] == pytest.approx(240.0)
    assert p_toi[205] == pytest.approx(240.0)

    # Shot 1 on-ice: 105 is on ice, 106 is NOT
    s1_pids = set(sweep.shot_on_ice.loc[sweep.shot_on_ice["event_id"] == 1, "player_id"])
    assert s1_pids == {101, 102, 103, 104, 105, h_goalie, 201, 202, 203, 204, 205, a_goalie}

    # Shot 3 boundary fallback at t=360: 106 IS on ice, 105 is NOT
    s3_pids = set(sweep.shot_on_ice.loc[sweep.shot_on_ice["event_id"] == 3, "player_id"])
    assert s3_pids == {101, 102, 103, 104, 106, h_goalie, 201, 202, 203, 204, 205, a_goalie}

    team_df = build_team_allplay_5v5(shots, sweep.team_game_toi)
    home_gf = team_df.loc[
        (team_df["team_id"] == home_team) & (team_df["role"] == "goals_for")
    ].iloc[0]
    assert home_gf["toi_5v5_min"] == pytest.approx(4.0)
    assert home_gf["allplay_goals_5v5"] == 0
    assert home_gf["allplay_shots_source_pop_5v5"] == 1


def test_traded_player_keeps_separate_team_tenures() -> None:
    """Player shifting for Team A in game 1 and Team B in game 2 must yield separate rows."""
    traded_pid = 777
    team_a, team_b, team_c = 1, 2, 3

    rosters = pd.DataFrame(
        _build_roster_rows(1, team_a, [traded_pid, 102, 103, 104, 105], 199, prefix="A1")
        + _build_roster_rows(1, team_c, [301, 302, 303, 304, 305], 399, prefix="C1")
        + _build_roster_rows(2, team_b, [traded_pid, 202, 203, 204, 205], 299, prefix="B2")
        + _build_roster_rows(2, team_c, [301, 302, 303, 304, 305], 399, prefix="C2")
    )

    # Game 1: 600s 5v5 (10 min), 1 goal for Team A
    # Game 2: 300s 5v5 (5 min), 2 goals for Team B
    shifts_g1 = [
        {
            "game_id": 1,
            "player_id": r["player_id"],
            "team_id": r["team_id"],
            "period": 1,
            "start_abs_seconds": 0,
            "end_abs_seconds": 600,
        }
        for r in rosters.loc[rosters["game_id"] == 1].to_dict("records")
    ]
    shifts_g2 = [
        {
            "game_id": 2,
            "player_id": r["player_id"],
            "team_id": r["team_id"],
            "period": 1,
            "start_abs_seconds": 0,
            "end_abs_seconds": 300,
        }
        for r in rosters.loc[rosters["game_id"] == 2].to_dict("records")
    ]
    shifts = pd.DataFrame(shifts_g1 + shifts_g2)

    shots = pd.DataFrame(
        [
            {
                "season": "20242025",
                "game_id": 1,
                "event_id": 10,
                "period": 1,
                "period_type": "REG",
                "abs_game_seconds": 100,
                "home_team_id": team_a,
                "away_team_id": team_c,
                "shooting_team_id": team_a,
                "event_type": "goal",
                "shot_made": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "xg": 0.15,
                "xg_status": "ok",
            },
            {
                "season": "20242025",
                "game_id": 2,
                "event_id": 20,
                "period": 1,
                "period_type": "REG",
                "abs_game_seconds": 100,
                "home_team_id": team_b,
                "away_team_id": team_c,
                "shooting_team_id": team_b,
                "event_type": "goal",
                "shot_made": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "xg": 0.20,
                "xg_status": "ok",
            },
            {
                "season": "20242025",
                "game_id": 2,
                "event_id": 21,
                "period": 1,
                "period_type": "REG",
                "abs_game_seconds": 200,
                "home_team_id": team_b,
                "away_team_id": team_c,
                "shooting_team_id": team_b,
                "event_type": "goal",
                "shot_made": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "xg": 0.30,
                "xg_status": "ok",
            },
        ]
    )

    sweep = compute_5v5_stints_and_toi(shots, shifts, rosters)
    player_df = build_player_allplay_5v5(
        shots, sweep.player_game_toi, sweep.shot_on_ice, rosters
    )
    atk = player_df.loc[
        (player_df["player_id"] == traded_pid) & (player_df["role"] == "attacking_buildup")
    ].sort_values("team_id")

    assert len(atk) == 2
    row_a, row_b = atk.iloc[0], atk.iloc[1]
    assert int(row_a["team_id"]) == team_a
    assert int(row_b["team_id"]) == team_b
    assert row_a["toi_5v5_min"] == pytest.approx(10.0)
    assert row_b["toi_5v5_min"] == pytest.approx(5.0)
    # 1 goal / 10 min = 6.0 per 60; 2 goals / 5 min = 24.0 per 60
    assert row_a["on_ice_goals_per_60"] == pytest.approx(6.0)
    assert row_b["on_ice_goals_per_60"] == pytest.approx(24.0)
    assert (atk["context_population_label"] == CONTEXT_POPULATION_LABEL).all()


def test_sign_conventions_and_calibration_exclusion() -> None:
    """Verify GF-xGF for goals_for, GSAx=xGA-GA for goals_against, and missed-shot handling."""
    scored_shots = pd.DataFrame(
        [
            # Team 1 scores 1 goal on 0.40 xG (source pop) -> GF - xGF = +0.60
            {
                "season": "20242025",
                "game_id": 500,
                "event_id": 1,
                "period": 1,
                "period_type": "REG",
                "home_team_id": 1,
                "away_team_id": 2,
                "shooting_team_id": 1,
                "event_type": "goal",
                "shot_made": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "stratum": "5v5_goalies",
                "xg": 0.40,
                "xg_status": "ok",
            },
            # Team 1 missed shot -> excluded from statsyuk_source_pop xG, included in unblocked
            {
                "season": "20242025",
                "game_id": 500,
                "event_id": 2,
                "period": 1,
                "period_type": "REG",
                "home_team_id": 1,
                "away_team_id": 2,
                "shooting_team_id": 1,
                "event_type": "missed-shot",
                "shot_made": 0,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "stratum": "5v5_goalies",
                "xg": 0.15,
                "xg_status": "ok",
            },
            # Team 2 takes a shot on goal (no goal) with 0.25 xG -> Team 1 GSAx = 0.25 - 0 = +0.25
            {
                "season": "20242025",
                "game_id": 500,
                "event_id": 3,
                "period": 1,
                "period_type": "REG",
                "home_team_id": 1,
                "away_team_id": 2,
                "shooting_team_id": 2,
                "event_type": "shot-on-goal",
                "shot_made": 0,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "stratum": "5v5_goalies",
                "xg": 0.25,
                "xg_status": "ok",
            },
        ]
    )
    team_toi = pd.DataFrame(
        [
            {"game_id": 500, "team_id": 1, "toi_5v5_seconds": 3600.0},
            {"game_id": 500, "team_id": 2, "toi_5v5_seconds": 3600.0},
        ]
    )

    cal = summarize_xg_calibration(scored_shots)
    sp = cal["5v5_goalies"]["statsyuk_source_pop"]
    ub = cal["5v5_goalies"]["unblocked"]
    assert sp["n_shots"] == 2
    assert sp["xg_sum"] == pytest.approx(0.65)
    assert ub["n_shots"] == 3
    assert ub["xg_sum"] == pytest.approx(0.80)

    team_df = build_team_allplay_5v5(scored_shots, team_toi)
    t1_gf = team_df.loc[(team_df["team_id"] == 1) & (team_df["role"] == "goals_for")].iloc[0]
    t1_ga = team_df.loc[(team_df["team_id"] == 1) & (team_df["role"] == "goals_against")].iloc[0]
    t2_gf = team_df.loc[(team_df["team_id"] == 2) & (team_df["role"] == "goals_for")].iloc[0]
    t2_ga = team_df.loc[(team_df["team_id"] == 2) & (team_df["role"] == "goals_against")].iloc[0]

    assert t1_gf["pbp_xG_total_5v5"] == pytest.approx(0.40)
    assert t1_gf["pbp_goals_vs_xG"] == pytest.approx(1.0 - 0.40)
    assert t1_ga["pbp_xG_total_5v5"] == pytest.approx(0.25)
    assert t1_ga["pbp_goals_vs_xG"] == pytest.approx(0.25 - 0.0)
    assert t2_gf["pbp_goals_vs_xG"] == pytest.approx(0.0 - 0.25)
    assert t2_ga["pbp_goals_vs_xG"] == pytest.approx(0.40 - 1.0)
    assert t1_gf["allplay_unblocked_shots_5v5"] == 2
    assert t1_gf["allplay_shots_source_pop_5v5"] == 1


def test_full_season_outputs_sanity() -> None:
    """Verify full 2024-25 outputs exist and satisfy league-wide invariants."""
    out_dir = Path("outputs/allplay_context")
    summary_path = out_dir / "allplay_summary.json"
    team_path = out_dir / "team_allplay_5v5.parquet"
    player_path = out_dir / "player_allplay_5v5.parquet"

    assert summary_path.exists(), "Run scripts/build_allplay_context.py first"
    assert team_path.exists()
    assert player_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["context_population_label"] == CONTEXT_POPULATION_LABEL
    assert summary["n_games"] == 1312
    assert summary["n_teams"] == 32
    assert summary["n_team_role_rows"] == 64

    qa = summary["shift_sweep_qa"]
    assert 3500.0 <= qa["mean_team_5v5_min"] <= 4500.0
    assert qa["shot_shift_match_rate"] >= 0.99

    team_df = pd.read_parquet(team_path)
    assert len(team_df) == 64
    assert not team_df.duplicated(subset=["season", "team_id", "role"]).any()
    assert (team_df["toi_5v5_min"].between(3500.0, 4500.0)).all()
    assert (team_df["context_population_label"] == CONTEXT_POPULATION_LABEL).all()

    player_df = pd.read_parquet(player_path)
    assert not player_df.duplicated(subset=["season", "player_id", "team_id", "role"]).any()
    assert (player_df["context_population_label"] == CONTEXT_POPULATION_LABEL).all()
