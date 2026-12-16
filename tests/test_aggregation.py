"""Unit tests for honest-denominator team and player aggregation (Step 9)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ice_control.aggregation import (
    POPULATION_LABEL,
    aggregate_players,
    aggregate_teams,
    build_common_complete_cohort,
    build_stratum_coverage,
    classify_goal_stratum,
    cluster_bootstrap_ci,
)


def _make_goal_audit_fixture() -> pd.DataFrame:
    """Create a hand-verified 4-goal, 2-game 5v5 fixture (3 ready, 1 review)."""
    return pd.DataFrame(
        [
            {
                "season": "20242025",
                "game_id": 1001,
                "event_id": 10,
                "home_team_id": 1,
                "away_team_id": 2,
                "shooting_team_id": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "period_type": "REG",
                "quality_status": "ready",
                "observed_buildup_seconds": 5.0,
            },
            {
                "season": "20242025",
                "game_id": 1001,
                "event_id": 20,
                "home_team_id": 1,
                "away_team_id": 2,
                "shooting_team_id": 2,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "period_type": "REG",
                "quality_status": "ready",
                "observed_buildup_seconds": 4.0,
            },
            {
                "season": "20242025",
                "game_id": 1002,
                "event_id": 30,
                "home_team_id": 2,
                "away_team_id": 1,
                "shooting_team_id": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "period_type": "REG",
                "quality_status": "ready",
                "observed_buildup_seconds": 5.0,
            },
            {
                "season": "20242025",
                "game_id": 1002,
                "event_id": 40,
                "home_team_id": 2,
                "away_team_id": 1,
                "shooting_team_id": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "period_type": "REG",
                "quality_status": "review",
                "observed_buildup_seconds": 3.0,
            },
        ]
    )


def test_denominator_and_anti_duplication() -> None:
    """Verify exact counts, coverage, 1-goal=1-obs team means, and duplicate rejection."""
    audit = _make_goal_audit_fixture()
    goal_metrics = pd.DataFrame(
        [
            {"game_id": 1001, "event_id": 10, "B_attack_shootable_oz": 0.020, "O_attack_heur": 0.040},
            {"game_id": 1001, "event_id": 20, "B_attack_shootable_oz": 0.030, "O_attack_heur": 0.060},
            {"game_id": 1002, "event_id": 30, "B_attack_shootable_oz": 0.040, "O_attack_heur": 0.080},
        ]
    )

    teams = aggregate_teams(
        audit,
        goal_metrics,
        ["B_attack_shootable_oz", "O_attack_heur"],
        min_goals=2,
        n_boot=100,
        seed=42,
    )
    assert (teams["population_label"] == POPULATION_LABEL).all()

    t1_gf = teams.loc[
        (teams["team_id"] == 1)
        & (teams["role"] == "goals_for")
        & (teams["stratum"] == "5v5_goalies")
    ].iloc[0]
    assert t1_gf["all_goals_count"] == 3
    assert t1_gf["ready_goals_count"] == 2
    assert t1_gf["metric_usable_count"] == 2
    assert t1_gf["excluded_goals_count"] == 1
    assert t1_gf["coverage_fraction"] == pytest.approx(2.0 / 3.0)
    assert t1_gf["n_games"] == 2
    assert bool(t1_gf["meets_min_support"]) is True
    assert bool(t1_gf["is_unstratified"]) is False
    # 1 goal = 1 observation: mean of (0.020, 0.040) = 0.030
    assert t1_gf["B_attack_shootable_oz_mean"] == pytest.approx(0.030)
    assert t1_gf["O_attack_heur_mean"] == pytest.approx(0.060)

    t2_gf = teams.loc[
        (teams["team_id"] == 2)
        & (teams["role"] == "goals_for")
        & (teams["stratum"] == "5v5_goalies")
    ].iloc[0]
    assert t2_gf["all_goals_count"] == 1
    assert t2_gf["ready_goals_count"] == 1
    assert t2_gf["excluded_goals_count"] == 0
    assert t2_gf["coverage_fraction"] == pytest.approx(1.0)
    assert bool(t2_gf["meets_min_support"]) is False
    assert t2_gf["B_attack_shootable_oz_mean"] == pytest.approx(0.030)

    unstrat = teams.loc[
        (teams["team_id"] == 1)
        & (teams["role"] == "goals_for")
        & (teams["stratum"] == "all_situations")
    ].iloc[0]
    assert bool(unstrat["is_unstratified"]) is True

    cov = build_stratum_coverage(audit, goal_metrics, ["B_attack_shootable_oz", "O_attack_heur"])
    cov_5v5 = cov.loc[cov["stratum"] == "5v5_goalies"].iloc[0]
    assert cov_5v5["all_goals_count"] == 4
    assert cov_5v5["ready_goals_count"] == 3
    assert cov_5v5["excluded_goals_count"] == 1
    assert cov_5v5["coverage_fraction"] == pytest.approx(0.75)

    # Duplicate (game_id, event_id) must raise ValueError.
    dup_metrics = pd.concat([goal_metrics, goal_metrics.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_teams(audit, dup_metrics, ["B_attack_shootable_oz"])

    dup_audit = pd.concat([audit, audit.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_teams(dup_audit, goal_metrics, ["B_attack_shootable_oz"])


def test_goals_for_vs_goals_against_separation() -> None:
    """Verify each goal contributes to shooter's goals_for AND opponent's goals_against."""
    audit = _make_goal_audit_fixture().iloc[:2].copy()
    # Event 10: Team 1 scores on Team 2 (value 0.010)
    # Event 20: Team 2 scores on Team 1 (value 0.050)
    goal_metrics = pd.DataFrame(
        [
            {"game_id": 1001, "event_id": 10, "B_attack_shootable_oz": 0.010},
            {"game_id": 1001, "event_id": 20, "B_attack_shootable_oz": 0.050},
        ]
    )
    teams = aggregate_teams(audit, goal_metrics, ["B_attack_shootable_oz"], min_goals=1, n_boot=50)

    def _get(tid: int, role: str) -> float:
        row = teams.loc[
            (teams["team_id"] == tid)
            & (teams["role"] == role)
            & (teams["stratum"] == "5v5_goalies")
        ].iloc[0]
        return float(row["B_attack_shootable_oz_mean"])

    assert _get(1, "goals_for") == pytest.approx(0.010)
    assert _get(2, "goals_against") == pytest.approx(0.010)
    assert _get(2, "goals_for") == pytest.approx(0.050)
    assert _get(1, "goals_against") == pytest.approx(0.050)


def test_traded_player_tenure_separation() -> None:
    """A traded player appearing for Team A then Team B must yield 2 separate rows."""
    audit = _make_goal_audit_fixture().iloc[[0, 2]].copy()
    # Goal 1001/10: Team 1 vs Team 2; Goal 1002/30: Team 2 vs Team 1 (make Team 3 shoot in game 1002)
    audit.loc[audit["game_id"] == 1002, "away_team_id"] = 3
    audit.loc[audit["game_id"] == 1002, "shooting_team_id"] = 3

    rosters = pd.DataFrame(
        [
            {
                "game_id": 1001,
                "player_id": 99,
                "team_id": 1,
                "position_code": "C",
                "player_name": "Traded Forward",
            },
            {
                "game_id": 1002,
                "player_id": 99,
                "team_id": 3,
                "position_code": "C",
                "player_name": "Traded Forward",
            },
        ]
    )
    player_metrics = pd.DataFrame(
        [
            {
                "game_id": 1001,
                "event_id": 10,
                "player_id": 99,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.005,
                "O_i_heur": 0.020,
            },
            {
                "game_id": 1002,
                "event_id": 30,
                "player_id": 99,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.011,
                "O_i_heur": 0.040,
            },
        ]
    )

    players = aggregate_players(
        audit,
        player_metrics,
        rosters,
        ["B_i_shootable_oz", "O_i_heur"],
        min_goals=1,
        n_boot=50,
    )
    assert (players["population_label"] == POPULATION_LABEL).all()

    p99_5v5 = players.loc[
        (players["player_id"] == 99)
        & (players["role"] == "attacking_buildup")
        & (players["stratum"] == "5v5_goalies")
    ].sort_values("team_id")
    assert len(p99_5v5) == 2
    assert p99_5v5["team_id"].tolist() == [1, 3]
    assert p99_5v5.iloc[0]["B_i_shootable_oz_mean"] == pytest.approx(0.005)
    assert p99_5v5.iloc[0]["total_observed_seconds"] == pytest.approx(5.0)
    assert p99_5v5.iloc[1]["B_i_shootable_oz_mean"] == pytest.approx(0.011)
    assert p99_5v5.iloc[1]["n_goals"] == 1


def test_stratum_classification() -> None:
    """Verify all six canonical strata classify accurately."""
    df = pd.DataFrame(
        [
            {"situation": "even_strength", "situation_code": "1551", "empty_net": False, "period_type": "REG"},
            {"situation": "power_play", "situation_code": "1541", "empty_net": False, "period_type": "REG"},
            {"situation": "short_handed", "situation_code": "1451", "empty_net": False, "period_type": "REG"},
            {"situation": "short_handed", "situation_code": "0651", "empty_net": True, "period_type": "REG"},
            {"situation": "even_strength", "situation_code": "1331", "empty_net": False, "period_type": "OT"},
            {"situation": "even_strength", "situation_code": "1441", "empty_net": False, "period_type": "REG"},
        ]
    )
    strata = classify_goal_stratum(df).tolist()
    assert strata == [
        "5v5_goalies",
        "power_play",
        "short_handed",
        "empty_net",
        "overtime",
        "other_even_strength",
    ]


def test_cluster_bootstrap_determinism_and_edge_cases() -> None:
    """Verify deterministic CIs, constant-value [v, v] bounds, and <2 cluster safety."""
    df = pd.DataFrame(
        {
            "game_id": [1, 1, 2, 2, 3, 4, 5],
            "val": [0.10, 0.20, 0.30, 0.40, 0.25, 0.35, 0.15],
        }
    )
    res1 = cluster_bootstrap_ci(df, "val", n_boot=300, seed=123)
    res2 = cluster_bootstrap_ci(df, "val", n_boot=300, seed=123)
    assert res1 == res2
    assert res1["n_obs"] == 7
    assert res1["n_clusters"] == 5
    assert res1["ci_low"] <= res1["mean"] <= res1["ci_high"]

    const_df = pd.DataFrame({"game_id": [1, 2, 3, 4], "val": [0.42, 0.42, 0.42, 0.42]})
    const_res = cluster_bootstrap_ci(const_df, "val", n_boot=200, seed=123)
    assert const_res["mean"] == pytest.approx(0.42)
    assert const_res["ci_low"] == pytest.approx(0.42)
    assert const_res["ci_high"] == pytest.approx(0.42)

    single_cluster_df = pd.DataFrame({"game_id": [99, 99], "val": [0.10, 0.30]})
    single_res = cluster_bootstrap_ci(single_cluster_df, "val", n_boot=200, seed=123)
    assert single_res["n_clusters"] == 1
    assert single_res["n_obs"] == 2
    assert single_res["mean"] == pytest.approx(0.20)
    assert np.isnan(single_res["ci_low"])
    assert np.isnan(single_res["ci_high"])


def test_build_common_complete_cohort() -> None:
    """Goals with NaN in any compared metric are excluded and counted explicitly."""
    df = pd.DataFrame(
        [
            {"game_id": 1, "event_id": 1, "m1": 0.1, "m2": 0.2},
            {"game_id": 1, "event_id": 2, "m1": 0.3, "m2": np.nan},
            {"game_id": 2, "event_id": 3, "m1": np.inf, "m2": 0.4},
            {"game_id": 2, "event_id": 4, "m1": 0.5, "m2": 0.6},
        ]
    )
    filtered, report = build_common_complete_cohort(df, ["m1", "m2"])
    assert len(filtered) == 2
    assert filtered["event_id"].tolist() == [1, 4]
    assert report["population_label"] == POPULATION_LABEL
    assert report["input_goals"] == 4
    assert report["complete_goals"] == 2
    assert report["excluded_goals"] == 2
    assert report["coverage_fraction"] == pytest.approx(0.5)
    assert report["excluded_by_metric"] == {"m1": 1, "m2": 1}
    assert report["excluded_goal_keys"] == [
        {"game_id": 1, "event_id": 2},
        {"game_id": 2, "event_id": 3},
    ]
