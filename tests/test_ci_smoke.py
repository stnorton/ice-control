"""Pure-synthetic end-to-end CI smoke test for NHL xGoal Control.

Requires ZERO downloaded data, statsyuk model, or outputs. Exercises all 8 pure-synthetic stages:
1. Rink grid (build_rink_grid).
2. Causal velocity estimation (estimate_velocities with future leakage check).
3. Ice control (tti_control & geometric_control).
4. Spatial baseline (compute_frame_spatial_baseline).
5. Opportunity scoring (DummyScorer & score_frame_opportunity).
6. Buildup attribution (compute_buildup_attribution).
7. Aggregation (aggregate_teams & aggregate_players with 2-game bootstrap CIs).
8. Opportunity model & logit objective (conditional_logit_objective_and_grad & FactorizedOpportunityModel).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ice_control.aggregation import aggregate_players, aggregate_teams
from ice_control.attribution import compute_buildup_attribution
from ice_control.control import (
    ControlParams,
    build_rink_grid,
    estimate_velocities,
    geometric_control,
    tti_control,
)
from ice_control.opportunity import score_frame_opportunity
from ice_control.opportunity.dataset import (
    CANDIDATE_FEATURE_COLS,
    FRAME_FEATURE_COLS,
    OpportunityDataset,
)
from ice_control.opportunity.model import (
    ConditionalLogitModel,
    FactorizedOpportunityModel,
    ShotOccurrenceModel,
    conditional_logit_objective_and_grad,
)
from ice_control.spatial import compute_frame_spatial_baseline


class DummyScorer:
    """Mock scorer exposing score_points for testing opportunity and attribution."""

    version = "synthetic-v1"

    def score_points(
        self,
        x_att: np.ndarray,
        y_att: np.ndarray,
        q_grid: np.ndarray | None = None,
        q_status: np.ndarray | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        x = np.asarray(x_att, dtype=np.float64)
        y = np.asarray(y_att, dtype=np.float64)
        n = len(x)
        q = np.full(n, np.nan, dtype=np.float64)
        status = np.empty(n, dtype=object)
        flags = np.zeros(n, dtype=int)

        valid = (x >= 0.0) & (x <= 89.0)
        q[valid] = 0.25 * np.exp(-np.hypot(89.0 - x[valid], y[valid]) / 35.0)
        status[valid] = "ok"

        behind = x > 89.0
        status[behind] = "behind_net_excluded"

        defensive = x < 0.0
        status[defensive] = "defensive_half_excluded"

        return pd.DataFrame(
            {
                "x_att": x,
                "y_att": y,
                "q": q,
                "q_status": status,
                "q_flags": flags,
                "policy_id": [self.version] * n,
            }
        )


def test_stage1_rink_grid() -> None:
    grid = build_rink_grid(resolution_ft=5.0)
    assert grid.n_cells == 656
    assert int(grid.in_shootable_oz.sum()) == 219


def test_stage2_estimate_velocities_causal() -> None:
    df = pd.DataFrame(
        {
            "game_id": [1] * 5,
            "event_id": [10] * 5,
            "frame_idx": list(range(5)),
            "time_stamp": [1000, 1040, 1080, 1120, 1160],
            "entity_id": [101] * 5,
            "player_id": [101] * 5,
            "entity_type": ["player"] * 5,
            "is_goalie": [False] * 5,
            "is_scoring_team": [True] * 5,
            "x_att": [50.0, 52.0, 54.0, 56.0, 58.0],
            "y_att": [0.0, 0.5, 1.0, 1.5, 2.0],
        }
    )
    res1 = estimate_velocities(df)
    assert np.all(np.isfinite(res1["vx"]))
    assert np.all(np.isfinite(res1["vy"]))
    assert res1.loc[res1["frame_idx"] == 0, "vx"].iloc[0] == 0.0

    df_mutated = df.copy()
    df_mutated.loc[4, "x_att"] = 999.0
    res2 = estimate_velocities(df_mutated)
    assert np.isclose(res1.loc[res1["frame_idx"] == 1, "vx"].iloc[0], res2.loc[res2["frame_idx"] == 1, "vx"].iloc[0])


def test_stage3_ice_control() -> None:
    grid = build_rink_grid(resolution_ft=10.0)
    frame_df = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1],
            "event_id": [10, 10, 10, 10],
            "frame_idx": [0, 0, 0, 0],
            "time_stamp": [1000, 1000, 1000, 1000],
            "entity_id": [10, 101, 201, 202],
            "player_id": [-1, 101, 201, 202],
            "entity_type": ["puck", "player", "player", "player"],
            "is_goalie": [False, False, True, False],
            "is_scoring_team": [True, True, False, False],
            "x_att": [80.0, 75.0, 89.0, 85.0],
            "y_att": [0.0, 5.0, 0.0, 5.0],
            "vx": [0.0, 1.0, 0.0, 0.0],
            "vy": [0.0, 0.0, 0.0, 0.0],
        }
    )
    params = ControlParams(goalie_policy="exclude")

    tti_res = tti_control(frame_df, grid, params=params)
    assert getattr(tti_res, "converged", True) is True
    assert np.abs(tti_res.attack_control + tti_res.defend_control + tti_res.residual_prob - 1.0).max() < 1e-9

    geo_res = geometric_control(frame_df, grid, params=params)
    assert np.abs(geo_res.attack_control + geo_res.defend_control + geo_res.residual_prob - 1.0).max() < 1e-9


def test_stage4_spatial_baseline() -> None:
    grid = build_rink_grid(resolution_ft=20.0)
    frame_df = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1],
            "event_id": [10, 10, 10, 10],
            "frame_idx": [0, 0, 0, 0],
            "time_stamp": [1000, 1000, 1000, 1000],
            "entity_id": [10, 101, 201, 202],
            "player_id": [-1, 101, 201, 202],
            "entity_type": ["puck", "player", "player", "player"],
            "is_goalie": [False, False, True, False],
            "is_scoring_team": [True, True, False, False],
            "x_att": [80.0, 75.0, 89.0, 85.0],
            "y_att": [0.0, 5.0, 0.0, 5.0],
            "vx": [0.0, 1.0, 0.0, 0.0],
            "vy": [0.0, 0.0, 0.0, 0.0],
        }
    )
    ctrl = tti_control(frame_df, grid)
    df = grid.to_dataframe()
    q_grid = np.where(df["in_shootable_oz"], 0.25 * np.exp(-np.hypot(89.0 - df["x"], df["y"]) / 35.0), np.nan)

    baseline = compute_frame_spatial_baseline(ctrl, grid, q_grid)
    assert np.isfinite(baseline.B_attack_shootable_oz)
    assert baseline.max_additivity_error <= 1e-12


def test_stage5_opportunity_scoring() -> None:
    frame_df = pd.DataFrame(
        {
            "game_id": [1, 1, 1],
            "event_id": [10, 10, 10],
            "frame_idx": [0, 0, 0],
            "time_stamp": [1000, 1000, 1000],
            "entity_id": [10, 101, 102],
            "player_id": [-1, 101, 102],
            "entity_type": ["puck", "player", "player"],
            "is_goalie": [False, False, False],
            "is_scoring_team": [True, True, True],
            "x_att": [80.0, 80.0, 75.0],
            "y_att": [0.0, 0.0, 5.0],
            "vx": [0.0, 1.0, 0.0],
            "vy": [0.0, 0.0, 0.0],
        }
    )
    scorer = DummyScorer()
    opp = score_frame_opportunity(frame_df, scorer)
    assert np.abs(opp.F_attack_total + opp.F_other_or_no_shot - 1.0) < 1e-12
    assert np.abs(opp.player_table["O_i"].sum() - opp.O_attack) < 1e-12


def test_stage6_buildup_attribution() -> None:
    grid = build_rink_grid(resolution_ft=25.0)
    df = grid.to_dataframe()
    q_grid = np.where(df["in_shootable_oz"], 0.25 * np.exp(-np.hypot(89.0 - df["x"], df["y"]) / 35.0), np.nan)

    frames = []
    for f in range(2):
        frames.append(
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": f,
                "time_stamp": 1000 + f * 100,
                "entity_id": 10,
                "player_id": -1,
                "entity_type": "puck",
                "is_goalie": False,
                "is_scoring_team": True,
                "x_att": 80.0 + f,
                "y_att": 0.0,
                "vx": 1.0,
                "vy": 0.0,
                "C_player": 0.0,
                "seconds_to_shot": float(1.0 - f * 0.5),
            }
        )
        for e in [101, 102]:
            frames.append(
                {
                    "game_id": 1,
                    "event_id": 10,
                    "frame_idx": f,
                    "time_stamp": 1000 + f * 100,
                    "entity_id": e,
                    "player_id": e,
                    "entity_type": "player",
                    "is_goalie": False,
                    "is_scoring_team": True,
                    "x_att": 80.0 + f,
                    "y_att": 0.0,
                    "vx": 1.0,
                    "vy": 0.0,
                    "C_player": 0.3,
                    "seconds_to_shot": float(1.0 - f * 0.5),
                }
            )
    buildup_df = pd.DataFrame(frames)
    scorer = DummyScorer()
    attr = compute_buildup_attribution(buildup_df, grid, q_grid, scorer, window_s=1.0, sample_step_s=0.5)
    assert attr.max_mean_additivity_error_B <= 1e-11
    assert attr.max_mean_additivity_error_O <= 1e-11


def test_stage7_aggregation_bootstrapping() -> None:
    audit_df = pd.DataFrame(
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
                "observed_buildup_seconds": 1.0,
            },
            {
                "season": "20242025",
                "game_id": 1002,
                "event_id": 20,
                "home_team_id": 1,
                "away_team_id": 2,
                "shooting_team_id": 1,
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "period_type": "REG",
                "quality_status": "ready",
                "observed_buildup_seconds": 1.0,
            },
        ]
    )

    player_df = pd.DataFrame(
        [
            {
                "game_id": 1001,
                "event_id": 10,
                "player_id": 101,
                "is_scoring_team": True,
                "B_player": 0.6,
                "O_player": 0.5,
            },
            {
                "game_id": 1002,
                "event_id": 20,
                "player_id": 101,
                "is_scoring_team": True,
                "B_player": 0.4,
                "O_player": 0.5,
            },
        ]
    )

    rosters = pd.DataFrame(
        [
            {
                "game_id": 1001,
                "player_id": 101,
                "team_id": 1,
                "position_code": "C",
                "player_name": "Test Player",
            },
            {
                "game_id": 1002,
                "player_id": 101,
                "team_id": 1,
                "position_code": "C",
                "player_name": "Test Player",
            },
        ]
    )

    teams_res = aggregate_teams(audit_df, player_df, ["B_player"], min_goals=1, n_boot=20, seed=42)
    assert teams_res.population_label.iloc[0] == "observed_goal_buildups_only"
    row = teams_res.loc[teams_res["team_id"] == 1].iloc[0]
    assert row["B_player_ci_low"] <= row["B_player_mean"] <= row["B_player_ci_high"]

    players_res = aggregate_players(audit_df, player_df, rosters, ["B_player"], min_goals=1, n_boot=20, seed=42)
    assert players_res.population_label.iloc[0] == "observed_goal_buildups_only"
    p_row = players_res.iloc[0]
    assert p_row["B_player_ci_low"] <= p_row["B_player_mean"] <= p_row["B_player_ci_high"]


def test_stage8_opportunity_model_and_logit() -> None:
    anchors = pd.DataFrame(
        {
            "anchor_id": [1, 2],
            "game_id": [1, 1],
            "event_id": [10, 10],
            "anchor_weight": [1.0, 1.0],
            "outcome_type": ["attack_shot", "no_shot"],
        }
    )
    for col in FRAME_FEATURE_COLS:
        anchors[col] = [0.1, 0.2]

    candidates_dict = {}
    for col in CANDIDATE_FEATURE_COLS:
        candidates_dict[col] = [1.0, 0.5, 1.0]

    candidates = pd.DataFrame(
        {
            "anchor_id": [1, 1, 2],
            "game_id": [1, 1, 1],
            "player_id": [101, 102, 101],
            "anchor_weight": [1.0, 1.0, 1.0],
            "outcome_type": ["attack_shot", "attack_shot", "no_shot"],
            "is_target_shooter": [True, False, False],
            "q_i": [0.2, 0.1, 0.2],
            **candidates_dict,
        }
    )
    ds = OpportunityDataset(anchors=anchors, candidates=candidates, horizon_s=1.0, audit_counts={})

    X_logit = np.random.randn(3, 2)
    f_idx = np.array([0, 0, 1], dtype=np.int64)
    target_mask = np.array([True, False, True], dtype=bool)
    weights = np.array([1.0, 1.0], dtype=np.float64)
    w0 = np.zeros(2, dtype=np.float64)
    obj, grad = conditional_logit_objective_and_grad(w0, X_logit, f_idx, target_mask, weights, 0.01)
    assert np.isfinite(obj)
    assert grad.shape == w0.shape

    model = FactorizedOpportunityModel(
        "factorized_logit",
        ShotOccurrenceModel("logit"),
        ConditionalLogitModel(),
    )
    model.fit(ds, ds)
    preds = model.predict(ds)
    assert len(preds.frame_probs) == 2
    assert np.allclose(preds.candidate_probs["P_cond_shooter"].groupby(preds.candidate_probs["anchor_id"]).sum(), 1.0)
