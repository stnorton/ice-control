"""Unit tests for Step 8 additive player attribution and targeted counterfactual diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ice_control.attribution import (
    ATTACKER_MOVEMENT_CAVEAT,
    DEFENDER_REMOVAL_CAVEAT,
    DEFENDER_REPOSITION_CAVEAT,
    DIAGNOSTIC_TYPE,
    SPATIAL_REGIONS,
    aggregate_buildup_attribution,
    attacker_frozen_movement_diagnostic,
    compute_buildup_attribution,
    compute_rank_sensitivity,
    defender_removal_diagnostic,
    defender_repositioning_diagnostic,
    trapezoidal_integral_and_mean,
)
from ice_control.control import ControlParams, RinkGrid, build_rink_grid
from ice_control.opportunity import OpportunityResult
from ice_control.spatial import build_grid_xg_weights
from ice_control.xg.hypothetical import HypotheticalXGScorer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "statsyuk"


@pytest.fixture(scope="module")
def rink_assets() -> tuple[RinkGrid, HypotheticalXGScorer, np.ndarray]:
    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer(MODEL_DIR)
    q_grid = build_grid_xg_weights(grid, scorer)
    return grid, scorer, q_grid


def _make_frame(
    players: list[dict],
    puck_xy: tuple[float, float],
    *,
    game_id: int = 1,
    event_id: int = 1,
    frame_idx: int = 0,
    seconds_to_shot: float = 0.0,
) -> pd.DataFrame:
    rows = []
    for idx, p in enumerate(players):
        rows.append(
            {
                "game_id": game_id,
                "event_id": event_id,
                "frame_idx": frame_idx,
                "seconds_to_shot": seconds_to_shot,
                "is_shot_frame": abs(seconds_to_shot) <= 1e-9,
                "entity_id": p.get("entity_id", idx + 1),
                "player_id": p.get("player_id", 100 + idx + 1),
                "entity_type": "player",
                "is_scoring_team": p["is_scoring_team"],
                "is_goalie": p.get("is_goalie", False),
                "x_att": float(p["x"]),
                "y_att": float(p["y"]),
                "vx": float(p.get("vx", 0.0)),
                "vy": float(p.get("vy", 0.0)),
            }
        )
    rows.append(
        {
            "game_id": game_id,
            "event_id": event_id,
            "frame_idx": frame_idx,
            "seconds_to_shot": seconds_to_shot,
            "is_shot_frame": abs(seconds_to_shot) <= 1e-9,
            "entity_id": 999,
            "player_id": -1,
            "entity_type": "puck",
            "is_scoring_team": pd.NA,
            "is_goalie": pd.NA,
            "x_att": float(puck_xy[0]),
            "y_att": float(puck_xy[1]),
            "vx": 0.0,
            "vy": 0.0,
        }
    )
    return pd.DataFrame(rows)


def test_hand_calculated_trapezoidal_integration_and_single_frame():
    """Verify exact trapezoidal integral and duration-normalized mean on uneven & single-frame inputs."""
    # Direct helper check with uneven spacing: t = [-3.0, -1.0, 0.0], span = 3.0
    # v = [0.10, 0.30, 0.50]
    # trap = 0.5*(0.10+0.30)*2.0 + 0.5*(0.30+0.50)*1.0 = 0.40 + 0.40 = 0.80
    # mean = 0.80 / 3.0
    times = np.array([-3.0, -1.0, 0.0])
    vals = np.array([0.10, 0.30, 0.50])
    integ, mean = trapezoidal_integral_and_mean(times, vals)
    assert integ == pytest.approx(0.80, abs=1e-12)
    assert mean == pytest.approx(0.80 / 3.0, abs=1e-12)

    # Single-frame edge case: integral = 0.0, mean = value (no division by zero)
    integ_1, mean_1 = trapezoidal_integral_and_mean(np.array([0.0]), np.array([0.42]))
    assert integ_1 == 0.0
    assert mean_1 == pytest.approx(0.42, abs=1e-12)

    # Full pipeline check via aggregate_buildup_attribution on synthetic 3-frame buildup
    # t = [-3.0, -1.0, 0.0], observed_window_seconds = 3.0
    # Player 101: B_i_slot = [0.10, 0.30, 0.50], O_i = [0.02, 0.06, 0.10]
    # Player 102: B_i_slot = [0.20, 0.20, 0.20], O_i = [0.01, 0.02, 0.03]
    frame_team_df = pd.DataFrame(
        [
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 1,
                "seconds_to_shot": -3.0,
                "is_shot_frame": False,
                "control_model": "tti",
                "resolution_ft": 5.0,
                "goalie_policy": "exclude",
                "possession_state": "attack_possessed",
                "carrier_player_id": 101,
                "F_attack_total": 0.4,
                "F_other_or_no_shot": 0.6,
                "O_attack": 0.03,
                "converged": True,
                "frame_additivity_error_B": 0.0,
                "frame_additivity_error_O": 0.0,
                "B_attack_shootable_oz": 0.30,
                "B_defend_shootable_oz": 0.10,
                "C_attack_shootable_oz": 0.50,
                "C_defend_shootable_oz": 0.50,
                "B_attack_slot": 0.30,
                "B_defend_slot": 0.10,
                "C_attack_slot": 0.50,
                "C_defend_slot": 0.50,
                "B_attack_home_plate": 0.30,
                "B_defend_home_plate": 0.10,
                "C_attack_home_plate": 0.50,
                "C_defend_home_plate": 0.50,
            },
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 2,
                "seconds_to_shot": -1.0,
                "is_shot_frame": False,
                "control_model": "tti",
                "resolution_ft": 5.0,
                "goalie_policy": "exclude",
                "possession_state": "attack_possessed",
                "carrier_player_id": 101,
                "F_attack_total": 0.5,
                "F_other_or_no_shot": 0.5,
                "O_attack": 0.08,
                "converged": True,
                "frame_additivity_error_B": 0.0,
                "frame_additivity_error_O": 0.0,
                "B_attack_shootable_oz": 0.50,
                "B_defend_shootable_oz": 0.10,
                "C_attack_shootable_oz": 0.60,
                "C_defend_shootable_oz": 0.40,
                "B_attack_slot": 0.50,
                "B_defend_slot": 0.10,
                "C_attack_slot": 0.60,
                "C_defend_slot": 0.40,
                "B_attack_home_plate": 0.50,
                "B_defend_home_plate": 0.10,
                "C_attack_home_plate": 0.60,
                "C_defend_home_plate": 0.40,
            },
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 3,
                "seconds_to_shot": 0.0,
                "is_shot_frame": True,
                "control_model": "tti",
                "resolution_ft": 5.0,
                "goalie_policy": "exclude",
                "possession_state": "attack_possessed",
                "carrier_player_id": 101,
                "F_attack_total": 0.6,
                "F_other_or_no_shot": 0.4,
                "O_attack": 0.13,
                "converged": True,
                "frame_additivity_error_B": 0.0,
                "frame_additivity_error_O": 0.0,
                "B_attack_shootable_oz": 0.70,
                "B_defend_shootable_oz": 0.10,
                "C_attack_shootable_oz": 0.70,
                "C_defend_shootable_oz": 0.30,
                "B_attack_slot": 0.70,
                "B_defend_slot": 0.10,
                "C_attack_slot": 0.70,
                "C_defend_slot": 0.30,
                "B_attack_home_plate": 0.70,
                "B_defend_home_plate": 0.10,
                "C_attack_home_plate": 0.70,
                "C_defend_home_plate": 0.30,
            },
        ]
    )
    frame_player_df = pd.DataFrame(
        [
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 1,
                "seconds_to_shot": -3.0,
                "is_shot_frame": False,
                "entity_id": 1,
                "player_id": 101,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.10,
                "C_i_shootable_oz": 0.20,
                "B_i_slot": 0.10,
                "C_i_slot": 0.20,
                "B_i_home_plate": 0.10,
                "C_i_home_plate": 0.20,
                "F_i": 0.25,
                "q_i": 0.08,
                "O_i": 0.02,
            },
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 1,
                "seconds_to_shot": -3.0,
                "is_shot_frame": False,
                "entity_id": 2,
                "player_id": 102,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.20,
                "C_i_shootable_oz": 0.30,
                "B_i_slot": 0.20,
                "C_i_slot": 0.30,
                "B_i_home_plate": 0.20,
                "C_i_home_plate": 0.30,
                "F_i": 0.15,
                "q_i": 0.066666666667,
                "O_i": 0.01,
            },
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 2,
                "seconds_to_shot": -1.0,
                "is_shot_frame": False,
                "entity_id": 1,
                "player_id": 101,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.30,
                "C_i_shootable_oz": 0.30,
                "B_i_slot": 0.30,
                "C_i_slot": 0.30,
                "B_i_home_plate": 0.30,
                "C_i_home_plate": 0.30,
                "F_i": 0.30,
                "q_i": 0.20,
                "O_i": 0.06,
            },
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 2,
                "seconds_to_shot": -1.0,
                "is_shot_frame": False,
                "entity_id": 2,
                "player_id": 102,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.20,
                "C_i_shootable_oz": 0.30,
                "B_i_slot": 0.20,
                "C_i_slot": 0.30,
                "B_i_home_plate": 0.20,
                "C_i_home_plate": 0.30,
                "F_i": 0.20,
                "q_i": 0.10,
                "O_i": 0.02,
            },
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 3,
                "seconds_to_shot": 0.0,
                "is_shot_frame": True,
                "entity_id": 1,
                "player_id": 101,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.50,
                "C_i_shootable_oz": 0.40,
                "B_i_slot": 0.50,
                "C_i_slot": 0.40,
                "B_i_home_plate": 0.50,
                "C_i_home_plate": 0.40,
                "F_i": 0.40,
                "q_i": 0.25,
                "O_i": 0.10,
            },
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 3,
                "seconds_to_shot": 0.0,
                "is_shot_frame": True,
                "entity_id": 2,
                "player_id": 102,
                "is_scoring_team": True,
                "is_goalie": False,
                "B_i_shootable_oz": 0.20,
                "C_i_shootable_oz": 0.30,
                "B_i_slot": 0.20,
                "C_i_slot": 0.30,
                "B_i_home_plate": 0.20,
                "C_i_home_plate": 0.30,
                "F_i": 0.20,
                "q_i": 0.15,
                "O_i": 0.03,
            },
        ]
    )

    res = aggregate_buildup_attribution(frame_team_df, frame_player_df, window_s=5.0)
    p101 = res.player_attribution_df.loc[res.player_attribution_df["player_id"] == 101].iloc[0]
    p102 = res.player_attribution_df.loc[res.player_attribution_df["player_id"] == 102].iloc[0]

    # Player 101: integral_B_i = 0.80, mean_B_i = 0.80 / 3.0
    # integral_O_i = 0.5*(0.02+0.06)*2.0 + 0.5*(0.06+0.10)*1.0 = 0.08 + 0.08 = 0.16
    assert p101["integral_B_i_slot"] == pytest.approx(0.80, abs=1e-12)
    assert p101["mean_B_i_slot"] == pytest.approx(0.80 / 3.0, abs=1e-12)
    assert p101["integral_O_i"] == pytest.approx(0.16, abs=1e-12)
    assert p101["mean_O_i"] == pytest.approx(0.16 / 3.0, abs=1e-12)
    assert p101["delta_O_i"] == pytest.approx(0.10 - 0.02, abs=1e-12)
    assert p101["delta_B_i_slot"] == pytest.approx(0.50 - 0.10, abs=1e-12)

    # Player 102: integral_B_i = 0.20 * 3.0 = 0.60, mean_B_i = 0.20
    # integral_O_i = 0.5*(0.01+0.02)*2.0 + 0.5*(0.02+0.03)*1.0 = 0.03 + 0.025 = 0.055
    assert p102["integral_B_i_slot"] == pytest.approx(0.60, abs=1e-12)
    assert p102["mean_B_i_slot"] == pytest.approx(0.20, abs=1e-12)
    assert p102["integral_O_i"] == pytest.approx(0.055, abs=1e-12)
    assert p102["mean_O_i"] == pytest.approx(0.055 / 3.0, abs=1e-12)

    # Single-frame buildup via aggregate_buildup_attribution
    res_single = aggregate_buildup_attribution(
        frame_team_df.iloc[[2]], frame_player_df.iloc[[4, 5]], window_s=5.0
    )
    sp101 = res_single.player_attribution_df.loc[
        res_single.player_attribution_df["player_id"] == 101
    ].iloc[0]
    assert sp101["observed_window_seconds"] == 0.0
    assert sp101["integral_B_i_slot"] == 0.0
    assert sp101["mean_B_i_slot"] == pytest.approx(0.50, abs=1e-12)
    assert sp101["integral_O_i"] == 0.0
    assert sp101["mean_O_i"] == pytest.approx(0.10, abs=1e-12)


def test_exact_additivity_with_line_change_and_pluggable_opp_fn(rink_assets):
    """Verify exact frame & mean additivity (atol=1e-11) including mid-buildup line change."""
    grid, scorer, q_grid = rink_assets

    # Build a 4-frame buildup [-1.5, -1.0, -0.5, 0.0] where attacker 103 replaces 102 at -0.5,
    # and include a post-release frame at +0.5 that must be strictly ignored.
    frames = [
        _make_frame(
            [
                {"player_id": 101, "is_scoring_team": True, "x": 68.0, "y": 4.0, "vx": 8.0, "vy": 0.0},
                {"player_id": 102, "is_scoring_team": True, "x": 55.0, "y": -14.0, "vx": 3.0, "vy": 2.0},
                {"player_id": 201, "is_scoring_team": False, "x": 75.0, "y": -2.0, "vx": -2.0, "vy": 0.0},
                {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
            ],
            puck_xy=(68.0, 4.0),
            frame_idx=1,
            seconds_to_shot=-1.5,
        ),
        _make_frame(
            [
                {"player_id": 101, "is_scoring_team": True, "x": 71.0, "y": 3.0, "vx": 6.0, "vy": -2.0},
                {"player_id": 102, "is_scoring_team": True, "x": 57.0, "y": -13.0, "vx": 4.0, "vy": 2.0},
                {"player_id": 201, "is_scoring_team": False, "x": 76.0, "y": -1.0, "vx": -2.0, "vy": 1.0},
                {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
            ],
            puck_xy=(71.0, 3.0),
            frame_idx=2,
            seconds_to_shot=-1.0,
        ),
        _make_frame(
            [
                {"player_id": 101, "is_scoring_team": True, "x": 74.0, "y": 2.0, "vx": 6.0, "vy": -2.0},
                {"player_id": 103, "is_scoring_team": True, "x": 64.0, "y": 12.0, "vx": 5.0, "vy": -3.0},
                {"player_id": 201, "is_scoring_team": False, "x": 77.0, "y": 0.0, "vx": -1.0, "vy": 1.0},
                {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
            ],
            puck_xy=(74.0, 2.0),
            frame_idx=3,
            seconds_to_shot=-0.5,
        ),
        _make_frame(
            [
                {"player_id": 101, "is_scoring_team": True, "x": 77.0, "y": 1.0, "vx": 6.0, "vy": -2.0},
                {"player_id": 103, "is_scoring_team": True, "x": 67.0, "y": 10.0, "vx": 6.0, "vy": -4.0},
                {"player_id": 201, "is_scoring_team": False, "x": 78.0, "y": 1.0, "vx": 0.0, "vy": 1.0},
                {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
            ],
            puck_xy=(77.0, 1.0),
            frame_idx=4,
            seconds_to_shot=0.0,
        ),
        # Post-release frame that must be ignored
        _make_frame(
            [
                {"player_id": 101, "is_scoring_team": True, "x": 88.0, "y": 0.0, "vx": 20.0, "vy": 0.0},
                {"player_id": 201, "is_scoring_team": False, "x": 50.0, "y": 0.0, "vx": 0.0, "vy": 0.0},
            ],
            puck_xy=(88.0, 0.0),
            frame_idx=5,
            seconds_to_shot=0.5,
        ),
    ]
    tracking = pd.concat(frames, ignore_index=True)

    res = compute_buildup_attribution(
        tracking,
        grid,
        q_grid,
        scorer,
        window_s=5.0,
        sample_step_s=0.5,
        control_params=ControlParams(goalie_policy="exclude"),
    )

    assert len(res.frame_team_df) == 4
    assert (res.frame_team_df["seconds_to_shot"] <= 0.0).all()
    assert res.max_frame_additivity_error_B <= 1e-11
    assert res.max_frame_additivity_error_O <= 1e-11
    assert res.max_mean_additivity_error_B <= 1e-11
    assert res.max_mean_additivity_error_O <= 1e-11

    g = res.goal_attribution_df.iloc[0]
    p_atk = res.player_attribution_df.loc[
        res.player_attribution_df["is_scoring_team"] & (~res.player_attribution_df["is_goalie"])
    ]
    for region in SPATIAL_REGIONS:
        assert float(p_atk[f"mean_B_i_{region}"].sum()) == pytest.approx(
            float(g[f"mean_B_attack_{region}"]), abs=1e-11
        )
    assert float(p_atk["mean_O_i"].sum()) == pytest.approx(float(g["mean_O_attack"]), abs=1e-11)

    # Verify pluggable opportunity_fn swaps in cleanly
    def custom_opp_fn(frame: pd.DataFrame, sc: HypotheticalXGScorer) -> OpportunityResult:
        atk = frame.loc[
            (frame["entity_type"] == "player")
            & frame["is_scoring_team"].astype("boolean").fillna(False)
            & (~frame["is_goalie"].astype("boolean").fillna(False))
        ]
        n = len(atk)
        f_vals = np.full(n, 0.5 / n, dtype=np.float64)
        q_vals = np.full(n, 0.1, dtype=np.float64)
        o_vals = f_vals * q_vals
        tbl = pd.DataFrame(
            {
                "player_id": atk["player_id"].to_numpy(dtype=np.int64),
                "role": pd.Series(["custom"] * n, dtype="string"),
                "dist_to_puck_ft": np.zeros(n, dtype=np.float64),
                "q_status": pd.Series(["ok"] * n, dtype="string"),
                "q_i": q_vals,
                "F_i": f_vals,
                "O_i": o_vals,
            }
        )
        return OpportunityResult(
            possession_state="attack_possessed",
            carrier_player_id=int(atk["player_id"].iloc[0]),
            F_attack_total=float(f_vals.sum()),
            F_other_or_no_shot=0.5,
            O_attack=float(o_vals.sum()),
            player_table=tbl,
        )

    res_custom = compute_buildup_attribution(
        tracking,
        grid,
        q_grid,
        scorer,
        window_s=5.0,
        sample_step_s=0.5,
        opportunity_fn=custom_opp_fn,
    )
    assert float(res_custom.goal_attribution_df["mean_O_attack"].iloc[0]) == pytest.approx(
        0.05, abs=1e-11
    )


def test_frozen_movement_counterfactual_sanity(rink_assets):
    """Attacker skating blue line -> high slot has positive delta; stationary attacker has 0.0 delta."""
    grid, scorer, q_grid = rink_assets

    # Anchor at t = -2.0 s: attacker 101 at blue line (30, 0), attacker 102 stationary at (60, 20)
    f_anchor = _make_frame(
        [
            {"player_id": 101, "is_scoring_team": True, "x": 30.0, "y": 0.0, "vx": 15.0, "vy": 0.0},
            {"player_id": 102, "is_scoring_team": True, "x": 60.0, "y": 20.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 201, "is_scoring_team": False, "x": 70.0, "y": -18.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
        ],
        puck_xy=(30.0, 0.0),
        frame_idx=1,
        seconds_to_shot=-2.0,
    )
    # Release at t = 0.0 s: attacker 101 skated into open high slot (75, 0) with puck,
    # attacker 102 remained completely stationary at (60, 20) with vx=vy=0.
    f_release = _make_frame(
        [
            {"player_id": 101, "is_scoring_team": True, "x": 75.0, "y": 0.0, "vx": 10.0, "vy": 0.0},
            {"player_id": 102, "is_scoring_team": True, "x": 60.0, "y": 20.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 201, "is_scoring_team": False, "x": 70.0, "y": -18.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
        ],
        puck_xy=(75.0, 0.0),
        frame_idx=2,
        seconds_to_shot=0.0,
    )
    tracking = pd.concat([f_anchor, f_release], ignore_index=True)

    df = attacker_frozen_movement_diagnostic(
        tracking,
        grid,
        q_grid,
        scorer,
        t_anchor_s=-2.0,
        control_params=ControlParams(goalie_policy="exclude"),
    )
    assert len(df) == 2
    assert (df["diagnostic_type"] == DIAGNOSTIC_TYPE).all()
    assert (df["diagnostic_caveat"] == ATTACKER_MOVEMENT_CAVEAT).all()

    row_mover = df.loc[df["player_id"] == 101].iloc[0]
    row_stat = df.loc[df["player_id"] == 102].iloc[0]

    assert row_mover["displacement_ft"] == pytest.approx(45.0, abs=1e-9)
    assert row_mover["delta_self_O_movement"] > 0.0
    assert row_mover["delta_team_O_movement"] > 0.0
    assert row_mover["delta_team_B_slot_movement"] > 0.0
    # Exact identity: team delta == self delta + teammate spillover
    assert row_mover["delta_team_O_movement"] == pytest.approx(
        row_mover["delta_self_O_movement"] + row_mover["delta_teammate_O_spillover"], abs=1e-12
    )

    assert row_stat["displacement_ft"] == pytest.approx(0.0, abs=1e-12)
    assert row_stat["delta_self_O_movement"] == pytest.approx(0.0, abs=1e-12)
    assert row_stat["delta_team_O_movement"] == pytest.approx(0.0, abs=1e-12)
    assert row_stat["delta_team_B_oz_movement"] == pytest.approx(0.0, abs=1e-12)


def test_defender_removal_and_repositioning_sanity(rink_assets):
    """Removing a lane-blocking defender strictly raises opp O_attack and carries caveat."""
    grid, scorer, q_grid = rink_assets

    # At t = -2.0 s, defender 201 is far away at (45, -25); defender 202 is in corner at (85, 30).
    f_anchor = _make_frame(
        [
            {"player_id": 101, "is_scoring_team": True, "x": 62.0, "y": 16.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 102, "is_scoring_team": True, "x": 74.0, "y": -10.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 201, "is_scoring_team": False, "x": 45.0, "y": -25.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 202, "is_scoring_team": False, "x": 85.0, "y": 30.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
        ],
        puck_xy=(62.0, 16.0),
        frame_idx=1,
        seconds_to_shot=-2.0,
    )
    # At release t = 0.0 s, defender 201 stands directly on the passing lane midpoint (68, 3)
    # and in front of the shot lane from (74, -10) -> (89, 0) / (62, 16) -> (89, 0).
    f_release = _make_frame(
        [
            {"player_id": 101, "is_scoring_team": True, "x": 62.0, "y": 16.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 102, "is_scoring_team": True, "x": 74.0, "y": -10.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 201, "is_scoring_team": False, "x": 68.0, "y": 3.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 202, "is_scoring_team": False, "x": 85.0, "y": 30.0, "vx": 0.0, "vy": 0.0},
            {"player_id": 900, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
        ],
        puck_xy=(62.0, 16.0),
        frame_idx=2,
        seconds_to_shot=0.0,
    )
    tracking = pd.concat([f_anchor, f_release], ignore_index=True)
    cp = ControlParams(goalie_policy="exclude")

    rem_df = defender_removal_diagnostic(
        tracking, grid, q_grid, scorer, eval_seconds_to_shot=(0.0,), control_params=cp
    )
    assert len(rem_df) == 2
    assert (rem_df["diagnostic_type"] == DIAGNOSTIC_TYPE).all()
    assert (rem_df["diagnostic_caveat"] == DEFENDER_REMOVAL_CAVEAT).all()

    d201 = rem_df.loc[rem_df["defender_player_id"] == 201].iloc[0]
    assert d201["opp_O_prevented_by_presence"] > 0.0
    assert d201["opp_B_oz_prevented"] > 0.0
    assert d201["opp_B_slot_prevented"] > 0.0
    # Removal deltas are non-additive diagnostics (sum across defenders != O_attack_actual).
    assert not np.isclose(
        rem_df["opp_O_prevented_by_presence"].sum(), d201["O_attack_actual"], atol=1e-4
    )

    # Constant-manpower repositioning diagnostic: frozen_earlier and slot_anchor
    rep_frozen = defender_repositioning_diagnostic(
        tracking, grid, q_grid, scorer, baseline_mode="frozen_earlier", t_anchor_s=-2.0, control_params=cp
    )
    assert len(rep_frozen) == 2
    assert (rep_frozen["diagnostic_type"] == DIAGNOSTIC_TYPE).all()
    assert (rep_frozen["diagnostic_caveat"] == DEFENDER_REPOSITION_CAVEAT).all()
    r201 = rep_frozen.loc[rep_frozen["defender_player_id"] == 201].iloc[0]
    # Moving 201 back to (45, -25) opens up the passing lane & slot, raising opponent O_attack
    assert r201["delta_opp_O_reposition"] > 0.0
    assert r201["delta_opp_B_slot_reposition"] > 0.0

    rep_slot = defender_repositioning_diagnostic(
        tracking, grid, q_grid, scorer, baseline_mode="slot_anchor", control_params=cp
    )
    assert len(rep_slot) == 2
    assert (rep_slot["baseline_mode"] == "slot_anchor").all()


def test_truncated_clip_flag_and_rank_sensitivity(rink_assets):
    """Clips shorter than window_s are retained with is_full_window == False and exact duration."""
    grid, scorer, q_grid = rink_assets

    # Goal 1: full 5.0s window (-5.0 to 0.0 at 0.5s cadence -> 11 frames)
    # Goal 2: truncated 2.0s window (-2.0 to 0.0 at 0.5s cadence -> 5 frames)
    frames = []
    fid = 1
    for gid, offsets in [
        (1, np.round(np.arange(-5.0, 0.01, 0.5), 2)),
        (2, np.round(np.arange(-2.0, 0.01, 0.5), 2)),
    ]:
        for k, sec in enumerate(offsets):
            frames.append(
                _make_frame(
                    [
                        {
                            "player_id": 101,
                            "is_scoring_team": True,
                            "x": 55.0 + 1.5 * k,
                            "y": 5.0 - 0.5 * k,
                            "vx": 4.0,
                            "vy": -1.0,
                        },
                        {
                            "player_id": 102,
                            "is_scoring_team": True,
                            "x": 65.0,
                            "y": -12.0,
                            "vx": 1.0,
                            "vy": 1.0,
                        },
                        {
                            "player_id": 201,
                            "is_scoring_team": False,
                            "x": 76.0,
                            "y": 2.0,
                            "vx": 0.0,
                            "vy": 0.0,
                        },
                        {
                            "player_id": 900,
                            "is_scoring_team": False,
                            "is_goalie": True,
                            "x": 87.0,
                            "y": 0.0,
                        },
                    ],
                    puck_xy=(55.0 + 1.5 * k, 5.0 - 0.5 * k),
                    game_id=1,
                    event_id=gid,
                    frame_idx=fid,
                    seconds_to_shot=float(sec),
                )
            )
            fid += 1

    tracking = pd.concat(frames, ignore_index=True)
    res = compute_buildup_attribution(
        tracking, grid, q_grid, scorer, window_s=5.0, sample_step_s=0.5
    )

    g1 = res.goal_attribution_df.loc[res.goal_attribution_df["event_id"] == 1].iloc[0]
    g2 = res.goal_attribution_df.loc[res.goal_attribution_df["event_id"] == 2].iloc[0]

    assert bool(g1["is_full_window"]) is True
    assert g1["window_cohort"] == "full_window"
    assert g1["observed_window_seconds"] == pytest.approx(5.0, abs=1e-9)

    assert bool(g2["is_full_window"]) is False
    assert g2["window_cohort"] == "truncated_clip"
    assert g2["observed_window_seconds"] == pytest.approx(2.0, abs=1e-9)

    p_g2 = res.player_attribution_df.loc[res.player_attribution_df["event_id"] == 2]
    assert (~p_g2["is_full_window"]).all()
    assert (p_g2["window_cohort"] == "truncated_clip").all()
    assert np.allclose(p_g2["observed_window_seconds"], 2.0, atol=1e-9)

    # Rank sensitivity runs cleanly across 2s, 3s, 5s
    sens = compute_rank_sensitivity(
        res.frame_team_df, res.frame_player_df, windows=(2.0, 3.0, 5.0), min_player_buildups=1
    )
    assert sens["window_cohort_counts"]["5s"]["n_full_window"] == 1
    assert sens["window_cohort_counts"]["5s"]["n_truncated_clip"] == 1
    assert sens["window_cohort_counts"]["2s"]["n_full_window"] == 2


def test_missing_puck_frame_skipped_cleanly(rink_assets):
    """Frames missing a puck row are skipped cleanly without breaking buildup additivity."""
    grid, scorer, q_grid = rink_assets
    f_bad = _make_frame(
        [
            {"player_id": 101, "is_scoring_team": True, "x": 60.0, "y": 0.0},
            {"player_id": 201, "is_scoring_team": False, "x": 75.0, "y": 0.0},
        ],
        puck_xy=(60.0, 0.0),
        frame_idx=1,
        seconds_to_shot=-5.0,
    )
    f_bad = f_bad.loc[f_bad["entity_type"] != "puck"].copy()
    f_good_1 = _make_frame(
        [
            {"player_id": 101, "is_scoring_team": True, "x": 68.0, "y": 0.0},
            {"player_id": 201, "is_scoring_team": False, "x": 78.0, "y": 5.0},
        ],
        puck_xy=(68.0, 0.0),
        frame_idx=2,
        seconds_to_shot=-2.0,
    )
    f_good_2 = _make_frame(
        [
            {"player_id": 101, "is_scoring_team": True, "x": 72.0, "y": 0.0},
            {"player_id": 201, "is_scoring_team": False, "x": 78.0, "y": 5.0},
        ],
        puck_xy=(72.0, 0.0),
        frame_idx=3,
        seconds_to_shot=0.0,
    )
    res = compute_buildup_attribution(
        pd.concat([f_bad, f_good_1, f_good_2], ignore_index=True),
        grid,
        q_grid,
        scorer,
        window_s=5.0,
        sample_step_s=0.5,
    )
    g = res.goal_attribution_df.iloc[0]
    assert int(g["n_frames_sampled"]) == 2
    assert float(g["observed_window_seconds"]) == pytest.approx(2.0, abs=1e-9)
    assert bool(g["is_full_window"]) is False
    assert res.max_mean_additivity_error_O <= 1e-11
    assert res.max_mean_additivity_error_B <= 1e-11
