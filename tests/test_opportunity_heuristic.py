"""Unit tests for deterministic geometric access heuristic F_i^heur and O_A^heur."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ice_control.opportunity import (
    HeuristicParams,
    classify_possession,
    lane_clearance,
    marking_clearance,
    point_to_segment_distances,
    score_frame_opportunity,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer


@pytest.fixture(scope="module")
def xg_scorer() -> HypotheticalXGScorer:
    return HypotheticalXGScorer()


def _make_frame(
    players: list[dict],
    puck_xy: tuple[float, float],
    *,
    game_id: int = 1,
    event_id: int = 1,
    frame_idx: int = 0,
) -> pd.DataFrame:
    rows = []
    for idx, p in enumerate(players):
        rows.append(
            {
                "game_id": game_id,
                "event_id": event_id,
                "frame_idx": frame_idx,
                "entity_id": p.get("entity_id", idx + 1),
                "player_id": p.get("player_id", 100 + idx + 1),
                "entity_type": "player",
                "is_scoring_team": bool(p["is_scoring_team"]),
                "is_goalie": bool(p.get("is_goalie", False)),
                "is_scorer": bool(p.get("is_scorer", False)),
                "is_assist1": bool(p.get("is_assist1", False)),
                "shot_type": p.get("shot_type", "wrist"),
                "shot_made": p.get("shot_made", 1),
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
            "entity_id": 999,
            "player_id": -1,
            "entity_type": "puck",
            "is_scoring_team": pd.NA,
            "is_goalie": pd.NA,
            "is_scorer": pd.NA,
            "is_assist1": pd.NA,
            "shot_type": pd.NA,
            "shot_made": pd.NA,
            "x_att": float(puck_xy[0]),
            "y_att": float(puck_xy[1]),
            "vx": 0.0,
            "vy": 0.0,
        }
    )
    return pd.DataFrame(rows)


def test_point_to_segment_distances_and_helpers():
    pts = np.array(
        [
            [0.0, 0.0],   # segment start
            [5.0, 3.0],   # interior perpendicular 3.0
            [12.0, 0.0],  # past end -> clamped distance 2.0, s = 1.2
            [-3.0, 4.0],  # before start -> clamped distance 5.0, s = -0.3
        ]
    )
    d, s = point_to_segment_distances(pts, np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    assert np.allclose(d, [0.0, 3.0, 2.0, 5.0], atol=1e-12)
    assert np.allclose(s, [0.0, 0.5, 1.2, -0.3], atol=1e-12)

    # Interior-only filtering ignores defenders behind start (s < 0.05) or past end (s > 0.95).
    c_outside = lane_clearance(
        np.array([0.0, 0.0]),
        np.array([20.0, 0.0]),
        np.array([[-2.0, 0.0], [21.0, 0.0]]),
        np.zeros((2, 2)),
        lane_width_ft=4.0,
        puck_speed_fps=65.0,
        max_lead_s=0.35,
    )
    assert c_outside == pytest.approx(1.0, abs=1e-12)

    # Marking clearance limits: 0.25 at zero separation, 1.0 when no defenders.
    assert marking_clearance(np.array([70.0, 0.0]), np.empty((0, 2)), 5.0) == pytest.approx(1.0)
    assert marking_clearance(np.array([70.0, 0.0]), np.array([[70.0, 0.0]]), 5.0) == pytest.approx(
        0.25
    )


def test_classify_possession_skaters_only_and_margin():
    params = HeuristicParams()
    puck = np.array([65.0, 0.0])

    # Clear attacker possession within 5 ft and >= 1 ft closer than defender.
    state, idx = classify_possession(
        puck, np.array([[67.0, 0.0], [50.0, 15.0]]), np.array([[69.0, 0.0]]), params
    )
    assert state == "attack_possessed"
    assert idx == 0

    # Contested within margin -> loose_or_contested.
    state_cont, idx_cont = classify_possession(
        puck, np.array([[67.0, 0.0]]), np.array([[67.5, 0.0]]), params
    )
    assert state_cont == "loose_or_contested"
    assert idx_cont is None

    # Clear defender possession.
    state_def, idx_def = classify_possession(
        puck, np.array([[72.0, 0.0]]), np.array([[66.5, 0.0]]), params
    )
    assert state_def == "defend_possessed"
    assert idx_def is None

    # Goalies are excluded by score_frame_opportunity even if goalie sits right on the puck.
    frame = _make_frame(
        [
            {"player_id": 1, "is_scoring_team": True, "is_goalie": True, "x": 65.0, "y": 0.0},
            {"player_id": 2, "is_scoring_team": True, "x": 75.0, "y": 10.0},
            {"player_id": 3, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
            {"player_id": 4, "is_scoring_team": False, "x": 75.0, "y": -10.0},
        ],
        puck_xy=(65.0, 0.0),
    )
    res = score_frame_opportunity(frame, HypotheticalXGScorer())
    assert res.possession_state == "loose_or_contested"
    assert res.carrier_player_id is None
    assert 1 not in res.player_table["player_id"].tolist()


def test_probability_and_additivity_invariants(xg_scorer: HypotheticalXGScorer):
    frame = _make_frame(
        [
            {"player_id": 10, "is_scoring_team": True, "x": 65.0, "y": 10.0},
            {"player_id": 11, "is_scoring_team": True, "x": 72.0, "y": -8.0},
            {"player_id": 12, "is_scoring_team": True, "x": 50.0, "y": 20.0},
            {"player_id": 13, "is_scoring_team": True, "x": 93.0, "y": 3.0},   # behind net
            {"player_id": 14, "is_scoring_team": True, "x": -15.0, "y": 0.0},  # defensive half
            {"player_id": 20, "is_scoring_team": False, "x": 74.0, "y": 2.0, "vx": -5.0, "vy": -3.0},
            {"player_id": 21, "is_scoring_team": False, "x": 60.0, "y": -15.0},
            {"player_id": 22, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
        ],
        puck_xy=(65.5, 10.2),
    )
    res = score_frame_opportunity(frame, xg_scorer)
    tbl = res.player_table

    assert np.all((tbl["F_i"] >= 0.0) & (tbl["F_i"] <= 1.0))
    assert float(tbl["F_i"].sum()) == pytest.approx(res.F_attack_total, abs=1e-12)
    assert res.F_attack_total + res.F_other_or_no_shot == pytest.approx(1.0, abs=1e-12)
    assert float(tbl["O_i"].sum()) == pytest.approx(res.O_attack, abs=1e-12)
    assert float(tbl["P_cond_shooter"].sum()) == pytest.approx(1.0, abs=1e-12)

    # All-ineligible attackers edge case: sum(F_i) == 0, F_other == 1, P_cond == 0.
    inelig_frame = _make_frame(
        [
            {"player_id": 13, "is_scoring_team": True, "x": 93.0, "y": 3.0},
            {"player_id": 14, "is_scoring_team": True, "x": -15.0, "y": 0.0},
            {"player_id": 20, "is_scoring_team": False, "x": 74.0, "y": 2.0},
        ],
        puck_xy=(74.0, 2.0),
    )
    res_inelig = score_frame_opportunity(inelig_frame, xg_scorer)
    assert res_inelig.F_attack_total == pytest.approx(0.0, abs=1e-12)
    assert res_inelig.F_other_or_no_shot == pytest.approx(1.0, abs=1e-12)
    assert res_inelig.O_attack == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(res_inelig.player_table["P_cond_shooter"], 0.0)


def test_canonical_tactical_scenarios(xg_scorer: HypotheticalXGScorer):
    # Base scenario: Carrier at (62, 18), Receiver at (72, -12), Goalie at (87, 0).
    base_players = [
        {"player_id": 1, "is_scoring_team": True, "x": 62.0, "y": 18.0},   # carrier
        {"player_id": 2, "is_scoring_team": True, "x": 72.0, "y": -12.0},  # receiver
        {"player_id": 9, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
    ]

    # 1 & 2. Open receiver vs. equidistant marked receiver.
    open_frame = _make_frame(
        base_players + [{"player_id": 20, "is_scoring_team": False, "x": 50.0, "y": 30.0}],
        puck_xy=(62.0, 18.0),
    )
    marked_frame = _make_frame(
        base_players + [{"player_id": 20, "is_scoring_team": False, "x": 72.0, "y": -13.5}],
        puck_xy=(62.0, 18.0),
    )
    res_open = score_frame_opportunity(open_frame, xg_scorer)
    res_marked = score_frame_opportunity(marked_frame, xg_scorer)

    f_open = float(res_open.player_table.set_index("player_id").loc[2, "F_i"])
    f_marked = float(res_marked.player_table.set_index("player_id").loc[2, "F_i"])
    m_open = float(res_open.player_table.set_index("player_id").loc[2, "marking_clearance"])
    m_marked = float(res_marked.player_table.set_index("player_id").loc[2, "marking_clearance"])
    assert m_open > m_marked
    assert f_open > f_marked

    # 3. Open passing lane vs. blocked passing lane (defender at midpoint (67, 3)).
    blocked_frame = _make_frame(
        base_players + [{"player_id": 20, "is_scoring_team": False, "x": 67.0, "y": 3.0}],
        puck_xy=(62.0, 18.0),
    )
    res_blocked = score_frame_opportunity(blocked_frame, xg_scorer)
    f_blocked = float(res_blocked.player_table.set_index("player_id").loc[2, "F_i"])
    p_open = float(res_open.player_table.set_index("player_id").loc[2, "pass_lane_clearance"])
    p_blocked = float(res_blocked.player_table.set_index("player_id").loc[2, "pass_lane_clearance"])
    assert p_blocked < 0.05
    assert p_open > p_blocked
    assert f_open > f_blocked

    # 4. Defender moving INTO passing lane lowers pass_lane_clearance vs moving AWAY.
    moving_into = _make_frame(
        base_players
        + [{"player_id": 20, "is_scoring_team": False, "x": 69.0, "y": 3.0, "vx": -5.0, "vy": 0.0}],
        puck_xy=(62.0, 18.0),
    )
    moving_away = _make_frame(
        base_players
        + [{"player_id": 20, "is_scoring_team": False, "x": 69.0, "y": 3.0, "vx": 5.0, "vy": 0.0}],
        puck_xy=(62.0, 18.0),
    )
    p_into = float(
        score_frame_opportunity(moving_into, xg_scorer)
        .player_table.set_index("player_id")
        .loc[2, "pass_lane_clearance"]
    )
    p_away = float(
        score_frame_opportunity(moving_away, xg_scorer)
        .player_table.set_index("player_id")
        .loc[2, "pass_lane_clearance"]
    )
    assert p_into < p_away

    # 5. Behind-net (x_att > 89) and defensive-half (x_att < 0) attackers get F_i == 0, O_i == 0.
    inelig_check = _make_frame(
        [
            {"player_id": 1, "is_scoring_team": True, "x": 65.0, "y": 10.0},
            {"player_id": 2, "is_scoring_team": True, "x": 93.0, "y": 2.0},
            {"player_id": 3, "is_scoring_team": True, "x": -10.0, "y": 0.0},
            {"player_id": 20, "is_scoring_team": False, "x": 75.0, "y": -5.0},
        ],
        puck_xy=(65.0, 10.0),
    )
    tbl_inelig = score_frame_opportunity(inelig_check, xg_scorer).player_table.set_index("player_id")
    for pid in (2, 3):
        assert tbl_inelig.loc[pid, "role"] == "ineligible"
        assert np.isnan(tbl_inelig.loc[pid, "q_i"])
        assert tbl_inelig.loc[pid, "F_i"] == 0.0
        assert tbl_inelig.loc[pid, "O_i"] == 0.0

    # 6. Possession state ordering of F_other_or_no_shot:
    # attack_possessed < loose_or_contested < defend_possessed.
    att_poss_frame = _make_frame(
        [
            {"player_id": 1, "is_scoring_team": True, "x": 70.0, "y": 0.0},
            {"player_id": 20, "is_scoring_team": False, "x": 62.0, "y": 0.0},
        ],
        puck_xy=(70.0, 0.0),
    )
    loose_frame = _make_frame(
        [
            {"player_id": 1, "is_scoring_team": True, "x": 70.0, "y": 8.0},
            {"player_id": 20, "is_scoring_team": False, "x": 70.0, "y": -8.0},
        ],
        puck_xy=(70.0, 0.0),
    )
    def_poss_frame = _make_frame(
        [
            {"player_id": 1, "is_scoring_team": True, "x": 76.0, "y": 0.0},
            {"player_id": 20, "is_scoring_team": False, "x": 70.0, "y": 0.0},
        ],
        puck_xy=(70.0, 0.0),
    )
    r_att = score_frame_opportunity(att_poss_frame, xg_scorer)
    r_loose = score_frame_opportunity(loose_frame, xg_scorer)
    r_def = score_frame_opportunity(def_poss_frame, xg_scorer)

    assert r_att.possession_state == "attack_possessed"
    assert r_loose.possession_state == "loose_or_contested"
    assert r_def.possession_state == "defend_possessed"
    assert r_att.F_other_or_no_shot < r_loose.F_other_or_no_shot < r_def.F_other_or_no_shot


def test_y_mirror_symmetry(xg_scorer: HypotheticalXGScorer):
    frame = _make_frame(
        [
            {"player_id": 1, "is_scoring_team": True, "x": 64.0, "y": 14.0, "vx": 3.0, "vy": -4.0},
            {"player_id": 2, "is_scoring_team": True, "x": 73.0, "y": -9.0, "vx": 5.0, "vy": 6.0},
            {"player_id": 3, "is_scoring_team": True, "x": 52.0, "y": -20.0, "vx": 1.0, "vy": 2.0},
            {"player_id": 20, "is_scoring_team": False, "x": 69.0, "y": 2.5, "vx": -4.0, "vy": -5.0},
            {"player_id": 21, "is_scoring_team": False, "x": 76.0, "y": -6.0, "vx": 2.0, "vy": 3.0},
            {"player_id": 22, "is_scoring_team": False, "is_goalie": True, "x": 87.5, "y": 0.5},
        ],
        puck_xy=(64.5, 13.8),
    )
    mirrored = frame.copy()
    mirrored["y_att"] = -mirrored["y_att"]
    mirrored["vy"] = -mirrored["vy"]

    res1 = score_frame_opportunity(frame, xg_scorer)
    res2 = score_frame_opportunity(mirrored, xg_scorer)

    assert res1.possession_state == res2.possession_state
    assert res1.carrier_player_id == res2.carrier_player_id
    for col in ("F_i", "pass_lane_clearance", "shot_lane_clearance", "marking_clearance"):
        assert np.allclose(res1.player_table[col], res2.player_table[col], atol=1e-12)


def test_zero_outcome_scorer_leakage(xg_scorer: HypotheticalXGScorer):
    frame = _make_frame(
        [
            {
                "player_id": 1,
                "is_scoring_team": True,
                "is_scorer": True,
                "is_assist1": False,
                "shot_type": "wrist",
                "shot_made": 1,
                "x": 64.0,
                "y": 12.0,
            },
            {
                "player_id": 2,
                "is_scoring_team": True,
                "is_scorer": False,
                "is_assist1": True,
                "shot_type": "wrist",
                "shot_made": 1,
                "x": 74.0,
                "y": -8.0,
            },
            {"player_id": 20, "is_scoring_team": False, "x": 70.0, "y": 1.0, "vx": -3.0, "vy": -2.0},
        ],
        puck_xy=(64.5, 11.8),
    )
    mutated = frame.copy()
    mutated["is_scorer"] = False
    mutated.loc[mutated["player_id"] == 2, "is_scorer"] = True
    mutated["is_assist1"] = False
    mutated["shot_type"] = "slap"
    mutated["shot_made"] = 0

    res1 = score_frame_opportunity(frame, xg_scorer)
    res2 = score_frame_opportunity(mutated, xg_scorer)

    assert np.array_equal(res1.player_table["F_i"].to_numpy(), res2.player_table["F_i"].to_numpy())
    assert np.array_equal(res1.player_table["O_i"].to_numpy(), res2.player_table["O_i"].to_numpy())
