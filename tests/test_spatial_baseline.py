"""Unit tests for xG-weighted spatial baseline metrics and buildup evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ice_control.control import (
    ControlParams,
    ControlResult,
    RinkGrid,
    build_rink_grid,
    geometric_control,
    tti_control,
)
from ice_control.spatial import (
    REGIONS,
    build_grid_xg_weights,
    compute_frame_spatial_baseline,
    evaluate_buildup_spatial_baseline,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "statsyuk"


def _make_synthetic_grid() -> RinkGrid:
    """Create a 4-cell synthetic grid spanning shootable OZ, slot, and home plate."""
    # Cells:
    # 0: slot + home_plate + shootable_oz, area = 1.0
    # 1: home_plate + shootable_oz (outside slot), area = 2.0
    # 2: outer shootable_oz only, area = 3.0
    # 3: behind net (not in shootable_oz), area = 4.0
    xs = np.array([75.0, 60.0, 35.0, 95.0], dtype=np.float64)
    ys = np.array([0.0, 5.0, 30.0, 0.0], dtype=np.float64)
    return RinkGrid(
        resolution_ft=1.0,
        cell_id=np.arange(4, dtype=np.int64),
        x=xs,
        y=ys,
        area_sqft=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        in_offensive_zone=np.array([True, True, True, True]),
        in_shootable_oz=np.array([True, True, True, False]),
        behind_net=np.array([False, False, False, True]),
        in_slot=np.array([True, False, False, False]),
        in_home_plate=np.array([True, True, False, False]),
        xs=xs,
        ys=np.array([0.0, 5.0, 30.0], dtype=np.float64),
        grid_mask=np.ones((3, 4), dtype=bool),
    )


def _make_control_result_from_players(
    player_control: np.ndarray,
    is_scoring_team: np.ndarray,
    is_goalie: np.ndarray | None = None,
    model_name: str = "synthetic",
) -> ControlResult:
    """Construct a minimal valid ControlResult from a (N_players, N_cells) control matrix."""
    n_players, n_cells = player_control.shape
    if is_goalie is None:
        is_goalie = np.zeros(n_players, dtype=bool)
    attack = player_control[is_scoring_team].sum(axis=0)
    defend = player_control[~is_scoring_team].sum(axis=0)
    residual = np.maximum(0.0, 1.0 - attack - defend)
    return ControlResult(
        model_name=model_name,
        player_control=player_control,
        attack_control=attack,
        defend_control=defend,
        residual_prob=residual,
        player_ids=np.arange(100, 100 + n_players, dtype=np.int64),
        entity_ids=np.arange(1, 1 + n_players, dtype=np.int64),
        is_scoring_team=is_scoring_team,
        is_goalie=is_goalie,
        C_attack_rink=0.0,
        C_attack_oz=0.0,
        C_attack_shootable_oz=0.0,
        C_attack_slot=0.0,
        C_attack_home_plate=0.0,
        C_attack_puck=0.0,
        C_defend_puck=0.0,
        residual_puck=0.0,
        max_residual_prob=float(residual.max()) if n_cells else 0.0,
        mean_residual_prob=float(residual.mean()) if n_cells else 0.0,
        converged=True,
        n_steps_run=1,
        player_shares=pd.DataFrame(),
    )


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


def test_hand_calculated_discrete_integrals():
    """Verify exact B_attack, avg_q_controlled, danger_share, and B_i against hand fractions."""
    grid = _make_synthetic_grid()
    q_grid = np.array([0.4, 0.2, 0.1, np.nan], dtype=np.float64)
    # 3 players: 2 attacking, 1 defending
    player_control = np.array(
        [
            [0.5, 0.25, 0.0, 1.0],   # attacker 0
            [0.25, 0.25, 0.5, 0.0],  # attacker 1
            [0.25, 0.5, 0.25, 0.0],  # defender 0
        ],
        dtype=np.float64,
    )
    is_scoring = np.array([True, True, False])
    ctrl = _make_control_result_from_players(player_control, is_scoring)
    res = compute_frame_spatial_baseline(ctrl, grid, q_grid)

    # Shootable OZ cells = {0, 1, 2}, areas = {1, 2, 3}, sum a = 6
    # C_attack = [0.75, 0.50, 0.50], C_defend = [0.25, 0.50, 0.25], q = [0.4, 0.2, 0.1]
    # B_attack_num = 1*0.75*0.4 + 2*0.5*0.2 + 3*0.5*0.1 = 0.30 + 0.20 + 0.15 = 0.65
    # B_defend_num = 1*0.25*0.4 + 2*0.5*0.2 + 3*0.25*0.1 = 0.10 + 0.20 + 0.075 = 0.375
    # C_attack_area = 1*0.75 + 2*0.5 + 3*0.5 = 0.75 + 1.0 + 1.5 = 3.25
    # total_q_area = 1*0.4 + 2*0.2 + 3*0.1 = 1.1
    assert res.B_attack_shootable_oz == pytest.approx(0.65 / 6.0, abs=1e-12)
    assert res.B_defend_shootable_oz == pytest.approx(0.375 / 6.0, abs=1e-12)
    assert res.total_xg_density_shootable_oz == pytest.approx(1.1 / 6.0, abs=1e-12)
    assert res.C_attack_shootable_oz == pytest.approx(3.25 / 6.0, abs=1e-12)
    assert res.avg_q_controlled_attack_shootable_oz == pytest.approx(0.65 / 3.25, abs=1e-12)
    assert res.danger_share_attack_shootable_oz == pytest.approx(0.65 / (0.65 + 0.375), abs=1e-12)

    # Home plate cells = {0, 1}, areas = {1, 2}, sum a = 3
    # B_attack_hp = (0.30 + 0.20) / 3 = 0.5 / 3
    assert res.B_attack_home_plate == pytest.approx(0.5 / 3.0, abs=1e-12)
    assert res.avg_q_controlled_attack_home_plate == pytest.approx(0.5 / 1.75, abs=1e-12)

    # Slot cell = {0}, area = 1
    assert res.B_attack_slot == pytest.approx(0.30, abs=1e-12)
    assert res.avg_q_controlled_attack_slot == pytest.approx(0.4, abs=1e-12)

    # Player components in shootable_oz:
    # Attacker 0: (1*0.5*0.4 + 2*0.25*0.2 + 3*0*0.1) / 6 = (0.20 + 0.10) / 6 = 0.30 / 6 = 0.05
    # Attacker 1: (1*0.25*0.4 + 2*0.25*0.2 + 3*0.5*0.1) / 6 = (0.10 + 0.10 + 0.15) / 6 = 0.35 / 6
    # Defender 0: 0.375 / 6
    ps = res.player_shares
    assert ps["B_i_shootable_oz"].iloc[0] == pytest.approx(0.30 / 6.0, abs=1e-12)
    assert ps["B_i_shootable_oz"].iloc[1] == pytest.approx(0.35 / 6.0, abs=1e-12)
    assert ps["B_i_shootable_oz"].iloc[2] == pytest.approx(0.375 / 6.0, abs=1e-12)

    # Weighted surface is NaN behind net (cell 3)
    assert np.isnan(res.weighted_attack_surface[3])
    assert res.weighted_attack_surface[0] == pytest.approx(0.75 * 0.4, abs=1e-12)


def test_exact_player_to_team_additivity():
    """Verify sum(B_i_attack) == B_attack and sum(B_i_defend) == B_defend across all regions."""
    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer(MODEL_DIR)
    q_grid = build_grid_xg_weights(grid, scorer)

    frame = _make_frame(
        players=[
            {"is_scoring_team": True, "x": 72.0, "y": 4.0, "vx": 8.0, "vy": -2.0},
            {"is_scoring_team": True, "x": 58.0, "y": -14.0, "vx": 5.0, "vy": 3.0},
            {"is_scoring_team": True, "x": 38.0, "y": 20.0, "vx": 1.0, "vy": 0.0},
            {"is_scoring_team": False, "x": 78.0, "y": -3.0, "vx": -4.0, "vy": 2.0},
            {"is_scoring_team": False, "x": 65.0, "y": 15.0, "vx": 0.0, "vy": -3.0},
            {"is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
        ],
        puck_xy=(70.0, 2.0),
    )

    for fn in (tti_control, geometric_control):
        ctrl = fn(frame, grid, ControlParams())
        base = compute_frame_spatial_baseline(ctrl, grid, q_grid)
        assert base.max_additivity_error <= 1e-12
        ps = base.player_shares
        atk = ps["is_scoring_team"]
        for region in REGIONS:
            assert float(ps.loc[atk, f"B_i_{region}"].sum()) == pytest.approx(
                getattr(base, f"B_attack_{region}"), abs=1e-12
            )
            assert float(ps.loc[~atk, f"B_i_{region}"].sum()) == pytest.approx(
                getattr(base, f"B_defend_{region}"), abs=1e-12
            )


def test_amount_vs_average_quality_opposite_ranking():
    """Frame A controls tiny high-slot pocket; Frame B controls broad outer OZ -> opposite ranks."""
    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer(MODEL_DIR)
    q_grid = build_grid_xg_weights(grid, scorer)

    # Frame A: Attack controls 2 high-slot cells near net, Defend controls everything else.
    # High avg_q_controlled, small B_attack amount.
    high_slot_cells = grid.in_slot & (grid.x >= 77.5) & (np.abs(grid.y) <= 5.0)
    assert high_slot_cells.sum() >= 2
    pc_a = np.zeros((2, grid.n_cells), dtype=np.float64)
    pc_a[0, high_slot_cells] = 1.0
    pc_a[1, ~high_slot_cells] = 1.0
    res_a = compute_frame_spatial_baseline(
        _make_control_result_from_players(pc_a, np.array([True, False])), grid, q_grid
    )

    # Frame B: Attack controls all outer shootable_oz (outside home_plate), Defend controls home_plate.
    # Much larger B_attack amount, lower avg_q_controlled.
    outer_oz_cells = grid.in_shootable_oz & (~grid.in_home_plate)
    assert outer_oz_cells.sum() > 100
    pc_b = np.zeros((2, grid.n_cells), dtype=np.float64)
    pc_b[0, outer_oz_cells] = 1.0
    pc_b[1, ~outer_oz_cells] = 1.0
    res_b = compute_frame_spatial_baseline(
        _make_control_result_from_players(pc_b, np.array([True, False])), grid, q_grid
    )

    assert res_a.avg_q_controlled_attack_shootable_oz > res_b.avg_q_controlled_attack_shootable_oz
    assert res_a.B_attack_shootable_oz < res_b.B_attack_shootable_oz


def test_zero_controlled_area_edge_case():
    """avg_q_controlled returns NaN cleanly when a team controls zero area."""
    grid = _make_synthetic_grid()
    q_grid = np.array([0.4, 0.2, 0.1, np.nan], dtype=np.float64)
    player_control = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],  # attacking team controls nothing
            [1.0, 1.0, 1.0, 1.0],  # defending team controls everything
        ],
        dtype=np.float64,
    )
    ctrl = _make_control_result_from_players(player_control, np.array([True, False]))
    res = compute_frame_spatial_baseline(ctrl, grid, q_grid)

    for region in REGIONS:
        assert getattr(res, f"B_attack_{region}") == 0.0
        assert getattr(res, f"C_attack_{region}") == 0.0
        assert np.isnan(getattr(res, f"avg_q_controlled_attack_{region}"))
        assert getattr(res, f"danger_share_attack_{region}") == 0.0
        assert np.isfinite(getattr(res, f"avg_q_controlled_defend_{region}"))


def test_prerelease_isolation_ignores_post_release():
    """evaluate_buildup_spatial_baseline must ignore all seconds_to_shot > 0 rows."""
    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer(MODEL_DIR)
    q_grid = build_grid_xg_weights(grid, scorer)

    frames = []
    # Pre-release frames at -1.0, -0.5, 0.0
    for idx, sec in enumerate([-1.0, -0.5, 0.0]):
        frames.append(
            _make_frame(
                players=[
                    {"is_scoring_team": True, "x": 65.0 + idx, "y": 0.0, "vx": 5.0, "vy": 0.0},
                    {"is_scoring_team": False, "x": 75.0, "y": 5.0, "vx": 0.0, "vy": 0.0},
                ],
                puck_xy=(65.0 + idx, 0.0),
                frame_idx=idx,
                seconds_to_shot=sec,
            )
        )
    # Post-release frames at +0.5, +1.0 with extreme coordinates
    for offset, sec in enumerate([0.5, 1.0], start=3):
        frames.append(
            _make_frame(
                players=[
                    {"is_scoring_team": True, "x": 88.0, "y": 0.0, "vx": 20.0, "vy": 0.0},
                    {"is_scoring_team": False, "x": -80.0, "y": -30.0, "vx": 0.0, "vy": 0.0},
                ],
                puck_xy=(88.0, 0.0),
                frame_idx=offset,
                seconds_to_shot=sec,
            )
        )
    full_df = pd.concat(frames, ignore_index=True)
    pre_only_df = full_df.loc[full_df["seconds_to_shot"] <= 0.0].copy()

    f_full, p_full, g_full = evaluate_buildup_spatial_baseline(
        full_df, grid, q_grid, model="tti", window_seconds=5.0, sample_step_seconds=0.5
    )
    f_pre, p_pre, g_pre = evaluate_buildup_spatial_baseline(
        pre_only_df, grid, q_grid, model="tti", window_seconds=5.0, sample_step_seconds=0.5
    )

    assert len(f_full) == 3
    assert (f_full["seconds_to_shot"] <= 0.0).all()
    assert int(g_full["n_frames_sampled"].iloc[0]) == 3
    assert float(g_full["observed_window_seconds"].iloc[0]) == pytest.approx(1.0)
    pd.testing.assert_frame_equal(f_full, f_pre)
    pd.testing.assert_frame_equal(p_full, p_pre)
    pd.testing.assert_frame_equal(g_full, g_pre)


def test_grid_to_xg_alignment_5ft():
    """All 219 in_shootable_oz cells on 5-ft grid receive finite q strictly in (0, 1)."""
    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer(MODEL_DIR)
    q_grid = build_grid_xg_weights(grid, scorer)

    assert int(grid.in_shootable_oz.sum()) == 219
    q_oz = q_grid[grid.in_shootable_oz]
    assert np.all(np.isfinite(q_oz))
    assert np.all((q_oz > 0.0) & (q_oz < 1.0))
    assert np.all(np.isnan(q_grid[grid.behind_net]))
    assert np.all(np.isnan(q_grid[grid.x < 0.0]))
