"""Unit tests for rink grid, causal velocity estimation, and unweighted ice control."""

import numpy as np
import pandas as pd
import pytest

from ice_control.control import (
    ControlParams,
    build_rink_grid,
    estimate_velocities,
    evaluate_frames,
    geometric_control,
    in_home_plate_mask,
    in_rink_mask,
    tti_control,
)


def _make_tracking_track(
    xs: list[float],
    ys: list[float],
    timestamps: list[int],
    *,
    game_id: int = 1,
    event_id: int = 10,
    entity_id: int = 101,
    entity_type: str = "player",
    is_goalie: bool = False,
    is_scoring_team: bool = True,
) -> pd.DataFrame:
    n = len(xs)
    return pd.DataFrame(
        {
            "game_id": [game_id] * n,
            "event_id": [event_id] * n,
            "frame_idx": list(range(n)),
            "time_stamp": timestamps,
            "entity_id": [entity_id] * n,
            "player_id": [entity_id if entity_type == "player" else -1] * n,
            "entity_type": [entity_type] * n,
            "is_goalie": [is_goalie] * n,
            "is_scoring_team": [is_scoring_team] * n,
            "x_att": xs,
            "y_att": ys,
        }
    )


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
                "player_id": p.get("player_id", idx + 1),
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


def test_grid_mask_and_regions():
    grid5 = build_rink_grid(5.0)
    assert grid5.resolution_ft == 5.0
    assert np.all(grid5.area_sqft == 25.0)
    assert grid5.total_area_sqft == pytest.approx(grid5.n_cells * 25.0)

    # Corners outside rounded rink boundary must be excluded.
    corner_points = [(97.5, 40.0), (97.5, -40.0), (-97.5, 40.0), (-97.5, -40.0)]
    for cx, cy in corner_points:
        assert not bool(in_rink_mask(cx, cy))
        assert not np.any((grid5.x == cx) & (grid5.y == cy))

    # Center and net-front points inside.
    assert bool(in_rink_mask(0.0, 0.0))
    assert bool(in_rink_mask(85.0, 0.0))

    # Region mask consistency.
    assert np.all(grid5.in_shootable_oz <= grid5.in_offensive_zone)
    assert np.all(~(grid5.in_shootable_oz & grid5.behind_net))
    assert np.all(grid5.x[grid5.behind_net] > 89.0)
    assert np.all(grid5.in_slot <= grid5.in_shootable_oz)
    assert bool(in_home_plate_mask(np.array([75.0]), np.array([0.0]))[0])
    assert not bool(in_home_plate_mask(np.array([75.0]), np.array([30.0]))[0])

    # 2 ft grid is also symmetric in y.
    grid2 = build_rink_grid(2.0)
    assert grid2.n_cells > grid5.n_cells
    assert np.allclose(grid2.ys, -grid2.ys[::-1])


def test_strict_causality_no_future_leakage():
    xs = [0.0, 2.0, 4.1, 6.3, 8.2, 10.5, 12.1]
    ys = [1.0, 1.5, 2.0, 2.4, 2.9, 3.3, 3.9]
    ts = [100, 101, 102, 103, 104, 105, 106]
    base = _make_tracking_track(xs, ys, ts)
    # Shuffle row order to ensure ordering does not affect causality.
    shuffled = base.sample(frac=1.0, random_state=42)
    out_base = estimate_velocities(shuffled, window_frames=4).sort_values("frame_idx")

    # Mutate future frames t' > 3 dramatically (huge teleport + timestamp gap).
    mutated = base.copy()
    mutated.loc[mutated["frame_idx"] > 3, "x_att"] = [99.0, -90.0, 80.0]
    mutated.loc[mutated["frame_idx"] > 3, "y_att"] = [-40.0, 35.0, -30.0]
    mutated.loc[mutated["frame_idx"] > 3, "time_stamp"] = [104, 150, 151]
    out_mut = estimate_velocities(mutated, window_frames=4).sort_values("frame_idx")

    # Also test truncating future frames t' > 3 entirely.
    truncated = base.loc[base["frame_idx"] <= 3].copy()
    out_trunc = estimate_velocities(truncated, window_frames=4).sort_values("frame_idx")

    cols = [
        "vx",
        "vy",
        "speed",
        "vx_raw",
        "vy_raw",
        "speed_raw",
        "velocity_segment_start",
        "speed_clamped",
    ]
    pre_base = out_base.loc[out_base["frame_idx"] <= 3, cols].to_numpy()
    pre_mut = out_mut.loc[out_mut["frame_idx"] <= 3, cols].to_numpy()
    pre_trunc = out_trunc.loc[out_trunc["frame_idx"] <= 3, cols].to_numpy()

    assert np.array_equal(pre_base, pre_mut)
    assert np.array_equal(pre_base, pre_trunc)


def test_gap_handling_nonuniform_dt_and_clamping():
    # Frames 0..2: dt = 0.1s at 10 ft/s in +x
    # Frame 3: dt = 0.2s (diff=2 <= 0.25s, still contiguous) at 10 ft/s -> +2.0 ft
    # Frame 4: dt = 0.5s (diff=5 > 0.25s, gap!) with huge jump -> MUST reset velocity to 0
    # Frame 5: dt = 0.1s after gap, huge jump (10 ft in 0.1s = 100 ft/s) -> clamped to 36 ft/s
    xs = [0.0, 1.0, 2.0, 4.0, 50.0, 60.0]
    ys = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ts = [10, 11, 12, 14, 19, 20]
    df = _make_tracking_track(xs, ys, ts)
    out = estimate_velocities(df, window_frames=4, max_skater_speed_fps=36.0)

    assert bool(out.loc[0, "velocity_segment_start"]) is True
    assert out.loc[0, "speed"] == 0.0

    # Contiguous frames 1..3 should preserve exact constant 10.0 ft/s speed even across dt=0.2s.
    assert bool(out.loc[3, "velocity_segment_start"]) is False
    assert out.loc[3, "dt_s"] == pytest.approx(0.2)
    assert out.loc[3, "vx_raw"] == pytest.approx(10.0)
    assert out.loc[3, "vx"] == pytest.approx(10.0, abs=1e-12)

    # Gap at frame 4 must start a new segment and NOT differentiate across the 46 ft jump.
    assert bool(out.loc[4, "velocity_segment_start"]) is True
    assert np.isnan(out.loc[4, "dt_s"])
    assert out.loc[4, "vx_raw"] == 0.0
    assert out.loc[4, "vx"] == 0.0

    # Frame 5 is 100 ft/s > 36 ft/s -> clamped to 36 ft/s while preserving raw speed.
    assert out.loc[5, "vx_raw"] == pytest.approx(100.0)
    assert bool(out.loc[5, "speed_clamped"]) is True
    assert out.loc[5, "speed"] == pytest.approx(36.0)
    assert out.loc[5, "vx"] == pytest.approx(36.0)


def test_boundedness_overshoot_guard_and_reconciliation():
    grid = build_rink_grid(5.0)
    # Cluster 8 players on the same spot so raw sum(f_i * lambda * dt) > 1.0, exercising overshoot guard.
    players = [
        {"x": 60.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": i < 4}
        for i in range(8)
    ]
    frame = _make_frame(players, puck_xy=(60.0, 0.0))

    for res in (
        geometric_control(frame, grid),
        tti_control(frame, grid, ControlParams(lambda_control=4.3, dt_int=0.05)),
    ):
        assert np.all(res.player_control >= 0.0)
        assert np.all(res.player_control <= 1.0)
        total = res.player_control.sum(axis=0)
        assert np.all(total <= 1.0 + 1e-12)
        assert np.allclose(total + res.residual_prob, 1.0, atol=1e-9)
        assert res.C_attack_puck + res.C_defend_puck + res.residual_puck == pytest.approx(
            1.0, abs=1e-9
        )

        att = res.player_shares.loc[res.player_shares["is_scoring_team"]]
        assert att["share_rink"].sum() == pytest.approx(res.C_attack_rink, abs=1e-9)
        assert att["share_oz"].sum() == pytest.approx(res.C_attack_oz, abs=1e-9)
        assert att["share_shootable_oz"].sum() == pytest.approx(
            res.C_attack_shootable_oz, abs=1e-9
        )
        assert att["share_slot"].sum() == pytest.approx(res.C_attack_slot, abs=1e-9)
        assert att["share_home_plate"].sum() == pytest.approx(res.C_attack_home_plate, abs=1e-9)


def test_mirror_y_symmetry():
    players = [
        {"x": 50.0, "y": 15.0, "vx": 12.0, "vy": -8.0, "is_scoring_team": True},
        {"x": 65.0, "y": -10.0, "vx": 5.0, "vy": 6.0, "is_scoring_team": True},
        {"x": 70.0, "y": 5.0, "vx": -4.0, "vy": 9.0, "is_scoring_team": False},
        {"x": 85.0, "y": -2.0, "vx": 0.0, "vy": 1.0, "is_scoring_team": False, "is_goalie": True},
    ]
    mirrored_players = [
        {**p, "y": -p["y"], "vy": -p["vy"]}
        for p in players
    ]
    puck = (58.0, 12.0)
    mirrored_puck = (58.0, -12.0)

    for res_ft in (5.0, 2.0):
        grid = build_rink_grid(res_ft)
        frame = _make_frame(players, puck)
        frame_m = _make_frame(mirrored_players, mirrored_puck)
        for policy in ("exclude", "crease_only", "include"):
            cfg = ControlParams(goalie_policy=policy)
            for fn in (geometric_control, tti_control):
                r1 = fn(frame, grid, cfg)
                r2 = fn(frame_m, grid, cfg)
                s1 = grid.to_2d(r1.attack_control)
                s2 = grid.to_2d(r2.attack_control)
                assert np.allclose(s1[::-1, :], s2, atol=1e-9, equal_nan=True)
                assert r1.C_attack_rink == pytest.approx(r2.C_attack_rink, abs=1e-9)
                assert r1.C_attack_puck == pytest.approx(r2.C_attack_puck, abs=1e-9)


def test_synthetic_interception_sanity():
    grid = build_rink_grid(5.0)
    target_mask = (grid.x == 72.5) & (grid.y == 0.0)
    assert np.sum(target_mask) == 1
    idx = int(np.flatnonzero(target_mask)[0])

    # 1. Stationary defender at (72.5, 10) vs attacking skater at (72.5, -10) moving toward z=(72.5, 0)
    f_moving = _make_frame(
        [
            {"x": 72.5, "y": -10.0, "vx": 0.0, "vy": 25.0, "is_scoring_team": True},
            {"x": 72.5, "y": 10.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": False},
        ],
        puck_xy=(50.0, 0.0),
    )
    res_moving = tti_control(f_moving, grid)
    assert res_moving.attack_control[idx] > res_moving.defend_control[idx]

    # 2. Player standing directly on z=(72.5, 0) with puck nearby gets dominant control
    f_on_cell = _make_frame(
        [
            {"x": 72.5, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": True},
            {"x": 50.0, "y": 20.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": False},
        ],
        puck_xy=(70.0, 0.0),
    )
    res_on_cell = tti_control(f_on_cell, grid)
    assert res_on_cell.attack_control[idx] > 0.85

    # 3. Equal opposing players symmetrically placed yield 0.5 / 0.5 control at midpoint & rink
    f_sym = _make_frame(
        [
            {"x": -10.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": True},
            {"x": 10.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": False},
        ],
        puck_xy=(0.0, 0.0),
    )
    mid_idx = int(np.flatnonzero((grid.x == 2.5) & (grid.y == 0.0))[0])
    # Exact symmetry around x=0 -> equal team control at puck (0, 0) and across rink!
    res_sym_geo = geometric_control(f_sym, grid)
    res_sym_tti = tti_control(f_sym, grid)
    res_sym_tti_tight = tti_control(
        f_sym, grid, ControlParams(convergence_tol=1e-12, t_max_extra=12.0)
    )
    assert res_sym_geo.C_attack_puck == pytest.approx(0.5, abs=1e-9)
    assert res_sym_tti.C_attack_puck == pytest.approx(res_sym_tti.C_defend_puck, abs=1e-12)
    assert res_sym_tti.C_attack_puck == pytest.approx(0.5, abs=1e-4)
    assert res_sym_tti_tight.C_attack_puck == pytest.approx(0.5, abs=1e-9)
    assert res_sym_geo.C_attack_rink == pytest.approx(0.5, abs=1e-9)
    assert res_sym_tti.C_attack_rink == pytest.approx(0.5, abs=1e-4)
    assert res_sym_tti_tight.C_attack_rink == pytest.approx(0.5, abs=1e-9)
    # Defender at x=+10 is closer to (2.5, 0) than attacker at x=-10
    assert res_sym_tti.defend_control[mid_idx] > res_sym_tti.attack_control[mid_idx]


def test_goalie_policies():
    grid = build_rink_grid(5.0)
    # Place defending goalie right in the slot at (75, 0) (> 8 ft from defended net (89, 0)),
    # plus one skater from each team far away in the neutral zone.
    frame = _make_frame(
        [
            {"entity_id": 1, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": True},
            {"entity_id": 2, "x": 0.0, "y": 20.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": False},
            {
                "entity_id": 3,
                "x": 75.0,
                "y": 0.0,
                "vx": 0.0,
                "vy": 0.0,
                "is_scoring_team": False,
                "is_goalie": True,
            },
        ],
        puck_xy=(75.0, 0.0),
    )

    # exclude: goalie has zero control everywhere, including slot and puck
    res_excl = tti_control(frame, grid, ControlParams(goalie_policy="exclude"))
    g_mask_excl = res_excl.is_goalie
    assert np.all(res_excl.player_control[g_mask_excl] == 0.0)
    assert float(res_excl.player_shares.loc[g_mask_excl, "control_puck"].iloc[0]) == 0.0

    # crease_only: goalie has zero control outside 8 ft of (89, 0), positive inside 8 ft
    res_crease = tti_control(frame, grid, ControlParams(goalie_policy="crease_only"))
    dist_to_net = np.hypot(grid.x - 89.0, grid.y)
    g_ctrl = res_crease.player_control[res_crease.is_goalie][0]
    assert np.all(g_ctrl[dist_to_net > 8.0] == 0.0)
    assert np.any(g_ctrl[dist_to_net <= 8.0] > 0.1)

    # include: goalie gains dominant open-ice control at slot & puck
    res_incl = tti_control(frame, grid, ControlParams(goalie_policy="include"))
    assert float(res_incl.player_shares.loc[res_incl.is_goalie, "control_puck"].iloc[0]) > 0.5
    assert res_incl.C_attack_slot < res_excl.C_attack_slot


def test_evaluate_frames_batch_helper():
    grid = build_rink_grid(5.0)
    f0 = _make_frame(
        [
            {"x": 60.0, "y": 5.0, "vx": 5.0, "vy": 0.0, "is_scoring_team": True},
            {"x": 75.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": False},
        ],
        puck_xy=(60.0, 5.0),
        frame_idx=0,
    )
    f1 = _make_frame(
        [
            {"x": 62.0, "y": 5.0, "vx": 10.0, "vy": 0.0, "is_scoring_team": True},
            {"x": 75.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "is_scoring_team": False},
        ],
        puck_xy=(62.0, 5.0),
        frame_idx=1,
    )
    batch = pd.concat([f0, f1], ignore_index=True)
    summary = evaluate_frames(batch, grid)
    assert len(summary) == 4  # 2 frames x 2 models
    assert set(summary["model"]) == {"geometric", "tti"}
    assert np.all(summary.loc[summary["model"] == "tti", "converged"])
