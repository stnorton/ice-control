"""Parity, edge-case, speedup, and pilot-immutability tests for NHL season scaling."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ice_control.nhl.archive import digest
from ice_control.nhl.audit import audit_goals, normalize_tracking
from ice_control.nhl.events import goal_tags
from ice_control.nhl.scale import (
    audit_goals_fast,
    normalize_tracking_fast,
    select_season_games,
)

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data/nhl/pilot-20242025"


def _assert_series_identical(left: pd.Series, right: pd.Series, label: str) -> None:
    na_match = left.isna() == right.isna()
    assert bool(na_match.all()), f"{label}: NA mask mismatch"
    both_valid = ~left.isna()
    if both_valid.any():
        l_vals = left[both_valid].reset_index(drop=True)
        r_vals = right[both_valid].reset_index(drop=True)
        if pd.api.types.is_float_dtype(l_vals) or pd.api.types.is_float_dtype(r_vals):
            np.testing.assert_allclose(
                l_vals.to_numpy(dtype=float),
                r_vals.to_numpy(dtype=float),
                rtol=0.0,
                atol=0.0,
                err_msg=f"{label}: float mismatch",
            )
        else:
            assert bool((l_vals == r_vals).all()), f"{label}: value mismatch"


def test_normalize_tracking_fast_synthetic_parity():
    timeline = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1, 1, 2, 2],
            "period": [1, 1, 1, 1, 2, 1, 1],
            "period_seconds": [10, 20, 20, 35, 5, 12, 15],
            "event_id": [101, 102, 103, 104, 201, 301, 302],
            "home_score_post": [0, 1, 1, 1, 2, 0, 1],
            "away_score_post": [0, 0, 0, 1, 1, 0, 0],
            "situation_code": ["1551", "1541", "1551", "1451", "1551", "1551", "0651"],
        }
    )
    tracking = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1, 1, 1, 2, 2, 2],
            "event_id": [104, 104, 104, 104, 201, 201, 302, 302, 999],
            "frame_idx": [0, 1, 2, 3, 0, 1, 0, 1, 0],
            "period": [1, 1, 1, 1, 2, 2, 1, 1, 1],
            # Covers: before first event (9.5), exact integer tie (20.0 -> must pick 101!),
            # after multiple same-second events (20.1 -> must pick 103!), after 35 (35.5),
            # period 2 before/after event 201, game 2 with NaN seconds_to_goal.
            "abs_game_seconds": [10, 20, 20, 35, 1205, 1206, 12, 15, 50],
            "seconds_to_goal": [-0.5, 0.0, 0.1, 0.5, -0.2, 0.0, 0.5, np.nan, 0.0],
            "seconds_to_shot": [-1.0, -0.5, 0.0, 0.2, -0.5, 0.0, 0.0, np.nan, -0.1],
            "x": [10.0, 50.0, 80.0, 89.0, -40.0, 0.0, 100.0, 101.5, 0.0],
            "y": [5.0, 10.0, 20.0, 0.0, -15.0, 43.0, 42.5, 0.0, 0.0],
        }
    )
    # Shuffle row order to exercise non-contiguous (game_id, period) groups as well.
    shuffled = tracking.iloc[[3, 7, 0, 5, 2, 8, 1, 6, 4]].reset_index(drop=True)

    for df in (tracking, shuffled):
        expected = normalize_tracking(df, timeline)
        actual = normalize_tracking_fast(df, timeline)
        assert list(actual.columns) == list(expected.columns)
        for col in expected.columns:
            _assert_series_identical(actual[col], expected[col], col)


def test_normalize_tracking_fast_empty():
    empty_tr = pd.DataFrame(
        columns=[
            "game_id",
            "event_id",
            "frame_idx",
            "period",
            "abs_game_seconds",
            "seconds_to_goal",
            "seconds_to_shot",
            "x",
            "y",
        ]
    )
    empty_tl = pd.DataFrame(
        columns=[
            "game_id",
            "period",
            "period_seconds",
            "event_id",
            "home_score_post",
            "away_score_post",
            "situation_code",
        ]
    )
    actual = normalize_tracking_fast(empty_tr, empty_tl)
    assert actual.empty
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
        assert col in actual.columns


def test_audit_goals_fast_synthetic_parity():
    goal_inventory = pd.DataFrame(
        {
            "season": ["20242025"] * 4,
            "game_id": [1, 1, 1, 2],
            "event_id": [10, 11, 12, 20],
            "period": [1, 1, 1, 2],
            "shooting_player_id": [100, 100, 100, 300],
            "home_team_id": [1, 1, 1, 3],
            "away_team_id": [2, 2, 2, 4],
            "x_coord": [70.0, 72.0, 60.0, 50.0],
            "y_coord": [5.0, -3.0, 0.0, 10.0],
        }
    )
    upstream_audit = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 2],
            "event_id": [10, 11, 12, 20],
            "sprite_exists": [False, True, True, True],
            "parsed": [False, True, True, True],
            "shot_confidence": [None, None, "high", "low"],
            "shot_method": [None, None, "local-min", "global-min"],
            "shotframe_index": [None, None, 1, 0],
            "goalframe_index": [None, None, 2, 1],
            "shot_n_contacts": [None, None, 1, 0],
            "shot_pbp_err_ft": [None, None, 2.0, 15.0],
            "note": ["missing", "no-release", "", ""],
        }
    )
    tracking = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1, 1, 1, 2, 2],
            "event_id": [11, 12, 12, 12, 12, 12, 20, 20],
            "frame_idx": [0, 0, 1, 1, 1, 2, 0, 0],
            "time_stamp": [10, 20, 22, 22, 22, 23, 30, 30],
            "is_shot_frame": [False, False, True, True, True, False, True, True],
            "entity_type": [
                "player",
                "player",
                "puck",
                "player",
                "player",
                "puck",
                "puck",
                "player",
            ],
            "player_id": [100, 100, np.nan, 100, 200, np.nan, np.nan, 999],
            "team_id": [1, 1, np.nan, 1, 2, np.nan, np.nan, 4],
            "is_goalie": [False, False, False, False, True, False, False, False],
            "x": [0.0, 55.0, 61.0, 60.0, 88.0, 89.0, 40.0, 105.0],
            "y": [0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "x_att": [0.0, 55.0, 61.0, 60.0, 88.0, 89.0, -40.0, -105.0],
            "y_att": [0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "flip": [1, 1, 1, 1, 1, 1, -1, -1],
            "net_source": ["pbp", "pbp", "pbp", "pbp", "pbp", "pbp", "puck-sign", "puck-sign"],
            "post_goal": [False, False, False, False, False, True, False, False],
            "post_release": [False, False, False, False, False, True, False, False],
            "frame_period_seconds_est": [10.0, 99.0, 100.0, 100.0, 100.0, 100.1, 50.0, 50.0],
            "seconds_to_goal": [-1.0, -0.2, -0.1, -0.1, -0.1, 0.0, -0.5, -0.5],
            "seconds_to_shot": [0.0, -0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
            "inside_rink_tolerance": [True, True, True, True, True, True, True, False],
        }
    )
    shifts = pd.DataFrame(
        {
            "game_id": [1, 1, 1],
            "period": [1, 1, 1],
            "player_id": [100, 200, 101],
            "start_abs_seconds": [90.0, 99.5, 90.0],
            "end_abs_seconds": [120.0, 120.0, 120.0],
            "source": ["json", "json", "html"],
        }
    )
    rosters = pd.DataFrame(
        {
            "game_id": [1, 1, 2],
            "player_id": [100, 200, 999],
            "team_id": [1, 2, 3],
        }
    )
    review_keys = {(1, 12)}
    exp_ga, exp_rra = audit_goals(
        goal_inventory, tracking, upstream_audit, shifts, rosters, review_keys
    )
    act_ga, act_rra = audit_goals_fast(
        goal_inventory, tracking, upstream_audit, shifts, rosters, review_keys
    )

    assert list(act_ga.columns) == list(exp_ga.columns)
    for col in exp_ga.columns:
        _assert_series_identical(act_ga[col], exp_ga[col], f"goal_audit.{col}")

    assert list(act_rra.columns) == list(exp_rra.columns)
    for col in exp_rra.columns:
        _assert_series_identical(act_rra[col], exp_rra[col], f"release_roster_audit.{col}")


@pytest.mark.skipif(not PILOT_DIR.exists(), reason="Real pilot data not present")
def test_pilot_parity_and_speedup():
    tr_raw = pd.read_parquet(
        PILOT_DIR / "processed/tracking/20242025.parquet", dtype_backend="numpy_nullable"
    )
    tl = pd.read_parquet(PILOT_DIR / "analysis/timeline.parquet")
    exp_tr = pd.read_parquet(
        PILOT_DIR / "analysis/tracking.parquet", dtype_backend="numpy_nullable"
    )

    # Subset parity check against audit.normalize_tracking directly on 5 games.
    sample_games = sorted(tl["game_id"].unique())[:5]
    sub_tr = tr_raw.loc[tr_raw["game_id"].isin(sample_games)].reset_index(drop=True)
    sub_tl = tl.loc[tl["game_id"].isin(sample_games)].reset_index(drop=True)

    t0 = time.perf_counter()
    slow_sub = normalize_tracking(sub_tr, sub_tl)
    slow_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    fast_sub = normalize_tracking_fast(sub_tr, sub_tl)
    fast_elapsed = time.perf_counter() - t1

    assert fast_elapsed < slow_elapsed
    for col in slow_sub.columns:
        _assert_series_identical(fast_sub[col], slow_sub[col], f"sub.{col}")

    # Full 30-game pilot parity + speedup check.
    t2 = time.perf_counter()
    fast_full = normalize_tracking_fast(tr_raw, tl)
    full_fast_elapsed = time.perf_counter() - t2
    assert full_fast_elapsed < 1.0
    for col in exp_tr.columns:
        _assert_series_identical(fast_full[col], exp_tr[col], f"pilot_tr.{col}")

    # Full 30-game goal audit parity against immutable pilot goal_audit.parquet.
    shots = pd.read_parquet(PILOT_DIR / "analysis/shot_attempts.parquet")
    goals = shots.loc[shots.shot_made.eq(1)].copy()
    goals["selection_tags"] = goals.apply(goal_tags, axis=1)
    shifts = pd.read_parquet(PILOT_DIR / "processed/shifts/20242025.parquet")
    up_audit = pd.read_parquet(PILOT_DIR / "audit/completeness_20242025.parquet")
    rosters = pd.read_parquet(PILOT_DIR / "analysis/rosters.parquet")
    exp_ga = pd.read_parquet(PILOT_DIR / "analysis/goal_audit.parquet")
    exp_rra = pd.read_parquet(PILOT_DIR / "analysis/release_roster_audit.parquet")

    cohort = json.loads((PILOT_DIR / "cohort.json").read_text())
    review_keys = {(r["game_id"], r["event_id"]) for r in cohort["selected_review_goals"]}
    act_ga, act_rra = audit_goals_fast(goals, fast_full, up_audit, shifts, rosters, review_keys)

    for col in [
        "quality_status",
        "quality_flags",
        "eligible_release_analysis",
        "release_time_est",
        "observed_buildup_seconds",
        "puck_pbp_error_ft",
        "tracked_not_possible_shift",
        "certain_shift_not_tracked",
        "roster_team_mismatch_count",
        "selected_for_review",
    ]:
        _assert_series_identical(act_ga[col], exp_ga[col], f"pilot_ga.{col}")

    assert act_rra.shape == exp_rra.shape
    for col in exp_rra.columns:
        _assert_series_identical(act_rra[col], exp_rra[col], f"pilot_rra.{col}")


def test_select_season_games_uniform_stride():
    all_games = [2024020001 + i for i in range(1312)]
    stride_100 = select_season_games(all_games, max_games=100)
    assert len(stride_100) == 100
    assert stride_100[0] == 2024020001
    assert stride_100[-1] == 2024021312
    assert stride_100 == sorted(set(stride_100))
    assert select_season_games(all_games, max_games=0) == all_games
    assert select_season_games(all_games, game_ids=[2024020010, 2024020005]) == [
        2024020005,
        2024020010,
    ]
    with pytest.raises(ValueError, match="not in archive"):
        select_season_games(all_games, game_ids=[9999999999])


@pytest.mark.skipif(not PILOT_DIR.exists(), reason="Real pilot data not present")
def test_immutable_pilot_unchanged():
    summary = json.loads((PILOT_DIR / "analysis/summary.json").read_text())
    assert summary["pilot_game_count"] == 30
    assert summary["pilot_goal_count"] == 203
    assert summary["tracking_rows"] == 366715
    assert summary["quality_status_counts"] == {"ready": 152, "review": 49, "unavailable": 2}
    manifest = json.loads((PILOT_DIR / "analysis/manifest.json").read_text())
    for name, expected_sha in manifest["outputs"].items():
        assert digest(PILOT_DIR / "analysis" / name) == expected_sha
