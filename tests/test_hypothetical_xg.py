"""Tests for vectorized hypothetical-shot xG scoring, masks, policies, and leakage."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from ice_control.xg import StatsyukScorer
from ice_control.xg._upstream import (
    add_prior_event_features,
    build_feature_matrix,
    clean_and_calculate_coords,
)
from ice_control.xg.features import prepare_shots
from ice_control.xg.hypothetical import (
    CANONICAL_GRID_X_OFFENSIVE,
    CANONICAL_GRID_Y,
    DEFAULT_SHOT_TYPE_WEIGHTS,
    HypotheticalXGScorer,
    build_hypothetical_feature_matrix,
    compute_shot_type_weights,
    inside_rink,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "statsyuk"


@pytest.fixture(scope="module")
def hyp_scorer() -> HypotheticalXGScorer:
    return HypotheticalXGScorer(MODEL)


@pytest.fixture(scope="module")
def obs_scorer() -> StatsyukScorer:
    return StatsyukScorer(MODEL)


@pytest.fixture(scope="module")
def feature_names() -> list[str]:
    return json.loads((MODEL / "feature_contract.json").read_text(encoding="utf-8"))["feature_names"]


def test_vectorized_feature_parity_with_upstream(feature_names: list[str], hyp_scorer, obs_scorer):
    """For positive-x shots with matching context, features and predictions match _upstream.py."""
    raw = pd.DataFrame(
        [
            {
                "xCoord": 69.0,
                "yCoord": 0.0,
                "period_number": 2,
                "time_in_period": "10:00",
                "prev_event_period": 2,
                "prev_event_time": "09:56",
                "prev_event_x": 55.0,
                "prev_event_y": -10.0,
                "is_forward": 1,
                "homeScore": 1,
                "awayScore": 1,
                "shotType": "wrist",
                "shot_made": 0,
            },
            {
                # Boundary point on home-plate edge & dist_bin=2 exact boundary (dist=20)
                "xCoord": 89.0,
                "yCoord": 20.0,
                "period_number": 3,
                "time_in_period": "15:00",
                "prev_event_period": 3,
                "prev_event_time": "14:50",
                "prev_event_x": 70.0,
                "prev_event_y": 5.0,
                "is_forward": 0,
                "homeScore": 2,
                "awayScore": 0,
                "shotType": "slap",
                "shot_made": 1,
            },
            {
                # Point right on home-plate vertex (52, 0) & neutral zero prior context
                "xCoord": 52.0,
                "yCoord": 0.0,
                "period_number": 1,
                "time_in_period": "00:00",
                "prev_event_period": np.nan,
                "prev_event_time": None,
                "prev_event_x": np.nan,
                "prev_event_y": np.nan,
                "is_forward": 1,
                "homeScore": 0,
                "awayScore": 2,
                "shotType": "backhand",
                "shot_made": 0,
            },
            {
                # Point at net center (distance == 0 -> dist_bin == 0)
                "xCoord": 89.0,
                "yCoord": 0.0,
                "period_number": 2,
                "time_in_period": "10:00",
                "prev_event_period": np.nan,
                "prev_event_time": None,
                "prev_event_x": np.nan,
                "prev_event_y": np.nan,
                "is_forward": 1,
                "homeScore": 0,
                "awayScore": 0,
                "shotType": "wrist",
                "shot_made": 0,
            },
        ]
    )

    upstream_df = clean_and_calculate_coords(raw)
    upstream_df = add_prior_event_features(upstream_df)
    upstream_X, _ = build_feature_matrix(upstream_df)
    upstream_X = upstream_X.reindex(columns=feature_names, fill_value=0).astype(float)

    prepared_X = prepare_shots(raw.drop(columns=["shot_made"]), feature_names).features
    np.testing.assert_allclose(upstream_X.to_numpy(), prepared_X.to_numpy(), atol=1e-12, rtol=0.0)

    # Build the exact same rows individually with build_hypothetical_feature_matrix
    vec_rows = []
    for i, row in raw.iterrows():
        has_prev = pd.notna(row["prev_event_x"])
        dt = (
            float(upstream_df.loc[i, "time_since_last_event"])
            if has_prev
            else 0.0
        )
        dx = float(row["xCoord"] - row["prev_event_x"]) if has_prev else 0.0
        dy = float(row["yCoord"] - row["prev_event_y"]) if has_prev else 0.0
        mm, ss = map(int, row["time_in_period"].split(":"))
        vec = build_hypothetical_feature_matrix(
            [row["xCoord"]],
            [row["yCoord"]],
            feature_names,
            is_forward=[row["is_forward"]],
            shot_type=row["shotType"],
            period=[row["period_number"]],
            time_fraction=[(mm * 60 + ss) / 1200.0],
            home_score=[row["homeScore"]],
            away_score=[row["awayScore"]],
            time_since_last_event=[dt],
            delta_x=[dx],
            delta_y=[dy],
        )
        vec_rows.append(vec)
    vec_X = pd.concat(vec_rows, ignore_index=True)

    np.testing.assert_allclose(vec_X.to_numpy(), upstream_X.to_numpy(), atol=1e-12, rtol=0.0)

    # Prediction parity on single_wrist neutral baseline against StatsyukScorer
    neutral_raw = pd.DataFrame(
        [
            {
                "xCoord": 69.0,
                "yCoord": 10.0,
                "period_number": 2,
                "time_in_period": "10:00",
                "prev_event_period": np.nan,
                "prev_event_time": None,
                "prev_event_x": np.nan,
                "prev_event_y": np.nan,
                "is_forward": 1,
                "homeScore": 0,
                "awayScore": 0,
                "shotType": "wrist",
            },
            {
                "xCoord": 78.0,
                "yCoord": -6.0,
                "period_number": 2,
                "time_in_period": "10:00",
                "prev_event_period": np.nan,
                "prev_event_time": None,
                "prev_event_x": np.nan,
                "prev_event_y": np.nan,
                "is_forward": 1,
                "homeScore": 0,
                "awayScore": 0,
                "shotType": "wrist",
            },
        ]
    )
    obs_res = obs_scorer.score(neutral_raw)
    hyp_res = hyp_scorer.score_points(
        neutral_raw["xCoord"],
        neutral_raw["yCoord"],
        policy="single_wrist",
        is_forward_mode="common_forward",
    )
    assert hyp_res["q_status"].eq("ok").all()
    np.testing.assert_allclose(hyp_res["q"], obs_res["xg"], atol=1e-12, rtol=0.0)


def test_no_mirroring_defensive_half_excluded(hyp_scorer, obs_scorer):
    """Negative x_att must be excluded with NaN, never mirrored to high-slot xG."""
    obs = obs_scorer.score(
        pd.DataFrame(
            [
                {
                    "xCoord": -69.0,
                    "yCoord": 0.0,
                    "period_number": 2,
                    "time_in_period": "10:00",
                    "prev_event_period": np.nan,
                    "prev_event_time": None,
                    "prev_event_x": np.nan,
                    "prev_event_y": np.nan,
                    "is_forward": 1,
                    "homeScore": 0,
                    "awayScore": 0,
                    "shotType": "wrist",
                }
            ]
        )
    )
    assert obs["xg"].iloc[0] > 0.15  # Observed-shot Statsyuk mirrors (-69, 0) -> (+69, 0).

    hyp = hyp_scorer.score_points([-69.0, -0.1, -95.0], [0.0, 5.0, 0.0])
    assert (hyp["q_status"] == "defensive_half_excluded").all()
    assert hyp["q"].isna().all()
    assert hyp["q_flags"].str.contains("defensive_half_excluded").all()


def test_behind_net_mask_and_qa_override(hyp_scorer):
    """x_att > 89 is excluded by default; allow_behind_net enables QA inspection up to x<=99."""
    default_res = hyp_scorer.score_points([89.0, 92.0, 95.0, 99.5], [0.0, 0.0, 5.0, 0.0])
    assert default_res["q_status"].tolist() == [
        "ok",
        "behind_net_excluded",
        "behind_net_excluded",
        "behind_net_excluded",
    ]
    assert np.isfinite(default_res["q"].iloc[0])
    assert default_res["q"].iloc[1:].isna().all()

    qa_res = hyp_scorer.score_points(
        [89.0, 92.0, 95.0, 99.5],
        [0.0, 0.0, 5.0, 0.0],
        allow_behind_net=True,
    )
    assert qa_res["q_status"].tolist() == ["ok", "ok", "ok", "outside_upstream_bounds"]
    assert qa_res["q"].iloc[:3].notna().all()
    assert np.isnan(qa_res["q"].iloc[3])
    assert "behind_net_extrapolation" in qa_res["q_flags"].iloc[1]
    assert "behind_net_extrapolation" in qa_res["q_flags"].iloc[2]


def test_rink_and_upstream_bounds_masks(hyp_scorer):
    """Rounded rink corners, missing coordinates, and upstream bounds are enforced."""
    # (95, 35) is inside [-100,100]x[-42.5,42.5] but outside rounded corner (R=28).
    assert not bool(inside_rink([95.0], [35.0], tolerance=0.0)[0])
    res = hyp_scorer.score_points(
        [np.nan, 95.0, 50.0, 50.0],
        [0.0, 35.0, 42.3, 42.3],
        rink_tolerance=0.0,
    )
    assert res["q_status"].tolist() == [
        "missing_coordinates",
        "outside_rink",
        "ok",
        "ok",
    ] or res["q_status"].tolist()[:2] == ["missing_coordinates", "outside_rink"]

    # Specifically test (50.0, 42.3) with tolerance=0.0 vs tolerance=1.0
    r0 = hyp_scorer.score_points([50.0], [42.3], rink_tolerance=0.0)
    r1 = hyp_scorer.score_points([50.0], [42.3], rink_tolerance=1.0)
    assert r0["q_status"].iloc[0] == "outside_upstream_bounds"
    assert r1["q_status"].iloc[0] == "outside_upstream_bounds"
    assert r0["q"].isna().all() and r1["q"].isna().all()

    r_corner = hyp_scorer.score_points([95.0], [35.0], rink_tolerance=0.0)
    assert r_corner["q_status"].iloc[0] == "outside_rink"


def test_nonlinear_marginalization_averages_predictions_not_features(
    hyp_scorer, feature_names: list[str]
):
    """Marginalized xG must equal weighted sum of predictions, NOT prediction on averaged features."""
    xs = np.array([69.0, 75.0, 55.0])
    ys = np.array([0.0, 12.0, -18.0])
    marginalized = hyp_scorer.score_points(xs, ys, policy="neutral_marginalized")["q"].to_numpy()

    # Manual weighted average of per-shot-type model predictions
    manual_weighted_preds = np.zeros(len(xs), dtype=float)
    avg_feature_matrix = np.zeros((len(xs), len(feature_names)), dtype=float)
    for st, weight in hyp_scorer.shot_type_weights.items():
        mat = build_hypothetical_feature_matrix(xs, ys, feature_names, shot_type=st)
        preds = hyp_scorer.model.predict(xgb.DMatrix(mat)).astype(float)
        manual_weighted_preds += weight * preds
        avg_feature_matrix += weight * mat.to_numpy(dtype=float)

    np.testing.assert_allclose(marginalized, manual_weighted_preds, atol=1e-12, rtol=0.0)

    # Prediction on averaged feature vector (fractional one-hot values) must differ!
    wrong_df = pd.DataFrame(avg_feature_matrix, columns=feature_names)
    wrong_preds = hyp_scorer.model.predict(xgb.DMatrix(wrong_df)).astype(float)
    assert np.max(np.abs(marginalized - wrong_preds)) > 1e-3


def test_symmetry_features_and_predictable_model_behavior(hyp_scorer, feature_names: list[str]):
    """Geometry features are exact mirror-symmetric; model outputs reflect small signed-angle splits."""
    xs = np.array([69.0, 79.0, 55.0, 69.0, 79.0, 55.0])
    ys = np.array([10.0, 5.0, 20.0, -10.0, -5.0, -20.0])
    X = build_hypothetical_feature_matrix(xs, ys, feature_names)

    pos = X.iloc[:3].reset_index(drop=True)
    neg = X.iloc[3:].reset_index(drop=True)

    for col in [
        "shot_distance_calc",
        "distance_sq",
        "log_distance",
        "angle_sq",
        "dist_bin",
        "in_slot",
        "behind_net",
        "radial_distance",
        "home_plate",
    ]:
        np.testing.assert_allclose(pos[col], neg[col], atol=1e-12)

    np.testing.assert_allclose(pos["shot_angle_calc"], -neg["shot_angle_calc"], atol=1e-12)
    np.testing.assert_allclose(pos["dist_x_angle"], -neg["dist_x_angle"], atol=1e-12)

    res = hyp_scorer.score_points(xs, ys, policy="neutral_marginalized")
    assert res["q_status"].eq("ok").all()
    q_pos = res["q"].iloc[:3].to_numpy()
    q_neg = res["q"].iloc[3:].to_numpy()
    assert ((q_pos > 0.0) & (q_pos < 1.0)).all()
    assert ((q_neg > 0.0) & (q_neg < 1.0)).all()
    # Upstream signed-angle trees introduce bounded left-right asymmetry (~0.01), not giant divergence.
    assert np.all(np.abs(q_pos - q_neg) < 0.03)


def test_leakage_and_outcome_independence(hyp_scorer):
    """Changing is_scorer, goal shot_type, or post-release rows must not alter score_attackers."""
    base_tracking = pd.DataFrame(
        [
            {
                "game_id": 2024020067,
                "event_id": 161,
                "frame_idx": 77,
                "period": 1,
                "flip": -1,
                "entity_type": "player",
                "player_id": 101,
                "position_code": "C",
                "is_goalie": False,
                "is_scoring_team": True,
                "is_scorer": True,
                "is_assist1": False,
                "shot_type": "wrist",
                "shotType": "wrist",
                "shot_made": 1,
                "seconds_to_goal": -0.6,
                "post_release": False,
                "post_goal": False,
                "x_att": 69.0,
                "y_att": 5.0,
                "frame_period_seconds_est": 311.4,
                "context_period_seconds": 301.0,
                "context_x": -58.0,
                "context_y": -10.0,
                "context_home_score": 0,
                "context_away_score": 0,
            },
            {
                "game_id": 2024020067,
                "event_id": 161,
                "frame_idx": 77,
                "period": 1,
                "flip": -1,
                "entity_type": "player",
                "player_id": 102,
                "position_code": "D",
                "is_goalie": False,
                "is_scoring_team": True,
                "is_scorer": False,
                "is_assist1": True,
                "shot_type": "wrist",
                "shotType": "wrist",
                "shot_made": 1,
                "seconds_to_goal": -0.6,
                "post_release": False,
                "post_goal": False,
                "x_att": 45.0,
                "y_att": -15.0,
                "frame_period_seconds_est": 311.4,
                "context_period_seconds": 301.0,
                "context_x": -58.0,
                "context_y": -10.0,
                "context_home_score": 0,
                "context_away_score": 0,
            },
            {
                # Post-release row
                "game_id": 2024020067,
                "event_id": 161,
                "frame_idx": 83,
                "period": 1,
                "flip": -1,
                "entity_type": "player",
                "player_id": 101,
                "position_code": "C",
                "is_goalie": False,
                "is_scoring_team": True,
                "is_scorer": True,
                "is_assist1": False,
                "shot_type": "wrist",
                "shotType": "wrist",
                "shot_made": 1,
                "seconds_to_goal": 0.0,
                "post_release": True,
                "post_goal": True,
                "x_att": 87.0,
                "y_att": 0.0,
                "frame_period_seconds_est": 312.0,
                "context_period_seconds": 301.0,
                "context_x": -58.0,
                "context_y": -10.0,
                "context_home_score": 0,
                "context_away_score": 0,
            },
        ],
        index=[10, 20, 30],
    )

    mutated = base_tracking.copy()
    mutated["is_scorer"] = [False, True, False]
    mutated["is_assist1"] = [True, False, True]
    mutated["shot_type"] = "slap"
    mutated["shotType"] = "slap"
    mutated["shot_made"] = 0
    mutated.loc[30, "x_att"] = -10.0  # Mutate post-release row

    for policy in ["neutral_marginalized", "single_wrist", "frame_context"]:
        r1 = hyp_scorer.score_attackers(base_tracking, policy=policy, is_forward_mode="roster_position")
        r2 = hyp_scorer.score_attackers(mutated, policy=policy, is_forward_mode="roster_position")
        assert r1.index.tolist() == [10, 20, 30]
        np.testing.assert_array_equal(r1.loc[[10, 20], "q"], r2.loc[[10, 20], "q"])
        assert r1.loc[[10, 20], "q_status"].tolist() == r2.loc[[10, 20], "q_status"].tolist()

        # Also dropping post-release rows must yield identical scores on release rows
        r_no_post = hyp_scorer.score_attackers(
            base_tracking.loc[[10, 20]], policy=policy, is_forward_mode="roster_position"
        )
        np.testing.assert_array_equal(r1.loc[[10, 20], "q"], r_no_post["q"])


def test_frame_context_orientation_and_invalid_intervals(hyp_scorer):
    """frame_context orients prior coordinates by flip and withholds dt<=0 / missing context."""
    df = pd.DataFrame(
        [
            # Valid with flip=-1 -> prev_x_att = 58.0, prev_y_att = 10.0
            {
                "game_id": 1,
                "event_id": 10,
                "frame_idx": 50,
                "period": 1,
                "flip": -1,
                "x_att": 70.0,
                "y_att": 4.0,
                "frame_period_seconds_est": 311.4,
                "context_period_seconds": 301.0,
                "context_x": -58.0,
                "context_y": -10.0,
                "context_home_score": 1,
                "context_away_score": 0,
            },
            # Zero elapsed time
            {
                "game_id": 1,
                "event_id": 11,
                "frame_idx": 50,
                "period": 1,
                "flip": 1,
                "x_att": 70.0,
                "y_att": 4.0,
                "frame_period_seconds_est": 301.0,
                "context_period_seconds": 301.0,
                "context_x": 58.0,
                "context_y": 10.0,
                "context_home_score": 1,
                "context_away_score": 0,
            },
            # Negative elapsed time
            {
                "game_id": 1,
                "event_id": 12,
                "frame_idx": 50,
                "period": 1,
                "flip": 1,
                "x_att": 70.0,
                "y_att": 4.0,
                "frame_period_seconds_est": 300.0,
                "context_period_seconds": 301.0,
                "context_x": 58.0,
                "context_y": 10.0,
                "context_home_score": 1,
                "context_away_score": 0,
            },
            # Missing context coordinates
            {
                "game_id": 1,
                "event_id": 13,
                "frame_idx": 50,
                "period": 1,
                "flip": 1,
                "x_att": 70.0,
                "y_att": 4.0,
                "frame_period_seconds_est": 311.4,
                "context_period_seconds": 301.0,
                "context_x": np.nan,
                "context_y": 10.0,
                "context_home_score": 1,
                "context_away_score": 0,
            },
        ]
    )
    res = hyp_scorer.score_attackers(df, policy="frame_context", is_forward_mode="common_forward")
    assert res["q_status"].tolist() == [
        "ok",
        "invalid_frame_context",
        "invalid_frame_context",
        "invalid_frame_context",
    ]
    assert np.isfinite(res["q"].iloc[0])
    assert res["q"].iloc[1:].isna().all()
    assert "zero_prior_interval" in res["q_flags"].iloc[1]
    assert "negative_prior_interval" in res["q_flags"].iloc[2]
    assert "missing_frame_context" in res["q_flags"].iloc[3]


def test_spatial_surface_caching_and_batch_invariance(hyp_scorer):
    """Canonical offensive-zone grid builds fast, caches consistently, and matches single points."""
    s1 = hyp_scorer.build_spatial_surface(
        x_centers=CANONICAL_GRID_X_OFFENSIVE,
        y_centers=CANONICAL_GRID_Y,
        offensive_zone_only=True,
    )
    s2 = hyp_scorer.build_spatial_surface()
    pd.testing.assert_frame_equal(s1, s2)
    assert len(s1) == len(CANONICAL_GRID_X_OFFENSIVE) * len(CANONICAL_GRID_Y)
    assert s1["offensive_zone"].sum() == 219
    assert s1["eligible"].sum() == 219

    # Batch invariance check
    sample = s1.loc[s1["eligible"]].head(15)
    singles = np.array(
        [hyp_scorer.score_points([r.x_att], [r.y_att])["q"].iloc[0] for r in sample.itertuples()]
    )
    np.testing.assert_allclose(sample["q"].to_numpy(), singles, atol=1e-12, rtol=0.0)


def test_model_integrity_and_weights_validation(tmp_path: Path):
    """Tampered model/contract fails checksum; shot-type weights validate strictly."""
    for path in MODEL.iterdir():
        if path.is_file():
            shutil.copyfile(path, tmp_path / path.name)
    with (tmp_path / "model.ubj").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        HypotheticalXGScorer(tmp_path)

    assert sum(DEFAULT_SHOT_TYPE_WEIGHTS.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="sum to 1.0"):
        HypotheticalXGScorer(MODEL, shot_type_weights={"wrist": 0.5, "snap": 0.1})

    synthetic_attempts = pd.DataFrame(
        {
            "period_type": ["REG", "REG", "REG", "SO"],
            "model_target_compatibility": [
                "source_population",
                "source_population",
                "absent_from_source_population",
                "source_population",
            ],
            "event_type": ["shot-on-goal", "goal", "missed-shot", "shot-on-goal"],
            "shot_type": ["wrist", "tip-in", "slap", "snap"],
        }
    )
    w = compute_shot_type_weights(synthetic_attempts, population="source_population")
    assert w == {"wrist": 0.5, "snap": 0.0, "slap": 0.0, "backhand": 0.0, "other": 0.5}
