"""Numerical, data-contract, and artifact checks for observed-shot compatibility."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ice_control.xg import StatsyukScorer
from ice_control.xg.features import REQUIRED_COLUMNS, prepare_shots

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/statsyuk"


@pytest.fixture(scope="module")
def scorer():
    return StatsyukScorer(MODEL)


@pytest.fixture(scope="module")
def names():
    return json.loads((MODEL / "feature_contract.json").read_text())["feature_names"]


def shot(**changes):
    row = {
        "xCoord": 69.0,
        "yCoord": 0.0,
        "period_number": 1,
        "time_in_period": "01:02",
        "prev_event_period": 1,
        "prev_event_time": "01:00",
        "prev_event_x": 65.0,
        "prev_event_y": 0.0,
        "is_forward": 1,
        "homeScore": 1,
        "awayScore": 0,
        "shotType": "wrist",
    }
    row.update(changes)
    return row


def test_hand_calculated_geometry_and_flow(names):
    X = prepare_shots(pd.DataFrame([shot()]), names).features.iloc[0]
    assert X.shot_distance_calc == 20
    assert X.shot_angle_calc == 0
    assert X.distance_sq == 400
    assert X.distance_from_last_event == 4
    assert X.delta_x == 4
    assert X.time_since_last_event == 2
    assert X.movement_speed == 2
    assert X.dist_bin == 2  # Intervals (10,20], not a spatial cell.
    assert X.in_slot == 1
    assert X.home_plate == 1
    assert X["scoreDiff_up1"] == 1


def test_original_mirroring_is_preserved_and_flagged(names):
    prepared = prepare_shots(
        pd.DataFrame([shot(xCoord=-69, yCoord=10, prev_event_x=-65, prev_event_y=5)]), names
    )
    X = prepared.features.iloc[0]
    assert X.delta_x == 134  # Shot mirrors, prior event does not: known upstream behavior.
    assert X.delta_y == -15
    assert X.shot_distance_calc == pytest.approx(np.sqrt(500))
    assert "upstream_shot_only_mirror" in prepared.flags.iloc[0]


def test_batch_invariance_and_feature_order(scorer):
    rows = pd.DataFrame(
        [
            shot(),
            shot(shotType="backhand", homeScore=0, awayScore=3),
            shot(shotType="snap"),
            shot(shotType="deflected"),
        ]
    )
    batch = scorer.score(rows).xg.to_numpy()
    singles = np.array([scorer.score(rows.iloc[[i]]).xg.iloc[0] for i in range(len(rows))])
    np.testing.assert_array_equal(batch, singles)
    reversed_columns = scorer.score(rows[rows.columns[::-1]]).xg.to_numpy()
    np.testing.assert_array_equal(batch, reversed_columns)


def test_outcome_is_not_a_feature(scorer):
    rows = pd.DataFrame([shot(), shot()])
    rows["shot_made"] = [0, 1]
    result = scorer.score(rows)
    assert result.xg.iloc[0] == result.xg.iloc[1]
    assert result.shot_made.tolist() == [0, 1]


def test_invalid_rows_and_duplicate_indices_are_preserved(scorer):
    rows = pd.DataFrame(
        [shot(), shot(xCoord=np.nan), shot(yCoord=43), shot(time_in_period="01:00")],
        index=[7, 7, 2, 2],
    )
    result = scorer.score(rows)
    assert result.index.tolist() == [7, 7, 2, 2]
    assert result.xg_status.tolist() == [
        "ok",
        "missing_coordinates",
        "outside_upstream_bounds",
        "nonfinite_features",
    ]
    assert result.xg.iloc[1:].isna().all()


def test_zero_over_zero_matches_original_default_and_is_flagged(names):
    rows = pd.DataFrame([shot(time_in_period="01:00", xCoord=65)])
    prepared = prepare_shots(rows, names)
    assert prepared.features.movement_speed.iloc[0] == 0
    assert "zero_prior_interval" in prepared.flags.iloc[0]


def test_missing_context_and_unknown_type_are_visible(names):
    rows = pd.DataFrame([shot(homeScore=np.nan, awayScore=np.nan, shotType="deflected")])
    prepared = prepare_shots(rows, names)
    # NaN comparisons all fail; upstream's final else assigns up2+.
    assert prepared.features["scoreDiff_up2+"].iloc[0] == 1
    assert prepared.features.filter(like="shotType_").iloc[0].sum() == 0
    assert "missing_context_defaulted" in prepared.flags.iloc[0]
    assert "unmodeled_shot_type" in prepared.flags.iloc[0]


def test_missing_columns_raise_instead_of_silently_inventing_context(names):
    with pytest.raises(ValueError, match="prev_event_x"):
        prepare_shots(pd.DataFrame([shot()]).drop(columns="prev_event_x"), names)


def test_duplicate_columns_raise(names):
    frame = pd.DataFrame([shot()])
    frame = pd.concat([frame, frame[["xCoord"]]], axis=1)
    with pytest.raises(ValueError, match="unique"):
        prepare_shots(frame, names)


def test_empty_batch(scorer):
    scored = scorer.score(pd.DataFrame(columns=REQUIRED_COLUMNS))
    assert scored.empty
    assert {"xg", "xg_status", "xg_flags", "xg_model_id"}.issubset(scored.columns)


def test_model_integrity(tmp_path):
    for path in MODEL.iterdir():
        if path.is_file():
            shutil.copyfile(path, tmp_path / path.name)
    with (tmp_path / "model.ubj").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        StatsyukScorer(tmp_path)


def test_contract_integrity(tmp_path):
    for path in MODEL.iterdir():
        if path.is_file():
            shutil.copyfile(path, tmp_path / path.name)
    with (tmp_path / "feature_contract.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="contract checksum mismatch"):
        StatsyukScorer(tmp_path)


def test_fixed_source_sample_matches_original_predictions(scorer):
    sample_path = ROOT / "outputs/statsyuk/reference_sample.csv"
    if not sample_path.exists():
        pytest.fail("Run scripts/prepare_statsyuk.py to generate the reference sample")
    sample = pd.read_csv(sample_path)
    reference = sample.pop("reference_xg")
    actual = scorer.score(sample)
    assert actual.xg_status.eq("ok").all()
    np.testing.assert_allclose(actual.xg, reference, atol=1e-7, rtol=0)
