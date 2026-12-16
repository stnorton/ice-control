"""Validated compatibility wrapper around the original feature calculations.

This is observed-shot preprocessing. It is not suitable for arbitrary rink
positions without the separate hypothetical-shot policy in roadmap Step 4.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._upstream import add_prior_event_features, build_feature_matrix, clean_and_calculate_coords

REQUIRED_COLUMNS = (
    "xCoord",
    "yCoord",
    "period_number",
    "time_in_period",
    "prev_event_period",
    "prev_event_time",
    "prev_event_x",
    "prev_event_y",
    "is_forward",
    "homeScore",
    "awayScore",
    "shotType",
)
NUMERIC_COLUMNS = (
    "xCoord",
    "yCoord",
    "period_number",
    "prev_event_period",
    "prev_event_x",
    "prev_event_y",
    "is_forward",
    "homeScore",
    "awayScore",
)


@dataclass
class PreparedShots:
    features: pd.DataFrame
    status: pd.Series
    flags: pd.Series


def prepare_shots(shots: pd.DataFrame, feature_names: Sequence[str]) -> PreparedShots:
    """Return model-ordered features and an explicit status for every input row.

    Use positional row IDs internally so duplicate caller indices cannot merge
    or multiply observations. Null context is preserved using upstream defaults
    and flagged. Invalid geometry/non-finite model inputs are never scored.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(shots.columns))
    if missing:
        raise ValueError(f"Missing Statsyuk input columns: {', '.join(missing)}")
    if shots.columns.duplicated().any():
        raise ValueError("Input column names must be unique")
    df = shots.reset_index(drop=True).copy()
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise")
    names = list(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Model feature names must be nonempty and unique")
    status = pd.Series("ok", index=df.index, dtype="string")
    flags = pd.Series("", index=df.index, dtype="string")

    def flag(mask: pd.Series, reason: str) -> None:
        flags.loc[mask] = flags.loc[mask] + reason + ";"

    context = [c for c in REQUIRED_COLUMNS if c not in ("xCoord", "yCoord")]
    flag(df[context].isna().any(axis=1), "missing_context_defaulted")
    flag(~df.shotType.isin(["wrist", "snap", "slap", "backhand"]), "unmodeled_shot_type")
    flag(df.xCoord.lt(0), "upstream_shot_only_mirror")
    status.loc[df[["xCoord", "yCoord"]].isna().any(axis=1)] = "missing_coordinates"
    inside = df.xCoord.between(-99, 99) & df.yCoord.between(-42, 42)
    status.loc[status.eq("ok") & ~inside] = "outside_upstream_bounds"
    df = df.loc[status.eq("ok")].copy()
    if df.empty:
        return PreparedShots(pd.DataFrame(columns=names, dtype=float), status, flags)

    # build_feature_matrix requires a target but never uses it as a feature.
    # Overwrite even if supplied, so inference cannot depend on shot outcome.
    df["shot_made"] = 0
    df = clean_and_calculate_coords(df)
    df = add_prior_event_features(df)
    flag(
        df["time_since_last_event"].lt(0).reindex(status.index, fill_value=False),
        "negative_prior_interval",
    )
    flag(
        df["time_since_last_event"].eq(0).reindex(status.index, fill_value=False),
        "zero_prior_interval",
    )
    # All original calculations and defaulting remain unchanged.
    matrix, _ = build_feature_matrix(df)
    extra = [c for c in matrix if c not in names]
    if extra:
        raise ValueError(f"Features absent from model contract: {extra}")
    matrix = matrix.reindex(columns=names, fill_value=0).astype(float)
    finite = pd.Series(np.isfinite(matrix.to_numpy()).all(axis=1), index=matrix.index)
    status.loc[finite.index[~finite]] = "nonfinite_features"
    return PreparedShots(matrix.loc[finite], status, flags.str.rstrip(";"))
