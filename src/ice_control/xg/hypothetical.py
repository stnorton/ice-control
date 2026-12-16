"""Vectorized hypothetical-shot xG scoring and policy surface utilities.

This module adapts the exported Statsyuk XGBoost booster (`models/statsyuk`) for
hypothetical-shot evaluation at arbitrary attack-oriented rink positions
`(x_att, y_att)` without x-sign mirroring, Python row loops, or future-event
leakage.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

# Attack-oriented rink dimensions (feet); attacked net is at (+89.0, 0.0).
RINK_HALF_LENGTH = 100.0
RINK_HALF_WIDTH = 42.5
RINK_CORNER_RADIUS = 28.0
RINK_CORNER_X = RINK_HALF_LENGTH - RINK_CORNER_RADIUS  # 72.0
RINK_CORNER_Y = RINK_HALF_WIDTH - RINK_CORNER_RADIUS  # 14.5
NET_X = 89.0
NET_Y = 0.0
UPSTREAM_MAX_X = 99.0
UPSTREAM_MAX_ABS_Y = 42.0
OFFENSIVE_ZONE_BLUE_LINE_X = 25.0

HOME_PLATE_POLYGON: tuple[tuple[float, float], ...] = (
    (89.0, -3.5),
    (89.0, 3.5),
    (69.0, 22.0),
    (52.0, 0.0),
    (69.0, -22.0),
)

MODEL_SHOT_TYPE_COLS: tuple[tuple[str, str], ...] = (
    ("backhand", "shotType_backhand"),
    ("slap", "shotType_slap"),
    ("snap", "shotType_snap"),
    ("wrist", "shotType_wrist"),
)
SHOT_TYPE_KEYS: tuple[str, ...] = ("wrist", "snap", "slap", "backhand", "other")
FORWARD_POSITIONS: frozenset[str] = frozenset({"C", "L", "R", "LW", "RW", "F"})

# Exact empirical shot-type distribution computed from the 2024-25 NHL pilot
# non-shootout Statsyuk source population (`shot-on-goal` + `goal`, n = 1,707).
DEFAULT_SHOT_TYPE_WEIGHTS: dict[str, float] = {
    "wrist": 760 / 1707,
    "snap": 427 / 1707,
    "slap": 192 / 1707,
    "backhand": 134 / 1707,
    "other": 194 / 1707,
}

VALID_POLICIES: tuple[str, ...] = (
    "neutral_marginalized",
    "single_wrist",
    "frame_context",
)
VALID_IS_FORWARD_MODES: tuple[str, ...] = (
    "common_forward",
    "roster_position",
    "common_defense",
)

# Canonical 5-ft grid centers.
CANONICAL_GRID_X_FULL: np.ndarray = np.arange(-97.5, 100.0, 5.0)
CANONICAL_GRID_X_OFFENSIVE: np.ndarray = np.arange(27.5, 90.0, 5.0)
CANONICAL_GRID_Y: np.ndarray = np.arange(-40.0, 45.0, 5.0)

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "statsyuk"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inside_rink(
    x_att: np.ndarray | Sequence[float] | pd.Series | float,
    y_att: np.ndarray | Sequence[float] | pd.Series | float,
    tolerance: float = 0.0,
) -> np.ndarray:
    """Return boolean mask for the rounded 200 x 85 ft rink with optional tolerance."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    x = np.asarray(x_att, dtype=float)
    y = np.asarray(y_att, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    ax = np.abs(x)
    ay = np.abs(y)
    rectangle = (ax <= RINK_HALF_LENGTH + tolerance) & (ay <= RINK_HALF_WIDTH + tolerance)
    corner = (ax > RINK_CORNER_X) & (ay > RINK_CORNER_Y)
    rounded = (ax - RINK_CORNER_X) ** 2 + (ay - RINK_CORNER_Y) ** 2 <= (
        RINK_CORNER_RADIUS + tolerance
    ) ** 2
    return finite & rectangle & (~corner | rounded)


def vectorized_point_in_polygon(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    polygon: Sequence[tuple[float, float]] = HOME_PLATE_POLYGON,
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon matching Statsyuk's boundary rule."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    px = np.asarray([pt[0] for pt in polygon], dtype=float)
    py = np.asarray([pt[1] for pt in polygon], dtype=float)
    qx = np.roll(px, -1)
    qy = np.roll(py, -1)

    x_col = x_arr[:, None]
    y_col = y_arr[:, None]
    cond_y = (y_col > np.minimum(py, qy)) & (y_col <= np.maximum(py, qy))
    cond_x = x_col <= np.maximum(px, qx)
    dy = qy - py
    safe_dy = np.where(py != qy, dy, 1.0)
    xinters = np.where(py != qy, (y_col - py) * (qx - px) / safe_dy + px, px)
    crossings = cond_y & cond_x & ((px == qx) | (x_col <= xinters))
    return (crossings.sum(axis=1) % 2) == 1


def compute_shot_type_weights(
    shot_attempts: pd.DataFrame,
    population: str = "source_population",
) -> dict[str, float]:
    """Compute empirical shot-type weights from pilot non-shootout attempts.

    Parameters
    ----------
    shot_attempts:
        Pilot `shot_attempts.parquet` table.
    population:
        `"source_population"` (non-shootout `shot-on-goal` + `goal`, matching
        Statsyuk's unblocked target definition) or `"unblocked"` (also includes
        `missed-shot`).
    """
    df = shot_attempts.copy()
    if "period_type" in df.columns:
        df = df.loc[df["period_type"].ne("SO")]
    if population == "source_population":
        if "model_target_compatibility" in df.columns:
            df = df.loc[df["model_target_compatibility"].eq("source_population")]
        else:
            df = df.loc[df["event_type"].isin(["shot-on-goal", "goal"])]
    elif population == "unblocked":
        df = df.loc[df["event_type"].ne("blocked-shot")]
    else:
        raise ValueError(f"Unsupported population: {population!r}")

    if df.empty:
        raise ValueError(f"No rows available for shot-type population {population!r}")

    col = "shot_type" if "shot_type" in df.columns else "shotType"
    mapped = df[col].where(df[col].isin(["wrist", "snap", "slap", "backhand"]), "other")
    counts = mapped.value_counts()
    total = float(len(df))
    return {key: float(counts.get(key, 0)) / total for key in SHOT_TYPE_KEYS}


def _validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
    unknown = set(weights.keys()) - set(SHOT_TYPE_KEYS)
    if unknown:
        raise ValueError(f"Unknown shot-type keys in weights: {sorted(unknown)}")
    cleaned = {key: float(weights.get(key, 0.0)) for key in SHOT_TYPE_KEYS}
    if any(not np.isfinite(val) or val < 0.0 for val in cleaned.values()):
        raise ValueError("Shot-type weights must be finite and non-negative")
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("Shot-type weights must sum to a positive value")
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Shot-type weights must sum to 1.0 (got {total})")
    return {key: val / total for key, val in cleaned.items()}


def _broadcast_array(
    value: Any,
    length: int,
    *,
    default: float,
    dtype: Any = float,
) -> np.ndarray:
    if value is None:
        return np.full(length, default, dtype=dtype)
    arr = np.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return np.full(length, arr.item(), dtype=dtype)
    if arr.shape != (length,):
        raise ValueError(f"Expected scalar or shape ({length},), got {arr.shape}")
    return arr


def _format_policy_id(
    policy: str,
    is_forward_mode: str,
    *,
    allow_behind_net: bool = False,
) -> str:
    suffix = "+behind_net" if allow_behind_net else ""
    return f"{policy}:{is_forward_mode}{suffix}"


def build_hypothetical_feature_matrix(
    x_att: np.ndarray | Sequence[float],
    y_att: np.ndarray | Sequence[float],
    feature_names: Sequence[str],
    *,
    is_forward: np.ndarray | Sequence[int] | int = 1,
    shot_type: str = "wrist",
    period: np.ndarray | Sequence[int] | int = 2,
    time_fraction: np.ndarray | Sequence[float] | float = 0.5,
    home_score: np.ndarray | Sequence[int] | int = 0,
    away_score: np.ndarray | Sequence[int] | int = 0,
    time_since_last_event: np.ndarray | Sequence[float] | float = 0.0,
    delta_x: np.ndarray | Sequence[float] | float = 0.0,
    delta_y: np.ndarray | Sequence[float] | float = 0.0,
    distance_from_last_event: np.ndarray | Sequence[float] | float | None = None,
    movement_angle: np.ndarray | Sequence[float] | float | None = None,
    movement_speed: np.ndarray | Sequence[float] | float | None = None,
) -> pd.DataFrame:
    """Build the 32-column Statsyuk feature matrix without x-mirroring or loops.

    Geometry is computed directly in attack-oriented coordinates `(x_att, y_att)`
    relative to the attacked net at `(89.0, 0.0)`.
    """
    x = np.asarray(x_att, dtype=float)
    y = np.asarray(y_att, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x_att and y_att must be 1-D arrays of equal length")
    n = len(x)
    names = list(feature_names)
    if n == 0:
        return pd.DataFrame(columns=names, dtype=float)

    dx_net = NET_X - x
    shot_distance = np.sqrt(dx_net**2 + y**2)
    shot_angle = np.degrees(np.arctan2(y, dx_net))

    is_fwd_arr = _broadcast_array(is_forward, n, default=1.0, dtype=float)
    dt_arr = _broadcast_array(time_since_last_event, n, default=0.0, dtype=float)
    dx_arr = _broadcast_array(delta_x, n, default=0.0, dtype=float)
    dy_arr = _broadcast_array(delta_y, n, default=0.0, dtype=float)

    if distance_from_last_event is None:
        dist_prev = np.hypot(dx_arr, dy_arr)
    else:
        dist_prev = _broadcast_array(distance_from_last_event, n, default=0.0, dtype=float)

    if movement_angle is None:
        move_angle = np.degrees(np.arctan2(dy_arr, dx_arr))
    else:
        move_angle = _broadcast_array(movement_angle, n, default=0.0, dtype=float)

    if movement_speed is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            move_speed = np.where(dt_arr == 0.0, np.where(dist_prev == 0.0, 0.0, np.inf), dist_prev / dt_arr)
    else:
        move_speed = _broadcast_array(movement_speed, n, default=0.0, dtype=float)

    dist_bin = np.zeros(n, dtype=float)
    dist_bin = np.where((shot_distance > 0.0) & (shot_distance <= 10.0), 1.0, dist_bin)
    dist_bin = np.where((shot_distance > 10.0) & (shot_distance <= 20.0), 2.0, dist_bin)
    dist_bin = np.where((shot_distance > 20.0) & (shot_distance <= 30.0), 3.0, dist_bin)
    dist_bin = np.where((shot_distance > 30.0) & (shot_distance <= 50.0), 4.0, dist_bin)
    dist_bin = np.where((shot_distance > 50.0) & (shot_distance <= 200.0), 5.0, dist_bin)

    in_slot = ((shot_distance < 25.0) & (np.abs(shot_angle) < 30.0)).astype(float)
    behind_net = ((x > NET_X) | (x < -NET_X)).astype(float)
    radial_distance = np.abs(y)
    home_plate = vectorized_point_in_polygon(x, y, HOME_PLATE_POLYGON).astype(float)

    period_arr = _broadcast_array(period, n, default=2.0, dtype=float)
    time_frac_arr = np.clip(_broadcast_array(time_fraction, n, default=0.5, dtype=float), 0.0, 1.0)
    home_arr = _broadcast_array(home_score, n, default=0.0, dtype=float)
    away_arr = _broadcast_array(away_score, n, default=0.0, dtype=float)
    diff = home_arr - away_arr

    score_down2 = (diff <= -2.0).astype(float)
    score_down1 = (diff == -1.0).astype(float)
    score_tie = (diff == 0.0).astype(float)
    score_up1 = (diff == 1.0).astype(float)
    score_up2 = (~((diff <= -2.0) | (diff == -1.0) | (diff == 0.0) | (diff == 1.0))).astype(float)

    if shot_type not in SHOT_TYPE_KEYS:
        raise ValueError(f"Unsupported shot_type: {shot_type!r}")

    columns: dict[str, np.ndarray] = {
        "shot_distance_calc": shot_distance,
        "shot_angle_calc": shot_angle,
        "is_forward": is_fwd_arr,
        "time_since_last_event": dt_arr,
        "distance_from_last_event": dist_prev,
        "delta_x": dx_arr,
        "delta_y": dy_arr,
        "movement_angle": move_angle,
        "movement_speed": move_speed,
        "distance_sq": shot_distance**2,
        "log_distance": np.log1p(shot_distance),
        "angle_sq": shot_angle**2,
        "dist_x_angle": shot_distance * shot_angle,
        "movement_speed_sq": move_speed**2,
        "time_since_last_event_sq": dt_arr**2,
        "dist_x_speed": shot_distance * move_speed,
        "dist_bin": dist_bin,
        "in_slot": in_slot,
        "behind_net": behind_net,
        "radial_distance": radial_distance,
        "home_plate": home_plate,
        "period": period_arr,
        "time_fraction": time_frac_arr,
        "scoreDiff_down1": score_down1,
        "scoreDiff_down2+": score_down2,
        "scoreDiff_tie": score_tie,
        "scoreDiff_up1": score_up1,
        "scoreDiff_up2+": score_up2,
        "shotType_backhand": np.full(n, float(shot_type == "backhand"), dtype=float),
        "shotType_slap": np.full(n, float(shot_type == "slap"), dtype=float),
        "shotType_snap": np.full(n, float(shot_type == "snap"), dtype=float),
        "shotType_wrist": np.full(n, float(shot_type == "wrist"), dtype=float),
    }

    extra = set(columns.keys()) - set(names)
    missing = set(names) - set(columns.keys())
    if extra or missing:
        raise ValueError(f"Feature contract mismatch: extra={sorted(extra)}, missing={sorted(missing)}")

    return pd.DataFrame({name: columns[name] for name in names})


class HypotheticalXGScorer:
    """Vectorized hypothetical-shot xG scorer backed by the exported Statsyuk booster."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        *,
        nthread: int = 4,
        shot_type_weights: Mapping[str, float] | None = None,
    ) -> None:
        if nthread < 0:
            raise ValueError("nthread must be >= 0")
        folder = Path(model_dir)
        self.contract = json.loads((folder / "feature_contract.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

        model_path = folder / "model.ubj"
        contract_path = folder / "feature_contract.json"
        if _sha256(model_path) != manifest["exported_model_sha256"]:
            raise ValueError("Exported model checksum mismatch")
        if _sha256(contract_path) != manifest["feature_contract_sha256"]:
            raise ValueError("Feature contract checksum mismatch")

        self.nthread = int(nthread)
        self.model = xgb.Booster(params={"device": "cpu", "nthread": self.nthread})
        self.model.load_model(model_path)
        self.model.set_param({"device": "cpu", "nthread": self.nthread})

        self.feature_names: list[str] = list(self.contract["feature_names"])
        if self.model.feature_names != self.feature_names:
            raise ValueError("Model feature names disagree with feature contract")

        self.version: str = str(manifest["model_id"])
        self.shot_type_weights: dict[str, float] = _validate_weights(
            DEFAULT_SHOT_TYPE_WEIGHTS if shot_type_weights is None else shot_type_weights
        )
        self._surface_cache: dict[tuple[Any, ...], pd.DataFrame] = {}

    def _predict_marginalized(
        self,
        base_features: pd.DataFrame,
        scenario_weights: Mapping[str, float],
    ) -> np.ndarray:
        n = len(base_features)
        if n == 0:
            return np.empty(0, dtype=float)

        active = [(st, float(w)) for st, w in scenario_weights.items() if float(w) > 0.0]
        if not active:
            raise ValueError("At least one scenario must have positive weight")

        shot_cols = [col for _, col in MODEL_SHOT_TYPE_COLS]
        if len(active) == 1:
            st, _ = active[0]
            X = base_features.copy()
            for col_st, col_name in MODEL_SHOT_TYPE_COLS:
                X[col_name] = float(st == col_st)
            preds = self.model.predict(xgb.DMatrix(X)).astype(float)
            if not np.isfinite(preds).all() or ((preds < 0.0) | (preds > 1.0)).any():
                raise ValueError("Model returned invalid probabilities")
            return preds

        # Stack scenarios into a single DMatrix so XGBoost evaluates all in one C++ call,
        # then take the weighted average of predicted probabilities (never features).
        blocks = []
        weights = []
        base_arr = base_features.to_numpy(dtype=float, copy=True)
        col_indices = {col: base_features.columns.get_loc(col) for col in shot_cols}
        for st, weight in active:
            block = base_arr.copy()
            for col_st, col_name in MODEL_SHOT_TYPE_COLS:
                block[:, col_indices[col_name]] = float(st == col_st)
            blocks.append(block)
            weights.append(weight)

        stacked = np.vstack(blocks)
        dmat = xgb.DMatrix(stacked, feature_names=self.feature_names)
        preds = self.model.predict(dmat).astype(float)
        if not np.isfinite(preds).all() or ((preds < 0.0) | (preds > 1.0)).any():
            raise ValueError("Model returned invalid probabilities")

        preds_matrix = preds.reshape(len(active), n)
        weight_vec = np.asarray(weights, dtype=float)
        return np.dot(weight_vec, preds_matrix)

    def score_points(
        self,
        x_att: np.ndarray | Sequence[float] | pd.Series,
        y_att: np.ndarray | Sequence[float] | pd.Series,
        *,
        policy: str = "neutral_marginalized",
        is_forward: np.ndarray | Sequence[int] | pd.Series | int | None = None,
        is_forward_mode: str | None = None,
        rink_tolerance: float = 0.0,
        allow_behind_net: bool = False,
        period: np.ndarray | Sequence[int] | int | None = None,
        time_fraction: np.ndarray | Sequence[float] | float | None = None,
        home_score: np.ndarray | Sequence[int] | int | None = None,
        away_score: np.ndarray | Sequence[int] | int | None = None,
        prev_x_att: np.ndarray | Sequence[float] | float | None = None,
        prev_y_att: np.ndarray | Sequence[float] | float | None = None,
        time_since_last_event: np.ndarray | Sequence[float] | float | None = None,
    ) -> pd.DataFrame:
        """Score hypothetical shots at attack-oriented `(x_att, y_att)` coordinates."""
        if policy not in VALID_POLICIES:
            raise ValueError(f"Unsupported policy {policy!r}; expected one of {VALID_POLICIES}")

        x = np.asarray(x_att, dtype=float)
        y = np.asarray(y_att, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("x_att and y_att must be 1-D arrays of equal length")
        n = len(x)

        if is_forward_mode is None:
            if is_forward is None:
                resolved_mode = "common_forward"
                is_fwd_arr = np.ones(n, dtype=float)
            else:
                is_fwd_arr = _broadcast_array(is_forward, n, default=1.0, dtype=float)
                if n > 0 and np.all(is_fwd_arr == 1.0):
                    resolved_mode = "common_forward"
                elif n > 0 and np.all(is_fwd_arr == 0.0):
                    resolved_mode = "common_defense"
                else:
                    resolved_mode = "roster_position"
        else:
            if is_forward_mode not in VALID_IS_FORWARD_MODES:
                raise ValueError(
                    f"Unsupported is_forward_mode {is_forward_mode!r}; "
                    f"expected one of {VALID_IS_FORWARD_MODES}"
                )
            resolved_mode = is_forward_mode
            if is_forward_mode == "common_forward":
                is_fwd_arr = np.ones(n, dtype=float)
            elif is_forward_mode == "common_defense":
                is_fwd_arr = np.zeros(n, dtype=float)
            else:
                if is_forward is None:
                    raise ValueError("is_forward must be supplied when is_forward_mode='roster_position'")
                is_fwd_arr = _broadcast_array(is_forward, n, default=np.nan, dtype=float)

        policy_id = _format_policy_id(policy, resolved_mode, allow_behind_net=allow_behind_net)
        status = np.full(n, "ok", dtype=object)
        flags = [[] for _ in range(n)]

        def add_flag(mask: np.ndarray, reason: str) -> None:
            for idx in np.flatnonzero(mask):
                flags[idx].append(reason)

        finite_coords = np.isfinite(x) & np.isfinite(y)
        status[~finite_coords] = "missing_coordinates"
        add_flag(~finite_coords, "missing_coordinates")

        in_rink = inside_rink(x, y, tolerance=rink_tolerance)
        outside_rink = finite_coords & ~in_rink
        status[outside_rink] = "outside_rink"
        add_flag(outside_rink, "outside_rink")

        defensive_half = in_rink & (x < 0.0)
        status[defensive_half] = "defensive_half_excluded"
        add_flag(defensive_half, "defensive_half_excluded")

        behind_net = in_rink & (x > NET_X)
        if allow_behind_net:
            add_flag(behind_net, "behind_net_extrapolation")
        else:
            status[behind_net] = "behind_net_excluded"
            add_flag(behind_net, "behind_net_excluded")

        outside_bounds = (status == "ok") & (
            (x > UPSTREAM_MAX_X) | (x < -UPSTREAM_MAX_X) | (np.abs(y) > UPSTREAM_MAX_ABS_Y)
        )
        status[outside_bounds] = "outside_upstream_bounds"
        add_flag(outside_bounds, "outside_upstream_bounds")

        missing_pos = (status == "ok") & ~np.isfinite(is_fwd_arr)
        status[missing_pos] = "missing_position"
        add_flag(missing_pos, "missing_position")

        if policy == "frame_context":
            period_arr = _broadcast_array(period, n, default=np.nan, dtype=float)
            time_frac_arr = _broadcast_array(time_fraction, n, default=np.nan, dtype=float)
            home_arr = _broadcast_array(home_score, n, default=np.nan, dtype=float)
            away_arr = _broadcast_array(away_score, n, default=np.nan, dtype=float)
            px_arr = _broadcast_array(prev_x_att, n, default=np.nan, dtype=float)
            py_arr = _broadcast_array(prev_y_att, n, default=np.nan, dtype=float)
            dt_arr = _broadcast_array(time_since_last_event, n, default=np.nan, dtype=float)

            ctx_finite = (
                np.isfinite(period_arr)
                & np.isfinite(time_frac_arr)
                & np.isfinite(home_arr)
                & np.isfinite(away_arr)
                & np.isfinite(px_arr)
                & np.isfinite(py_arr)
                & np.isfinite(dt_arr)
            )
            missing_ctx = (status == "ok") & ~ctx_finite
            status[missing_ctx] = "invalid_frame_context"
            add_flag(missing_ctx, "missing_frame_context")

            neg_dt = (status == "ok") & (dt_arr < 0.0)
            status[neg_dt] = "invalid_frame_context"
            add_flag(neg_dt, "negative_prior_interval")

            zero_dt = (status == "ok") & (dt_arr == 0.0)
            status[zero_dt] = "invalid_frame_context"
            add_flag(zero_dt, "zero_prior_interval")

            dx_arr = x - px_arr
            dy_arr = y - py_arr
        else:
            period_arr = _broadcast_array(period, n, default=2.0, dtype=float)
            time_frac_arr = _broadcast_array(time_fraction, n, default=0.5, dtype=float)
            home_arr = _broadcast_array(home_score, n, default=0.0, dtype=float)
            away_arr = _broadcast_array(away_score, n, default=0.0, dtype=float)
            dt_arr = np.zeros(n, dtype=float)
            dx_arr = np.zeros(n, dtype=float)
            dy_arr = np.zeros(n, dtype=float)

        q = np.full(n, np.nan, dtype=float)
        eligible_idx = np.flatnonzero(status == "ok")
        if len(eligible_idx) > 0:
            base_features = build_hypothetical_feature_matrix(
                x[eligible_idx],
                y[eligible_idx],
                self.feature_names,
                is_forward=is_fwd_arr[eligible_idx],
                shot_type="wrist",
                period=period_arr[eligible_idx],
                time_fraction=time_frac_arr[eligible_idx],
                home_score=home_arr[eligible_idx],
                away_score=away_arr[eligible_idx],
                time_since_last_event=dt_arr[eligible_idx],
                delta_x=dx_arr[eligible_idx],
                delta_y=dy_arr[eligible_idx],
            )
            finite_feat = np.isfinite(base_features.to_numpy(dtype=float)).all(axis=1)
            bad_pos = eligible_idx[~finite_feat]
            if len(bad_pos) > 0:
                status[bad_pos] = "nonfinite_features"
                add_flag(np.isin(np.arange(n), bad_pos), "nonfinite_features")

            good_mask = finite_feat
            good_idx = eligible_idx[good_mask]
            if len(good_idx) > 0:
                scenario_weights = (
                    {"wrist": 1.0} if policy == "single_wrist" else self.shot_type_weights
                )
                q[good_idx] = self._predict_marginalized(
                    base_features.loc[good_mask].reset_index(drop=True),
                    scenario_weights,
                )

        return pd.DataFrame(
            {
                "x_att": x,
                "y_att": y,
                "q": q,
                "q_status": pd.Series(status, dtype="string"),
                "q_flags": pd.Series([";".join(item) for item in flags], dtype="string"),
                "policy_id": pd.Series([policy_id] * n, dtype="string"),
            }
        )

    def build_spatial_surface(
        self,
        x_centers: Sequence[float] | np.ndarray | None = None,
        y_centers: Sequence[float] | np.ndarray | None = None,
        *,
        policy: str = "neutral_marginalized",
        is_forward_mode: str = "common_forward",
        rink_tolerance: float = 0.0,
        allow_behind_net: bool = False,
        offensive_zone_only: bool | None = None,
        cache: bool = True,
    ) -> pd.DataFrame:
        """Build (and optionally cache) a gridded `q(z)` surface over `(x_att, y_att)`."""
        if offensive_zone_only is None:
            offensive_zone_only = x_centers is None

        if x_centers is None:
            xs = (
                CANONICAL_GRID_X_OFFENSIVE.copy()
                if offensive_zone_only
                else CANONICAL_GRID_X_FULL.copy()
            )
        else:
            xs = np.asarray(x_centers, dtype=float)
            if offensive_zone_only:
                xs = xs[(xs >= OFFENSIVE_ZONE_BLUE_LINE_X) & (xs <= NET_X)]

        ys = CANONICAL_GRID_Y.copy() if y_centers is None else np.asarray(y_centers, dtype=float)

        cache_key = (
            tuple(np.round(xs, 6).tolist()),
            tuple(np.round(ys, 6).tolist()),
            policy,
            is_forward_mode,
            float(rink_tolerance),
            bool(allow_behind_net),
            tuple(self.shot_type_weights.items()),
        )
        if cache and cache_key in self._surface_cache:
            return self._surface_cache[cache_key].copy()

        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        flat_x = gx.ravel()
        flat_y = gy.ravel()
        scored = self.score_points(
            flat_x,
            flat_y,
            policy=policy,
            is_forward_mode=is_forward_mode,
            rink_tolerance=rink_tolerance,
            allow_behind_net=allow_behind_net,
        )
        scored["inside_rink"] = inside_rink(flat_x, flat_y, tolerance=rink_tolerance)
        scored["offensive_zone"] = scored["inside_rink"] & (flat_x >= OFFENSIVE_ZONE_BLUE_LINE_X) & (flat_x <= NET_X)
        scored["eligible"] = scored["q_status"].eq("ok")

        if cache:
            self._surface_cache[cache_key] = scored.copy()
        return scored

    def score_attackers(
        self,
        tracking_df: pd.DataFrame,
        *,
        policy: str = "neutral_marginalized",
        is_forward_mode: str = "common_forward",
        rink_tolerance: float = 1.0,
        allow_behind_net: bool = False,
        release_context_df: pd.DataFrame | None = None,
        attack_only: bool = True,
    ) -> pd.DataFrame:
        """Score attacking skaters at their current `(x_att, y_att)` without outcome leakage.

        Never reads retrospective/outcome columns (`is_scorer`, `shot_type`,
        `shotType`, `shot_made`, `post_release`, `post_goal`, `seconds_to_goal`).
        Preserves input row order and index.
        """
        if policy not in VALID_POLICIES:
            raise ValueError(f"Unsupported policy {policy!r}; expected one of {VALID_POLICIES}")
        if is_forward_mode not in VALID_IS_FORWARD_MODES:
            raise ValueError(
                f"Unsupported is_forward_mode {is_forward_mode!r}; "
                f"expected one of {VALID_IS_FORWARD_MODES}"
            )
        if not {"x_att", "y_att"}.issubset(tracking_df.columns):
            raise ValueError("tracking_df must contain 'x_att' and 'y_att' columns")

        result = tracking_df.copy()
        n = len(result)
        policy_id = _format_policy_id(policy, is_forward_mode, allow_behind_net=allow_behind_net)
        if n == 0:
            result["q"] = pd.Series(dtype=float)
            result["q_status"] = pd.Series(dtype="string")
            result["q_flags"] = pd.Series(dtype="string")
            result["policy_id"] = pd.Series(dtype="string")
            result["q_model_id"] = pd.Series(dtype="string")
            return result

        # Determine eligible attacking skater mask without touching outcome/scorer columns.
        skater_mask = np.ones(n, dtype=bool)
        if attack_only:
            if "entity_type" in result.columns:
                skater_mask &= result["entity_type"].eq("player").fillna(False).to_numpy()
            if "is_goalie" in result.columns:
                skater_mask &= ~result["is_goalie"].fillna(False).to_numpy(dtype=bool)
            if "is_scoring_team" in result.columns:
                skater_mask &= result["is_scoring_team"].fillna(False).to_numpy(dtype=bool)

        # Resolve is_forward safely without touching scorer/outcome fields.
        is_fwd_vals: np.ndarray | None = None
        if is_forward_mode == "roster_position":
            if "is_forward" in result.columns:
                is_fwd_vals = pd.to_numeric(result["is_forward"], errors="coerce").to_numpy(dtype=float)
            elif "position_code" in result.columns:
                pos = result["position_code"].astype("string")
                is_fwd_vals = np.where(
                    pos.isna(),
                    np.nan,
                    np.where(pos.isin(list(FORWARD_POSITIONS)), 1.0, np.where(pos.eq("D"), 0.0, np.nan)),
                )
            elif "player_position" in result.columns:
                pos = result["player_position"].astype("string")
                is_fwd_vals = np.where(
                    pos.isna(),
                    np.nan,
                    np.where(pos.isin(list(FORWARD_POSITIONS)), 1.0, np.where(pos.eq("D"), 0.0, np.nan)),
                )
            else:
                raise ValueError(
                    "is_forward_mode='roster_position' requires 'is_forward', "
                    "'position_code', or 'player_position' column"
                )

        # Resolve frame_context strictly from prior-event context columns.
        ctx_kwargs: dict[str, Any] = {}
        if policy == "frame_context":
            required_ctx = {
                "period",
                "flip",
                "frame_period_seconds_est",
                "context_period_seconds",
                "context_x",
                "context_y",
                "context_home_score",
                "context_away_score",
            }
            ctx_frame = result
            missing_cols = required_ctx - set(ctx_frame.columns)
            if missing_cols and release_context_df is not None:
                join_cols = ["game_id", "event_id", "frame_idx"]
                if not set(join_cols).issubset(ctx_frame.columns) or not set(join_cols).issubset(
                    release_context_df.columns
                ):
                    raise ValueError(
                        "Merging release_context_df requires 'game_id', 'event_id', 'frame_idx'"
                    )
                if release_context_df.duplicated(join_cols).any():
                    raise ValueError("release_context_df contains duplicate (game_id, event_id, frame_idx) keys")
                add_cols = [c for c in sorted(missing_cols) if c in release_context_df.columns]
                keep_cols = list(
                    dict.fromkeys(join_cols + [c for c in sorted(required_ctx) if c in ctx_frame.columns])
                )
                ctx_frame = ctx_frame[keep_cols].merge(
                    release_context_df[join_cols + add_cols],
                    on=join_cols,
                    how="left",
                    sort=False,
                    validate="many_to_one",
                )
                missing_cols = required_ctx - set(ctx_frame.columns)

            if missing_cols:
                raise ValueError(
                    f"policy='frame_context' missing required columns: {sorted(missing_cols)}"
                )

            flip = pd.to_numeric(ctx_frame["flip"], errors="coerce").to_numpy(dtype=float)
            ctx_x = pd.to_numeric(ctx_frame["context_x"], errors="coerce").to_numpy(dtype=float)
            ctx_y = pd.to_numeric(ctx_frame["context_y"], errors="coerce").to_numpy(dtype=float)
            frame_s = pd.to_numeric(ctx_frame["frame_period_seconds_est"], errors="coerce").to_numpy(dtype=float)
            ctx_s = pd.to_numeric(ctx_frame["context_period_seconds"], errors="coerce").to_numpy(dtype=float)

            ctx_kwargs = {
                "period": pd.to_numeric(ctx_frame["period"], errors="coerce").to_numpy(dtype=float),
                "time_fraction": frame_s / 1200.0,
                "home_score": pd.to_numeric(ctx_frame["context_home_score"], errors="coerce").to_numpy(dtype=float),
                "away_score": pd.to_numeric(ctx_frame["context_away_score"], errors="coerce").to_numpy(dtype=float),
                "prev_x_att": flip * ctx_x,
                "prev_y_att": flip * ctx_y,
                "time_since_last_event": frame_s - ctx_s,
            }

        q = np.full(n, np.nan, dtype=float)
        q_status = np.full(n, "not_attacking_skater", dtype=object)
        q_flags = np.full(n, "not_attacking_skater", dtype=object)

        atk_idx = np.flatnonzero(skater_mask)
        if len(atk_idx) > 0:
            x_atk = pd.to_numeric(result["x_att"].iloc[atk_idx], errors="coerce").to_numpy(dtype=float)
            y_atk = pd.to_numeric(result["y_att"].iloc[atk_idx], errors="coerce").to_numpy(dtype=float)
            sub_ctx = {k: v[atk_idx] for k, v in ctx_kwargs.items()}
            scored = self.score_points(
                x_atk,
                y_atk,
                policy=policy,
                is_forward=None if is_fwd_vals is None else is_fwd_vals[atk_idx],
                is_forward_mode=is_forward_mode,
                rink_tolerance=rink_tolerance,
                allow_behind_net=allow_behind_net,
                **sub_ctx,
            )
            q[atk_idx] = scored["q"].to_numpy(dtype=float)
            q_status[atk_idx] = scored["q_status"].to_numpy(dtype=object)
            q_flags[atk_idx] = scored["q_flags"].to_numpy(dtype=object)

        result["q"] = q
        result["q_status"] = pd.Series(q_status, index=result.index, dtype="string")
        result["q_flags"] = pd.Series(q_flags, index=result.index, dtype="string")
        result["policy_id"] = pd.Series([policy_id] * n, index=result.index, dtype="string")
        result["q_model_id"] = pd.Series([self.version] * n, index=result.index, dtype="string")
        return result


__all__ = [
    "CANONICAL_GRID_X_FULL",
    "CANONICAL_GRID_X_OFFENSIVE",
    "CANONICAL_GRID_Y",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_SHOT_TYPE_WEIGHTS",
    "HOME_PLATE_POLYGON",
    "HypotheticalXGScorer",
    "SHOT_TYPE_KEYS",
    "VALID_IS_FORWARD_MODES",
    "VALID_POLICIES",
    "build_hypothetical_feature_matrix",
    "compute_shot_type_weights",
    "inside_rink",
    "vectorized_point_in_polygon",
]
