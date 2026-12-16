"""Strictly causal (trailing-only) velocity estimation for tracking frames."""

import numpy as np
import pandas as pd

NOMINAL_DT_S = 0.1
MAX_CONTIGUOUS_DT_S = 0.25
DEFAULT_DECAY_TAU_S = 0.25


def estimate_velocities(
    tracking: pd.DataFrame,
    window_frames: int = 4,
    max_skater_speed_fps: float = 36.0,
    max_puck_speed_fps: float = 160.0,
    decay_tau_s: float = DEFAULT_DECAY_TAU_S,
) -> pd.DataFrame:
    """Estimate strictly causal trailing velocities on tracking frames.

    Groups by ``(game_id, event_id, entity_id)`` sorted by ``frame_idx``. Any
    non-positive step (``dt <= 0``) or timestamp gap (``dt > 0.25 s``) starts a
    new contiguous segment; differentiation and smoothing never cross segment or
    clip boundaries. At each segment start, velocity is ``0.0`` and
    ``velocity_segment_start`` is ``True``.

    Returns a copy of ``tracking`` (preserving original row order) with added
    columns: ``dt_s``, ``segment_id``, ``velocity_segment_start``, ``vx_raw``,
    ``vy_raw``, ``speed_raw``, ``vx``, ``vy``, ``speed``, ``speed_clamped``.
    """
    if window_frames < 1:
        raise ValueError(f"window_frames must be >= 1, got {window_frames}")
    if max_skater_speed_fps <= 0 or max_puck_speed_fps <= 0:
        raise ValueError("Speed limits must be positive")

    required = {"game_id", "event_id", "entity_id", "frame_idx", "time_stamp", "x_att", "y_att"}
    missing = sorted(required - set(tracking.columns))
    if missing:
        raise ValueError(f"Missing required tracking columns: {', '.join(missing)}")

    if tracking.empty:
        out = tracking.copy()
        for col, dtype in [
            ("dt_s", "float64"),
            ("segment_id", "int64"),
            ("velocity_segment_start", "bool"),
            ("vx_raw", "float64"),
            ("vy_raw", "float64"),
            ("speed_raw", "float64"),
            ("vx", "float64"),
            ("vy", "float64"),
            ("speed", "float64"),
            ("speed_clamped", "bool"),
        ]:
            out[col] = pd.Series(dtype=dtype, index=out.index)
        return out

    n = len(tracking)
    sort_cols = ["game_id", "event_id", "entity_id", "frame_idx"]
    work = tracking.reset_index(drop=True).copy()
    work["_orig_pos"] = np.arange(n, dtype=np.int64)
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    game = work["game_id"].to_numpy(dtype=np.int64)
    event = work["event_id"].to_numpy(dtype=np.int64)
    entity = work["entity_id"].to_numpy(dtype=np.int64)
    ts = work["time_stamp"].to_numpy(dtype=np.float64)
    x = work["x_att"].to_numpy(dtype=np.float64)
    y = work["y_att"].to_numpy(dtype=np.float64)

    same_group = (game[1:] == game[:-1]) & (event[1:] == event[:-1]) & (entity[1:] == entity[:-1])
    raw_dt = (ts[1:] - ts[:-1]) * NOMINAL_DT_S
    is_contiguous = same_group & (raw_dt > 0.0) & (raw_dt <= MAX_CONTIGUOUS_DT_S + 1e-12)

    seg_start = np.empty(n, dtype=bool)
    seg_start[0] = True
    seg_start[1:] = ~is_contiguous

    dt_s = np.full(n, np.nan, dtype=np.float64)
    dt_s[1:] = np.where(is_contiguous, raw_dt, np.nan)

    seg_id = np.cumsum(seg_start, dtype=np.int64) - 1

    # Raw 1-step trailing velocity within contiguous segments.
    vx_raw = np.zeros(n, dtype=np.float64)
    vy_raw = np.zeros(n, dtype=np.float64)
    valid_step = ~seg_start
    vx_raw[valid_step] = (x[1:][is_contiguous] - x[:-1][is_contiguous]) / raw_dt[is_contiguous]
    vy_raw[valid_step] = (y[1:][is_contiguous] - y[:-1][is_contiguous]) / raw_dt[is_contiguous]
    speed_raw = np.hypot(vx_raw, vy_raw)

    # Strictly causal weighted linear regression over up to window_frames trailing frames.
    if window_frames == 1:
        vx = np.zeros(n, dtype=np.float64)
        vy = np.zeros(n, dtype=np.float64)
    else:
        sum_w = np.zeros(n, dtype=np.float64)
        sum_w_tau = np.zeros(n, dtype=np.float64)
        sum_w_x = np.zeros(n, dtype=np.float64)
        sum_w_y = np.zeros(n, dtype=np.float64)

        lags = min(window_frames, n)
        taus = [None] * lags
        weights = [None] * lags
        valids = [None] * lags

        for d in range(lags):
            if d == 0:
                valid = np.ones(n, dtype=bool)
                tau = np.zeros(n, dtype=np.float64)
                w = np.ones(n, dtype=np.float64)
                xd = x
                yd = y
            else:
                valid = np.zeros(n, dtype=bool)
                valid[d:] = seg_id[d:] == seg_id[:-d]
                tau = np.zeros(n, dtype=np.float64)
                tau[d:] = np.where(valid[d:], (ts[:-d] - ts[d:]) * NOMINAL_DT_S, 0.0)
                w = np.zeros(n, dtype=np.float64)
                w[d:] = np.where(valid[d:], np.exp(tau[d:] / decay_tau_s), 0.0)
                xd = np.zeros(n, dtype=np.float64)
                xd[d:] = np.where(valid[d:], x[:-d], 0.0)
                yd = np.zeros(n, dtype=np.float64)
                yd[d:] = np.where(valid[d:], y[:-d], 0.0)

            valids[d] = valid
            taus[d] = tau
            weights[d] = w
            sum_w += w
            sum_w_tau += w * tau
            sum_w_x += w * xd
            sum_w_y += w * yd

        tau_bar = sum_w_tau / sum_w
        x_bar = sum_w_x / sum_w
        y_bar = sum_w_y / sum_w

        denom = np.zeros(n, dtype=np.float64)
        num_x = np.zeros(n, dtype=np.float64)
        num_y = np.zeros(n, dtype=np.float64)

        for d in range(lags):
            w = weights[d]
            dtau = np.where(valids[d], taus[d] - tau_bar, 0.0)
            if d == 0:
                dx = x - x_bar
                dy = y - y_bar
            else:
                dx = np.zeros(n, dtype=np.float64)
                dx[d:] = np.where(valids[d][d:], x[:-d] - x_bar[d:], 0.0)
                dy = np.zeros(n, dtype=np.float64)
                dy[d:] = np.where(valids[d][d:], y[:-d] - y_bar[d:], 0.0)
            denom += w * dtau * dtau
            num_x += w * dtau * dx
            num_y += w * dtau * dy

        has_slope = (~seg_start) & (denom > 1e-12)
        vx = np.zeros(n, dtype=np.float64)
        vy = np.zeros(n, dtype=np.float64)
        vx[has_slope] = num_x[has_slope] / denom[has_slope]
        vy[has_slope] = num_y[has_slope] / denom[has_slope]

    # Softly clamp unphysical speeds while preserving direction and raw speed diagnostics.
    speed_unclamped = np.hypot(vx, vy)
    if "entity_type" in work.columns:
        is_puck = work["entity_type"].astype(str).to_numpy() == "puck"
    else:
        is_puck = np.zeros(n, dtype=bool)
    max_speed = np.where(is_puck, float(max_puck_speed_fps), float(max_skater_speed_fps))
    speed_clamped = speed_unclamped > max_speed
    scale = np.where(speed_clamped, max_speed / np.maximum(speed_unclamped, 1e-12), 1.0)
    vx = vx * scale
    vy = vy * scale
    speed = np.hypot(vx, vy)

    work["dt_s"] = dt_s
    work["segment_id"] = seg_id
    work["velocity_segment_start"] = seg_start
    work["vx_raw"] = vx_raw
    work["vy_raw"] = vy_raw
    work["speed_raw"] = speed_raw
    work["vx"] = vx
    work["vy"] = vy
    work["speed"] = speed
    work["speed_clamped"] = speed_clamped

    # Restore caller's exact row order and index.
    restored = work.sort_values("_orig_pos", kind="mergesort").drop(columns=["_orig_pos"])
    restored.index = tracking.index
    return restored
