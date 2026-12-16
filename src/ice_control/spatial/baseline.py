"""xG-weighted spatial control baseline (B_A, B_i), quality decomposition, and buildup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ice_control.control import (
    ControlParams,
    ControlResult,
    RinkGrid,
    geometric_control,
    tti_control,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer

REGIONS: tuple[str, ...] = ("shootable_oz", "slot", "home_plate")


def _region_masks(grid: RinkGrid) -> dict[str, np.ndarray]:
    """Return mapping from canonical region names to boolean cell masks."""
    return {
        "shootable_oz": np.asarray(grid.in_shootable_oz, dtype=bool),
        "slot": np.asarray(grid.in_slot, dtype=bool),
        "home_plate": np.asarray(grid.in_home_plate, dtype=bool),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Return numerator / denominator, or NaN when denominator is non-positive."""
    if not np.isfinite(denominator) or denominator <= 0.0:
        return float("nan")
    return float(numerator / denominator)


@dataclass
class SpatialBaselineResult:
    """Single-frame xG-weighted spatial control metrics and additive player components."""

    model_name: str
    B_attack_shootable_oz: float
    B_defend_shootable_oz: float
    total_xg_density_shootable_oz: float
    avg_q_controlled_attack_shootable_oz: float
    avg_q_controlled_defend_shootable_oz: float
    danger_share_attack_shootable_oz: float
    C_attack_shootable_oz: float
    C_defend_shootable_oz: float
    B_attack_slot: float
    B_defend_slot: float
    total_xg_density_slot: float
    avg_q_controlled_attack_slot: float
    avg_q_controlled_defend_slot: float
    danger_share_attack_slot: float
    C_attack_slot: float
    C_defend_slot: float
    B_attack_home_plate: float
    B_defend_home_plate: float
    total_xg_density_home_plate: float
    avg_q_controlled_attack_home_plate: float
    avg_q_controlled_defend_home_plate: float
    danger_share_attack_home_plate: float
    C_attack_home_plate: float
    C_defend_home_plate: float
    weighted_attack_surface: np.ndarray
    player_shares: pd.DataFrame
    max_additivity_error: float

    def to_summary_dict(self) -> dict[str, float | str]:
        """Return scalar summary metrics as a flat dictionary."""
        out: dict[str, float | str] = {
            "model": self.model_name,
            "max_additivity_error": self.max_additivity_error,
        }
        for region in REGIONS:
            for prefix in (
                "B_attack",
                "B_defend",
                "total_xg_density",
                "avg_q_controlled_attack",
                "avg_q_controlled_defend",
                "danger_share_attack",
                "C_attack",
                "C_defend",
            ):
                key = f"{prefix}_{region}"
                out[key] = float(getattr(self, key))
        return out


def build_grid_xg_weights(
    grid: RinkGrid,
    scorer: HypotheticalXGScorer,
    *,
    policy: str = "neutral_marginalized",
    is_forward_mode: str = "common_forward",
) -> np.ndarray:
    """Score ``grid`` once with ``scorer`` and validate shootable-region xG weights.

    Returns a 1-D float64 array of length ``grid.n_cells`` aligned with ``grid.cell_id``,
    with ``NaN`` outside eligible cells.
    """
    scored = scorer.score_points(
        grid.x,
        grid.y,
        policy=policy,
        is_forward_mode=is_forward_mode,
        rink_tolerance=0.0,
    )
    q_values = scored["q"].to_numpy(dtype=np.float64, copy=True)
    status = scored["q_status"].astype(str).to_numpy()

    for region_name, mask in _region_masks(grid).items():
        if not np.any(mask):
            raise ValueError(f"Grid region {region_name!r} contains zero cells")
        bad_status = mask & (status != "ok")
        if np.any(bad_status):
            raise ValueError(
                f"Grid region {region_name!r} has {int(bad_status.sum())} cells with q_status != 'ok'"
            )
        q_reg = q_values[mask]
        if not np.all(np.isfinite(q_reg)) or np.any((q_reg < 0.0) | (q_reg > 1.0)):
            raise ValueError(f"Grid region {region_name!r} contains invalid q values outside [0, 1]")

    return q_values


def compute_frame_spatial_baseline(
    control_result: ControlResult,
    grid: RinkGrid,
    q_grid: np.ndarray,
) -> SpatialBaselineResult:
    """Compute xG-weighted spatial control baseline metrics and additive player shares."""
    q_arr = np.asarray(q_grid, dtype=np.float64)
    if q_arr.shape != (grid.n_cells,):
        raise ValueError(f"Expected q_grid shape ({grid.n_cells},), got {q_arr.shape}")

    c_attack = np.asarray(control_result.attack_control, dtype=np.float64)
    c_defend = np.asarray(control_result.defend_control, dtype=np.float64)
    c_players = np.asarray(control_result.player_control, dtype=np.float64)
    if c_attack.shape != (grid.n_cells,) or c_defend.shape != (grid.n_cells,):
        raise ValueError("control_result team surfaces do not match grid.n_cells")
    if c_players.ndim != 2 or c_players.shape[1] != grid.n_cells:
        raise ValueError("control_result.player_control does not match grid.n_cells")

    area = np.asarray(grid.area_sqft, dtype=np.float64)
    is_scoring = np.asarray(control_result.is_scoring_team, dtype=bool)
    is_goalie = np.asarray(control_result.is_goalie, dtype=bool)

    player_data: dict[str, Any] = {
        "entity_id": np.asarray(control_result.entity_ids, dtype=np.int64),
        "player_id": np.asarray(control_result.player_ids, dtype=np.int64),
        "is_scoring_team": is_scoring,
        "is_goalie": is_goalie,
    }
    region_metrics: dict[str, float] = {}
    max_additivity_err = 0.0

    for region, mask in _region_masks(grid).items():
        if not np.any(mask):
            for prefix in (
                "B_attack",
                "B_defend",
                "total_xg_density",
                "avg_q_controlled_attack",
                "avg_q_controlled_defend",
                "danger_share_attack",
                "C_attack",
                "C_defend",
            ):
                region_metrics[f"{prefix}_{region}"] = float("nan")
            player_data[f"B_i_{region}"] = np.full(c_players.shape[0], np.nan, dtype=np.float64)
            player_data[f"C_i_{region}"] = np.full(c_players.shape[0], np.nan, dtype=np.float64)
            continue

        q_reg = q_arr[mask]
        if not np.all(np.isfinite(q_reg)):
            raise ValueError(f"Non-finite q_grid values found inside region {region!r}")

        a_reg = area[mask]
        total_area = float(a_reg.sum())
        if total_area <= 0.0:
            raise ValueError(f"Region {region!r} has non-positive total area {total_area}")

        ca_reg = c_attack[mask]
        cd_reg = c_defend[mask]
        aq = a_reg * q_reg

        b_atk_num = float(np.dot(ca_reg, aq))
        b_def_num = float(np.dot(cd_reg, aq))
        c_atk_area = float(np.dot(ca_reg, a_reg))
        c_def_area = float(np.dot(cd_reg, a_reg))
        total_q_area = float(aq.sum())

        b_atk = b_atk_num / total_area
        b_def = b_def_num / total_area
        total_xg_density = total_q_area / total_area
        avg_q_atk = _safe_ratio(b_atk_num, c_atk_area)
        avg_q_def = _safe_ratio(b_def_num, c_def_area)
        danger_share = _safe_ratio(b_atk_num, b_atk_num + b_def_num)
        c_atk_mean = c_atk_area / total_area
        c_def_mean = c_def_area / total_area

        b_players = (c_players[:, mask] @ aq) / total_area
        c_players_mean = (c_players[:, mask] @ a_reg) / total_area

        atk_err = abs(float(b_players[is_scoring].sum()) - b_atk)
        def_err = abs(float(b_players[~is_scoring].sum()) - b_def)
        max_additivity_err = max(max_additivity_err, atk_err, def_err)
        if atk_err > 1e-12 or def_err > 1e-12:
            raise ValueError(
                f"Additivity check failed in region {region!r}: "
                f"atk_err={atk_err:.3e}, def_err={def_err:.3e}"
            )

        region_metrics[f"B_attack_{region}"] = b_atk
        region_metrics[f"B_defend_{region}"] = b_def
        region_metrics[f"total_xg_density_{region}"] = total_xg_density
        region_metrics[f"avg_q_controlled_attack_{region}"] = avg_q_atk
        region_metrics[f"avg_q_controlled_defend_{region}"] = avg_q_def
        region_metrics[f"danger_share_attack_{region}"] = danger_share
        region_metrics[f"C_attack_{region}"] = c_atk_mean
        region_metrics[f"C_defend_{region}"] = c_def_mean
        player_data[f"B_i_{region}"] = b_players
        player_data[f"C_i_{region}"] = c_players_mean

    weighted_attack_surface = c_attack * np.where(grid.in_shootable_oz, q_arr, np.nan)
    player_shares = pd.DataFrame(player_data)

    return SpatialBaselineResult(
        model_name=control_result.model_name,
        weighted_attack_surface=weighted_attack_surface,
        player_shares=player_shares,
        max_additivity_error=max_additivity_err,
        **region_metrics,
    )


def _select_buildup_frame_indices(
    goal_frames: pd.DataFrame,
    window_seconds: float,
    sample_step_seconds: float,
) -> pd.DataFrame:
    """Select unique pre-release frames nearest to backward step targets from t=0."""
    unique_frames = (
        goal_frames[["frame_idx", "seconds_to_shot"]]
        .drop_duplicates(subset=["frame_idx"])
        .sort_values("frame_idx")
        .reset_index(drop=True)
    )
    if unique_frames.empty:
        return unique_frames

    times = unique_frames["seconds_to_shot"].to_numpy(dtype=np.float64)
    targets = np.sort(-np.arange(0.0, window_seconds + 1e-9, sample_step_seconds))
    tol = 0.5 * sample_step_seconds + 1e-6

    selected_pos: list[int] = []
    seen_pos: set[int] = set()
    for t_target in targets:
        diffs = np.abs(times - t_target)
        best_pos = int(np.argmin(diffs))
        if diffs[best_pos] <= tol and best_pos not in seen_pos:
            selected_pos.append(best_pos)
            seen_pos.add(best_pos)

    return unique_frames.iloc[selected_pos].sort_values("frame_idx").reset_index(drop=True)


def evaluate_buildup_spatial_baseline(
    tracking_with_vel: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    *,
    params: ControlParams | None = None,
    model: Literal["tti", "geometric"] = "tti",
    window_seconds: float = 5.0,
    sample_step_seconds: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate xG-weighted spatial baseline over the pre-release buildup window.

    Strictly filters to ``seconds_to_shot <= 0.0`` so zero post-release rows enter,
    samples frames in ``[-window_seconds, 0.0]`` at ``sample_step_seconds`` cadence,
    and returns ``(frame_metrics_df, player_buildup_df, goal_summary_df)``.
    """
    if window_seconds < 0.0:
        raise ValueError(f"window_seconds must be non-negative, got {window_seconds}")
    if sample_step_seconds <= 0.0:
        raise ValueError(f"sample_step_seconds must be positive, got {sample_step_seconds}")
    if model not in ("tti", "geometric"):
        raise ValueError(f"Unsupported control model: {model!r}")

    required = {"game_id", "event_id", "frame_idx", "seconds_to_shot"}
    missing = sorted(required - set(tracking_with_vel.columns))
    if missing:
        raise ValueError(f"tracking_with_vel missing required columns: {', '.join(missing)}")

    cfg = params or ControlParams()
    sec = pd.to_numeric(tracking_with_vel["seconds_to_shot"], errors="coerce")
    pre_mask = sec.notna() & (sec <= 0.0) & (sec >= -(window_seconds + 1e-5))
    pre_df = tracking_with_vel.loc[pre_mask].copy()
    if pre_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    pre_df["_sec_f64"] = pd.to_numeric(pre_df["seconds_to_shot"], errors="coerce").astype(float)

    frame_rows: list[dict[str, Any]] = []
    player_chunks: list[pd.DataFrame] = []

    for (game_id, event_id), goal_df in pre_df.groupby(["game_id", "event_id"], sort=True):
        selected = _select_buildup_frame_indices(
            goal_df.assign(seconds_to_shot=goal_df["_sec_f64"]),
            window_seconds=window_seconds,
            sample_step_seconds=sample_step_seconds,
        )
        if selected.empty:
            continue

        selected_ids = set(selected["frame_idx"].astype(int).tolist())
        sampled_goal = goal_df.loc[goal_df["frame_idx"].astype(int).isin(selected_ids)]

        for frame_idx, frame in sampled_goal.groupby("frame_idx", sort=True):
            sec_val = float(frame["_sec_f64"].iloc[0])
            if "is_shot_frame" in frame.columns:
                is_shot = bool(frame["is_shot_frame"].iloc[0])
            else:
                is_shot = abs(sec_val) <= 1e-6

            ctrl = (
                tti_control(frame, grid, cfg)
                if model == "tti"
                else geometric_control(frame, grid, cfg)
            )
            baseline = compute_frame_spatial_baseline(ctrl, grid, q_grid)

            frame_rows.append(
                {
                    "game_id": int(game_id),
                    "event_id": int(event_id),
                    "frame_idx": int(frame_idx),
                    "seconds_to_shot": sec_val,
                    "is_shot_frame": is_shot,
                    "resolution_ft": grid.resolution_ft,
                    "goalie_policy": cfg.goalie_policy,
                    "n_players": len(ctrl.player_ids),
                    "n_attack_players": int(ctrl.is_scoring_team.sum()),
                    "n_defend_players": int((~ctrl.is_scoring_team).sum()),
                    "converged": bool(ctrl.converged),
                    "n_steps_run": int(ctrl.n_steps_run),
                    **baseline.to_summary_dict(),
                }
            )

            p_df = baseline.player_shares.copy()
            p_df.insert(0, "model", model)
            p_df.insert(0, "is_shot_frame", is_shot)
            p_df.insert(0, "seconds_to_shot", sec_val)
            p_df.insert(0, "frame_idx", int(frame_idx))
            p_df.insert(0, "event_id", int(event_id))
            p_df.insert(0, "game_id", int(game_id))
            player_chunks.append(p_df)

    frame_metrics_df = pd.DataFrame(frame_rows)
    player_buildup_df = (
        pd.concat(player_chunks, ignore_index=True) if player_chunks else pd.DataFrame()
    )
    goal_summary_df = _summarize_goal_buildup(frame_metrics_df)
    return frame_metrics_df, player_buildup_df, goal_summary_df


def _summarize_goal_buildup(frame_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate frame-level buildup metrics into release snapshots and duration-normalized means."""
    if frame_metrics_df.empty:
        return pd.DataFrame()

    metric_cols: list[str] = []
    for region in REGIONS:
        for prefix in (
            "B_attack",
            "B_defend",
            "total_xg_density",
            "avg_q_controlled_attack",
            "avg_q_controlled_defend",
            "danger_share_attack",
            "C_attack",
            "C_defend",
        ):
            metric_cols.append(f"{prefix}_{region}")

    summary_rows: list[dict[str, Any]] = []
    for (game_id, event_id), grp in frame_metrics_df.groupby(["game_id", "event_id"], sort=True):
        grp_sorted = grp.sort_values("seconds_to_shot")
        min_sec = float(grp_sorted["seconds_to_shot"].min())
        max_sec = float(grp_sorted["seconds_to_shot"].max())
        release_rows = grp_sorted.loc[
            grp_sorted["is_shot_frame"] | (grp_sorted["seconds_to_shot"].abs() <= 1e-6)
        ]
        has_release = not release_rows.empty
        rel_row = release_rows.iloc[-1] if has_release else None

        row: dict[str, Any] = {
            "game_id": int(game_id),
            "event_id": int(event_id),
            "model": str(grp_sorted["model"].iloc[0]),
            "resolution_ft": float(grp_sorted["resolution_ft"].iloc[0]),
            "goalie_policy": str(grp_sorted["goalie_policy"].iloc[0]),
            "n_frames_sampled": int(len(grp_sorted)),
            "min_seconds_to_shot": min_sec,
            "max_seconds_to_shot": max_sec,
            "observed_window_seconds": float(max_sec - min_sec),
            "has_release_frame": bool(has_release),
            "all_converged": bool(grp_sorted["converged"].all()),
            "max_additivity_error": float(grp_sorted["max_additivity_error"].max()),
        }
        for col in metric_cols:
            vals = pd.to_numeric(grp_sorted[col], errors="coerce").to_numpy(dtype=np.float64)
            finite_vals = vals[np.isfinite(vals)]
            row[f"buildup_mean_{col}"] = (
                float(np.mean(finite_vals)) if finite_vals.size > 0 else float("nan")
            )
            row[f"release_{col}"] = float(rel_row[col]) if rel_row is not None else float("nan")

        summary_rows.append(row)

    return pd.DataFrame(summary_rows)
