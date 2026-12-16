"""Player-level additive buildup attribution for B_i (spatial) and O_i = F_i * q_i."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ice_control.control import (
    ControlParams,
    RinkGrid,
    geometric_control,
    tti_control,
)
from ice_control.opportunity import HeuristicParams, OpportunityResult, score_frame_opportunity
from ice_control.spatial import REGIONS, compute_frame_spatial_baseline
from ice_control.xg.hypothetical import HypotheticalXGScorer

SPATIAL_REGIONS: tuple[str, ...] = REGIONS
OpportunityFn = Callable[[pd.DataFrame, HypotheticalXGScorer], OpportunityResult]


@dataclass
class BuildupAttributionResult:
    """Frame-level and goal/player-level additive buildup attribution outputs."""

    frame_team_df: pd.DataFrame
    frame_player_df: pd.DataFrame
    goal_attribution_df: pd.DataFrame
    player_attribution_df: pd.DataFrame
    window_s: float
    sample_step_s: float | None
    max_frame_additivity_error_B: float
    max_frame_additivity_error_O: float
    max_mean_additivity_error_B: float
    max_mean_additivity_error_O: float


def trapezoidal_integral_and_mean(
    times: np.ndarray,
    values: np.ndarray,
    observed_window_seconds: float | None = None,
) -> tuple[float, float]:
    """Compute trapezoidal integral and duration-normalized mean over sorted timestamps.

    For single-frame sequences or ``observed_window_seconds <= 0``, returns
    ``(0.0, float(np.mean(values)))`` so single-frame players never divide by zero.
    """
    t_arr = np.asarray(times, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    if t_arr.ndim != 1 or v_arr.ndim != 1 or len(t_arr) != len(v_arr):
        raise ValueError("times and values must be 1-D arrays of equal length")
    if len(t_arr) == 0:
        return 0.0, float("nan")

    order = np.argsort(t_arr, kind="mergesort")
    t_sorted = t_arr[order]
    v_sorted = v_arr[order]

    span = (
        float(t_sorted[-1] - t_sorted[0])
        if observed_window_seconds is None
        else float(observed_window_seconds)
    )
    if len(t_sorted) == 1 or span <= 0.0:
        return 0.0, float(np.mean(v_sorted))

    integral = float(np.trapezoid(v_sorted, x=t_sorted))
    return integral, float(integral / span)


def _select_buildup_frame_indices(
    goal_frames: pd.DataFrame,
    window_s: float,
    sample_step_s: float | None,
) -> pd.DataFrame:
    """Select unique pre-release frames in ``[-window_s, 0.0]``."""
    unique_frames = (
        goal_frames[["frame_idx", "seconds_to_shot"]]
        .drop_duplicates(subset=["frame_idx"])
        .sort_values("frame_idx")
        .reset_index(drop=True)
    )
    if unique_frames.empty:
        return unique_frames

    if sample_step_s is None:
        return unique_frames.sort_values(["seconds_to_shot", "frame_idx"]).reset_index(drop=True)

    times = unique_frames["seconds_to_shot"].to_numpy(dtype=np.float64)
    targets = np.sort(-np.arange(0.0, window_s + 1e-9, sample_step_s))
    tol = 0.5 * sample_step_s + 1e-6

    selected_pos: list[int] = []
    seen_pos: set[int] = set()
    for t_target in targets:
        diffs = np.abs(times - t_target)
        best_pos = int(np.argmin(diffs))
        if diffs[best_pos] <= tol and best_pos not in seen_pos:
            selected_pos.append(best_pos)
            seen_pos.add(best_pos)

    return (
        unique_frames.iloc[selected_pos]
        .sort_values(["seconds_to_shot", "frame_idx"])
        .reset_index(drop=True)
    )


def _filter_valid_scorable_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only frames with exactly 1 valid puck row and >= 1 valid player row."""
    if df.empty:
        return df

    etype = df["entity_type"].astype(str)
    is_puck = etype == "puck"
    is_player = etype == "player"

    finite_xyv = (
        np.isfinite(pd.to_numeric(df["x_att"], errors="coerce").to_numpy(dtype=np.float64))
        & np.isfinite(pd.to_numeric(df["y_att"], errors="coerce").to_numpy(dtype=np.float64))
        & np.isfinite(pd.to_numeric(df["vx"], errors="coerce").to_numpy(dtype=np.float64))
        & np.isfinite(pd.to_numeric(df["vy"], errors="coerce").to_numpy(dtype=np.float64))
    )
    valid_puck = is_puck & finite_xyv
    valid_player = is_player & finite_xyv & df["is_scoring_team"].notna().to_numpy()
    invalid_entity = (is_puck & ~valid_puck) | (is_player & ~valid_player)

    work = df.assign(
        _vpuck=valid_puck.astype(np.int64),
        _vplayer=valid_player.astype(np.int64),
        _inv=invalid_entity.astype(np.int64),
    )
    frame_stats = work.groupby(["game_id", "event_id", "frame_idx"], as_index=False).agg(
        _npuck=("_vpuck", "sum"),
        _nplayer=("_vplayer", "sum"),
        _ninv=("_inv", "sum"),
    )
    valid_keys = frame_stats.loc[
        (frame_stats["_npuck"] == 1) & (frame_stats["_nplayer"] >= 1) & (frame_stats["_ninv"] == 0),
        ["game_id", "event_id", "frame_idx"],
    ]
    if len(valid_keys) == len(frame_stats):
        return df
    return df.merge(valid_keys, on=["game_id", "event_id", "frame_idx"], how="inner")


def score_buildup_frames(
    tracking_with_vel: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    scorer: HypotheticalXGScorer,
    *,
    window_s: float = 5.0,
    sample_step_s: float | None = 0.5,
    control_params: ControlParams | None = None,
    control_model: Literal["tti", "geometric"] = "tti",
    opportunity_fn: OpportunityFn | None = None,
    opportunity_params: HeuristicParams | None = None,
    additivity_atol: float = 1e-11,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score sampled pre-release frames for both spatial baseline and opportunity shares.

    Strictly filters ``seconds_to_shot <= 0.0`` so zero post-release rows enter.
    Enforces exact frame-level additivity across attacking skaters (``atol=1e-11``).
    Returns ``(frame_team_df, frame_player_df)``.
    """
    if window_s < 0.0:
        raise ValueError(f"window_s must be non-negative, got {window_s}")
    if sample_step_s is not None and sample_step_s <= 0.0:
        raise ValueError(f"sample_step_s must be positive when provided, got {sample_step_s}")
    if control_model not in ("tti", "geometric"):
        raise ValueError(f"Unsupported control_model: {control_model!r}")

    required = {
        "game_id",
        "event_id",
        "frame_idx",
        "seconds_to_shot",
        "entity_type",
        "player_id",
        "is_scoring_team",
        "is_goalie",
        "x_att",
        "y_att",
        "vx",
        "vy",
    }
    missing = sorted(required - set(tracking_with_vel.columns))
    if missing:
        raise ValueError(f"tracking_with_vel missing required columns: {', '.join(missing)}")

    cfg = control_params or ControlParams()
    opp_cfg = opportunity_params or HeuristicParams()
    opp_scorer: OpportunityFn = (
        opportunity_fn
        if opportunity_fn is not None
        else (lambda frm, sc: score_frame_opportunity(frm, sc, opp_cfg))
    )

    sec = pd.to_numeric(tracking_with_vel["seconds_to_shot"], errors="coerce")
    pre_mask = sec.notna() & (sec <= 0.0) & (sec >= -(window_s + 1e-5))
    pre_df = _filter_valid_scorable_frames(tracking_with_vel.loc[pre_mask].copy())
    if pre_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    pre_df["_sec_f64"] = pd.to_numeric(pre_df["seconds_to_shot"], errors="coerce").astype(float)

    team_rows: list[dict[str, Any]] = []
    player_chunks: list[pd.DataFrame] = []

    optional_meta = [
        col
        for col in ("team_id", "team_abbrev", "position_code", "is_scorer", "is_assist1", "is_assist2")
        if col in pre_df.columns
    ]

    for (game_id, event_id), goal_df in pre_df.groupby(["game_id", "event_id"], sort=True):
        selected = _select_buildup_frame_indices(
            goal_df.assign(seconds_to_shot=goal_df["_sec_f64"]),
            window_s=window_s,
            sample_step_s=sample_step_s,
        )
        if selected.empty:
            continue

        selected_ids = set(selected["frame_idx"].astype(int).tolist())
        sampled_goal = goal_df.loc[goal_df["frame_idx"].astype(int).isin(selected_ids)]

        for frame_idx, frame in sampled_goal.groupby("frame_idx", sort=True):
            sec_val = float(frame["_sec_f64"].iloc[0])
            if "is_shot_frame" in frame.columns:
                is_shot = bool(frame["is_shot_frame"].astype("boolean").fillna(False).iloc[0])
            else:
                is_shot = abs(sec_val) <= 1e-6

            ctrl = (
                tti_control(frame, grid, cfg)
                if control_model == "tti"
                else geometric_control(frame, grid, cfg)
            )
            spatial = compute_frame_spatial_baseline(ctrl, grid, q_grid)
            opp = opp_scorer(frame, scorer)

            sp_df = spatial.player_shares.copy()
            opp_tbl = opp.player_table.copy()
            # Keep expected opportunity columns from opp_tbl and merge by player_id onto sp_df.
            opp_cols = [
                "player_id",
                "role",
                "dist_to_puck_ft",
                "q_status",
                "q_i",
                "F_i",
                "O_i",
            ]
            if not opp_tbl.empty:
                opp_sub = opp_tbl[opp_cols].copy()
                opp_sub["_is_scoring_join"] = True
                merged = sp_df.merge(
                    opp_sub,
                    left_on=["player_id", "is_scoring_team"],
                    right_on=["player_id", "_is_scoring_join"],
                    how="left",
                ).drop(columns=["_is_scoring_join"])
            else:
                merged = sp_df
                merged["role"] = pd.Series("none", index=merged.index, dtype="string")
                merged["dist_to_puck_ft"] = np.nan
                merged["q_status"] = pd.Series("none", index=merged.index, dtype="string")
                merged["q_i"] = np.nan
                merged["F_i"] = 0.0
                merged["O_i"] = 0.0

            merged["F_i"] = pd.to_numeric(merged["F_i"], errors="coerce").fillna(0.0)
            merged["O_i"] = pd.to_numeric(merged["O_i"], errors="coerce").fillna(0.0)
            merged["q_i"] = pd.to_numeric(merged["q_i"], errors="coerce")
            merged["role"] = merged["role"].astype("string").fillna("defender_or_goalie")
            merged["q_status"] = merged["q_status"].astype("string").fillna("not_attacking_skater")

            # Attach optional static player metadata from the frame without leaking into scoring.
            if optional_meta:
                player_rows = frame.loc[frame["entity_type"].astype(str) == "player"].drop_duplicates(
                    subset=["entity_id"]
                )
                meta_df = player_rows[["entity_id", *optional_meta]]
                merged = merged.merge(meta_df, on="entity_id", how="left")

            atk_skater_mask = merged["is_scoring_team"].to_numpy(dtype=bool) & (
                ~merged["is_goalie"].to_numpy(dtype=bool)
            )
            atk_all_mask = merged["is_scoring_team"].to_numpy(dtype=bool)

            max_b_err = 0.0
            for region in SPATIAL_REGIONS:
                b_team = float(getattr(spatial, f"B_attack_{region}"))
                sum_mask = atk_skater_mask if cfg.goalie_policy == "exclude" else atk_all_mask
                b_sum = float(merged.loc[sum_mask, f"B_i_{region}"].sum())
                err = abs(b_sum - b_team)
                max_b_err = max(max_b_err, err)
                if err > additivity_atol:
                    raise ValueError(
                        f"Frame spatial additivity failed for ({game_id}, {event_id}, {frame_idx}) "
                        f"in {region}: sum={b_sum:.12g}, team={b_team:.12g}, err={err:.3e}"
                    )

            o_sum = float(merged.loc[atk_skater_mask, "O_i"].sum())
            f_sum = float(merged.loc[atk_skater_mask, "F_i"].sum())
            o_err = abs(o_sum - float(opp.O_attack))
            f_err = abs(f_sum - float(opp.F_attack_total))
            if o_err > additivity_atol or f_err > additivity_atol:
                raise ValueError(
                    f"Frame opportunity additivity failed for ({game_id}, {event_id}, {frame_idx}): "
                    f"o_err={o_err:.3e}, f_err={f_err:.3e}"
                )

            team_row: dict[str, Any] = {
                "game_id": int(game_id),
                "event_id": int(event_id),
                "frame_idx": int(frame_idx),
                "seconds_to_shot": sec_val,
                "is_shot_frame": is_shot,
                "control_model": control_model,
                "resolution_ft": grid.resolution_ft,
                "goalie_policy": cfg.goalie_policy,
                "possession_state": opp.possession_state,
                "carrier_player_id": -1 if opp.carrier_player_id is None else int(opp.carrier_player_id),
                "F_attack_total": float(opp.F_attack_total),
                "F_other_or_no_shot": float(opp.F_other_or_no_shot),
                "O_attack": float(opp.O_attack),
                "converged": bool(ctrl.converged),
                "frame_additivity_error_B": max_b_err,
                "frame_additivity_error_O": max(o_err, f_err),
            }
            for region in SPATIAL_REGIONS:
                for prefix in ("B_attack", "B_defend", "C_attack", "C_defend"):
                    team_row[f"{prefix}_{region}"] = float(getattr(spatial, f"{prefix}_{region}"))
            team_rows.append(team_row)

            merged.insert(0, "is_shot_frame", is_shot)
            merged.insert(0, "seconds_to_shot", sec_val)
            merged.insert(0, "frame_idx", int(frame_idx))
            merged.insert(0, "event_id", int(event_id))
            merged.insert(0, "game_id", int(game_id))
            player_chunks.append(merged)

    frame_team_df = pd.DataFrame(team_rows)
    frame_player_df = pd.concat(player_chunks, ignore_index=True) if player_chunks else pd.DataFrame()
    return frame_team_df, frame_player_df


def aggregate_buildup_attribution(
    frame_team_df: pd.DataFrame,
    frame_player_df: pd.DataFrame,
    *,
    window_s: float = 5.0,
    sample_step_s: float | None = 0.5,
    full_window_slack_s: float = 0.5,
    additivity_atol: float = 1e-11,
) -> BuildupAttributionResult:
    """Integrate frame-level spatial and opportunity shares over ``[-window_s, 0.0]``.

    Handles line changes and single-frame players cleanly by integrating every
    player on the goal's sorted sampled frame grid (zero-padded when off-ice),
    guaranteeing exact player-to-team additivity in both integrals and
    duration-normalized means (``atol=1e-11``).
    """
    if frame_team_df.empty or frame_player_df.empty:
        empty = pd.DataFrame()
        return BuildupAttributionResult(
            frame_team_df=empty,
            frame_player_df=empty,
            goal_attribution_df=empty,
            player_attribution_df=empty,
            window_s=window_s,
            sample_step_s=sample_step_s,
            max_frame_additivity_error_B=0.0,
            max_frame_additivity_error_O=0.0,
            max_mean_additivity_error_B=0.0,
            max_mean_additivity_error_O=0.0,
        )

    t_sec = pd.to_numeric(frame_team_df["seconds_to_shot"], errors="coerce")
    t_mask = t_sec.notna() & (t_sec <= 0.0) & (t_sec >= -(window_s + 1e-5))
    sub_team = frame_team_df.loc[t_mask].copy()

    p_sec = pd.to_numeric(frame_player_df["seconds_to_shot"], errors="coerce")
    p_mask = p_sec.notna() & (p_sec <= 0.0) & (p_sec >= -(window_s + 1e-5))
    sub_player = frame_player_df.loc[p_mask].copy()

    team_metric_cols: list[str] = ["F_attack_total", "O_attack"]
    for region in SPATIAL_REGIONS:
        for prefix in ("B_attack", "B_defend", "C_attack", "C_defend"):
            team_metric_cols.append(f"{prefix}_{region}")

    player_metric_cols: list[str] = ["F_i", "O_i"]
    for region in SPATIAL_REGIONS:
        player_metric_cols.append(f"B_i_{region}")
        player_metric_cols.append(f"C_i_{region}")

    optional_meta = [
        col
        for col in ("team_id", "team_abbrev", "position_code", "is_scorer", "is_assist1", "is_assist2")
        if col in sub_player.columns
    ]

    goal_rows: list[dict[str, Any]] = []
    player_rows: list[dict[str, Any]] = []
    max_mean_err_b = 0.0
    max_mean_err_o = 0.0

    player_groups = {
        key: grp
        for key, grp in sub_player.groupby(["game_id", "event_id"], sort=False)
    }

    for (game_id, event_id), g_team in sub_team.groupby(["game_id", "event_id"], sort=True):
        g_sorted = g_team.sort_values(["seconds_to_shot", "frame_idx"]).reset_index(drop=True)
        frame_ids = g_sorted["frame_idx"].to_numpy(dtype=np.int64)
        t_goal = g_sorted["seconds_to_shot"].to_numpy(dtype=np.float64)
        n_frames = len(t_goal)
        min_sec = float(t_goal[0])
        max_sec = float(t_goal[-1])
        observed_window_s = float(max_sec - min_sec) if n_frames >= 2 else 0.0
        is_full_window = bool(observed_window_s >= (window_s - full_window_slack_s - 1e-6))
        window_cohort = "full_window" if is_full_window else "truncated_clip"

        release_idx_arr = np.flatnonzero(
            g_sorted["is_shot_frame"].to_numpy(dtype=bool) | (np.abs(t_goal) <= 1e-6)
        )
        has_release = len(release_idx_arr) > 0
        release_pos = int(release_idx_arr[-1]) if has_release else None
        release_frame_idx = int(frame_ids[release_pos]) if release_pos is not None else -1
        start_frame_idx = int(frame_ids[0])

        goalie_policy = str(g_sorted["goalie_policy"].iloc[0])

        g_row: dict[str, Any] = {
            "game_id": int(game_id),
            "event_id": int(event_id),
            "control_model": str(g_sorted["control_model"].iloc[0]),
            "goalie_policy": goalie_policy,
            "window_s": float(window_s),
            "n_frames_sampled": int(n_frames),
            "min_seconds_to_shot": min_sec,
            "max_seconds_to_shot": max_sec,
            "observed_window_seconds": observed_window_s,
            "is_full_window": is_full_window,
            "window_cohort": window_cohort,
            "has_release_frame": has_release,
            "all_converged": bool(g_sorted["converged"].all()),
            "max_frame_additivity_error_B": float(g_sorted["frame_additivity_error_B"].max()),
            "max_frame_additivity_error_O": float(g_sorted["frame_additivity_error_O"].max()),
        }

        for col in team_metric_cols:
            vals = g_sorted[col].to_numpy(dtype=np.float64)
            integ, mean_val = trapezoidal_integral_and_mean(t_goal, vals, observed_window_s)
            rel_val = float(vals[release_pos]) if release_pos is not None else float("nan")
            start_val = float(vals[0])
            g_row[f"integral_{col}"] = integ
            g_row[f"mean_{col}"] = mean_val
            g_row[f"release_{col}"] = rel_val
            g_row[f"delta_{col}"] = float(rel_val - start_val) if np.isfinite(rel_val) else float("nan")

        g_player = player_groups.get((game_id, event_id))
        if g_player is None or g_player.empty:
            goal_rows.append(g_row)
            continue

        frame_pos_map = {int(fid): idx for idx, fid in enumerate(frame_ids)}
        goal_player_rows: list[dict[str, Any]] = []

        # Group per player within this goal (preserving team/goalie flags).
        for (pid, is_atk, is_gk), p_grp in g_player.groupby(
            ["player_id", "is_scoring_team", "is_goalie"], sort=True
        ):
            p_fids = p_grp["frame_idx"].to_numpy(dtype=np.int64)
            present_mask = np.zeros(n_frames, dtype=bool)
            grid_positions = np.array([frame_pos_map[int(fid)] for fid in p_fids], dtype=np.int64)
            present_mask[grid_positions] = True

            n_present = int(present_mask.sum())
            player_obs_s = (
                float(np.trapezoid(present_mask.astype(np.float64), x=t_goal))
                if n_frames >= 2
                else 0.0
            )
            present_at_release = bool(release_pos is not None and present_mask[release_pos])
            present_at_start = bool(present_mask[0])

            p_row: dict[str, Any] = {
                "game_id": int(game_id),
                "event_id": int(event_id),
                "player_id": int(pid),
                "entity_id": int(p_grp["entity_id"].iloc[0]),
                "is_scoring_team": bool(is_atk),
                "is_goalie": bool(is_gk),
                "window_s": float(window_s),
                "observed_window_seconds": observed_window_s,
                "is_full_window": is_full_window,
                "window_cohort": window_cohort,
                "n_frames_goal": int(n_frames),
                "n_frames_present": n_present,
                "player_observed_seconds": player_obs_s,
                "present_at_release": present_at_release,
                "present_at_window_start": present_at_start,
                "has_release_frame": has_release,
            }
            for mcol in optional_meta:
                if mcol in ("is_scorer", "is_assist1", "is_assist2"):
                    p_row[mcol] = bool(p_grp[mcol].astype("boolean").fillna(False).any())
                else:
                    non_null = p_grp[mcol].dropna()
                    p_row[mcol] = non_null.iloc[0] if not non_null.empty else pd.NA

            for mcol in player_metric_cols:
                grid_vals = np.zeros(n_frames, dtype=np.float64)
                grid_vals[grid_positions] = p_grp[mcol].to_numpy(dtype=np.float64)
                integ, mean_val = trapezoidal_integral_and_mean(t_goal, grid_vals, observed_window_s)
                if release_pos is not None:
                    rel_val = float(grid_vals[release_pos])
                    delta_val = float(rel_val - grid_vals[0])
                else:
                    rel_val = float("nan")
                    delta_val = float("nan")
                p_row[f"integral_{mcol}"] = integ
                p_row[f"mean_{mcol}"] = mean_val
                p_row[f"release_{mcol}"] = rel_val
                p_row[f"delta_{mcol}"] = delta_val

            # Track q_i at release (NaN if absent or ineligible) and mean finite q_i when present.
            q_present = p_grp["q_i"].to_numpy(dtype=np.float64)
            finite_q = q_present[np.isfinite(q_present)]
            p_row["mean_q_i_when_present"] = (
                float(np.mean(finite_q)) if finite_q.size > 0 else float("nan")
            )
            if present_at_release:
                rel_match = p_grp.loc[p_grp["frame_idx"] == release_frame_idx, "q_i"]
                p_row["release_q_i"] = float(rel_match.iloc[0]) if not rel_match.empty else float("nan")
            else:
                p_row["release_q_i"] = float("nan")
            if present_at_start:
                st_match = p_grp.loc[p_grp["frame_idx"] == start_frame_idx, "q_i"]
                p_row["start_q_i"] = float(st_match.iloc[0]) if not st_match.empty else float("nan")
            else:
                p_row["start_q_i"] = float("nan")

            goal_player_rows.append(p_row)

        # Enforce exact additivity on duration-normalized means (and integrals).
        gp_df = pd.DataFrame(goal_player_rows)
        atk_sk = gp_df["is_scoring_team"].to_numpy(dtype=bool) & (
            ~gp_df["is_goalie"].to_numpy(dtype=bool)
        )
        atk_all = gp_df["is_scoring_team"].to_numpy(dtype=bool)
        sum_mask_b = atk_sk if goalie_policy == "exclude" else atk_all

        goal_err_b = 0.0
        for region in SPATIAL_REGIONS:
            sum_mean_b = float(gp_df.loc[sum_mask_b, f"mean_B_i_{region}"].sum())
            err_b = abs(sum_mean_b - g_row[f"mean_B_attack_{region}"])
            goal_err_b = max(goal_err_b, err_b)
            max_mean_err_b = max(max_mean_err_b, err_b)
            if err_b > additivity_atol:
                raise ValueError(
                    f"Mean spatial additivity failed for ({game_id}, {event_id}) in {region}: "
                    f"sum={sum_mean_b:.12g}, team={g_row[f'mean_B_attack_{region}']:.12g}, err={err_b:.3e}"
                )

        sum_mean_o = float(gp_df.loc[atk_sk, "mean_O_i"].sum())
        err_o = abs(sum_mean_o - g_row["mean_O_attack"])
        max_mean_err_o = max(max_mean_err_o, err_o)
        if err_o > additivity_atol:
            raise ValueError(
                f"Mean opportunity additivity failed for ({game_id}, {event_id}): "
                f"sum={sum_mean_o:.12g}, team={g_row['mean_O_attack']:.12g}, err={err_o:.3e}"
            )

        g_row["mean_additivity_error_B"] = goal_err_b
        g_row["mean_additivity_error_O"] = err_o
        goal_rows.append(g_row)
        player_rows.extend(goal_player_rows)

    goal_attribution_df = pd.DataFrame(goal_rows)
    player_attribution_df = pd.DataFrame(player_rows)
    return BuildupAttributionResult(
        frame_team_df=sub_team.reset_index(drop=True),
        frame_player_df=sub_player.reset_index(drop=True),
        goal_attribution_df=goal_attribution_df,
        player_attribution_df=player_attribution_df,
        window_s=float(window_s),
        sample_step_s=sample_step_s,
        max_frame_additivity_error_B=(
            float(goal_attribution_df["max_frame_additivity_error_B"].max())
            if not goal_attribution_df.empty
            else 0.0
        ),
        max_frame_additivity_error_O=(
            float(goal_attribution_df["max_frame_additivity_error_O"].max())
            if not goal_attribution_df.empty
            else 0.0
        ),
        max_mean_additivity_error_B=max_mean_err_b,
        max_mean_additivity_error_O=max_mean_err_o,
    )


def compute_buildup_attribution(
    tracking_with_vel: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    scorer: HypotheticalXGScorer,
    *,
    window_s: float = 5.0,
    sample_step_s: float | None = 0.5,
    full_window_slack_s: float = 0.5,
    control_params: ControlParams | None = None,
    control_model: Literal["tti", "geometric"] = "tti",
    opportunity_fn: OpportunityFn | None = None,
    opportunity_params: HeuristicParams | None = None,
    additivity_atol: float = 1e-11,
) -> BuildupAttributionResult:
    """Compute full additive buildup attribution for ``B_i`` and ``O_i = F_i * q_i``."""
    frame_team_df, frame_player_df = score_buildup_frames(
        tracking_with_vel,
        grid,
        q_grid,
        scorer,
        window_s=window_s,
        sample_step_s=sample_step_s,
        control_params=control_params,
        control_model=control_model,
        opportunity_fn=opportunity_fn,
        opportunity_params=opportunity_params,
        additivity_atol=additivity_atol,
    )
    return aggregate_buildup_attribution(
        frame_team_df,
        frame_player_df,
        window_s=window_s,
        sample_step_s=sample_step_s,
        full_window_slack_s=full_window_slack_s,
        additivity_atol=additivity_atol,
    )
