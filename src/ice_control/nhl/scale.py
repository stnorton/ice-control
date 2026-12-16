"""Vectorized, checksum-verified NHL season scaling builder and parity helpers."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import platform
import shutil
import time
import tracemalloc
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ice_control.xg import StatsyukScorer
from ice_control.xg.features import REQUIRED_COLUMNS

from .archive import acquire, extract_member, load_file_manifest
from .audit import rink_mask
from .events import elapsed_seconds, event_tables, goal_tags

_MISSING = object()
_UPSTREAM_AUDIT_COLS = (
    "sprite_exists",
    "parsed",
    "shot_confidence",
    "shot_method",
    "shotframe_index",
    "goalframe_index",
    "shot_n_contacts",
    "shot_pbp_err_ft",
    "note",
)


def _peak_memory_mb() -> float:
    """Return process peak working set in MiB on Windows, or tracemalloc peak fallback."""
    try:
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        if k32.K32GetProcessMemoryInfo(
            k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    if tracemalloc.is_tracing():
        _, peak = tracemalloc.get_traced_memory()
        return round(peak / (1024 * 1024), 2)
    return 0.0


def _dir_size_mb(path: Path) -> float:
    """Total size of all files under `path` in MiB."""
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def _build_timeline_index(timeline: pd.DataFrame) -> dict[tuple[int, int], tuple]:
    """Pre-index timeline events by (game_id, period) with numpy arrays."""
    if timeline.empty:
        return {}
    valid = timeline.loc[timeline["period"].notna() & timeline["period_seconds"].notna()]
    if valid.empty:
        return {}
    sec_vals = valid["period_seconds"].to_numpy(dtype=np.float64)
    eid_vals = valid["event_id"].to_numpy()
    hs_vals = valid["home_score_post"].to_numpy(dtype=np.int64)
    as_vals = valid["away_score_post"].to_numpy(dtype=np.int64)
    sit_vals = valid["situation_code"].to_numpy(dtype=object)
    index: dict[tuple[int, int], tuple] = {}
    for key, idx in valid.groupby(["game_id", "period"], sort=False).indices.items():
        ev_sec = sec_vals[idx]
        is_mono = len(ev_sec) <= 1 or bool(np.all(ev_sec[:-1] <= ev_sec[1:]))
        index[(int(key[0]), int(key[1]))] = (
            ev_sec,
            eid_vals[idx],
            hs_vals[idx],
            as_vals[idx],
            sit_vals[idx],
            is_mono,
        )
    return index


def normalize_tracking_fast(tracking: pd.DataFrame, timeline: pd.DataFrame) -> pd.DataFrame:
    """Vectorized replacement for audit.normalize_tracking using np.searchsorted.

    Produces identical columns and values to `audit.normalize_tracking` without
    the O(frames * events) inner Python loop.
    """
    result = tracking.copy(deep=False)
    result["frame_period_seconds_est"] = (
        result.abs_game_seconds - (result.period - 1) * 1200 + result.seconds_to_goal
    )
    result["frame_abs_seconds_est"] = result.abs_game_seconds + result.seconds_to_goal
    result["clock_uncertainty_seconds"] = 1.0
    result["post_release"] = result.seconds_to_shot.gt(0)
    result["post_goal"] = result.seconds_to_goal.gt(0)
    result["inside_rink_tolerance"] = rink_mask(result.x, result.y)

    n = len(result)
    if n == 0:
        result["context_event_id"] = pd.Series(dtype=float)
        result["context_home_score"] = pd.Series(dtype="int64")
        result["context_away_score"] = pd.Series(dtype="int64")
        result["context_situation_code"] = pd.Series(dtype=object)
        return result

    tl_index = _build_timeline_index(timeline)
    ctx_event_id = np.full(n, np.nan, dtype=np.float64)
    ctx_home_score = np.zeros(n, dtype=np.int64)
    ctx_away_score = np.zeros(n, dtype=np.int64)
    ctx_sit_code = np.full(n, None, dtype=object)
    matched_any = False
    matched_all = True

    g_arr = result["game_id"].to_numpy(dtype=np.float64, na_value=np.nan)
    p_arr = result["period"].to_numpy(dtype=np.float64, na_value=np.nan)
    t_arr = result["frame_period_seconds_est"].to_numpy(dtype=np.float64, na_value=np.nan)

    g_nan = np.isnan(g_arr)
    p_nan = np.isnan(p_arr)
    same_gp = ((g_arr[1:] == g_arr[:-1]) | (g_nan[1:] & g_nan[:-1])) & (
        (p_arr[1:] == p_arr[:-1]) | (p_nan[1:] & p_nan[:-1])
    )
    boundaries = np.flatnonzero(~same_gp) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    if len(starts) <= 50_000:
        slices = ((g_arr[s], p_arr[s], slice(s, e)) for s, e in zip(starts, ends, strict=True))
    else:
        gp_groups = result.groupby(["game_id", "period"], sort=False, dropna=False).indices
        slices = ((k[0], k[1], idx) for k, idx in gp_groups.items())

    for g_val, p_val, sel in slices:
        if pd.isna(g_val) or pd.isna(p_val):
            matched_all = False
            continue
        entry = tl_index.get((int(g_val), int(p_val)))
        if entry is None:
            matched_all = False
            continue
        ev_sec, ev_id, hs, as_, sit, is_mono = entry
        sec_slice = t_arr[sel]
        valid_mask = ~np.isnan(sec_slice)
        if is_mono:
            pos = np.searchsorted(ev_sec, sec_slice, side="left") - 1
        else:
            cmp_mask = sec_slice[:, None] > ev_sec[None, :]
            has_any = cmp_mask.any(axis=1)
            pos = np.where(has_any, len(ev_sec) - 1 - np.argmax(cmp_mask[:, ::-1], axis=1), -1)
        pos = np.where(valid_mask, pos, -1)
        hit = pos >= 0
        if not np.all(hit):
            matched_all = False
        if np.any(hit):
            matched_any = True
            hit_pos = pos[hit]
            if isinstance(sel, slice):
                hit_idx = np.flatnonzero(hit) + sel.start
            else:
                hit_idx = sel[hit]
            ctx_event_id[hit_idx] = ev_id[hit_pos]
            ctx_home_score[hit_idx] = hs[hit_pos]
            ctx_away_score[hit_idx] = as_[hit_pos]
            ctx_sit_code[hit_idx] = sit[hit_pos]

    if matched_any and matched_all:
        result["context_event_id"] = ctx_event_id.astype(np.int64)
    elif matched_any:
        result["context_event_id"] = ctx_event_id
    else:
        result["context_event_id"] = np.full(n, None, dtype=object)
    result["context_home_score"] = ctx_home_score
    result["context_away_score"] = ctx_away_score
    result["context_situation_code"] = ctx_sit_code
    return result


def _index_shifts(shifts: pd.DataFrame) -> tuple[dict, dict]:
    """Pre-index shifts by (game_id, period) and shift sources by game_id."""
    shifts_by_gp: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    sources_by_game: dict[int, str] = {}
    if shifts.empty:
        return shifts_by_gp, sources_by_game
    starts = shifts["start_abs_seconds"].to_numpy(dtype=np.float64)
    ends = shifts["end_abs_seconds"].to_numpy(dtype=np.float64)
    pids = shifts["player_id"].to_numpy(dtype=np.int64)
    has_source = "source" in shifts.columns
    src_vals = shifts["source"].to_numpy(dtype=object) if has_source else None
    for g_id, idx in shifts.groupby("game_id", sort=False).indices.items():
        if has_source and src_vals is not None:
            uniq = {str(s) for s in src_vals[idx] if pd.notna(s)}
            sources_by_game[g_id] = ";".join(sorted(uniq))
        else:
            sources_by_game[g_id] = ""
    for (g_id, period), idx in shifts.groupby(["game_id", "period"], sort=False).indices.items():
        shifts_by_gp[(g_id, period)] = (starts[idx], ends[idx], pids[idx])
    return shifts_by_gp, sources_by_game


def _index_tracking_clips(tracking: pd.DataFrame) -> dict[tuple[int, int], slice | np.ndarray]:
    """Map (game_id, event_id) to contiguous slices or index arrays without copying."""
    if tracking.empty:
        return {}
    clip_map: dict[tuple[int, int], slice | np.ndarray] = {}
    for key, idx in tracking.groupby(["game_id", "event_id"], sort=False).indices.items():
        if len(idx) and (idx[-1] - idx[0] + 1 == len(idx)) and np.all(np.diff(idx) == 1):
            clip_map[(key[0], key[1])] = slice(int(idx[0]), int(idx[-1]) + 1)
        else:
            clip_map[(key[0], key[1])] = idx
    return clip_map


def audit_goals_fast(
    goal_inventory: pd.DataFrame,
    tracking: pd.DataFrame,
    upstream_audit: pd.DataFrame,
    shifts: pd.DataFrame,
    rosters: pd.DataFrame,
    review_keys: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fast equivalent to `audit.audit_goals` using pre-indexed shifts and clips."""
    if review_keys is None:
        review_keys = set()

    if not upstream_audit.empty and upstream_audit.duplicated(["game_id", "event_id"]).any():
        raise ValueError("Duplicate keys in upstream_audit")

    avail_audit_cols = [c for c in _UPSTREAM_AUDIT_COLS if c in upstream_audit.columns]
    audit_map: dict[tuple[int, int], dict] = {}
    if not upstream_audit.empty:
        for row in upstream_audit[["game_id", "event_id", *avail_audit_cols]].itertuples(index=False):
            g_id, e_id, *vals = row
            audit_map[(g_id, e_id)] = dict(zip(avail_audit_cols, vals, strict=True))

    roster_team_map: dict[tuple[int, int], int] = {}
    if not rosters.empty:
        for g_id, p_id, t_id in zip(
            rosters["game_id"].to_numpy(),
            rosters["player_id"].to_numpy(),
            rosters["team_id"].to_numpy(),
            strict=True,
        ):
            roster_team_map[(g_id, p_id)] = t_id

    shifts_by_gp, shift_sources_by_game = _index_shifts(shifts)
    clip_map = _index_tracking_clips(tracking)

    # Pre-extract tracking columns as numpy/pandas arrays for fast per-goal slicing.
    has_tracking = not tracking.empty
    if has_tracking:
        t_is_shot = tracking["is_shot_frame"].to_numpy(dtype=bool, na_value=False)
        t_post_goal = tracking["post_goal"].to_numpy(dtype=bool, na_value=False)
        t_post_rel = tracking["post_release"].to_numpy(dtype=bool, na_value=False)
        t_net_src = tracking["net_source"].to_numpy(dtype=object)
        t_frame_idx = tracking["frame_idx"].to_numpy()
        t_time_stamp = tracking["time_stamp"].to_numpy()
        t_ent_type = tracking["entity_type"].to_numpy(dtype=object)
        t_player_id = tracking["player_id"].to_numpy()
        t_x_att = tracking["x_att"]
        t_y_att = tracking["y_att"]
        t_x = tracking["x"]
        t_y = tracking["y"]
        t_flip = tracking["flip"]
        t_rot_err_x = (t_x_att - t_x * t_flip).abs().to_numpy(dtype=np.float64, na_value=np.nan)
        t_rot_err_y = (t_y_att - t_y * t_flip).abs().to_numpy(dtype=np.float64, na_value=np.nan)
        x_dtype = np.float32 if str(t_x.dtype).lower() == "float32" else np.float64
        y_dtype = np.float32 if str(t_y.dtype).lower() == "float32" else np.float64
        t_x_np = t_x.to_numpy(dtype=x_dtype, na_value=np.nan)
        t_y_np = t_y.to_numpy(dtype=y_dtype, na_value=np.nan)
        t_team_id = tracking["team_id"].to_numpy() if "team_id" in tracking.columns else None
        t_is_goalie = (
            tracking["is_goalie"].to_numpy(dtype=bool, na_value=False)
            if "is_goalie" in tracking.columns
            else None
        )
        t_fps_est = (
            tracking["frame_period_seconds_est"].to_numpy(dtype=np.float64, na_value=np.nan)
            if "frame_period_seconds_est" in tracking.columns
            else None
        )
        t_stg = (
            tracking["seconds_to_goal"].to_numpy(dtype=np.float64, na_value=np.nan)
            if "seconds_to_goal" in tracking.columns
            else None
        )
        t_sts = (
            tracking["seconds_to_shot"].to_numpy(dtype=np.float64, na_value=np.nan)
            if "seconds_to_shot" in tracking.columns
            else None
        )
        t_inside = (
            tracking["inside_rink_tolerance"].to_numpy(dtype=bool, na_value=False)
            if "inside_rink_tolerance" in tracking.columns
            else None
        )

    records = []
    roster_rows = []

    for goal in goal_inventory.itertuples(index=False):
        key = (goal.game_id, goal.event_id)
        record = goal._asdict()
        record["selected_for_review"] = key in review_keys
        issues: list[str] = []
        sel = clip_map.get(key)
        audit = audit_map.get(key)
        for column in _UPSTREAM_AUDIT_COLS:
            record[column] = None if audit is None else audit.get(column)

        if sel is None:
            issues.append("tracking_missing")
            record.update(
                quality_status="unavailable",
                eligible_release_analysis=False,
                quality_flags=";".join(issues),
            )
            records.append(record)
            continue

        c_is_shot = t_is_shot[sel]
        c_post_goal = t_post_goal[sel]
        c_post_rel = t_post_rel[sel]
        c_net_src = t_net_src[sel]
        c_frame_idx = t_frame_idx[sel]
        c_time_stamp = t_time_stamp[sel]
        c_ent_type = t_ent_type[sel]
        c_player_id = t_player_id[sel]
        c_rot_x = t_rot_err_x[sel]
        c_rot_y = t_rot_err_y[sel]

        clip_len = len(c_is_shot)
        if clip_len == 0:
            issues.append("tracking_missing")
            record.update(
                quality_status="unavailable",
                eligible_release_analysis=False,
                quality_flags=";".join(issues),
            )
            records.append(record)
            continue

        record["tracking_rows"] = clip_len
        record["frame_count"] = int(len(np.unique(c_frame_idx)))
        record["post_goal_rows"] = int(c_post_goal.sum())
        record["post_release_rows"] = int(c_post_rel.sum())
        net_src_0 = c_net_src[0]
        record["upstream_net_source"] = net_src_0
        if pd.isna(net_src_0) or net_src_0 != "pbp":
            issues.append("attack_direction_fallback")

        # Unique frame_idx -> timestamp gap check matching drop_duplicates().sort_values("frame_idx")
        _, first_pos = np.unique(c_frame_idx, return_index=True)
        # Note: np.unique returns sorted unique values and indices of first occurrences.
        ts_sorted = c_time_stamp[first_pos]
        if len(ts_sorted) > 1:
            # Match pandas Series.diff() != 1 on ordered unique frames
            ts_series = pd.Series(ts_sorted)
            gap_count = int((ts_series.diff() != 1).iloc[1:].sum())
        else:
            gap_count = 0
        record["timestamp_gap_count"] = gap_count
        if gap_count:
            issues.append("nonuniform_frame_timestamps")

        player_mask = c_ent_type == "player"
        if np.any(player_mask):
            p_df = pd.DataFrame(
                {"frame_idx": c_frame_idx[player_mask], "player_id": c_player_id[player_mask]}
            )
            dup_players = p_df.duplicated(["frame_idx", "player_id"], keep=False)
            dup_count = int(dup_players.sum())
        else:
            dup_count = 0
        record["duplicate_player_frame_rows"] = dup_count
        if dup_count:
            issues.append("duplicate_player_frame")

        valid_rot_x = c_rot_x[~np.isnan(c_rot_x)]
        valid_rot_y = c_rot_y[~np.isnan(c_rot_y)]
        if len(valid_rot_x) or len(valid_rot_y):
            max_err = max(
                float(valid_rot_x.max()) if len(valid_rot_x) else 0.0,
                float(valid_rot_y.max()) if len(valid_rot_y) else 0.0,
            )
            record["coordinate_rotation_max_error"] = max_err
            if max_err > 0.01:
                issues.append("coordinate_rotation_error")
        else:
            record["coordinate_rotation_max_error"] = None
            issues.append("attack_direction_missing")

        rel_pos = np.flatnonzero(c_is_shot)
        if len(rel_pos) == 0:
            issues.append("release_missing")
            record.update(
                quality_status="unavailable",
                eligible_release_analysis=False,
                quality_flags=";".join(issues),
            )
            records.append(record)
            continue

        if record["shot_confidence"] != "high":
            issues.append("release_needs_review")

        r_ent_type = c_ent_type[rel_pos]
        r_player_id = c_player_id[rel_pos]
        r_x = t_x_np[sel][rel_pos]
        r_y = t_y_np[sel][rel_pos]
        r_team = t_team_id[sel][rel_pos]
        r_goalie = t_is_goalie[sel][rel_pos]
        r_frame_idx = c_frame_idx[rel_pos]
        r_inside = t_inside[sel][rel_pos]

        puck_rel = np.flatnonzero(r_ent_type == "puck")
        player_rel = np.flatnonzero(r_ent_type == "player")
        p_pids = r_player_id[player_rel]
        p_teams = r_team[player_rel]
        p_goalie = r_goalie[player_rel]
        p_frames = r_frame_idx[player_rel]

        scorer_rel = np.flatnonzero(p_pids == goal.shooting_player_id)
        record["release_puck_count"] = int(len(puck_rel))
        valid_p_pids = [int(pid) for pid in p_pids if pd.notna(pid)]
        record["release_player_count"] = len(set(valid_p_pids))
        record["release_home_skater_count"] = int(
            np.sum((p_teams == goal.home_team_id) & (~p_goalie))
        )
        record["release_away_skater_count"] = int(
            np.sum((p_teams == goal.away_team_id) & (~p_goalie))
        )
        record["release_goalie_count"] = int(np.sum(p_goalie))
        record["release_time_est"] = float(t_fps_est[sel][rel_pos[0]])
        record["release_to_goal_seconds"] = float(-t_stg[sel][rel_pos[0]])
        record["observed_buildup_seconds"] = float(-np.nanmin(t_sts[sel]))
        record["full_five_second_buildup"] = record["observed_buildup_seconds"] >= 5

        if record["release_time_est"] < 0:
            issues.append("release_before_period")
        if len(puck_rel) != 1:
            issues.append("release_puck_missing_or_duplicate")
        if len(scorer_rel) != 1:
            issues.append("release_scorer_missing_or_duplicate")

        has_xy = goal.x_coord is not None and not pd.isna(goal.x_coord)
        if len(puck_rel) == 1 and has_xy:
            px = r_x[puck_rel[0]]
            py = r_y[puck_rel[0]]
            record["puck_pbp_error_ft"] = math.hypot(px - goal.x_coord, py - goal.y_coord)
            record["flipped_y_pbp_error_ft"] = math.hypot(px - goal.x_coord, -py - goal.y_coord)
            if record["puck_pbp_error_ft"] > 10:
                issues.append("release_location_disagrees")
        if len(scorer_rel) == 1 and has_xy:
            sx = r_x[player_rel[scorer_rel[0]]]
            sy = r_y[player_rel[scorer_rel[0]]]
            record["scorer_pbp_error_ft"] = math.hypot(sx - goal.x_coord, sy - goal.y_coord)

        outside = int(np.sum(~r_inside))
        record["release_outside_rink_count"] = outside
        if outside:
            issues.append("release_coordinates_outside_rink")

        if goal.game_id not in shift_sources_by_game:
            possible: set[int] = set()
            certain: set[int] = set()
            issues.append("shifts_missing")
            shift_sources_val = ""
        else:
            shift_sources_val = shift_sources_by_game[goal.game_id]
            gp = shifts_by_gp.get((goal.game_id, goal.period))
            if gp is None:
                possible, certain = set(), set()
            else:
                s_starts, s_ends, s_pids = gp
                t_rel = (goal.period - 1) * 1200 + record["release_time_est"]
                possible = set(s_pids[(s_starts <= t_rel + 1.0) & (s_ends > t_rel - 1.0)].tolist())
                certain = set(s_pids[(s_starts <= t_rel - 1.0) & (s_ends > t_rel + 1.0)].tolist())

        tracked = set(valid_p_pids)
        record["tracked_not_possible_shift"] = len(tracked - possible)
        record["certain_shift_not_tracked"] = len(certain - tracked)
        record["shift_boundary_uncertain_count"] = len((possible - certain) & tracked)
        record["shift_sources"] = shift_sources_val
        if tracked - possible:
            issues.append("tracked_player_outside_shift")
        if certain - tracked:
            issues.append("on_shift_player_missing")

        roster_mismatches = 0
        rel_time = record["release_time_est"]
        for f_idx, pid_raw, t_id in zip(p_frames, p_pids, p_teams, strict=True):
            pid = int(pid_raw)
            roster_team = roster_team_map.get((goal.game_id, pid), _MISSING)
            match = roster_team is not _MISSING and roster_team == t_id
            roster_mismatches += int(not match)
            roster_rows.append(
                {
                    "game_id": goal.game_id,
                    "event_id": goal.event_id,
                    "frame_idx": f_idx,
                    "player_id": pid,
                    "team_id": t_id,
                    "roster_team_match": match,
                    "shift_membership": "certain"
                    if pid in certain
                    else "boundary_uncertain"
                    if pid in possible
                    else "outside",
                    "release_time_est": rel_time,
                }
            )
        record["roster_team_mismatch_count"] = roster_mismatches
        if roster_mismatches:
            issues.append("roster_team_mismatch")
        record["eligible_release_analysis"] = not issues
        record["quality_status"] = "review" if issues else "ready"
        record["quality_flags"] = ";".join(issues)
        records.append(record)

    result = pd.DataFrame(records)
    if result.duplicated(["game_id", "event_id"]).any() or len(result) != len(goal_inventory):
        raise ValueError("Goal audit failed one-row-per-goal reconciliation")
    return result, pd.DataFrame(roster_rows)


def select_season_games(
    all_game_ids: list[int],
    *,
    max_games: int = 0,
    game_ids: list[int] | tuple[int, ...] | set[int] | None = None,
) -> list[int]:
    """Deterministically select games by explicit list, uniform stride, or full season."""
    sorted_all = sorted(int(g) for g in all_game_ids)
    all_set = set(sorted_all)
    if game_ids is not None:
        selected = sorted({int(g) for g in game_ids})
        missing = [g for g in selected if g not in all_set]
        if missing:
            raise ValueError(f"Requested game_ids not in archive: {missing[:5]}")
        return selected
    if max_games < 0:
        raise ValueError("max_games must be non-negative")
    if max_games == 0 or max_games >= len(sorted_all):
        return sorted_all
    indices = np.linspace(0, len(sorted_all) - 1, num=max_games, dtype=int)
    if len(set(indices.tolist())) != max_games:
        raise ValueError("Uniform stride produced duplicate game indices")
    return [sorted_all[i] for i in indices]


def _build_analysis_tables(
    root: Path,
    work: Path,
    pbp_paths: list[Path],
    *,
    season: str,
    include_statsyuk_scores: bool = False,
) -> dict:
    """Build normalized tracking, goal audit, and downstream analysis parquets in `work/analysis`."""
    t2 = time.monotonic()
    timelines, attempts, rosters = [], [], []
    for path in pbp_paths:
        pbp = json.loads(path.read_bytes())
        events, shot_df = event_tables(pbp)
        timelines.append(events)
        attempts.append(shot_df)
        for player in pbp.get("rosterSpots", []):
            rosters.append(
                {
                    "game_id": pbp["id"],
                    "player_id": player["playerId"],
                    "team_id": player["teamId"],
                    "position_code": player.get("positionCode"),
                    "sweater_number": player.get("sweaterNumber"),
                    "player_name": (
                        f"{player.get('firstName', {}).get('default', '')} "
                        f"{player.get('lastName', {}).get('default', '')}"
                    ),
                }
            )
    timeline = pd.concat(timelines, ignore_index=True)
    shots = pd.concat(attempts, ignore_index=True)
    roster = pd.DataFrame(rosters)
    if roster.duplicated(["game_id", "player_id"]).any():
        raise ValueError("Duplicate game roster IDs")
    if timeline.duplicated(["game_id", "event_id"]).any():
        raise ValueError("Duplicate timeline keys")
    events_seconds = round(time.monotonic() - t2, 3)

    t3 = time.monotonic()
    tracking = pd.read_parquet(
        work / f"processed/tracking/{season}.parquet", dtype_backend="numpy_nullable"
    )
    tracking = normalize_tracking_fast(tracking, timeline)
    gc.collect()
    normalize_tracking_seconds = round(time.monotonic() - t3, 3)

    t4 = time.monotonic()
    shifts = pd.read_parquet(work / f"processed/shifts/{season}.parquet")
    upstream_audit = pd.read_parquet(work / f"audit/completeness_{season}.parquet")
    goals = shots.loc[shots.shot_made.eq(1)].copy()
    goals["selection_tags"] = goals.apply(goal_tags, axis=1)
    audit, membership = audit_goals_fast(
        goals, tracking, upstream_audit, shifts, roster, review_keys=set()
    )
    audit_goals_seconds = round(time.monotonic() - t4, 3)

    quality_by_team = audit.groupby(["season", "shooting_team_id"], dropna=False).agg(
        goal_count=("event_id", "size"), ready_count=("eligible_release_analysis", "sum")
    )
    quality_by_team["ready_fraction"] = quality_by_team.ready_count / quality_by_team.goal_count
    quality_by_team = quality_by_team.reset_index()

    quality_by_situation = audit.groupby(["season", "situation", "empty_net"], dropna=False).agg(
        goal_count=("event_id", "size"), ready_count=("eligible_release_analysis", "sum")
    )
    quality_by_situation["ready_fraction"] = (
        quality_by_situation.ready_count / quality_by_situation.goal_count
    )
    quality_by_situation = quality_by_situation.reset_index()

    release_meta = audit[["game_id", "event_id", "release_time_est", "release_to_goal_seconds"]]
    shots = shots.merge(release_meta, on=["game_id", "event_id"], how="left", validate="one_to_one")
    previous_seconds = shots.prev_event_time.map(elapsed_seconds)
    has_release = shots.release_time_est.notna()
    same_period = shots.period_number.eq(shots.prev_event_period) & previous_seconds.notna()
    shots["prior_context_release_status"] = np.select(
        [
            ~has_release,
            ~same_period,
            previous_seconds.gt(shots.release_time_est + 1),
            previous_seconds.ge(shots.release_time_est - 1),
        ],
        [
            "release_not_available",
            "other_period_or_missing",
            "clearly_after_estimated_release",
            "overlaps_release_uncertainty",
        ],
        default="before_estimated_release",
    )
    shots["model_input_time_anchor"] = "integer_pbp_shot_event_time"
    shots["model_target_compatibility"] = shots.event_type.map(
        {
            "goal": "source_population",
            "shot-on-goal": "source_population",
            "blocked-shot": "source_population_coordinate_caution",
            "missed-shot": "absent_from_source_population",
        }
    )

    release_context = tracking.loc[
        tracking.is_shot_frame,
        [
            "game_id",
            "event_id",
            "frame_idx",
            "frame_period_seconds_est",
            "clock_uncertainty_seconds",
            "context_event_id",
            "context_home_score",
            "context_away_score",
            "context_situation_code",
        ],
    ].drop_duplicates()
    release_context = release_context.merge(
        timeline[
            ["game_id", "event_id", "event_type", "period_seconds", "x_coord", "y_coord"]
        ].rename(
            columns={
                "event_id": "context_event_id",
                "event_type": "context_event_type",
                "period_seconds": "context_period_seconds",
                "x_coord": "context_x",
                "y_coord": "context_y",
            }
        ),
        on=["game_id", "context_event_id"],
        how="left",
        validate="many_to_one",
    )

    tables: list[tuple[str, pd.DataFrame]] = [
        ("timeline", timeline),
        ("shot_attempts", shots),
        ("rosters", roster),
        ("tracking", tracking),
        ("goal_audit", audit),
        ("release_roster_audit", membership),
        ("release_context", release_context),
        ("quality_by_team", quality_by_team),
        ("quality_by_situation", quality_by_situation),
    ]
    scoring_status_counts = None
    if include_statsyuk_scores:
        input_columns = [
            "game_id",
            "event_id",
            "event_type",
            "shot_made",
            "model_target_compatibility",
            "mapping_flags",
            "prior_context_release_status",
            "model_input_time_anchor",
        ] + list(REQUIRED_COLUMNS)
        inputs = shots[input_columns].copy()
        scored = StatsyukScorer(root / "models/statsyuk").score(inputs)
        scored["interpretation"] = "mapping_smoke_test_not_validated_xg"
        scoring_status_counts = scored.xg_status.value_counts().to_dict()
        tables.extend([("statsyuk_inputs", inputs), ("statsyuk_mapping_scores", scored)])

    output = work / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    t5 = time.monotonic()
    for name, frame in tables:
        frame.to_parquet(output / f"{name}.parquet", index=False)
    write_parquet_seconds = round(time.monotonic() - t5, 3)

    same_keys = len(audit) == len(goals) == len(upstream_audit)
    if not same_keys:
        raise ValueError("Season cohort goal counts disagree")

    flags = Counter(flag for value in audit.quality_flags for flag in value.split(";") if flag)
    snapshot = tracking.loc[tracking.is_shot_frame & tracking.entity_type.eq("puck")]
    upstream_shots_count = len(pd.read_parquet(work / f"processed/shots/{season}.parquet"))
    excluded_so = int(
        (
            timeline.event_type.isin({"goal", "shot-on-goal", "missed-shot", "blocked-shot"})
            & timeline.period_type.eq("SO")
        ).sum()
    )
    puck_notna = (
        int(audit.puck_pbp_error_ft.notna().sum()) if "puck_pbp_error_ft" in audit.columns else 0
    )
    flipped_notna = (
        int(audit.flipped_y_pbp_error_ft.notna().sum())
        if "flipped_y_pbp_error_ft" in audit.columns
        else 0
    )
    return {
        "output": output,
        "events_seconds": events_seconds,
        "normalize_tracking_seconds": normalize_tracking_seconds,
        "audit_goals_seconds": audit_goals_seconds,
        "write_parquet_seconds": write_parquet_seconds,
        "analysis_dir_mb": _dir_size_mb(output),
        "processed_dir_mb": _dir_size_mb(work / "processed"),
        "tracking_parquet_mb": round((output / "tracking.parquet").stat().st_size / (1024 * 1024), 2),
        "goal_count": len(goals),
        "tracking_rows": len(tracking),
        "shot_attempt_count": len(shots),
        "upstream_attempt_count_including_shootout": upstream_shots_count,
        "excluded_shootout_attempts": excluded_so,
        "shot_types": shots.event_type.value_counts().to_dict(),
        "quality_status_counts": audit.quality_status.value_counts().to_dict(),
        "quality_flag_counts": dict(flags),
        "shift_source_counts": shifts.source.value_counts().to_dict() if not shifts.empty else {},
        "mapped_target_counts": shots.model_target_compatibility.value_counts().to_dict(),
        "reported_score_mismatch_events": int(timeline.score_details_mismatch.sum()),
        "goal_prior_context_release_status_counts": shots.loc[
            shots.shot_made.eq(1), "prior_context_release_status"
        ]
        .value_counts()
        .to_dict(),
        "one_row_per_goal_reconciles": same_keys,
        "median_puck_pbp_error_ft": float(audit.puck_pbp_error_ft.median()) if puck_notna else None,
        "median_flipped_y_error_ft": (
            float(audit.flipped_y_pbp_error_ft.median()) if flipped_notna else None
        ),
        "puck_location_within_10ft_fraction": (
            float(audit.puck_pbp_error_ft.le(10).sum() / puck_notna) if puck_notna else None
        ),
        "release_puck_rows": len(snapshot),
        "scoring_status_counts": scoring_status_counts,
    }


def _stage_file(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` unless both resolve to the same file."""
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def ingest_local_season(
    root: str | Path,
    source_root: str | Path,
    work_dir: str | Path,
    *,
    season: str = "20262027",
    include_statsyuk_scores: bool = False,
) -> dict:
    """Bridge a locally scraped nhl-tracking-pipeline season into ice-control's cohort layout."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    t_total_start = time.monotonic()

    root_path = Path(root).resolve()
    src = Path(source_root).resolve()
    work = Path(work_dir).resolve()

    required_season_tables = (
        "games",
        "shots",
        "shifts",
        "events",
        "stints",
        "stint_players",
        "tracking",
    )
    optional_season_tables = ("faceoffs",)

    staged_pairs: list[tuple[Path, Path]] = []
    for table in required_season_tables:
        rel = Path("processed") / table / f"{season}.parquet"
        src_file = src / rel
        if not src_file.exists():
            raise FileNotFoundError(f"Missing required local pipeline table: {src_file}")
        staged_pairs.append((src_file, work / rel))

    for table in optional_season_tables:
        rel = Path("processed") / table / f"{season}.parquet"
        src_file = src / rel
        if src_file.exists():
            staged_pairs.append((src_file, work / rel))

    players_rel = Path("processed") / "players.parquet"
    players_src = src / players_rel
    if not players_src.exists():
        raise FileNotFoundError(f"Missing required local pipeline table: {players_src}")
    staged_pairs.append((players_src, work / players_rel))

    audit_rel = Path("audit") / f"completeness_{season}.parquet"
    audit_src = src / audit_rel
    if not audit_src.exists():
        raise FileNotFoundError(f"Missing required local audit table: {audit_src}")
    staged_pairs.append((audit_src, work / audit_rel))

    games_df = pd.read_parquet(src / "processed" / "games" / f"{season}.parquet")
    selected_games = sorted(int(g) for g in games_df["game_id"].dropna().unique())
    if not selected_games:
        raise ValueError(f"No games found in {src / 'processed' / 'games' / f'{season}.parquet'}")

    # Read only the PBP JSONs for games already committed to processed/games (safe during live scrape).
    pbp_paths = [src / "raw" / "pbp" / season / f"{gid}.json" for gid in selected_games]
    missing_pbp = [str(p) for p in pbp_paths if not p.exists()]
    if missing_pbp:
        raise FileNotFoundError(
            f"Missing raw PBP JSON files for processed games (showing up to 5): {missing_pbp[:5]}"
        )

    t_stage = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    for src_file, dst_file in staged_pairs:
        _stage_file(src_file, dst_file)
    cohort = {
        "season": season,
        "selection_method": "local_sync",
        "max_games": 0,
        "selected_game_count": len(selected_games),
        "selected_game_ids": selected_games,
        "source_root": str(src),
    }
    (work / "cohort.json").write_text(json.dumps(cohort, indent=2) + "\n")
    stage_seconds = round(time.monotonic() - t_stage, 3)

    analysis = _build_analysis_tables(
        root_path,
        work,
        pbp_paths,
        season=season,
        include_statsyuk_scores=include_statsyuk_scores,
    )
    output = analysis["output"]
    total_seconds = round(time.monotonic() - t_total_start, 3)
    peak_memory_mb = _peak_memory_mb()
    if not was_tracing:
        tracemalloc.stop()

    telemetry = {
        "stage_seconds": stage_seconds,
        "events_seconds": analysis["events_seconds"],
        "normalize_tracking_seconds": analysis["normalize_tracking_seconds"],
        "audit_goals_seconds": analysis["audit_goals_seconds"],
        "write_parquet_seconds": analysis["write_parquet_seconds"],
        "total_seconds": total_seconds,
        "processed_dir_mb": analysis["processed_dir_mb"],
        "analysis_dir_mb": analysis["analysis_dir_mb"],
        "tracking_parquet_mb": analysis["tracking_parquet_mb"],
        "peak_memory_mb": peak_memory_mb,
    }
    summary = {
        "season": season,
        "source_mode": "local_pipeline",
        "source_root": str(src),
        "scope": "local_sync",
        "game_count": len(selected_games),
        "goal_count": analysis["goal_count"],
        "tracking_rows": analysis["tracking_rows"],
        "shot_attempt_count": analysis["shot_attempt_count"],
        "upstream_attempt_count_including_shootout": analysis[
            "upstream_attempt_count_including_shootout"
        ],
        "excluded_shootout_attempts": analysis["excluded_shootout_attempts"],
        "shot_types": analysis["shot_types"],
        "quality_status_counts": analysis["quality_status_counts"],
        "quality_flag_counts": analysis["quality_flag_counts"],
        "shift_source_counts": analysis["shift_source_counts"],
        "mapped_target_counts": analysis["mapped_target_counts"],
        "reported_score_mismatch_events": analysis["reported_score_mismatch_events"],
        "goal_prior_context_release_status_counts": analysis[
            "goal_prior_context_release_status_counts"
        ],
        "one_row_per_goal_reconciles": analysis["one_row_per_goal_reconciles"],
        "median_puck_pbp_error_ft": analysis["median_puck_pbp_error_ft"],
        "median_flipped_y_error_ft": analysis["median_flipped_y_error_ft"],
        "puck_location_within_10ft_fraction": analysis["puck_location_within_10ft_fraction"],
        "release_puck_rows": analysis["release_puck_rows"],
        "include_statsyuk_scores": include_statsyuk_scores,
        "clock_policy": "PBP goal integer time + frame offset, +/-1 second uncertainty",
        "python": platform.python_version(),
        "telemetry": telemetry,
    }
    if analysis["scoring_status_counts"] is not None:
        summary["scoring_status_counts"] = analysis["scoring_status_counts"]

    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance = {
        "source": {
            "mode": "local_pipeline",
            "source_root": str(src),
            "season": season,
        },
        "cohort": cohort,
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(output.glob("*.parquet"))
        },
    }
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return summary


def build_season_cohort(
    root,
    work_dir,
    *,
    season: str = "20242025",
    max_games: int = 0,
    game_ids: list[int] | tuple[int, ...] | set[int] | None = None,
    offline: bool = True,
    include_statsyuk_scores: bool = False,
    cleanup_raw: bool = False,
) -> dict:
    """Build a checksum-verified NHL season (or strided subset) cohort with telemetry."""
    tracemalloc.start()
    t_total_start = time.monotonic()
    root = Path(root).resolve()
    work = Path(work_dir).resolve()
    source = json.loads((root / "config/nhl_source.json").read_text())
    upstream = acquire(root, source, offline)

    archive_path = root / f"data/archives/nhl-tracking-raw-{season}.zip"
    file_manifest = load_file_manifest(root / f"data/archives/manifest-{season}.jsonl")

    t0 = time.monotonic()
    extracted = []
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Archive has duplicate members")
        all_game_ids = sorted(
            int(Path(n).stem)
            for n in members
            if n.startswith(f"pbp/{season}/") and n.endswith(".json")
        )
        selected_games = select_season_games(all_game_ids, max_games=max_games, game_ids=game_ids)
        games_set = set(selected_games)
        selection_method = (
            "explicit_game_ids"
            if game_ids is not None
            else "full_season"
            if max_games == 0 or max_games >= len(all_game_ids)
            else "chronological_uniform_stride"
        )
        work.mkdir(parents=True, exist_ok=True)
        cohort = {
            "season": season,
            "selection_method": selection_method,
            "max_games": max_games,
            "selected_game_count": len(selected_games),
            "selected_game_ids": selected_games,
            "source_revision": source["revision"],
        }
        cohort_path = work / "cohort.json"
        if cohort_path.exists() and json.loads(cohort_path.read_text()) != cohort:
            raise ValueError("Existing season cohort differs; choose a new work directory")
        cohort_path.write_text(json.dumps(cohort, indent=2) + "\n")

        for name in sorted(members):
            parts = name.split("/")
            if len(parts) < 3 or parts[1] != season:
                continue
            if parts[0] == "sprites":
                game = int(parts[2])
            elif parts[0] in {"pbp", "shifts", "shifts_html"}:
                game = int(Path(parts[2]).stem.split("_")[0])
            else:
                continue
            if game in games_set:
                extracted.append(extract_member(archive, name, work / "raw", file_manifest))

    actual_games = sorted(int(p.stem) for p in (work / f"raw/pbp/{season}").glob("*.json"))
    if actual_games != selected_games:
        raise ValueError("Raw folder contains games outside the selected cohort")
    extract_seconds = round(time.monotonic() - t0, 3)
    raw_dir_mb = _dir_size_mb(work / "raw")

    t1 = time.monotonic()
    lay = upstream.pc.Layout(work)
    positions = upstream.build_players(lay)
    upstream.build_season(lay, season, positions, tracking=True)
    upstream_build_seconds = round(time.monotonic() - t1, 3)

    pbp_paths = sorted((work / f"raw/pbp/{season}").glob("*.json"))
    analysis = _build_analysis_tables(
        root,
        work,
        pbp_paths,
        season=season,
        include_statsyuk_scores=include_statsyuk_scores,
    )
    output = analysis["output"]
    total_seconds = round(time.monotonic() - t_total_start, 3)
    peak_memory_mb = _peak_memory_mb()
    tracemalloc.stop()

    telemetry = {
        "extract_seconds": extract_seconds,
        "upstream_build_seconds": upstream_build_seconds,
        "events_seconds": analysis["events_seconds"],
        "normalize_tracking_seconds": analysis["normalize_tracking_seconds"],
        "audit_goals_seconds": analysis["audit_goals_seconds"],
        "write_parquet_seconds": analysis["write_parquet_seconds"],
        "total_seconds": total_seconds,
        "raw_dir_mb": raw_dir_mb,
        "processed_dir_mb": analysis["processed_dir_mb"],
        "analysis_dir_mb": analysis["analysis_dir_mb"],
        "tracking_parquet_mb": analysis["tracking_parquet_mb"],
        "peak_memory_mb": peak_memory_mb,
        "cleanup_raw": cleanup_raw,
    }

    summary = {
        "season": season,
        "source_revision": source["revision"],
        "archive_doi": source["doi"],
        "scope": selection_method,
        "archive_game_count": len(all_game_ids),
        "game_count": len(selected_games),
        "goal_count": analysis["goal_count"],
        "tracking_rows": analysis["tracking_rows"],
        "shot_attempt_count": analysis["shot_attempt_count"],
        "upstream_attempt_count_including_shootout": analysis[
            "upstream_attempt_count_including_shootout"
        ],
        "excluded_shootout_attempts": analysis["excluded_shootout_attempts"],
        "shot_types": analysis["shot_types"],
        "quality_status_counts": analysis["quality_status_counts"],
        "quality_flag_counts": analysis["quality_flag_counts"],
        "shift_source_counts": analysis["shift_source_counts"],
        "mapped_target_counts": analysis["mapped_target_counts"],
        "reported_score_mismatch_events": analysis["reported_score_mismatch_events"],
        "goal_prior_context_release_status_counts": analysis[
            "goal_prior_context_release_status_counts"
        ],
        "one_row_per_goal_reconciles": analysis["one_row_per_goal_reconciles"],
        "median_puck_pbp_error_ft": analysis["median_puck_pbp_error_ft"],
        "median_flipped_y_error_ft": analysis["median_flipped_y_error_ft"],
        "puck_location_within_10ft_fraction": analysis["puck_location_within_10ft_fraction"],
        "release_puck_rows": analysis["release_puck_rows"],
        "include_statsyuk_scores": include_statsyuk_scores,
        "clock_policy": "PBP goal integer time + frame offset, +/-1 second uncertainty",
        "python": platform.python_version(),
        "telemetry": telemetry,
    }
    if analysis["scoring_status_counts"] is not None:
        summary["scoring_status_counts"] = analysis["scoring_status_counts"]

    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance = {
        "source": source,
        "cohort": cohort,
        "verified_extracted_files": extracted,
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(output.glob("*.parquet"))
        },
    }
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")

    if cleanup_raw and (work / "raw").exists():
        shutil.rmtree(work / "raw")

    return summary
