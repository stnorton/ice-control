"""Data packager and self-contained HTML5/Canvas/JS Goal Explorer builder (Step 10a)."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ice_control.aggregation import ALL_SITUATIONS_STRATUM, POPULATION_LABEL, classify_goal_stratum
from ice_control.control import (
    ControlParams,
    RinkGrid,
    build_rink_grid,
    estimate_velocities,
    tti_control,
)
from ice_control.opportunity import HeuristicParams, score_frame_opportunity
from ice_control.spatial import build_grid_xg_weights, compute_frame_spatial_baseline
from ice_control.xg.hypothetical import HypotheticalXGScorer

POPULATION_BADGE = "Observed Goal Buildups Only — Not All-Play or Causal Per-60"

DEFAULT_NHL_TEAM_ABBREVS: dict[int, str] = {
    1: "NJD",
    2: "NYI",
    3: "NYR",
    4: "PHI",
    5: "PIT",
    6: "BOS",
    7: "BUF",
    8: "MTL",
    9: "OTT",
    10: "TOR",
    12: "CAR",
    13: "FLA",
    14: "TBL",
    15: "WSH",
    16: "CHI",
    17: "DET",
    18: "NSH",
    19: "STL",
    20: "CGY",
    21: "COL",
    22: "EDM",
    23: "VAN",
    24: "ANA",
    25: "DAL",
    26: "LAK",
    28: "SJS",
    29: "CBJ",
    30: "MIN",
    52: "WPG",
    54: "VGK",
    55: "SEA",
    59: "UTA",
    68: "UTA",
}

_TEAM_SUMMARY_COLS: tuple[str, ...] = (
    "team_id",
    "role",
    "stratum",
    "is_unstratified",
    "all_goals_count",
    "ready_goals_count",
    "metric_usable_count",
    "excluded_goals_count",
    "coverage_fraction",
    "n_games",
    "meets_min_support",
    "B_attack_shootable_oz_mean",
    "B_attack_shootable_oz_ci_low",
    "B_attack_shootable_oz_ci_high",
    "avg_q_controlled_attack_shootable_oz_mean",
    "avg_q_controlled_attack_shootable_oz_ci_low",
    "avg_q_controlled_attack_shootable_oz_ci_high",
    "B_attack_slot_mean",
    "B_attack_slot_ci_low",
    "B_attack_slot_ci_high",
    "C_attack_shootable_oz_mean",
    "C_attack_shootable_oz_ci_low",
    "C_attack_shootable_oz_ci_high",
    "O_attack_ml_mean",
    "O_attack_ml_ci_low",
    "O_attack_ml_ci_high",
    "F_attack_total_ml_mean",
    "F_attack_total_ml_ci_low",
    "F_attack_total_ml_ci_high",
    "O_attack_heur_mean",
    "O_attack_heur_ci_low",
    "O_attack_heur_ci_high",
    "F_attack_total_heur_mean",
    "F_attack_total_heur_ci_low",
    "F_attack_total_heur_ci_high",
    # Play-context reweighted (5v5_goalies)
    "ess_ipw_c03",
    "ess_ps_team_own",
    "ess_ps_league_std",
    "B_attack_shootable_oz_ps_team_own",
    "B_attack_shootable_oz_ps_team_own_ci_low",
    "B_attack_shootable_oz_ps_team_own_ci_high",
    "B_attack_shootable_oz_ipw_c03",
    "B_attack_shootable_oz_ipw_c03_ci_low",
    "B_attack_shootable_oz_ipw_c03_ci_high",
    "B_attack_shootable_oz_ps_league_std",
    "B_attack_shootable_oz_ps_league_std_ci_low",
    "B_attack_shootable_oz_ps_league_std_ci_high",
    "O_attack_heur_ps_team_own",
    "O_attack_heur_ipw_c03",
    "O_attack_heur_ps_league_std",
    "exposure_coupled_B_oz_raw",
    "exposure_coupled_B_oz_ps_own",
    "exposure_coupled_B_oz_ipw_c03",
    # All-play 5v5 PBP + shifts context (5v5_goalies)
    "toi_5v5_min",
    "allplay_goals_5v5",
    "goals_per_60_5v5",
    "shots_per_60_5v5",
    "pbp_xG_total_5v5",
    "pbp_xG_per_60_5v5",
    "pbp_goals_vs_xG",
    "goal_obs_xG_mean",
)

_PLAYER_SUMMARY_COLS: tuple[str, ...] = (
    "player_id",
    "player_name",
    "position_code",
    "is_goalie",
    "team_id",
    "role",
    "stratum",
    "is_unstratified",
    "n_goals",
    "n_games",
    "total_observed_seconds",
    "meets_min_support",
    "B_i_shootable_oz_mean",
    "B_i_shootable_oz_ci_low",
    "B_i_shootable_oz_ci_high",
    "B_i_slot_mean",
    "B_i_slot_ci_low",
    "B_i_slot_ci_high",
    "C_i_shootable_oz_mean",
    "C_i_shootable_oz_ci_low",
    "C_i_shootable_oz_ci_high",
    "O_i_ml_mean",
    "O_i_ml_ci_low",
    "O_i_ml_ci_high",
    "F_i_ml_mean",
    "F_i_ml_ci_low",
    "F_i_ml_ci_high",
    "O_i_ml_share_mean",
    "O_i_ml_share_ci_low",
    "O_i_ml_share_ci_high",
    "on_ice_O_attack_ml_mean",
    "O_i_heur_mean",
    "O_i_heur_ci_low",
    "O_i_heur_ci_high",
    "F_i_heur_mean",
    "F_i_heur_ci_low",
    "F_i_heur_ci_high",
    "q_i_heur_mean",
    "q_i_heur_ci_low",
    "q_i_heur_ci_high",
    # Play-context reweighted (5v5_goalies)
    "ess_ipw_c03",
    "ess_ipw_stratum5",
    "meets_ess_support",
    "on_ice_B_attack_ipw_c03",
    "on_ice_B_attack_ipw_stratum5",
    "on_ice_O_attack_ipw_c03",
    "on_ice_O_attack_ipw_stratum5",
    # All-play 5v5 PBP + shifts context (5v5_goalies)
    "toi_5v5_min",
    "on_ice_goals_5v5",
    "on_ice_goals_per_60",
    "on_ice_shots_per_60",
    "on_ice_xG_per_60",
    "on_ice_goals_vs_xG",
    "on_ice_goal_obs_xG_mean",
)

_STRENGTH_TEAM_COLS: tuple[str, ...] = (
    "team_id",
    "team_abbrev",
    "overall_total_pct",
    "overall_total_rank",
    "overall_skater_pct",
    "overall_skater_rank",
    "offense_pct",
    "defense_pct",
    "goaltending_pct",
    "finishing_pct",
    "gt_fin_pct",
    "gf_per_60",
    "ga_per_60",
    "xgf_per_60",
    "xga_per_60",
    "gsax",
    "gf_vs_xgf",
    "coverage_for",
    "coverage_against",
    "confidence_tier",
    "style_badge",
    "scouting_blurb",
)

_STRENGTH_PLAYER_COLS: tuple[str, ...] = (
    "player_id",
    "player_name",
    "position_code",
    "position_group",
    "team_id",
    "team_abbrev",
    "toi_5v5_min",
    "n_goals_for",
    "n_goals_against",
    "n_goals_total",
    "is_qualified",
    "confidence_tier",
    "overall_pct",
    "position_rank",
    "finishing_pct",
    "play_driving_pct",
    "defense_pct",
    "individual_xG_per_60",
    "on_ice_gf_per_60",
    "on_ice_ga_per_60",
    "on_ice_xGF_per_60",
    "on_ice_xGA_per_60",
    "role_badge",
    "scouting_blurb",
)


def _clean_float(val: Any, digits: int = 4) -> float | None:
    """Convert scalar to rounded finite float, or None for NaN/Inf/null."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _clean_int(val: Any) -> int | None:
    """Convert scalar to int, or None if missing/non-finite."""
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


def _clean_bool(val: Any, default: bool = False) -> bool:
    """Convert scalar to Python bool safely."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return bool(val)


def _clean_str(val: Any, default: str = "") -> str:
    """Convert scalar to stripped string safely."""
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return str(val).strip()


_NAME_SUFFIXES: frozenset[str] = frozenset({"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v"})


def player_last_name_key(name: str | None) -> str:
    """Return lowercased 'lastname, firstname' sort key, stripping trailing suffixes."""
    parts = [p for p in _clean_str(name).split() if p]
    if not parts:
        return ""
    while len(parts) > 1 and parts[-1].lower() in _NAME_SUFFIXES:
        parts.pop()
    if len(parts) == 1:
        return parts[0].lower()
    last = parts[-1].lower()
    first = " ".join(parts[:-1]).lower()
    return f"{last}, {first}"


def _sanitize_json_obj(obj: Any, float_digits: int = 4) -> Any:
    """Recursively convert numpy/pandas scalars and non-finite floats for JSON."""
    if obj is None:
        return None
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        f = float(obj)
        return round(f, float_digits) if math.isfinite(f) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_obj(x, float_digits) for x in obj.tolist()]
    if isinstance(obj, list | tuple):
        return [_sanitize_json_obj(x, float_digits) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v, float_digits) for k, v in obj.items()}
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def _resolve_analysis_dir(cohort_dir: Path) -> Path:
    """Locate the analysis directory containing goal_audit.parquet."""
    if (cohort_dir / "analysis" / "goal_audit.parquet").exists():
        return cohort_dir / "analysis"
    if (cohort_dir / "goal_audit.parquet").exists():
        return cohort_dir
    raise FileNotFoundError(f"Could not find goal_audit.parquet under {cohort_dir}")


def _load_tracking_table(cohort_dir: Path, analysis_dir: Path) -> pd.DataFrame:
    """Load tracking parquet from analysis/ or processed/tracking/."""
    candidates = [
        analysis_dir / "tracking.parquet",
        cohort_dir / "processed" / "tracking" / "20242025.parquet",
    ]
    processed_dir = cohort_dir / "processed" / "tracking"
    if processed_dir.exists():
        candidates.extend(sorted(processed_dir.glob("*.parquet")))
    for path in candidates:
        if path.exists():
            return pd.read_parquet(path)
    raise FileNotFoundError(f"Could not find tracking parquet under {cohort_dir}")


def _build_team_abbrevs(
    cohort_dir: Path,
    tracking: pd.DataFrame,
    agg_summary: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build stringified team_id -> team_abbrev mapping from local files + NHL defaults."""
    mapping: dict[int, str] = dict(DEFAULT_NHL_TEAM_ABBREVS)

    search_roots = [cohort_dir]
    if agg_summary and agg_summary.get("cohort_dir"):
        agg_cohort = Path(str(agg_summary["cohort_dir"]))
        if not agg_cohort.is_absolute():
            agg_cohort = Path.cwd() / agg_cohort
        if agg_cohort.exists():
            search_roots.append(agg_cohort)

    for root in search_roots:
        games_dir = root / "processed" / "games"
        if games_dir.exists():
            for fp in sorted(games_dir.glob("*.parquet")):
                gdf = pd.read_parquet(fp)
                for id_col, ab_col in (
                    ("home_team_id", "home_team_abbrev"),
                    ("away_team_id", "away_team_abbrev"),
                ):
                    if id_col in gdf.columns and ab_col in gdf.columns:
                        sub = gdf[[id_col, ab_col]].dropna().drop_duplicates()
                        for tid, ab in sub.itertuples(index=False):
                            mapping[int(tid)] = str(ab)

    if "team_id" in tracking.columns and "team_abbrev" in tracking.columns:
        sub = tracking[["team_id", "team_abbrev"]].dropna().drop_duplicates()
        for tid, ab in sub.itertuples(index=False):
            mapping[int(tid)] = str(ab)

    return {str(k): v for k, v in sorted(mapping.items())}


def _build_player_lookup(
    cohort_dir: Path,
    analysis_dir: Path,
    tracking: pd.DataFrame,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[int, dict[str, Any]]]:
    """Build per-(game_id, player_id) and global player_id metadata lookups."""
    by_game: dict[tuple[int, int], dict[str, Any]] = {}
    by_pid: dict[int, dict[str, Any]] = {}

    players_fp = cohort_dir / "processed" / "players.parquet"
    if players_fp.exists():
        pdf = pd.read_parquet(players_fp)
        for row in pdf.itertuples(index=False):
            pid = _clean_int(getattr(row, "playerId", getattr(row, "player_id", None)))
            if pid is None:
                continue
            first = _clean_str(getattr(row, "firstName", ""))
            last = _clean_str(getattr(row, "lastName", ""))
            name = _clean_str(getattr(row, "player_name", f"{first} {last}".strip()))
            pos = _clean_str(getattr(row, "positionCode", getattr(row, "position_code", "")))
            by_pid[pid] = {"player_name": name or f"Player {pid}", "position_code": pos}

    rosters_fp = analysis_dir / "rosters.parquet"
    if rosters_fp.exists():
        rdf = pd.read_parquet(rosters_fp)
        for row in rdf.itertuples(index=False):
            gid = _clean_int(getattr(row, "game_id", None))
            pid = _clean_int(getattr(row, "player_id", None))
            if gid is None or pid is None:
                continue
            info = {
                "player_name": _clean_str(getattr(row, "player_name", "")) or f"Player {pid}",
                "position_code": _clean_str(getattr(row, "position_code", "")),
                "sweater_number": _clean_int(getattr(row, "sweater_number", None)),
            }
            by_game[(gid, pid)] = info
            by_pid.setdefault(pid, info)

    if not tracking.empty and "player_id" in tracking.columns:
        cols = [
            c
            for c in ("game_id", "player_id", "sweater_number", "position_code")
            if c in tracking.columns
        ]
        sub = tracking.loc[tracking["entity_type"].astype(str) == "player", cols].drop_duplicates(
            subset=[c for c in ("game_id", "player_id") if c in cols]
        )
        for row in sub.itertuples(index=False):
            gid = _clean_int(getattr(row, "game_id", None))
            pid = _clean_int(getattr(row, "player_id", None))
            if gid is None or pid is None:
                continue
            existing = by_game.get((gid, pid), {})
            pos = existing.get("position_code") or _clean_str(getattr(row, "position_code", ""))
            num = existing.get("sweater_number")
            if num is None:
                num = _clean_int(getattr(row, "sweater_number", None))
            name = existing.get("player_name") or by_pid.get(pid, {}).get(
                "player_name", f"Player {pid}"
            )
            by_game[(gid, pid)] = {
                "player_name": name,
                "position_code": pos,
                "sweater_number": num,
            }

    return by_game, by_pid


def _filter_valid_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Keep frames with 1 valid puck row and >= 1 valid player row."""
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
    stats = work.groupby(["game_id", "event_id", "frame_idx"], as_index=False).agg(
        _npuck=("_vpuck", "sum"),
        _nplayer=("_vplayer", "sum"),
        _ninv=("_inv", "sum"),
    )
    valid_keys = stats.loc[
        (stats["_npuck"] == 1) & (stats["_nplayer"] >= 1) & (stats["_ninv"] == 0),
        ["game_id", "event_id", "frame_idx"],
    ]
    if len(valid_keys) == len(stats):
        return df
    return df.merge(valid_keys, on=["game_id", "event_id", "frame_idx"], how="inner")


def _select_cadence_frames(
    goal_df: pd.DataFrame,
    *,
    window_s: float,
    sample_step_s: float,
) -> pd.DataFrame:
    """Select unique pre-release frames in [-window_s, 0.0] at sample_step_s cadence."""
    unique_frames = (
        goal_df[["frame_idx", "seconds_to_shot"]]
        .drop_duplicates(subset=["frame_idx"])
        .sort_values(["seconds_to_shot", "frame_idx"])
        .reset_index(drop=True)
    )
    if unique_frames.empty:
        return unique_frames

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


def _score_single_frame(
    frame: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    oz_mask: np.ndarray,
    scorer: HypotheticalXGScorer,
    ctrl_params: ControlParams,
    opp_params: HeuristicParams,
    player_by_game: dict[tuple[int, int], dict[str, Any]],
    player_by_pid: dict[int, dict[str, Any]],
    ml_frame_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one frame for TTI control, spatial baseline, and opportunity heuristic + ML."""
    gid = int(frame["game_id"].iloc[0])
    frame_idx = int(frame["frame_idx"].iloc[0])
    sec_to_shot = float(frame["seconds_to_shot"].iloc[0])

    ctrl = tti_control(frame, grid, ctrl_params)
    sb = compute_frame_spatial_baseline(ctrl, grid, q_grid)
    opp = score_frame_opportunity(frame, scorer, opp_params)

    etype = frame["entity_type"].astype(str)
    puck_row = frame.loc[etype == "puck"].iloc[0]
    puck_xy = [_clean_float(puck_row["x_att"], 2), _clean_float(puck_row["y_att"], 2)]

    players = frame.loc[etype == "player"].copy()
    is_scoring = players["is_scoring_team"].astype("boolean").to_numpy(dtype=bool)
    is_goalie = players["is_goalie"].astype("boolean").fillna(False).to_numpy(dtype=bool)

    def _meta(row: Any) -> tuple[str, int | None, str]:
        pid = _clean_int(getattr(row, "player_id", None))
        g_info = player_by_game.get((gid, pid), {}) if pid is not None else {}
        p_info = player_by_pid.get(pid, {}) if pid is not None else {}
        name = (
            g_info.get("player_name")
            or p_info.get("player_name")
            or (f"Player {pid}" if pid is not None else "Unknown")
        )
        num = _clean_int(getattr(row, "sweater_number", None))
        if num is None:
            num = g_info.get("sweater_number")
        pos = _clean_str(getattr(row, "position_code", "")) or g_info.get("position_code", "")
        return str(name), num, str(pos)

    att_skaters = players.loc[is_scoring & (~is_goalie)].copy()
    att_meta: dict[int, dict[str, Any]] = {}
    for row in att_skaters.itertuples(index=False):
        pid = _clean_int(getattr(row, "player_id", None))
        if pid is None:
            continue
        name, num, pos = _meta(row)
        att_meta[pid] = {
            "player_name": name,
            "sweater_number": num,
            "position_code": pos,
            "vx": _clean_float(getattr(row, "vx", 0.0), 2),
            "vy": _clean_float(getattr(row, "vy", 0.0), 2),
        }

    ml_players = (ml_frame_data or {}).get("players", {})
    attackers: list[dict[str, Any]] = []
    if not opp.player_table.empty:
        pt = opp.player_table.sort_values(["O_i", "F_i"], ascending=[False, False])
        o_tot_heur = float(opp.O_attack) if opp.O_attack and opp.O_attack > 0.0 else 0.0
        for row in pt.itertuples(index=False):
            pid = int(row.player_id)
            meta = att_meta.get(pid, {})
            ml_p = ml_players.get(pid, {})
            o_i_val = float(row.O_i) if row.O_i is not None else 0.0
            o_i_share = (o_i_val / o_tot_heur) if o_tot_heur > 0.0 else None
            attackers.append(
                {
                    "player_id": pid,
                    "player_name": meta.get("player_name", f"Player {pid}"),
                    "sweater_number": meta.get("sweater_number"),
                    "position_code": meta.get("position_code", ""),
                    "x_att": _clean_float(row.x_att, 2),
                    "y_att": _clean_float(row.y_att, 2),
                    "vx": meta.get("vx", 0.0),
                    "vy": meta.get("vy", 0.0),
                    "role": str(row.role),
                    "q_i": _clean_float(row.q_i, 4),
                    "F_i": _clean_float(row.F_i, 4),
                    "O_i": _clean_float(row.O_i, 5),
                    "O_i_share": _clean_float(o_i_share, 4),
                    "F_i_ml": ml_p.get("F_i_ml"),
                    "O_i_ml": ml_p.get("O_i_ml"),
                    "O_i_ml_share": ml_p.get("O_i_ml_share"),
                    "pass_lane_clearance": _clean_float(row.pass_lane_clearance, 3),
                    "shot_lane_clearance": _clean_float(row.shot_lane_clearance, 3),
                }
            )

    defenders: list[dict[str, Any]] = []
    for row in players.loc[(~is_scoring) & (~is_goalie)].itertuples(index=False):
        pid = _clean_int(getattr(row, "player_id", None))
        name, num, pos = _meta(row)
        defenders.append(
            {
                "player_id": pid,
                "player_name": name,
                "sweater_number": num,
                "position_code": pos,
                "x_att": _clean_float(getattr(row, "x_att", 0.0), 2),
                "y_att": _clean_float(getattr(row, "y_att", 0.0), 2),
                "vx": _clean_float(getattr(row, "vx", 0.0), 2),
                "vy": _clean_float(getattr(row, "vy", 0.0), 2),
            }
        )

    goalies: list[dict[str, Any]] = []
    for row in players.loc[is_goalie].itertuples(index=False):
        pid = _clean_int(getattr(row, "player_id", None))
        name, num, _ = _meta(row)
        goalies.append(
            {
                "player_id": pid,
                "player_name": name,
                "sweater_number": num,
                "is_scoring_team": _clean_bool(getattr(row, "is_scoring_team", False)),
                "x_att": _clean_float(getattr(row, "x_att", 0.0), 2),
                "y_att": _clean_float(getattr(row, "y_att", 0.0), 2),
                "vx": _clean_float(getattr(row, "vx", 0.0), 2),
                "vy": _clean_float(getattr(row, "vy", 0.0), 2),
            }
        )

    return {
        "frame_idx": frame_idx,
        "seconds_to_shot": _clean_float(sec_to_shot, 2),
        "possession_state": str(opp.possession_state),
        "carrier_player_id": opp.carrier_player_id,
        "B_attack_shootable_oz": _clean_float(sb.B_attack_shootable_oz, 5),
        "avg_q_controlled_attack_shootable_oz": _clean_float(
            sb.avg_q_controlled_attack_shootable_oz, 5
        ),
        "B_attack_slot": _clean_float(sb.B_attack_slot, 5),
        "C_attack_shootable_oz": _clean_float(sb.C_attack_shootable_oz, 4),
        "O_attack": _clean_float(opp.O_attack, 5),
        "F_attack_total": _clean_float(opp.F_attack_total, 4),
        "F_other_or_no_shot": _clean_float(opp.F_other_or_no_shot, 4),
        "O_attack_ml": (ml_frame_data or {}).get("O_attack_ml"),
        "F_attack_total_ml": (ml_frame_data or {}).get("F_attack_total_ml"),
        "F_other_ml": (ml_frame_data or {}).get("F_other_ml"),
        "c_oz": [round(float(v), 3) for v in ctrl.attack_control[oz_mask]],
        "puck": puck_xy,
        "attackers": attackers,
        "defenders": defenders,
        "goalies": goalies,
    }


def _load_counterfactuals(
    attribution_dir: Path | None,
    goal_keys: set[tuple[int, int]],
) -> dict[tuple[int, int], dict[str, list[dict[str, Any]]]]:
    """Optionally load targeted counterfactual diagnostics keyed by (game_id, event_id)."""
    out: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = {
        k: {"attacker_movement": [], "defender_reposition": [], "defender_removal": []}
        for k in goal_keys
    }
    if attribution_dir is None or not attribution_dir.exists():
        return out

    specs = [
        (
            "attacker_movement",
            attribution_dir / "review_attacker_movement_cf.parquet",
            (
                "player_id",
                "player_name",
                "is_scorer",
                "t_anchor_s",
                "x_actual",
                "y_actual",
                "x_frozen",
                "y_frozen",
                "displacement_ft",
                "O_attack_actual",
                "O_attack_frozen_i",
                "delta_team_O_movement",
                "delta_self_O_movement",
                "delta_teammate_O_spillover",
                "delta_team_B_oz_movement",
                "delta_team_B_slot_movement",
                "anchor_status",
                "diagnostic_caveat",
            ),
        ),
        (
            "defender_reposition",
            attribution_dir / "review_defender_reposition_cf.parquet",
            (
                "defender_player_id",
                "defender_name",
                "t_anchor_s",
                "defender_x_actual",
                "defender_y_actual",
                "defender_x_repositioned",
                "defender_y_repositioned",
                "displacement_ft",
                "O_attack_actual",
                "O_attack_repositioned_d",
                "delta_opp_O_reposition",
                "delta_opp_B_oz_reposition",
                "delta_opp_B_slot_reposition",
                "anchor_status",
                "diagnostic_caveat",
            ),
        ),
        (
            "defender_removal",
            attribution_dir / "review_defender_removal_cf.parquet",
            (
                "defender_player_id",
                "defender_name",
                "eval_seconds_to_shot",
                "O_attack_actual",
                "O_attack_without_d",
                "opp_O_prevented_by_presence",
                "opp_B_oz_prevented",
                "opp_B_slot_prevented",
                "diagnostic_caveat",
            ),
        ),
    ]

    for key_name, fp, keep_cols in specs:
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        if df.empty or "game_id" not in df.columns or "event_id" not in df.columns:
            continue
        avail_cols = [c for c in keep_cols if c in df.columns]
        for row in df.itertuples(index=False):
            gk = (int(row.game_id), int(row.event_id))
            if gk not in out:
                continue
            rec: dict[str, Any] = {}
            for col in avail_cols:
                rec[col] = _sanitize_json_obj(getattr(row, col), float_digits=5)
            out[gk][key_name].append(rec)

    return out


def _df_to_compact_table(
    df: pd.DataFrame, desired_cols: tuple[str, ...], *, float_digits: int = 4
) -> dict[str, Any]:
    """Serialize a DataFrame as a compact {columns, rows} payload with rounded floats."""
    cols = [c for c in desired_cols if c in df.columns]
    if df.empty or not cols:
        return {"columns": cols, "rows": []}
    sub = df[cols]
    rows: list[list[Any]] = []
    for rec in sub.itertuples(index=False, name=None):
        rows.append([_sanitize_json_obj(v, float_digits=float_digits) for v in rec])
    return {"columns": cols, "rows": rows}


def _safe_left_join(
    base_df: pd.DataFrame,
    extra_df: pd.DataFrame | None,
    keys: list[str],
    *,
    force_stratum_5v5: bool = False,
) -> pd.DataFrame:
    """Left-join non-overlapping columns from extra_df onto base_df safely."""
    if base_df.empty or extra_df is None or extra_df.empty:
        return base_df
    work_extra = extra_df.copy()
    if force_stratum_5v5 and "stratum" not in work_extra.columns and "stratum" in keys:
        work_extra["stratum"] = "5v5_goalies"
    if not all(k in base_df.columns and k in work_extra.columns for k in keys):
        return base_df

    work_base = base_df.copy()
    for k in keys:
        if k in ("team_id", "player_id"):
            work_base[k] = pd.to_numeric(work_base[k], errors="coerce").astype("Int64")
            work_extra[k] = pd.to_numeric(work_extra[k], errors="coerce").astype("Int64")
        else:
            work_base[k] = work_base[k].astype(str)
            work_extra[k] = work_extra[k].astype(str)

    keep_cols = keys + [c for c in work_extra.columns if c not in keys and c not in work_base.columns]
    if len(keep_cols) == len(keys):
        return work_base
    work_extra = work_extra[keep_cols].drop_duplicates(subset=keys)
    return work_base.merge(work_extra, on=keys, how="left")


def _load_allplay_bundle(
    allplay_dir: Path | None,
) -> tuple[dict[str, Any], pd.DataFrame | None, pd.DataFrame | None]:
    """Load optional all-play 5v5 PBP + shifts context tables and summary."""
    if allplay_dir is None or not allplay_dir.exists():
        return {"available": False}, None, None

    summary: dict[str, Any] = {}
    sum_fp = allplay_dir / "allplay_summary.json"
    if sum_fp.exists():
        with sum_fp.open("r", encoding="utf-8") as fh:
            summary = _sanitize_json_obj(json.load(fh), float_digits=4)

    team_fp = allplay_dir / "team_allplay_5v5.parquet"
    player_fp = allplay_dir / "player_allplay_5v5.parquet"
    tdf = pd.read_parquet(team_fp) if team_fp.exists() else None
    pdf = pd.read_parquet(player_fp) if player_fp.exists() else None

    bundle = {
        "available": bool(
            (tdf is not None and not tdf.empty)
            or (pdf is not None and not pdf.empty)
            or summary
        ),
        "context_population_label": summary.get(
            "context_population_label", "all_play_5v5_pbp_and_shifts"
        ),
        "n_games": summary.get("n_games"),
        "n_teams": summary.get("n_teams"),
        "n_team_rows": int(len(tdf)) if tdf is not None else 0,
        "n_player_rows": int(len(pdf)) if pdf is not None else 0,
        "calibration": summary.get("calibration", {}),
        "shift_sweep_qa": summary.get("shift_sweep_qa", {}),
    }
    return bundle, tdf, pdf


def _load_oof_ml_bundle(
    oof_ml_dir: Path | None,
) -> tuple[
    dict[str, Any],
    pd.DataFrame | None,
    pd.DataFrame | None,
    dict[tuple[int, int, int], dict[str, Any]],
]:
    """Load optional full-season 5-fold OOF ML summaries and review buildup predictions."""
    if oof_ml_dir is None or not oof_ml_dir.exists():
        return {"available": False}, None, None, {}

    summary: dict[str, Any] = {}
    sum_fp = oof_ml_dir / "oof_summary.json"
    if sum_fp.exists():
        with sum_fp.open("r", encoding="utf-8") as fh:
            summary = _sanitize_json_obj(json.load(fh), float_digits=4)

    team_fp = oof_ml_dir / "team_ml_summary.parquet"
    player_fp = oof_ml_dir / "player_ml_summary.parquet"
    review_fp = oof_ml_dir / "review_buildup_ml.parquet"

    tdf = pd.read_parquet(team_fp) if team_fp.exists() else None
    pdf = pd.read_parquet(player_fp) if player_fp.exists() else None

    review_by_frame: dict[tuple[int, int, int], dict[str, Any]] = {}
    n_review_rows = 0
    if review_fp.exists():
        rdf = pd.read_parquet(review_fp)
        n_review_rows = int(len(rdf))
        for row in rdf.itertuples(index=False):
            gid = _clean_int(getattr(row, "game_id", None))
            eid = _clean_int(getattr(row, "event_id", None))
            fidx = _clean_int(getattr(row, "frame_idx", None))
            pid = _clean_int(getattr(row, "player_id", None))
            if gid is None or eid is None or fidx is None or pid is None:
                continue
            fk = (gid, eid, fidx)
            entry = review_by_frame.get(fk)
            if entry is None:
                p_other = getattr(row, "P_other_ml", getattr(row, "P_no_shot_ml", None))
                entry = {
                    "O_attack_ml": _clean_float(getattr(row, "O_attack_ml", None), 5),
                    "F_attack_total_ml": _clean_float(getattr(row, "F_attack_total_ml", None), 4),
                    "F_other_ml": _clean_float(p_other, 4),
                    "players": {},
                }
                review_by_frame[fk] = entry
            entry["players"][pid] = {
                "F_i_ml": _clean_float(getattr(row, "F_i_ml", None), 4),
                "O_i_ml": _clean_float(getattr(row, "O_i_ml", None), 5),
                "O_i_ml_share": _clean_float(getattr(row, "O_i_ml_share", None), 4),
            }

    bundle = {
        "available": bool(
            (tdf is not None and not tdf.empty)
            or (pdf is not None and not pdf.empty)
            or bool(review_by_frame)
            or summary
        ),
        "config": summary.get("config", {}),
        "oof_metrics": summary.get("oof_metrics", {}),
        "dataset_audit_counts": summary.get("dataset_audit_counts", {}),
        "n_review_frames": len(review_by_frame),
        "n_review_rows": n_review_rows,
        "n_team_rows": int(len(tdf)) if tdf is not None else 0,
        "n_player_rows": int(len(pdf)) if pdf is not None else 0,
    }
    return bundle, tdf, pdf, review_by_frame


def _load_weighting_bundle(
    weighting_dir: Path | None,
) -> tuple[dict[str, Any], pd.DataFrame | None, pd.DataFrame | None]:
    """Load optional collider-bias reweighting comparisons and ground-truth investigation."""
    if weighting_dir is None or not weighting_dir.exists():
        return {"available": False}, None, None

    inv: dict[str, Any] = {}
    inv_fp = weighting_dir / "weighting_investigation.json"
    if inv_fp.exists():
        with inv_fp.open("r", encoding="utf-8") as fh:
            inv = _sanitize_json_obj(json.load(fh), float_digits=4)

    team_fp = weighting_dir / "team_weighted_comparison.parquet"
    player_fp = weighting_dir / "player_weighted_comparison.parquet"
    tdf = pd.read_parquet(team_fp) if team_fp.exists() else None
    pdf = pd.read_parquet(player_fp) if player_fp.exists() else None

    ci_inflation_summary: dict[str, Any] = {}
    if tdf is not None and not tdf.empty:
        for role_val, grp in tdf.groupby("role"):
            ci_inflation_summary[str(role_val)] = {
                "median_ci_inflation_ps_team_own": _clean_float(
                    grp["ci_inflation_ps_team_own"].median()
                    if "ci_inflation_ps_team_own" in grp.columns
                    else None,
                    3,
                ),
                "median_ci_inflation_ipw_c03": _clean_float(
                    grp["ci_inflation_ipw_c03"].median()
                    if "ci_inflation_ipw_c03" in grp.columns
                    else None,
                    3,
                ),
            }

    bundle = {
        "available": bool(
            (tdf is not None and not tdf.empty)
            or (pdf is not None and not pdf.empty)
            or inv
        ),
        "source_audit": inv.get("source_audit", {}),
        "ready_goal_audit": inv.get("ready_goal_audit", {}),
        "ground_truth_validation": inv.get("ground_truth_validation", []),
        "team_rank_correlations": inv.get("team_rank_correlations", {}),
        "player_diagnostics": inv.get("player_diagnostics", {}),
        "recommendation": inv.get("recommendation", {}),
        "ci_inflation_summary": ci_inflation_summary,
        "n_team_rows": int(len(tdf)) if tdf is not None else 0,
        "n_player_rows": int(len(pdf)) if pdf is not None else 0,
    }
    return bundle, tdf, pdf


def _load_aggregation_bundle(
    aggregation_dir: Path | None,
    *,
    team_ml_df: pd.DataFrame | None = None,
    player_ml_df: pd.DataFrame | None = None,
    team_allplay_df: pd.DataFrame | None = None,
    player_allplay_df: pd.DataFrame | None = None,
    team_weight_df: pd.DataFrame | None = None,
    player_weight_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, int]]:
    """Load team/player leaderboards, join optional ML/allplay/weighting tables, and return counts."""
    join_counts = {
        "team_ml_joined": 0,
        "team_allplay_joined": 0,
        "team_weighting_joined": 0,
        "player_ml_joined": 0,
        "player_allplay_joined": 0,
        "player_weighting_joined": 0,
    }
    if aggregation_dir is None or not aggregation_dir.exists():
        return {
            "available": False,
            "summary": None,
            "stratum_coverage": [],
            "team_table": {"columns": [], "rows": []},
            "player_table": {"columns": [], "rows": []},
        }, None, join_counts

    summary: dict[str, Any] | None = None
    summary_fp = aggregation_dir / "aggregation_summary.json"
    if summary_fp.exists():
        with summary_fp.open("r", encoding="utf-8") as fh:
            summary = _sanitize_json_obj(json.load(fh), float_digits=4)

    coverage_rows: list[dict[str, Any]] = []
    cov_fp = aggregation_dir / "stratum_coverage.parquet"
    if cov_fp.exists():
        cdf = pd.read_parquet(cov_fp)
        coverage_rows = _sanitize_json_obj(cdf.to_dict(orient="records"), float_digits=4)

    team_table = {"columns": [], "rows": []}
    team_fp = aggregation_dir / "team_summary.parquet"
    if team_fp.exists():
        tdf = pd.read_parquet(team_fp)
        tdf = _safe_left_join(tdf, team_ml_df, ["team_id", "role", "stratum"])
        if "O_attack_ml_mean" in tdf.columns:
            join_counts["team_ml_joined"] = int(tdf["O_attack_ml_mean"].notna().sum())
        tdf = _safe_left_join(
            tdf, team_allplay_df, ["team_id", "role", "stratum"], force_stratum_5v5=True
        )
        if "goals_per_60_5v5" in tdf.columns:
            join_counts["team_allplay_joined"] = int(tdf["goals_per_60_5v5"].notna().sum())
        tdf = _safe_left_join(tdf, team_weight_df, ["team_id", "role", "stratum"])
        if "B_attack_shootable_oz_ps_team_own" in tdf.columns:
            join_counts["team_weighting_joined"] = int(
                tdf["B_attack_shootable_oz_ps_team_own"].notna().sum()
            )
        team_table = _df_to_compact_table(tdf, _TEAM_SUMMARY_COLS)

    player_table = {"columns": [], "rows": []}
    player_fp = aggregation_dir / "player_summary.parquet"
    if player_fp.exists():
        pdf = pd.read_parquet(player_fp)
        pdf = _safe_left_join(pdf, player_ml_df, ["player_id", "team_id", "role", "stratum"])
        if "O_i_ml_mean" in pdf.columns:
            join_counts["player_ml_joined"] = int(pdf["O_i_ml_mean"].notna().sum())
        pdf = _safe_left_join(
            pdf, player_allplay_df, ["player_id", "team_id", "role", "stratum"], force_stratum_5v5=True
        )
        if "on_ice_goals_per_60" in pdf.columns:
            join_counts["player_allplay_joined"] = int(pdf["on_ice_goals_per_60"].notna().sum())
        pdf = _safe_left_join(pdf, player_weight_df, ["player_id", "team_id", "role", "stratum"])
        if "on_ice_B_attack_ipw_c03" in pdf.columns:
            join_counts["player_weighting_joined"] = int(
                pdf["on_ice_B_attack_ipw_c03"].notna().sum()
            )
        player_table = _df_to_compact_table(pdf, _PLAYER_SUMMARY_COLS)

    bundle = {
        "available": bool(team_table["rows"] or player_table["rows"] or coverage_rows),
        "summary": summary,
        "stratum_coverage": coverage_rows,
        "team_table": team_table,
        "player_table": player_table,
    }
    return bundle, summary, join_counts


def _load_model_eval_bundle(model_eval_json: Path | None) -> dict[str, Any]:
    """Load compact Step 7b held-out chronological model benchmark summary."""
    if model_eval_json is None or not model_eval_json.exists():
        return {"available": False, "horizons": {}}

    with model_eval_json.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    horizons_out: dict[str, Any] = {}
    for h_key, h_val in raw.get("horizon_results", {}).items():
        splits_out = {}
        for split_name, split_val in h_val.get("splits", {}).items():
            splits_out[split_name] = {
                "n_games": _clean_int(split_val.get("n_games")),
                "n_goals": _clean_int(split_val.get("n_goals")),
                "n_anchors": _clean_int(split_val.get("n_anchors")),
                "date_min": split_val.get("date_min"),
                "date_max": split_val.get("date_max"),
            }
        models_list: list[dict[str, Any]] = []
        for model_name, metrics in h_val.get("test_metrics", {}).items():
            row = {"model": model_name}
            for k, v in metrics.items():
                if isinstance(v, list | dict):
                    continue
                row[k] = _sanitize_json_obj(v, float_digits=4)
            models_list.append(row)
        horizons_out[h_key] = {
            "splits": splits_out,
            "models": models_list,
        }

    return {
        "available": bool(horizons_out),
        "primary_horizon_s": raw.get("primary_horizon_s"),
        "horizons_evaluated": _sanitize_json_obj(raw.get("horizons_evaluated", []), 2),
        "conditional_framing_note": raw.get("conditional_framing_note", ""),
        "horizons": horizons_out,
    }


def _load_strength_bundle(
    strength_dir: Path | None,
    *,
    player_allplay_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Load executive 0-100 5v5 team and player relative strength tables."""
    empty_bundle: dict[str, Any] = {
        "available": False,
        "summary": None,
        "n_teams": 0,
        "n_skaters": 0,
        "n_qualified_skaters": 0,
        "n_forwards_qualified": 0,
        "n_defensemen_qualified": 0,
        "team_table": {"columns": [], "rows": []},
        "player_table": {"columns": [], "rows": []},
    }
    if strength_dir is None or not strength_dir.exists():
        return empty_bundle

    summary: dict[str, Any] | None = None
    summary_fp = strength_dir / "strength_summary.json"
    if summary_fp.exists():
        with summary_fp.open("r", encoding="utf-8") as fh:
            raw_summary = json.load(fh)
        summary = _sanitize_json_obj(
            {
                k: raw_summary[k]
                for k in (
                    "n_teams",
                    "n_skaters_total",
                    "n_skaters_qualified",
                    "n_forwards_qualified",
                    "n_defensemen_qualified",
                    "confidence_tier_counts",
                    "thresholds",
                    "team_style_badge_counts",
                    "runtime_seconds",
                )
                if k in raw_summary
            },
            float_digits=3,
        )

    team_table: dict[str, Any] = {"columns": [], "rows": []}
    team_fp = strength_dir / "team_strength_5v5.parquet"
    n_teams = 0
    if team_fp.exists():
        tdf = pd.read_parquet(team_fp)
        n_teams = int(len(tdf))
        team_table = _df_to_compact_table(tdf, _STRENGTH_TEAM_COLS, float_digits=2)

    player_table: dict[str, Any] = {"columns": [], "rows": []}
    player_fp = strength_dir / "player_strength_5v5.parquet"
    n_skaters = 0
    n_qual = 0
    n_fwd_qual = 0
    n_def_qual = 0
    if player_fp.exists():
        pdf = pd.read_parquet(player_fp)
        if (
            not pdf.empty
            and player_allplay_df is not None
            and not player_allplay_df.empty
            and {"player_id", "team_id", "role", "on_ice_goals_per_60"}.issubset(
                player_allplay_df.columns
            )
        ):
            pa = player_allplay_df.copy()
            pa["player_id"] = pd.to_numeric(pa["player_id"], errors="coerce").astype("Int64")
            pa["team_id"] = pd.to_numeric(pa["team_id"], errors="coerce").astype("Int64")
            gf_df = (
                pa.loc[pa["role"] == "attacking_buildup", ["player_id", "team_id", "on_ice_goals_per_60"]]
                .drop_duplicates(subset=["player_id", "team_id"])
                .rename(columns={"on_ice_goals_per_60": "on_ice_gf_per_60"})
            )
            ga_df = (
                pa.loc[pa["role"] == "defending_buildup", ["player_id", "team_id", "on_ice_goals_per_60"]]
                .drop_duplicates(subset=["player_id", "team_id"])
                .rename(columns={"on_ice_goals_per_60": "on_ice_ga_per_60"})
            )
            pdf["player_id"] = pd.to_numeric(pdf["player_id"], errors="coerce").astype("Int64")
            pdf["team_id"] = pd.to_numeric(pdf["team_id"], errors="coerce").astype("Int64")
            pdf = pdf.merge(gf_df, on=["player_id", "team_id"], how="left")
            pdf = pdf.merge(ga_df, on=["player_id", "team_id"], how="left")

        n_skaters = int(len(pdf))
        if "is_qualified" in pdf.columns:
            qual_mask = pdf["is_qualified"].fillna(False).astype(bool)
            n_qual = int(qual_mask.sum())
            if "position_group" in pdf.columns:
                n_fwd_qual = int((qual_mask & (pdf["position_group"] != "D")).sum())
                n_def_qual = int((qual_mask & (pdf["position_group"] == "D")).sum())
        player_table = _df_to_compact_table(pdf, _STRENGTH_PLAYER_COLS, float_digits=2)

    return {
        "available": bool(team_table["rows"] or player_table["rows"]),
        "summary": summary,
        "n_teams": n_teams,
        "n_skaters": n_skaters,
        "n_qualified_skaters": n_qual,
        "n_forwards_qualified": n_fwd_qual,
        "n_defensemen_qualified": n_def_qual,
        "team_table": team_table,
        "player_table": player_table,
    }


def _normalize_selection_tags(val: Any) -> list[str]:
    """Convert selection_tags list/ndarray/string to a clean list of strings."""
    if val is None:
        return []
    if isinstance(val, np.ndarray):
        return [str(x) for x in val.tolist() if str(x)]
    if isinstance(val, list | tuple):
        return [str(x) for x in val if str(x)]
    s = _clean_str(val)
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
        return [part.strip().strip("'\"") for part in s.split(",") if part.strip()]
    return [s]


def _empty_strength_bundle() -> dict[str, Any]:
    """Return an empty strength bundle structure."""
    return {
        "available": False,
        "summary": None,
        "n_teams": 0,
        "n_skaters": 0,
        "n_qualified_skaters": 0,
        "n_forwards_qualified": 0,
        "n_defensemen_qualified": 0,
        "team_table": {"columns": [], "rows": []},
        "player_table": {"columns": [], "rows": []},
    }


def _empty_aggregation_bundle() -> dict[str, Any]:
    """Return an empty aggregation bundle structure."""
    return {
        "available": False,
        "summary": None,
        "stratum_coverage": [],
        "team_table": {"columns": [], "rows": []},
        "player_table": {"columns": [], "rows": []},
    }


def _build_pending_season_bundle(
    *,
    season_id: str,
    label: str,
    message: str,
    models: dict[str, Any],
    window_s: float,
    sample_step_s: float,
) -> dict[str, Any]:
    """Construct a clean staged/pending season bundle."""
    return {
        "id": season_id,
        "label": label,
        "status": "pending",
        "pending_message": message,
        "models": dict(models),
        "stats": {
            "n_review_goals": 0,
            "n_frames": 0,
            "n_ml_frames": 0,
            "window_s": float(window_s),
            "sample_step_s": float(sample_step_s),
            "strength_teams": 0,
            "strength_skaters": 0,
            "strength_qualified_skaters": 0,
        },
        "team_abbrevs": {str(k): v for k, v in sorted(DEFAULT_NHL_TEAM_ABBREVS.items())},
        "summary": None,
        "goals": [],
        "strength": _empty_strength_bundle(),
        "aggregation": _empty_aggregation_bundle(),
        "allplay": {"available": False},
        "oof_ml": {"available": False},
        "weighting": {"available": False},
        "model_eval": {"available": False, "horizons": {}},
    }


def _normalize_pending_entry(item: dict[str, str] | str) -> dict[str, str]:
    """Normalize a pending season specification to {id, label, message}."""
    if isinstance(item, str):
        sid = item.strip()
        return {
            "id": sid,
            "label": f"{sid} (Syncing)",
            "message": (
                f"{sid} tracking data is currently being synced and processed. "
                f"Once complete, rebuild the explorer to view live {sid} ratings and goals."
            ),
        }
    sid = _clean_str(item.get("id") or item.get("season_id") or item.get("label"))
    label = _clean_str(item.get("label")) or f"{sid} (Syncing)"
    msg = _clean_str(item.get("message")) or (
        f"{sid} tracking data is currently being synced and processed. "
        f"Once complete, rebuild the explorer to view live {sid} ratings and goals."
    )
    return {"id": sid, "label": label, "message": msg}


def _build_season_bundle(
    *,
    season_id: str,
    season_label: str,
    pilot_dir: Path | str,
    aggregation_dir: Path | str | None,
    attribution_dir: Path | str | None,
    allplay_dir: Path | str | None,
    oof_ml_dir: Path | str | None,
    weighting_dir: Path | str | None,
    model_eval_json: Path | str | None,
    strength_dir: Path | str | None,
    max_goals: int,
    window_s: float,
    sample_step_s: float,
    grid: RinkGrid,
    scorer: HypotheticalXGScorer,
    q_grid: np.ndarray,
    oz_mask: np.ndarray,
    ctrl_params: ControlParams,
    opp_params: HeuristicParams,
) -> dict[str, Any]:
    """Build one ready season bundle for the explorer payload."""
    pilot_path = Path(pilot_dir)
    analysis_dir = _resolve_analysis_dir(pilot_path)
    goal_audit = pd.read_parquet(analysis_dir / "goal_audit.parquet")
    tracking = _load_tracking_table(pilot_path, analysis_dir)

    agg_path = Path(aggregation_dir) if aggregation_dir is not None else None
    attr_path = Path(attribution_dir) if attribution_dir is not None else None
    allplay_path = Path(allplay_dir) if allplay_dir is not None else None
    oof_ml_path = Path(oof_ml_dir) if oof_ml_dir is not None else None
    weighting_path = Path(weighting_dir) if weighting_dir is not None else None
    eval_path = Path(model_eval_json) if model_eval_json is not None else None
    strength_path = Path(strength_dir) if strength_dir is not None else None

    allplay_bundle, team_allplay_df, player_allplay_df = _load_allplay_bundle(allplay_path)
    oof_ml_bundle, team_ml_df, player_ml_df, review_ml_by_frame = _load_oof_ml_bundle(oof_ml_path)
    weighting_bundle, team_weight_df, player_weight_df = _load_weighting_bundle(weighting_path)
    agg_bundle, agg_summary, join_counts = _load_aggregation_bundle(
        agg_path,
        team_ml_df=team_ml_df,
        player_ml_df=player_ml_df,
        team_allplay_df=team_allplay_df,
        player_allplay_df=player_allplay_df,
        team_weight_df=team_weight_df,
        player_weight_df=player_weight_df,
    )
    model_eval_bundle = _load_model_eval_bundle(eval_path)
    strength_bundle = _load_strength_bundle(strength_path, player_allplay_df=player_allplay_df)
    team_abbrevs = _build_team_abbrevs(pilot_path, tracking, agg_summary)
    if team_weight_df is not None and {"team_id", "team_abbrev"}.issubset(team_weight_df.columns):
        for tid, ab in (
            team_weight_df[["team_id", "team_abbrev"]].dropna().drop_duplicates().itertuples(index=False)
        ):
            team_abbrevs.setdefault(str(int(tid)), str(ab))
    player_by_game, player_by_pid = _build_player_lookup(pilot_path, analysis_dir, tracking)

    if "selected_for_review" not in goal_audit.columns or "quality_status" not in goal_audit.columns:
        raise ValueError("goal_audit.parquet must contain selected_for_review and quality_status")

    selected_mask = (goal_audit["selected_for_review"].fillna(False).astype(bool)) & (
        goal_audit["quality_status"].astype(str) == "ready"
    )
    selected_goals = (
        goal_audit.loc[selected_mask]
        .sort_values(["game_id", "event_id"], kind="mergesort")
        .head(max_goals)
        .copy()
    )

    if not selected_goals.empty:
        audit_for_stratum = selected_goals.copy()
        if "situation" not in audit_for_stratum.columns:
            audit_for_stratum["situation"] = "even_strength"
        if "empty_net" not in audit_for_stratum.columns:
            audit_for_stratum["empty_net"] = False
        if "period_type" not in audit_for_stratum.columns:
            audit_for_stratum["period_type"] = "REG"
        selected_goals["_stratum"] = classify_goal_stratum(audit_for_stratum)
    else:
        selected_goals["_stratum"] = pd.Series(dtype="object", index=selected_goals.index)

    goal_keys_df = selected_goals[["game_id", "event_id"]].drop_duplicates()
    goal_key_set = {(int(r.game_id), int(r.event_id)) for r in goal_keys_df.itertuples(index=False)}

    # Strictly pre-release tracking only (seconds_to_shot <= 0.0) before velocity estimation.
    pre_release_mask = pd.to_numeric(tracking["seconds_to_shot"], errors="coerce") <= 0.0
    pre_release = tracking.loc[pre_release_mask].merge(
        goal_keys_df, on=["game_id", "event_id"], how="inner"
    )
    vel_tracking = estimate_velocities(pre_release)
    vel_tracking = _filter_valid_frames(vel_tracking)
    in_window = pd.to_numeric(vel_tracking["seconds_to_shot"], errors="coerce") >= (
        -window_s - 1e-6
    )
    vel_window = vel_tracking.loc[in_window].copy()

    cf_by_goal = _load_counterfactuals(attr_path, goal_key_set)
    grouped_goals = {
        (int(k[0]), int(k[1])): grp
        for k, grp in vel_window.groupby(["game_id", "event_id"], sort=False)
    }

    goals_payload: list[dict[str, Any]] = []
    total_frames = 0
    total_ml_frames = 0
    for row in selected_goals.itertuples(index=False):
        gid = int(row.game_id)
        eid = int(row.event_id)
        goal_df = grouped_goals.get((gid, eid))
        if goal_df is None or goal_df.empty:
            continue

        cadence_df = _select_cadence_frames(goal_df, window_s=window_s, sample_step_s=sample_step_s)
        if cadence_df.empty:
            continue

        selected_fids = set(cadence_df["frame_idx"].astype(int).tolist())
        sub_frames = goal_df.loc[goal_df["frame_idx"].astype(int).isin(selected_fids)]

        frames_out: list[dict[str, Any]] = []
        for fidx_val, frame_df in sub_frames.groupby("frame_idx", sort=False):
            ml_frame_data = review_ml_by_frame.get((gid, eid, int(fidx_val)))
            if ml_frame_data is not None:
                total_ml_frames += 1
            frames_out.append(
                _score_single_frame(
                    frame_df,
                    grid,
                    q_grid,
                    oz_mask,
                    scorer,
                    ctrl_params,
                    opp_params,
                    player_by_game,
                    player_by_pid,
                    ml_frame_data=ml_frame_data,
                )
            )
        frames_out.sort(key=lambda f: (f["seconds_to_shot"] or 0.0, f["frame_idx"]))
        if not frames_out:
            continue

        total_frames += len(frames_out)
        scorer_pid = _clean_int(getattr(row, "scoring_player_id", None))
        scorer_name = (
            player_by_game.get((gid, scorer_pid), {}).get("player_name")
            or player_by_pid.get(scorer_pid, {}).get("player_name")
            if scorer_pid is not None
            else None
        ) or (f"Player {scorer_pid}" if scorer_pid is not None else "Unknown")

        shoot_tid = _clean_int(getattr(row, "shooting_team_id", None))
        home_tid = _clean_int(getattr(row, "home_team_id", None))
        away_tid = _clean_int(getattr(row, "away_team_id", None))

        b_vals = [f["B_attack_shootable_oz"] for f in frames_out if f["B_attack_shootable_oz"] is not None]
        o_vals = [f["O_attack"] for f in frames_out if f["O_attack"] is not None]
        o_ml_vals = [f["O_attack_ml"] for f in frames_out if f["O_attack_ml"] is not None]
        rel_frame = frames_out[-1]

        goals_payload.append(
            {
                "goal_key": f"{gid}_{eid}",
                "game_id": gid,
                "event_id": eid,
                "season": _clean_str(getattr(row, "season", "20242025")),
                "game_date": _clean_str(getattr(row, "game_date", "")),
                "period": _clean_int(getattr(row, "period", None)),
                "period_type": _clean_str(getattr(row, "period_type", "REG")),
                "time_in_period": _clean_str(getattr(row, "time_in_period", "")),
                "situation": _clean_str(getattr(row, "situation", "")),
                "situation_code": _clean_str(getattr(row, "situation_code", "")),
                "empty_net": _clean_bool(getattr(row, "empty_net", False)),
                "stratum": _clean_str(getattr(row, "_stratum", "")),
                "shot_type": _clean_str(getattr(row, "shot_type", "")),
                "scoring_player_id": scorer_pid,
                "scorer_name": scorer_name,
                "shooting_team_id": shoot_tid,
                "shooting_team_abbrev": team_abbrevs.get(str(shoot_tid), str(shoot_tid or "")),
                "home_team_id": home_tid,
                "home_team_abbrev": team_abbrevs.get(str(home_tid), str(home_tid or "")),
                "away_team_id": away_tid,
                "away_team_abbrev": team_abbrevs.get(str(away_tid), str(away_tid or "")),
                "home_score_pre": _clean_int(getattr(row, "home_score_pre", None)),
                "away_score_pre": _clean_int(getattr(row, "away_score_pre", None)),
                "observed_buildup_seconds": _clean_float(
                    getattr(row, "observed_buildup_seconds", None), 2
                ),
                "selection_tags": _normalize_selection_tags(getattr(row, "selection_tags", None)),
                "has_ml_buildup": bool(o_ml_vals),
                "release_B_attack_oz": rel_frame["B_attack_shootable_oz"],
                "release_O_attack": rel_frame["O_attack"],
                "release_O_attack_ml": rel_frame["O_attack_ml"],
                "mean_B_attack_oz": _clean_float(np.mean(b_vals), 5) if b_vals else None,
                "mean_O_attack": _clean_float(np.mean(o_vals), 5) if o_vals else None,
                "mean_O_attack_ml": _clean_float(np.mean(o_ml_vals), 5) if o_ml_vals else None,
                "frames": frames_out,
                "counterfactuals": cf_by_goal.get(
                    (gid, eid),
                    {"attacker_movement": [], "defender_reposition": [], "defender_removal": []},
                ),
            }
        )

    ml_summary = "Unavailable"
    if oof_ml_bundle.get("available") and oof_ml_bundle.get("oof_metrics"):
        om = oof_ml_bundle["oof_metrics"]
        ml_summary = (
            f"5-Fold OOF factorized_tree (H={om.get('horizon_s', 2.0)}s: "
            f"top1={om.get('oof_top1')}, cond_LL={om.get('oof_cond_log_loss')})"
        )
    elif model_eval_bundle.get("available"):
        prim_h = model_eval_bundle.get("primary_horizon_s", 2.0)
        h_key = f"H_{float(prim_h):.1f}"
        h_data = model_eval_bundle.get("horizons", {}).get(h_key, {})
        ft = next((m for m in h_data.get("models", []) if m.get("model") == "factorized_tree"), None)
        if ft:
            ml_summary = (
                f"F_i^ML (factorized_tree H={prim_h}s: top1={ft.get('top1_acc')}, "
                f"cond_LL={ft.get('cond_log_loss')})"
            )

    stats_dict = {
        "n_review_goals": len(goals_payload),
        "n_frames": total_frames,
        "n_ml_frames": total_ml_frames,
        "window_s": float(window_s),
        "sample_step_s": float(sample_step_s),
        "strength_teams": strength_bundle["n_teams"],
        "strength_skaters": strength_bundle["n_skaters"],
        "strength_qualified_skaters": strength_bundle["n_qualified_skaters"],
        **join_counts,
    }
    models_dict = {
        "xg_version": scorer.version,
        "control_model": "TTI 5-ft grid (goalie_policy=exclude)",
        "opportunity_heuristic": "F_i^heur deterministic geometric access",
        "opportunity_ml_summary": ml_summary,
    }

    return {
        "id": season_id,
        "label": season_label,
        "status": "ready",
        "pending_message": None,
        "models": models_dict,
        "stats": stats_dict,
        "summary": agg_bundle.get("summary") or stats_dict,
        "team_abbrevs": team_abbrevs,
        "goals": goals_payload,
        "strength": strength_bundle,
        "aggregation": agg_bundle,
        "allplay": allplay_bundle,
        "oof_ml": oof_ml_bundle,
        "weighting": weighting_bundle,
        "model_eval": model_eval_bundle,
    }


def build_explorer_payload(
    *,
    pilot_dir: Path | str = Path("data/nhl/pilot-20242025"),
    aggregation_dir: Path | str | None = Path("outputs/aggregation_season"),
    attribution_dir: Path | str | None = Path("outputs/attribution"),
    allplay_dir: Path | str | None = Path("outputs/allplay_context"),
    oof_ml_dir: Path | str | None = Path("outputs/opportunity_oof_season"),
    weighting_dir: Path | str | None = Path("outputs/collider_weighting"),
    model_eval_json: Path | str | None = Path("outputs/opportunity_model_season/model_evaluation.json"),
    strength_dir: Path | str | None = Path("outputs/strength"),
    max_goals: int = 25,
    window_s: float = 5.0,
    sample_step_s: float = 0.5,
    season_label: str = "2024-25",
    extra_seasons: dict[str, dict[str, Any]] | None = None,
    pending_seasons: list[dict[str, str] | str] | None = None,
    default_season: str | None = None,
) -> dict[str, Any]:
    """Package goal buildup playback, spatial surfaces, counterfactuals, and multi-season summaries."""
    if max_goals < 1:
        raise ValueError(f"max_goals must be >= 1, got {max_goals}")
    if window_s < 0.0:
        raise ValueError(f"window_s must be non-negative, got {window_s}")
    if sample_step_s <= 0.0:
        raise ValueError(f"sample_step_s must be positive, got {sample_step_s}")

    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer()
    q_grid = build_grid_xg_weights(
        grid, scorer, policy="neutral_marginalized", is_forward_mode="common_forward"
    )
    oz_mask = np.asarray(grid.in_shootable_oz, dtype=bool)
    ctrl_params = ControlParams(goalie_policy="exclude")
    opp_params = HeuristicParams()

    primary_id = _clean_str(season_label, "2024-25") or "2024-25"
    default_bundle = _build_season_bundle(
        season_id=primary_id,
        season_label=primary_id,
        pilot_dir=pilot_dir,
        aggregation_dir=aggregation_dir,
        attribution_dir=attribution_dir,
        allplay_dir=allplay_dir,
        oof_ml_dir=oof_ml_dir,
        weighting_dir=weighting_dir,
        model_eval_json=model_eval_json,
        strength_dir=strength_dir,
        max_goals=max_goals,
        window_s=window_s,
        sample_step_s=sample_step_s,
        grid=grid,
        scorer=scorer,
        q_grid=q_grid,
        oz_mask=oz_mask,
        ctrl_params=ctrl_params,
        opp_params=opp_params,
    )

    seasons: dict[str, dict[str, Any]] = {primary_id: default_bundle}
    season_order: list[str] = [primary_id]

    if extra_seasons:
        for raw_sid, spec in extra_seasons.items():
            sid = _clean_str(raw_sid)
            if not sid:
                continue
            s_label = _clean_str(spec.get("label"), sid) or sid
            if "pilot_dir" in spec:
                bundle = _build_season_bundle(
                    season_id=sid,
                    season_label=s_label,
                    pilot_dir=spec["pilot_dir"],
                    aggregation_dir=spec.get("aggregation_dir"),
                    attribution_dir=spec.get("attribution_dir"),
                    allplay_dir=spec.get("allplay_dir"),
                    oof_ml_dir=spec.get("oof_ml_dir"),
                    weighting_dir=spec.get("weighting_dir"),
                    model_eval_json=spec.get("model_eval_json"),
                    strength_dir=spec.get("strength_dir"),
                    max_goals=int(spec.get("max_goals", max_goals)),
                    window_s=float(spec.get("window_s", window_s)),
                    sample_step_s=float(spec.get("sample_step_s", sample_step_s)),
                    grid=grid,
                    scorer=scorer,
                    q_grid=q_grid,
                    oz_mask=oz_mask,
                    ctrl_params=ctrl_params,
                    opp_params=opp_params,
                )
            elif spec.get("status") == "pending":
                norm = _normalize_pending_entry(
                    {
                        "id": sid,
                        "label": s_label,
                        "message": _clean_str(spec.get("pending_message") or spec.get("message")),
                    }
                )
                bundle = _build_pending_season_bundle(
                    season_id=norm["id"],
                    label=norm["label"],
                    message=norm["message"],
                    models=default_bundle["models"],
                    window_s=window_s,
                    sample_step_s=sample_step_s,
                )
            else:
                bundle = {
                    "id": sid,
                    "label": s_label,
                    "status": _clean_str(spec.get("status"), "ready") or "ready",
                    "pending_message": spec.get("pending_message"),
                    "models": spec.get("models", default_bundle["models"]),
                    "stats": spec.get("stats", default_bundle["stats"]),
                    "summary": spec.get("summary"),
                    "team_abbrevs": spec.get("team_abbrevs", default_bundle["team_abbrevs"]),
                    "goals": spec.get("goals", []),
                    "strength": spec.get("strength", _empty_strength_bundle()),
                    "aggregation": spec.get("aggregation", _empty_aggregation_bundle()),
                    "allplay": spec.get("allplay", {"available": False}),
                    "oof_ml": spec.get("oof_ml", {"available": False}),
                    "weighting": spec.get("weighting", {"available": False}),
                    "model_eval": spec.get("model_eval", {"available": False, "horizons": {}}),
                }
            seasons[sid] = bundle
            if sid not in season_order:
                season_order.append(sid)

    if pending_seasons:
        for item in pending_seasons:
            norm = _normalize_pending_entry(item)
            sid = norm["id"]
            if not sid:
                continue
            if sid in seasons and seasons[sid].get("status") == "ready":
                continue
            seasons[sid] = _build_pending_season_bundle(
                season_id=sid,
                label=norm["label"],
                message=norm["message"],
                models=default_bundle["models"],
                window_s=window_s,
                sample_step_s=sample_step_s,
            )
            if sid not in season_order:
                season_order.append(sid)

    active_default = _clean_str(default_season) if default_season else None
    if active_default and active_default in seasons:
        selected_default = active_default
        default_bundle = seasons[selected_default]
        season_order = [selected_default] + [s for s in season_order if s != selected_default]
    else:
        selected_default = primary_id

    payload: dict[str, Any] = {
        "schema_version": "explorer-v4",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "population_label": POPULATION_LABEL,
        "population_badge": POPULATION_BADGE,
        "all_situations_stratum": ALL_SITUATIONS_STRATUM,
        "default_season": selected_default,
        "season_order": season_order,
        "seasons": seasons,
        "grid": {
            "resolution_ft": float(grid.resolution_ft),
            "n_shootable_oz": int(oz_mask.sum()),
            "x": [round(float(v), 2) for v in grid.x[oz_mask]],
            "y": [round(float(v), 2) for v in grid.y[oz_mask]],
            "in_slot": [bool(v) for v in grid.in_slot[oz_mask]],
            "in_home_plate": [bool(v) for v in grid.in_home_plate[oz_mask]],
            "q": [round(float(v), 5) for v in q_grid[oz_mask]],
        },
        # Backward-compatible top-level keys populated from default_season:
        "models": default_bundle["models"],
        "stats": default_bundle["stats"],
        "summary": default_bundle["summary"],
        "team_abbrevs": default_bundle["team_abbrevs"],
        "goals": default_bundle["goals"],
        "strength": default_bundle["strength"],
        "aggregation": default_bundle["aggregation"],
        "allplay": default_bundle["allplay"],
        "oof_ml": default_bundle["oof_ml"],
        "weighting": default_bundle["weighting"],
        "model_eval": default_bundle["model_eval"],
    }
    return payload


def _encode_embedded_json(payload: dict[str, Any]) -> str:
    """Serialize payload to strict JSON and escape HTML script-breaking sequences."""
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    return raw.replace("</", "\\u003c/").replace("<!--", "\\u003c!--")


_SEASON_DUPLICATED_KEYS: tuple[str, ...] = (
    "models",
    "stats",
    "team_abbrevs",
    "goals",
    "strength",
    "aggregation",
    "allplay",
    "oof_ml",
    "weighting",
    "model_eval",
    "summary",
    "leaderboards",
)


def render_explorer_html(payload: dict[str, Any]) -> str:
    """Render a self-contained, zero-CDN interactive HTML5/Canvas/JS Goal Explorer."""
    if payload.get("seasons"):
        embed_payload = {k: v for k, v in payload.items() if k not in _SEASON_DUPLICATED_KEYS}
    else:
        embed_payload = payload
    embedded_json = _encode_embedded_json(embed_payload)
    return _HTML_TEMPLATE.replace("__EXPLORER_JSON__", embedded_json)


def build_goal_explorer(
    *,
    pilot_dir: Path | str = Path("data/nhl/pilot-20242025"),
    aggregation_dir: Path | str | None = Path("outputs/aggregation_season"),
    attribution_dir: Path | str | None = Path("outputs/attribution"),
    allplay_dir: Path | str | None = Path("outputs/allplay_context"),
    oof_ml_dir: Path | str | None = Path("outputs/opportunity_oof_season"),
    weighting_dir: Path | str | None = Path("outputs/collider_weighting"),
    model_eval_json: Path | str | None = Path("outputs/opportunity_model_season/model_evaluation.json"),
    strength_dir: Path | str | None = Path("outputs/strength"),
    out_dir: Path | str = Path("outputs/explorer"),
    max_goals: int = 25,
    window_s: float = 5.0,
    sample_step_s: float = 0.5,
    season_label: str = "2024-25",
    extra_seasons: dict[str, dict[str, Any]] | None = None,
    pending_seasons: list[dict[str, str] | str] | None = None,
    default_season: str | None = None,
) -> dict[str, Any]:
    """Build payload, render index.html, and write explorer_manifest.json."""
    t0 = time.perf_counter()
    payload = build_explorer_payload(
        pilot_dir=pilot_dir,
        aggregation_dir=aggregation_dir,
        attribution_dir=attribution_dir,
        allplay_dir=allplay_dir,
        oof_ml_dir=oof_ml_dir,
        weighting_dir=weighting_dir,
        model_eval_json=model_eval_json,
        strength_dir=strength_dir,
        max_goals=max_goals,
        window_s=window_s,
        sample_step_s=sample_step_s,
        season_label=season_label,
        extra_seasons=extra_seasons,
        pending_seasons=pending_seasons,
        default_season=default_season,
    )
    html_text = render_explorer_html(payload)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    html_path = out_path / "index.html"
    html_path.write_text(html_text, encoding="utf-8")

    elapsed_s = round(time.perf_counter() - t0, 3)
    html_size_bytes = html_path.stat().st_size
    cf_counts = {
        "attacker_movement_rows": sum(
            len(g["counterfactuals"]["attacker_movement"]) for g in payload["goals"]
        ),
        "defender_reposition_rows": sum(
            len(g["counterfactuals"]["defender_reposition"]) for g in payload["goals"]
        ),
        "defender_removal_rows": sum(
            len(g["counterfactuals"]["defender_removal"]) for g in payload["goals"]
        ),
    }
    manifest = {
        "schema_version": payload["schema_version"],
        "generated_utc": payload["generated_utc"],
        "population_label": payload["population_label"],
        "default_season": payload["default_season"],
        "season_order": payload["season_order"],
        "seasons": {
            sid: {
                "label": s["label"],
                "status": s["status"],
                "n_review_goals": len(s["goals"]),
                "strength_available": bool(s["strength"].get("available")),
            }
            for sid, s in payload["seasons"].items()
        },
        "inputs": {
            "pilot_dir": str(pilot_dir),
            "aggregation_dir": str(aggregation_dir) if aggregation_dir is not None else None,
            "attribution_dir": str(attribution_dir) if attribution_dir is not None else None,
            "allplay_dir": str(allplay_dir) if allplay_dir is not None else None,
            "oof_ml_dir": str(oof_ml_dir) if oof_ml_dir is not None else None,
            "weighting_dir": str(weighting_dir) if weighting_dir is not None else None,
            "model_eval_json": str(model_eval_json) if model_eval_json is not None else None,
            "strength_dir": str(strength_dir) if strength_dir is not None else None,
            "max_goals": int(max_goals),
            "season_label": payload["default_season"],
        },
        "outputs": {
            "html_path": str(html_path),
            "html_size_bytes": html_size_bytes,
            "html_size_kb": round(html_size_bytes / 1024.0, 2),
        },
        "stats": {
            **payload["stats"],
            "n_shootable_oz_cells": payload["grid"]["n_shootable_oz"],
            "team_summary_rows": len(payload["aggregation"]["team_table"]["rows"]),
            "player_summary_rows": len(payload["aggregation"]["player_table"]["rows"]),
            "stratum_coverage_rows": len(payload["aggregation"]["stratum_coverage"]),
            "counterfactual_counts": cf_counts,
            "allplay_available": payload["allplay"]["available"],
            "oof_ml_available": payload["oof_ml"]["available"],
            "weighting_available": payload["weighting"]["available"],
            "model_eval_available": payload["model_eval"]["available"],
            "strength_available": payload["strength"]["available"],
            "build_runtime_s": elapsed_s,
        },
    }
    manifest_path = out_path / "explorer_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>NHL xGoal Control — Interactive Goal Explorer</title>
<style>
  :root {
    --bg: #0b1220;
    --surface: #111a2e;
    --surface-2: #17233d;
    --border: #253558;
    --text: #e6edf8;
    --muted: #93a4c3;
    --accent: #38bdf8;
    --accent-2: #60a5fa;
    --warn-bg: #2b1f0e;
    --warn-border: #d97706;
    --warn-text: #fbbf24;
    --att: #3b82f6;
    --def: #ef4444;
    --puck: #f59e0b;
    --good: #34d399;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
    font-size: 14px;
  }
  .app-shell {
    max-width: 1480px;
    margin: 0 auto;
    padding: 16px 20px 40px;
  }
  .header-card {
    background: linear-gradient(135deg, #101a30 0%, #15223e 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 14px;
  }
  .header-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }
  .title {
    margin: 0;
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .subtitle {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 13px;
  }
  .scope-banner {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    color: var(--warn-text);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }
  .meta-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
  }
  .pill {
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
  }
  .pill code { font-family: var(--mono); color: var(--accent); font-size: 11.5px; }
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
  }
  .tab-btn {
    background: var(--surface);
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 8px 16px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
    font-size: 13px;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { color: var(--text); border-color: var(--accent-2); }
  .tab-btn.active {
    background: #1a3058;
    color: #fff;
    border-color: var(--accent);
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 14px;
  }
  .card-title {
    margin: 0 0 10px;
    font-size: 15px;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: flex-end;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .field label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 600;
  }
  select, input[type="text"] {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
    font-family: var(--sans);
  }
  select:focus, input:focus { outline: 1px solid var(--accent); }
  button.btn {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 500;
  }
  button.btn:hover { border-color: var(--accent); }
  button.btn.primary { background: #1d4ed8; border-color: #3b82f6; color: #fff; }
  button.btn.active { background: #0f3a60; border-color: var(--accent); color: #fff; }
  .playback-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(340px, 1fr);
    gap: 14px;
    align-items: start;
  }
  @media (max-width: 1080px) {
    .playback-grid { grid-template-columns: 1fr; }
  }
  .canvas-wrap {
    position: relative;
    background: #08101c;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
  }
  canvas {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 6px;
  }
  .canvas-toolbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }
  .btn-group { display: flex; flex-wrap: wrap; gap: 5px; }
  .scrubber-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
  }
  .scrubber-row input[type="range"] {
    flex: 1 1 220px;
    accent-color: var(--accent);
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 8px;
    margin-bottom: 12px;
  }
  .kpi {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .kpi .k-label { font-size: 11px; color: var(--muted); }
  .kpi .k-val { font-size: 16px; font-weight: 700; font-family: var(--mono); margin-top: 2px; }
  .legend-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    font-size: 12px;
    color: var(--muted);
    margin-top: 8px;
  }
  .swatch {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 3px;
    margin-right: 4px;
    vertical-align: middle;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  th, td {
    padding: 7px 8px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    white-space: nowrap;
  }
  th {
    color: var(--muted);
    font-weight: 600;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    background: var(--surface-2);
    position: sticky;
    top: 0;
  }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--accent); }
  td.num, th.num { text-align: right; font-family: var(--mono); }
  .table-scroll {
    max-height: 480px;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .badge.carrier { background: #1e3a8a; border-color: #60a5fa; color: #dbeafe; }
  .badge.receiver { background: #172554; border-color: #3b82f6; color: #bfdbfe; }
  .badge.loose { background: #3f2d13; border-color: #d97706; color: #fde68a; }
  .badge.warn { background: var(--warn-bg); border-color: var(--warn-border); color: var(--warn-text); }
  .ci-sub { display: block; font-size: 10.5px; color: var(--muted); }
  details.cf-box {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    background: #0e1628;
    margin-top: 10px;
  }
  details.cf-box summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 13.5px;
  }
  .link-btn {
    background: none;
    border: none;
    color: var(--accent);
    cursor: pointer;
    padding: 0;
    font-size: 12px;
    text-decoration: underline;
  }
  .tooltip {
    position: absolute;
    pointer-events: none;
    background: rgba(11, 18, 32, 0.94);
    border: 1px solid var(--accent);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 11.5px;
    font-family: var(--mono);
    color: var(--text);
    display: none;
    z-index: 20;
    white-space: nowrap;
  }
  .checklist {
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    gap: 8px;
  }
  .checklist li {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
  }
  .caution-box {
    background: linear-gradient(135deg, rgba(43, 31, 14, 0.92), rgba(30, 27, 46, 0.92));
    border: 1px solid var(--warn-border);
    border-left: 4px solid var(--warn-border);
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 12.8px;
    color: #fde68a;
  }
  .caution-box strong { color: #fef3c7; }
  thead tr.group-row th {
    position: static;
    font-size: 10.5px;
    letter-spacing: 0.05em;
    text-align: center;
    padding: 5px 8px;
    background: #0d1629;
    border-bottom: 2px solid var(--border);
  }
  thead tr.group-row th.grp-a { border-top: 2px solid #38bdf8; color: #7dd3fc; }
  thead tr.group-row th.grp-b { border-top: 2px solid #a78bfa; color: #c4b5fd; }
  thead tr.group-row th.grp-c { border-top: 2px solid #34d399; color: #6ee7b7; }
  thead tr.col-row th { position: sticky; top: 0; z-index: 2; }
  .quad-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 10px;
    margin-bottom: 10px;
  }
  .doc-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 14px;
  }
  .doc-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }
  .doc-card h3 {
    margin: 0 0 8px;
    font-size: 15.5px;
    color: var(--accent);
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
  }
  .doc-card p, .doc-card li { font-size: 13px; color: var(--text); }
  .doc-card ul { margin: 6px 0 0; padding-left: 18px; display: grid; gap: 6px; }
  sub, sup { font-size: 0.74em; line-height: 0; position: relative; vertical-align: baseline; }
  sup { top: -0.45em; }
  sub { bottom: -0.22em; }
  .var-key-card {
    background: linear-gradient(135deg, rgba(17, 26, 46, 0.96), rgba(14, 22, 40, 0.96));
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
  }
  .var-key-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
  }
  .var-key-title {
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
  }
  .var-key-sub {
    font-size: 11.5px;
    color: var(--muted);
  }
  .var-key-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 7px 12px;
  }
  .var-key-item {
    display: flex;
    align-items: baseline;
    gap: 8px;
    background: rgba(23, 35, 61, 0.55);
    border: 1px solid rgba(37, 53, 88, 0.75);
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 12px;
    line-height: 1.4;
  }
  .var-key-sym {
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 700;
    color: #bae6fd;
    background: #091122;
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .var-key-desc { color: var(--muted); }
  .archetype-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px 12px; }
  .archetype-item { background: rgba(15, 23, 42, 0.5); border: 1px solid rgba(51, 65, 85, 0.7); border-radius: 7px; padding: 7px 9px; font-size: 12px; line-height: 1.4; }
  .archetype-item .archetype-head { display: flex; align-items: center; gap: 6px; margin-bottom: 3px; }
  .archetype-item .archetype-desc { color: var(--muted); }
  .var-key-desc strong { color: var(--text); }
  .eq-block {
    background: #091122;
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 6px;
    padding: 8px 12px;
    margin: 8px 0;
    font-family: var(--mono);
    font-size: 12.2px;
    color: #bae6fd;
    overflow-x: auto;
  }
  .do-dont-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 12px;
  }
  .do-card {
    background: rgba(6, 78, 59, 0.22);
    border: 1px solid #10b981;
    border-radius: 8px;
    padding: 12px 14px;
  }
  .dont-card {
    background: rgba(127, 29, 29, 0.22);
    border: 1px solid #ef4444;
    border-radius: 8px;
    padding: 12px 14px;
  }
  .quad-guide-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 10px;
  }
  @media (max-width: 720px) {
    .quad-guide-grid { grid-template-columns: 1fr; }
  }
  .quad-guide-cell {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 12.8px;
  }
  .badge.good { background: rgba(16, 185, 129, 0.16); border-color: #34d399; color: #6ee7b7; }
  .badge.conf-high { background: rgba(16, 185, 129, 0.18); border-color: #10b981; color: #6ee7b7; }
  .badge.conf-medium { background: rgba(245, 158, 11, 0.18); border-color: #f59e0b; color: #fcd34d; }
  .badge.conf-low { background: rgba(244, 63, 94, 0.18); border-color: #f43f5e; color: #fda4af; }
  .badge.role-pill { background: rgba(56, 189, 248, 0.15); border-color: #38bdf8; color: #bae6fd; }
  .exec-intro {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    background: linear-gradient(135deg, #101d36 0%, #162848 100%);
  }
  .overview-hero-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.5fr) minmax(340px, 1fr);
    gap: 14px;
    align-items: stretch;
    margin-bottom: 14px;
  }
  @media (max-width: 1080px) {
    .overview-hero-grid { grid-template-columns: 1fr; }
  }
  .scouting-card {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 0;
  }
  .scouting-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
  }
  .scouting-title {
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .scouting-rank {
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    background: #1a3058;
    border: 1px solid var(--accent);
    color: #e0f2fe;
  }
  .savant-bars {
    display: grid;
    gap: 9px;
  }
  .savant-row {
    display: grid;
    grid-template-columns: 112px minmax(0, 1fr) 44px;
    align-items: center;
    gap: 10px;
    font-size: 12.5px;
  }
  .savant-label {
    color: var(--text);
    font-weight: 600;
    white-space: nowrap;
  }
  .savant-track {
    position: relative;
    height: 14px;
    background: #0a1222;
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
  }
  .savant-track::after {
    content: "";
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: rgba(226, 232, 240, 0.35);
    z-index: 2;
  }
  .savant-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.2s ease;
  }
  .savant-num {
    font-family: var(--mono);
    font-weight: 700;
    font-size: 12px;
    text-align: center;
    padding: 2px 6px;
    border-radius: 999px;
    color: #08101c;
  }
  .blurb-box {
    background: #0c162b;
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 12.8px;
    color: #dbe7f8;
    line-height: 1.5;
  }
  .mini-bar-cell {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    min-width: 96px;
    justify-content: flex-end;
  }
  .mini-track {
    width: 58px;
    height: 9px;
    background: #0a1222;
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
    position: relative;
    flex-shrink: 0;
  }
  .mini-fill { height: 100%; border-radius: 999px; }
  .mini-val {
    font-family: var(--mono);
    font-weight: 700;
    font-size: 12px;
    min-width: 26px;
    text-align: right;
  }
  #strength-table tbody tr { cursor: pointer; transition: background 0.12s ease; }
  #strength-table tbody tr:hover { background: rgba(56, 189, 248, 0.08); }
  #strength-table tbody tr.selected-row { background: rgba(56, 189, 248, 0.18); }
  .season-switcher {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 4px 8px;
  }
  .season-switcher-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    font-weight: 700;
  }
  .season-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    font-size: 12.5px;
    font-weight: 600;
  }
  .season-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    display: inline-block;
  }
  .season-dot.ready { background: var(--good); }
  .season-dot.pending { background: var(--warn-text); }
  .pending-banner {
    background: linear-gradient(135deg, rgba(43, 31, 14, 0.9), rgba(23, 35, 61, 0.92));
    border: 1px solid var(--warn-border);
    border-left: 4px solid var(--warn-border);
    color: #fef3c7;
  }
  .scouting-picker {
    display: flex;
    align-items: center;
    gap: 8px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
  }
  .scouting-picker label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 600;
    white-space: nowrap;
  }
  .scouting-picker select { flex: 1 1 auto; min-width: 180px; }
  .table-tools {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .table-tools input[type="text"], .table-tools select {
    font-size: 12.5px;
    padding: 5px 9px;
  }
</style>
</head>
<body>
<div class="app-shell">
  <header class="header-card">
    <div class="header-top">
      <div>
        <h1 class="title">NHL xGoal Control — Interactive Goal Explorer v4</h1>
        <p class="subtitle">Multi-season executive 0–100 5v5 relative strength, pre-release spatial ice control, 5-fold OOF ML opportunity, all-play 5v5 PBP/shifts context &amp; collider reweighting</p>
      </div>
      <div style="display:flex;flex-direction:column;align-items:flex-end;gap:8px;">
        <div class="scope-banner" id="scope-banner"></div>
        <div class="season-switcher" id="season-switcher" role="group" aria-label="Season selector">
          <span class="season-switcher-label">Season</span>
          <div class="btn-group" id="season-buttons"></div>
        </div>
      </div>
    </div>
    <div class="meta-pills" id="header-pills"></div>
  </header>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="tab-overview">1. Overview &amp; Strength</button>
    <button class="tab-btn" data-tab="tab-playback">2. Goal Playback</button>
    <button class="tab-btn" data-tab="tab-leaderboards">3. Advanced Leaderboards</button>
    <button class="tab-btn" data-tab="tab-methodology">4. Model &amp; Weighting</button>
    <button class="tab-btn" data-tab="tab-intuitive-guide">5. Reader's Guide (Non-Technical)</button>
    <button class="tab-btn" data-tab="tab-stats-guide">6. Technical &amp; Statistical Reference</button>
  </nav>

  <div id="season-pending-banner" class="card pending-banner" style="display:none;"></div>

  <!-- TAB 1: OVERVIEW & STRENGTH (EXECUTIVE LANDING PAGE) -->
  <section id="tab-overview" class="tab-panel active">
    <div class="card exec-intro" id="overview-intro">
      <div>
        <h2 id="overview-season-heading" style="margin:0;font-size:18px;font-weight:700;">2024–25 NHL 5v5 Relative Strength</h2>
        <p style="margin:4px 0 0;color:var(--muted);font-size:13px;">
          All scores are 0–100 NHL percentiles (50 = league average, higher = always better). Tracking components reflect goal buildups blended with all-play 5v5 shot/shift rates.
        </p>
      </div>
      <div class="btn-group">
        <button class="btn" id="btn-goto-guide">How to Read These Scores &rarr;</button>
        <button class="btn" id="btn-goto-advanced">Open Advanced Diagnostics &rarr;</button>
      </div>
    </div>

    <div id="overview-unavailable" class="card" style="display:none;color:var(--muted);">
      Executive 5v5 strength tables were not provided for this build (<code>--strength-dir</code> unavailable). Explore Tabs 2–6 or rebuild with <code>outputs/strength</code>.
    </div>

    <div id="overview-body">
      <div class="card">
        <div class="controls-bar" style="align-items:center;justify-content:space-between;">
          <div class="controls-bar" style="align-items:flex-end;">
            <div class="field">
              <label>View</label>
              <div class="btn-group" id="overview-entity-btns">
                <button class="btn active" data-entity="teams" id="btn-entity-teams">Teams (32)</button>
                <button class="btn" data-entity="forwards" id="btn-entity-forwards">Forwards</button>
                <button class="btn" data-entity="defensemen" id="btn-entity-defensemen">Defensemen</button>
              </div>
            </div>
            <div class="field" id="overview-team-ctx-wrap">
              <label>Team Composite</label>
              <div class="btn-group" id="overview-team-mode-btns">
                <button class="btn active" data-teammode="total">Total Strength (incl. Goalie)</button>
                <button class="btn" data-teammode="skater">Skater Strength Only</button>
              </div>
            </div>
            <div class="field" id="overview-player-team-wrap" style="display:none;">
              <label for="ov-player-team">Team</label>
              <select id="ov-player-team"><option value="ALL">All Teams</option></select>
            </div>
            <div class="field" id="overview-player-ctx-wrap" style="display:none;">
              <label>Sample Confidence</label>
              <div class="btn-group" id="overview-conf-btns">
                <button class="btn active" data-conf="high">High Confidence (&ge;500m &amp; &ge;40g)</button>
                <button class="btn" data-conf="qualified">Qualified (&ge;300m &amp; &ge;25g)</button>
                <button class="btn" data-conf="all">All (&ge;100m)</button>
              </div>
            </div>
            <div class="field" id="overview-team-search-wrap">
              <label for="overview-team-search">Search Teams</label>
              <input type="text" id="overview-team-search" placeholder="Search teams...">
            </div>
            <div class="field" id="overview-player-search-wrap" style="display:none;">
              <label for="overview-player-search">Search Players</label>
              <input type="text" id="overview-player-search" placeholder="Search players or teams...">
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span id="overview-team-note" style="font-size:12px;color:var(--accent);"></span>
            <span id="overview-count-badge" class="badge"></span>
          </div>
        </div>
      </div>

      <div class="overview-hero-grid">
        <div class="card" style="margin-bottom:0;">
          <div class="card-title" style="margin-bottom:4px;">
            <span id="power-matrix-title">5v5 Team Power Matrix</span>
            <span style="font-size:11.5px;color:var(--muted);font-weight:400;">Click any dot to inspect scouting report</span>
          </div>
          <p id="power-matrix-subtitle" style="margin:0 0 8px;color:var(--muted);font-size:12.5px;"></p>
          <div class="canvas-wrap" style="padding:8px;">
            <canvas id="power-matrix-canvas" width="840" height="500"></canvas>
            <div id="power-matrix-tooltip" class="tooltip" style="white-space:normal;max-width:290px;"></div>
          </div>
          <div class="legend-bar" id="power-matrix-legend"></div>
        </div>

        <div class="card scouting-card" id="scouting-card">
          <div class="scouting-picker">
            <label for="ov-scouting-select" id="ov-scouting-select-label">Inspect</label>
            <select id="ov-scouting-select"></select>
          </div>
          <div id="scouting-card-body" style="display:flex;flex-direction:column;justify-content:space-between;gap:12px;flex:1;"></div>
        </div>
      </div>

      <div class="card" id="archetype-guide-card" style="padding:12px 14px;">
        <div class="card-title" style="margin-bottom:8px;">
          <span id="archetype-guide-title">Team Style Archetypes</span>
          <span id="archetype-guide-sub" style="font-size:11.5px;color:var(--muted);font-weight:400;">Evaluated in priority order from 0–100 5v5 percentiles</span>
        </div>
        <div class="archetype-grid" id="archetype-guide-grid"></div>
      </div>

      <div class="card">
        <div class="card-title">
          <span id="strength-table-title">2024–25 5v5 Executive Percentile Scorecard</span>
          <span style="font-size:12px;color:var(--muted);font-weight:400;">Click any column header to sort &bull; Click any row to update Scouting Card</span>
        </div>
        <div class="table-scroll" style="max-height:540px;">
          <table id="strength-table">
            <thead></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: GOAL PLAYBACK & SURFACE INSPECTOR -->
  <section id="tab-playback" class="tab-panel">
    <div id="playback-body">
    <div class="card">
      <div class="controls-bar">
        <div class="field">
          <label for="filter-stratum">Stratum</label>
          <select id="filter-stratum"><option value="">All Review Strata</option></select>
        </div>
        <div class="field">
          <label for="filter-team">Scoring Team</label>
          <select id="filter-team"><option value="">All Teams</option></select>
        </div>
        <div class="field" style="flex: 1 1 340px;">
          <label for="goal-select">Review Goal</label>
          <select id="goal-select" style="width: 100%;"></select>
        </div>
        <div class="field">
          <label>Opportunity Model</label>
          <div class="btn-group" id="opp-mode-btns">
            <button class="btn active" data-oppmode="ml">ML: factorized_tree OOF</button>
            <button class="btn" data-oppmode="heur">Heuristic</button>
          </div>
        </div>
      </div>
      <div id="goal-meta-pills" class="meta-pills"></div>
    </div>

    <div class="var-key-card" aria-label="Goal Playback Variable Key">
      <div class="var-key-head">
        <span class="var-key-title">Variable Key</span>
        <span class="var-key-sub">Definitions for surface layers, KPIs, timeline curves &amp; skater table</span>
      </div>
      <div class="var-key-grid">
        <div class="var-key-item">
          <span class="var-key-sym"><i>q</i>(<i>z</i>)</span>
          <span class="var-key-desc"><strong>Hypothetical Shot Quality:</strong> Statsyuk xG if a shot were taken from rink cell <i>z</i> (highest in the slot, near-zero at the blue line).</span>
        </div>
        <div class="var-key-item">
          <span class="var-key-sym"><i>C</i><sub>A</sub>(<i>z</i>, <i>t</i>)</span>
          <span class="var-key-desc"><strong>Attacking Ice Control (TTI):</strong> Probability (0–1) the attacking team reaches cell <i>z</i> first. <em>Note:</em> Often concentrates on the perimeter because defenses pack the slot.</span>
        </div>
        <div class="var-key-item">
          <span class="var-key-sym"><i>C</i><sub>A</sub>(<i>z</i>, <i>t</i>)&middot;<i>q</i>(<i>z</i>)</span>
          <span class="var-key-desc"><strong>Weighted Threat Value:</strong> Ice control multiplied by shot danger at cell <i>z</i> &mdash; highlights dangerous ice the offense has actually pried open.</span>
        </div>
        <div class="var-key-item">
          <span class="var-key-sym"><i>B</i><sub>A</sub>(<i>t</i>)</span>
          <span class="var-key-desc"><strong>Valuable Space Controlled:</strong> Offensive-zone average of <i>C</i><sub>A</sub>(<i>z</i>, <i>t</i>)&middot;<i>q</i>(<i>z</i>) (attacking space amount).</span>
        </div>
        <div class="var-key-item">
          <span class="var-key-sym"><i>q</i><sub>i</sub>, <i>F</i><sub>i</sub>, <i>O</i><sub>i</sub></span>
          <span class="var-key-desc"><strong>Per-Skater Opportunity:</strong> Shooter <i>i</i>&rsquo;s hypothetical shot quality (<i>q</i><sub>i</sub>), probability of getting a shot off within 2&nbsp;s (<i>F</i><sub>i</sub>), and realizable opportunity (<i>O</i><sub>i</sub> = <i>F</i><sub>i</sub>&middot;<i>q</i><sub>i</sub>).</span>
        </div>
        <div class="var-key-item">
          <span class="var-key-sym"><i>O</i><sub>A</sub>(<i>t</i>)</span>
          <span class="var-key-desc"><strong>Team Realizable Opportunity:</strong> Sum of <i>O</i><sub>i</sub> across all attacking skaters (&sum; <i>O</i><sub>i</sub>).</span>
        </div>
      </div>
    </div>

    <div class="playback-grid">
      <div class="card">
        <div class="canvas-toolbar">
          <div class="btn-group" id="surface-layer-btns">
            <button class="btn active" data-layer="cq">Weighted Value <i>C</i><sub>A</sub>(<i>z</i>, <i>t</i>)&middot;<i>q</i>(<i>z</i>) (Default)</button>
            <button class="btn" data-layer="c">TTI Control <i>C</i><sub>A</sub>(<i>z</i>, <i>t</i>)</button>
            <button class="btn" data-layer="q">Hypothetical xG <i>q</i>(<i>z</i>)</button>
            <button class="btn" data-layer="none">None</button>
          </div>
          <div class="btn-group" id="view-zoom-btns">
            <button class="btn active" data-zoom="oz">Offensive Zone</button>
            <button class="btn" data-zoom="full">Full Rink</button>
          </div>
        </div>

        <div class="canvas-wrap">
          <canvas id="rink-canvas" width="840" height="520"></canvas>
          <div id="canvas-tooltip" class="tooltip"></div>
        </div>

        <div class="scrubber-row">
          <button class="btn primary" id="btn-play">Play</button>
          <button class="btn" id="btn-prev">&laquo; -0.5s</button>
          <button class="btn" id="btn-next">+0.5s &raquo;</button>
          <input type="range" id="frame-slider" min="0" max="0" value="0" step="1">
          <span id="frame-time-label" style="font-family:var(--mono);font-weight:700;min-width:90px;text-align:right;">t = 0.0 s</span>
          <select id="play-speed" title="Playback speed">
            <option value="900">0.5x</option>
            <option value="500" selected>1.0x</option>
            <option value="250">2.0x</option>
          </select>
        </div>

        <div class="legend-bar">
          <span><span class="swatch" style="background:#3b82f6;"></span>Attacking Skater (halo = F<sub>i</sub>, label = O<sub>i</sub>)</span>
          <span><span class="swatch" style="background:#ef4444;"></span>Defending Skater</span>
          <span><span class="swatch" style="background:#94a3b8;"></span>Goalie (excluded from TTI)</span>
          <span><span class="swatch" style="background:#f59e0b;"></span>Puck</span>
          <span><span style="border-top:2px dashed #34d399;display:inline-block;width:16px;vertical-align:middle;margin-right:4px;"></span>Pass lane (opacity = clearance)</span>
        </div>
      </div>

      <div>
        <div class="card">
          <div class="card-title">
            <span>Frame Opportunity &amp; Spatial Metrics</span>
            <div style="display:flex;gap:6px;align-items:center;">
              <span id="opp-mode-badge" class="badge"></span>
              <span id="possession-badge" class="badge"></span>
            </div>
          </div>
          <div class="kpi-row" id="frame-kpis"></div>
          <div class="canvas-wrap" style="padding:6px;">
            <canvas id="timeline-canvas" width="540" height="195"></canvas>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span id="attacker-table-title">Attacking Skaters (Sorted by O<sub>i</sub> = F<sub>i</sub> · q<sub>i</sub>)</span>
          </div>
          <div class="table-scroll" style="max-height:280px;">
            <table>
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Role</th>
                  <th class="num">q<sub>i</sub></th>
                  <th class="num">F<sub>i</sub></th>
                  <th class="num">O<sub>i</sub></th>
                  <th class="num">Share</th>
                  <th class="num">Pass Clr</th>
                  <th class="num">Shot Clr</th>
                </tr>
              </thead>
              <tbody id="attacker-tbody"></tbody>
            </table>
          </div>

          <details class="cf-box" id="cf-details">
            <summary>Counterfactual Diagnostics <span class="badge warn">Model Counterfactual Diagnostic — Non-Causal</span></summary>
            <p style="font-size:12px;color:var(--muted);margin:6px 0 10px;">
              Single-player perturbation diagnostics hold all other agents fixed and are non-additive. Do not interpret as causal player credit or full-play defensive value.
            </p>
            <div id="cf-content"></div>
          </details>
        </div>
      </div>
    </div>
    </div>
  </section>

  <!-- TAB 2: TEAM & PLAYER LEADERBOARDS + 2x2 COLLIDER QUADRANTS -->
  <section id="tab-leaderboards" class="tab-panel">
    <div id="leaderboards-body">
    <div class="card">
      <div class="controls-bar">
        <div class="field">
          <label for="lb-stratum">Stratum</label>
          <select id="lb-stratum">
            <option value="5v5_goalies" selected>5v5_goalies (default)</option>
            <option value="power_play">power_play</option>
            <option value="short_handed">short_handed</option>
            <option value="empty_net">empty_net</option>
            <option value="overtime">overtime</option>
            <option value="other_even_strength">other_even_strength</option>
            <option value="all_situations">all_situations (unstratified)</option>
          </select>
        </div>
        <div class="field">
          <label for="lb-team-role">Team Role</label>
          <select id="lb-team-role">
            <option value="goals_for">goals_for</option>
            <option value="goals_against" selected>goals_against</option>
          </select>
        </div>
        <div class="field">
          <label for="lb-player-role">Player Role</label>
          <select id="lb-player-role">
            <option value="attacking_buildup">attacking_buildup</option>
            <option value="defending_buildup">defending_buildup</option>
          </select>
        </div>
        <div class="field">
          <label for="lb-support-preset">Support Filter Preset</label>
          <select id="lb-support-preset">
            <option value="high_support" selected>High-Support (Skaters &ge;25g &amp; &ge;300m 5v5)</option>
            <option value="standard">Standard (Meets Min Support &ge;5g)</option>
            <option value="all">All Rows (Include Low-Support)</option>
          </select>
        </div>
        <div class="field">
          <label for="lb-search">Filter Team / Player</label>
          <input type="text" id="lb-search" placeholder="e.g. WPG, Tkachuk">
        </div>
        <label style="display:flex;align-items:center;gap:6px;padding:6px 4px;cursor:pointer;">
          <input type="checkbox" id="lb-exclude-goalies" checked>
          <span>Exclude Goalies in Player Table</span>
        </label>
      </div>
      <div id="lb-warning" style="margin-top:8px;"></div>
    </div>

    <div id="lb-caution-box" class="caution-box"></div>

    <!-- 2x2 Collider Diagnostic Quadrant Card -->
    <div class="card" id="quadrant-card">
      <div class="quad-header">
        <div>
          <h2 style="margin:0;font-size:15.5px;font-weight:700;">Interactive 2&times;2 Collider Diagnostic Quadrant (5v5 All-Play Context &times; Goal-Buildup Tracking)</h2>
          <p id="quad-subtitle" style="margin:3px 0 0;color:var(--muted);font-size:12.5px;"></p>
        </div>
        <div class="controls-bar" style="align-items:flex-end;">
          <div class="field">
            <label for="quad-view">Quadrant View</label>
            <select id="quad-view">
              <option value="team_ga" selected>Team: goals_against (Defense Collider)</option>
              <option value="team_gf">Team: goals_for (Space vs Finishing)</option>
              <option value="player_att">Player: attacking_buildup (Skaters)</option>
              <option value="player_def">Player: defending_buildup (Skaters)</option>
            </select>
          </div>
          <div class="field">
            <label for="quad-x-metric">X-Axis Metric</label>
            <select id="quad-x-metric"></select>
          </div>
          <button class="btn" id="quad-clear-filter" style="display:none;">Clear Click Filter</button>
        </div>
      </div>
      <div id="quad-body">
        <div class="canvas-wrap" style="padding:8px;">
          <canvas id="quadrant-canvas" width="960" height="440"></canvas>
          <div id="quad-tooltip" class="tooltip"></div>
        </div>
        <div class="legend-bar" id="quad-legend"></div>
      </div>
      <p id="quad-unavailable" style="display:none;color:var(--muted);margin:6px 0 0;font-size:12.5px;">
        2&times;2 All-Play Collider Quadrant is active on <code>5v5_goalies</code> when 5v5 PBP/shifts context is loaded. Switch Stratum to <code>5v5_goalies</code> to inspect it.
      </p>
    </div>

    <div class="card">
      <div class="card-title" style="flex-wrap:wrap;">
        <span>Team Summary — Goal-Buildup Profile, Play-Context-Reweighted &amp; All-Play 5v5 Context</span>
        <div class="table-tools">
          <input type="text" id="lb-team-search" placeholder="Search teams..." aria-label="Search teams">
          <span id="team-count-badge" class="badge"></span>
        </div>
      </div>
      <div class="table-scroll">
        <table id="team-lb-table">
          <thead></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-title" style="flex-wrap:wrap;">
        <span>Player Summary — Team-Stint Stratified, OOF ML Share &amp; All-Play 5v5 Context</span>
        <div class="table-tools">
          <select id="lb-player-team" aria-label="Filter players by team"><option value="ALL">All Teams</option></select>
          <input type="text" id="lb-player-search" placeholder="Search players or teams..." aria-label="Search players or teams">
          <span id="lb-player-team-note" style="font-size:12px;color:var(--accent);font-weight:500;"></span>
          <span id="player-count-badge" class="badge"></span>
        </div>
      </div>
      <div class="table-scroll">
        <table id="player-lb-table">
          <thead></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
    </div>
  </section>

  <!-- TAB 3: METHODOLOGY, WEIGHTING & BENCHMARKS -->
  <section id="tab-methodology" class="tab-panel">
    <div id="methodology-body">
    <div class="card">
      <div class="card-title"><span>Stratum Coverage &amp; Readiness Accounting</span></div>
      <div class="table-scroll" style="max-height:320px;">
        <table id="coverage-table">
          <thead></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="card" id="weighting-card">
      <div class="card-title">
        <span>Play-Context Weighting Feasibility &amp; Ground-Truth Bias-Reduction Validation</span>
        <div class="controls-bar" style="gap:8px;">
          <span id="weighting-verdict-badge" class="badge warn"></span>
          <select id="weighting-role-select">
            <option value="goals_against" selected>goals_against</option>
            <option value="goals_for">goals_for</option>
          </select>
        </div>
      </div>
      <div id="weighting-pills" class="meta-pills" style="margin-bottom:10px;"></div>
      <div class="table-scroll" style="max-height:360px;">
        <table id="weighting-table">
          <thead></thead>
          <tbody></tbody>
        </table>
      </div>
      <div id="weighting-caveat-box" class="caution-box" style="margin-top:10px;margin-bottom:0;"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Step 7b Held-Out Chronological Model Comparison &amp; Full-Season 5-Fold OOF</span>
        <div class="field" style="flex-direction:row;align-items:center;gap:8px;">
          <label for="eval-horizon-select">Horizon</label>
          <select id="eval-horizon-select"></select>
        </div>
      </div>
      <p id="eval-note" style="color:var(--muted);font-size:12.5px;margin-top:0;"></p>
      <div id="oof-summary-pills" class="meta-pills" style="margin-bottom:8px;"></div>
      <div id="eval-splits-pills" class="meta-pills" style="margin-bottom:10px;"></div>
      <div class="table-scroll" style="max-height:360px;">
        <table id="eval-table">
          <thead></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Methodology, Assumptions &amp; Limitations Checklist</span></div>
      <ul class="checklist">
        <li><strong>Goal-Conditioned Population (<code>observed_goal_buildups_only</code>):</strong> All tracking clips originate from scored goals. Frame metrics, team leaderboards, and player summaries condition on observed goal buildups and must NOT be interpreted as all-play per-60 rates or full-season defensive prevention.</li>
        <li><strong>Broadcast / Clock Uncertainty (&plusmn;1 s):</strong> NHL play-by-play event clocks have 1-second integer resolution and sprite release synchronization carries uncertainty. Release anchors are audited for post-release leakage and clock ambiguity.</li>
        <li><strong>Strictly Causal Pre-Release Scoring:</strong> Only frames with <code>seconds_to_shot &le; 0.0</code> enter trailing velocity estimation and spatial/opportunity scoring; zero post-release or post-goal coordinates are used.</li>
        <li><strong>Statsyuk xG Compatibility (<code>statsyuk-24aad466db6c-compat-v1</code>):</strong> Hypothetical surface <code>q(z)</code> uses <code>neutral_marginalized</code> shot-type weights and <code>common_forward</code> position encoding. Because Statsyuk conditions implicitly on the defending goalie in the net, TTI spatial control excludes goalies (<code>goalie_policy=exclude</code>) to avoid double-counting goaltending.</li>
        <li><strong>Non-Causal Model Counterfactuals:</strong> Attacker freeze, defender reposition, and defender removal diagnostics re-evaluate the instantaneous scoring model holding other agents' trajectories fixed. Deltas are non-additive diagnostics, not causal counterfactual outcomes.</li>
      </ul>
    </div>
    </div>
  </section>

  <!-- TAB 6: TECHNICAL & STATISTICAL REFERENCE (FORMAL METRIC GUIDE) -->
  <section id="tab-stats-guide" class="tab-panel">
    <div class="card">
      <div class="card-title"><span>Technical &amp; Statistical Reference — Formal Equations, Estimands &amp; Identifiability Boundaries</span></div>
      <p style="color:var(--muted);margin:0;font-size:13px;">
        Complete mathematical specification of every spatial, opportunity, attribution, all-play context, uncertainty, collider-reweighting estimator, and advanced leaderboard column reported in Goal Explorer v4.
      </p>
    </div>

    <div class="doc-grid">
      <div class="doc-card">
        <h3>1. Shot-Quality Family (Statsyuk xG &amp; Surface <i>q</i>)</h3>
        <ul>
          <li><strong>Observed Shot Quality (<code>xG<sub>obs</sub></code>):</strong> Event-level Statsyuk 583-tree XGBoost probability <code>p&#770;(X<sub>shot</sub>) = &sigma;(base_margin + &sum;<sub>m=1</sub><sup>583</sup> f<sub>m</sub>(X<sub>shot</sub>))</code> evaluated from observed NHL play-by-play shot coordinates, shot type, rush/rebound flags, manpower, and shooter position (2024–25 <code>5v5_goalies</code> calibration: <code>&sum;G / &sum;xG = 0.939</code> over 93,805 shots).</li>
          <li><strong>Hypothetical Player-Position Quality <code>q<sub>i</sub>(t)</code>:</strong> Counterfactual shot quality if attacker <code>i</code> shoots immediately from tracking coordinates <code>(x<sub>i</sub>(t), y<sub>i</sub>(t))</code> using the neutral-marginalized shot-type distribution and player <code>i</code>&rsquo;s position code.</li>
          <li><strong>Spatial Surface <code>q(z)</code> (Prediction-Level Marginalization):</strong> Evaluated on the 5-ft offensive-zone grid <code>z &isin; R<sub>OZ</sub></code> with <code>common_forward</code> position encoding and empirical shot-type weights <code>w<sub>s</sub></code>:
            <div class="eq-block">q(z) = &sum;<sub>s</sub> w<sub>s</sub> &middot; p&#770;(z, s), &nbsp; s &isin; {wrist, snap, slap, backhand, tip, &hellip;}</div>
            Marginalizing predicted probabilities (rather than averaging feature inputs) preserves non-linear tree interactions across shot types.
          </li>
        </ul>
      </div>

      <div class="doc-card">
        <h3>2. Motion &amp; Spatial Control Family (TTI)</h3>
        <ul>
          <li><strong>Strictly Causal Velocity:</strong> At pre-release frame <code>t &le; 0</code>, velocity <code>v<sub>i</sub>(t) = (v<sub>x</sub>, v<sub>y</sub>)</code> is estimated using trailing weighted linear regression over frames <code>&tau; &le; t</code> (0.3 s window with gap reset when <code>&Delta;t &gt; 0.25 s</code>; zero future frames used).</li>
          <li><strong>Geometric Voronoi vs. Spearman-Style TTI Control:</strong> Rather than hard nearest-point Voronoi regions, each skater <code>i</code> has arrival time <code>T<sub>i</sub>(z, t) = &tau;<sub>react</sub> + &parallel;z &minus; (p<sub>i</sub> + v<sub>i</sub>&tau;<sub>react</sub>)&parallel; / v<sub>max</sub></code> (<code>&tau;<sub>react</sub> = 0.35 s</code>, <code>v<sub>max</sub> = 28 ft/s</code>, <code>v<sub>puck</sub> = 65 ft/s</code>, <code>&sigma; = 0.45 s</code>, <code>&lambda; = 4.3 s<sup>&minus;1</sup></code>). Integrating arrival hazard over horizon <code>T</code> yields soft probabilistic control:
            <div class="eq-block">C<sub>i</sub>(z, t) = &int;<sub>0</sub><sup>T</sup> &lambda;<sub>i</sub>(z, t, &tau;) S(z, t, &tau;) d&tau;, &nbsp; C<sub>A</sub>(z, t) = &sum;<sub>i &isin; A</sub> C<sub>i</sub>(z, t)</div>
            where <code>S(z, t, &tau;)</code> is survival against all skaters and any uncaptured arrival mass is assigned to contested residual convergence (<code>goalie_policy="exclude"</code> avoids double-counting the goalie already embedded in Statsyuk xG).
          </li>
        </ul>
      </div>

      <div class="doc-card">
        <h3>3. Weighted Value &amp; Spatial Baseline Family (C<sub>A</sub>&middot;q, B<sub>A</sub>, q&#772;<sub>A</sub>, S<sub>A</sub>, B<sub>i</sub>)</h3>
        <ul>
          <li><strong>Cell-Level Weighted Value <code>V<sub>A</sub>(z, t) = C<sub>A</sub>(z, t) &middot; q(z)</code> (Default Goal-Analysis Surface):</strong> Multiplies dynamic attacking ice control <code>C<sub>A</sub>(z, t)</code> by static hypothetical shot quality <code>q(z)</code> at every 5-ft offensive-zone cell. Unweighted <code>C<sub>A</sub>(z, t)</code> naturally concentrates along the perimeter/blue line because defenses pack 4–5 skaters into the slot; multiplying by <code>q(z)</code> down-weights harmless perimeter control (<code>0.95 &times; 0.015 &approx; 0.014</code>) and spotlights dangerous interior ice the offense has pried open (<code>0.45 &times; 0.25 &approx; 0.113</code>).</li>
          <li><strong>Fixed-Region Valuable-Space Amount <code>B<sub>A</sub>(t)</code>:</strong> Spatial average of Weighted Value across a fixed domain <code>R</code> (<code>shootable_oz</code> = 219 cells, 25 ft<sup>2</sup> each, or <code>slot</code>):
            <div class="eq-block">B<sub>A</sub>(t) = (1 / |R|) &sum;<sub>z &isin; R</sub> C<sub>A</sub>(z, t) &middot; q(z) = &sum;<sub>i &isin; A</sub> B<sub>i</sub>(t)</div>
          </li>
          <li><strong>Controlled-Area Average Quality <code>avg_q_controlled</code> (<code>q&#772;<sub>A</sub></code>):</strong> Quality per unit of controlled ice:
            <div class="eq-block">q&#772;<sub>A</sub>(t) = B<sub>A</sub>(t) / C&#772;<sub>A</sub>(t), &nbsp; C&#772;<sub>A</sub>(t) = (1 / |R|) &sum;<sub>z &isin; R</sub> C<sub>A</sub>(z, t)</div>
          </li>
          <li><strong>Danger Share <code>S<sub>A</sub>(t)</code> &amp; Additive Shares <code>B<sub>i</sub>(t)</code>:</strong> <code>S<sub>A</sub>(t) = B<sub>A</sub>(t) / q&#772;<sub>R</sub></code> measures the fraction of total available zone danger controlled by attacking skaters (or relative to <code>C<sub>A</sub> + C<sub>D</sub></code>). Because <code>C<sub>A</sub> = &sum;<sub>i &isin; A</sub> C<sub>i</sub></code>, player spatial shares decompose additively: <code>&sum;<sub>i &isin; A</sub> B<sub>i</sub>(t) = B<sub>A</sub>(t)</code> (and for defending skaters, <code>B<sub>i</sub></code> measures defending-skater control of valuable OZ space).</li>
        </ul>
      </div>

      <div class="doc-card">
        <h3>4. Opportunity Family (Heuristic vs. 5-Fold OOF ML)</h3>
        <ul>
          <li><strong>Heuristic Access <code>F<sub>i</sub><sup>heur</sup>(t)</code>:</strong> Deterministic geometric softmax over carrier/receiver roles, pass-lane defender clearance, and shot-lane clearance normalized against outside option <code>a<sub>0</sub>(t)</code>.</li>
          <li><strong>5-Fold Game-Grouped OOF <code>factorized_tree</code> (<code>F<sub>i</sub><sup>ML</sup></code>):</strong> Trained strictly out-of-fold by game at horizon <code>H = 2.0 s</code> (37 causal candidate features + 16 frame features over 5,842 clean goals / 93,293 anchors; OOF Cond LL = 1.189, Top-1 = 49.3%, MRR = 0.691, Joint LL = 0.809, Shot Occ ECE = 0.0085, <code>F<sub>i</sub></code> ECE = 0.0035):
            <div class="eq-block">F<sub>i</sub><sup>ML</sup>(t) = P(attack_shot in H | state<sub>t</sub>) &middot; P(shooter = i | attack_shot, state<sub>t</sub>)</div>
          </li>
          <li><strong>Realizable Opportunity <code>O<sub>A</sub></code> &amp; Finisher Share:</strong>
            <div class="eq-block">O<sub>A</sub>(t) = &sum;<sub>i &isin; A</sub> F<sub>i</sub>(t) &middot; q<sub>i</sub>(t) = &sum;<sub>i &isin; A</sub> O<sub>i</sub>(t), &nbsp; Share<sub>i</sub> = O<sub>i</sub>(t) / O<sub>A</sub>(t)</div>
            Separates players who take/threaten the high-leverage shot (<code>O<sub>i,share</sub><sup>ML</sup></code>) from teammates who open space off-puck (<code>B<sub>i</sub></code>).
          </li>
        </ul>
      </div>

      <div class="doc-card">
        <h3>5. Attribution &amp; Non-Causal Counterfactuals</h3>
        <ul>
          <li><strong>Buildup Time-Integration:</strong> For a pre-release clip on <code>[t<sub>0</sub>, 0]</code> (up to 5.0 s at 0.5 s cadence, zero-padded on the shared goal grid across line changes), goal-level summary metrics use trapezoidal time-integration divided by observed buildup duration <code>&Delta;t<sub>obs</sub></code> (duration-normalized buildup mean).</li>
          <li><strong>Frozen Attacker Movement &amp; Spillover Identity:</strong> Freezing attacker <code>i</code> at anchor <code>t<sub>anchor</sub></code> (<code>-2.0 s</code>) while re-scoring the frame/clip satisfies the exact algebraic decomposition:
            <div class="eq-block">&Delta;O<sub>A</sub> = (O<sub>A</sub><sup>actual</sup> &minus; O<sub>A</sub><sup>frozen, i</sup>) = &Delta;O<sub>i</sub><sup>self</sup> + &Delta;O<sub>&minus;i</sub><sup>spillover</sup></div>
          </li>
          <li><strong>Defender Removal vs. Constant-Manpower Repositioning:</strong> Removing defender <code>d</code> violates manpower conservation (~2&times; exaggeration); constant-manpower repositioning moves <code>d</code> to a baseline anchor. Both hold all other players' trajectories fixed and are explicitly <em>non-causal, non-additive diagnostics</em>.</li>
        </ul>
      </div>

      <div class="doc-card">
        <h3>6. Honest Denominators, All-Play Context &amp; Uncertainty</h3>
        <ul>
          <li><strong>1-Goal = 1-Observation Rule:</strong> Every team/player summary reports exact denominators (<code>all_goals_count</code>, <code>metric_usable_count</code>, <code>excluded_goals_count</code>, <code>coverage_fraction</code>) with zero silent imputation of missing tracking clips.</li>
          <li><strong>All-Play 5v5 Shift-Sweep Context:</strong> Exact 5v5 TOI (<code>toi_5v5_min</code>) is swept across all 1,312 regular-season games in 2024–25 (453,078 5v5 stints, 99.99% shot-shift match rate) and 509 games so far in 2026–27 (170,420 stints, 99.97% match rate). For defense, <code>GSAx = xGA &minus; GA</code>; for offense, <code>Finishing = GF &minus; xGF</code>.</li>
          <li><strong>Game-Cluster &amp; Calibrated Bootstrap:</strong> Confidence intervals resample whole games <code>g</code> with replacement (500 reps) via ratio-of-sums <code>(&sum; S<sub>g</sub>) / (&sum; n<sub>g</sub>)</code> to respect within-game correlation. Calibrated post-stratification bootstrap re-estimates cell means and renormalizes target stratum proportions inside every replicate, inflating raw CI widths by ~<code>1.18&times;</code> (median) on <code>B<sub>A</sub></code> to reflect stratum-weight variance.</li>
        </ul>
      </div>

      <div class="doc-card" style="grid-column: 1 / -1;">
        <h3>7. Collider Bias &amp; Reweighting Identifiability Boundary</h3>
        <ul>
          <li><strong>Why Goal-Conditioned Tracking Has Collider Bias:</strong> Conditioning on scored goals (<code>G = 1</code>) selects on a collider downstream of both tracking geometry <code>M<sub>tracking</sub></code> and shot/goalie luck <code>X<sub>shot</sub></code>. Low team <code>B<sub>A</sub></code> on goals against can occur either from tight defense OR from conceding perimeter goals that beat poor goaltending.</li>
          <li><strong>Hajek IPW &amp; Post-Stratification Estimators:</strong> Using all 93,805 finite-xG 5v5 PBP shots (2024–25) as reference population:
            <div class="eq-block">w<sub>g</sub><sup>IPW</sup>(c) = 1 / clip(xG<sub>obs,g</sub>, c, 1), &nbsp; &mu;&#770;<sub>IPW</sub> = (&sum;<sub>g</sub> w<sub>g</sub> Y<sub>g</sub>) / (&sum;<sub>g</sub> w<sub>g</sub>), &nbsp; ESS = (&sum;<sub>g</sub> w<sub>g</sub>)<sup>2</sup> / (&sum;<sub>g</sub> w<sub>g</sub><sup>2</sup>)</div>
            <code>PS_team_own</code> stratifies each team's goal weights to match its own 5-bin all-play shot-distance/rush distribution (median ESS &approx; 81.8, -82.6% distance MAE); <code>PS_league_std</code> standardizes to league shot-distance mix; players use <code>ipw_stratum5</code> or <code>ipw_c03</code>. Exposure coupling forms <code>(Shots/Game) &times; B<sub>A</sub><sup>weighted</sup></code> (<code>&rho; = +0.813</code> vs. all-play 5v5 <code>xGA/g</code>).
          </li>
          <li><strong>Exact Conditional-Independence Identifiability Boundary:</strong> Reweighting recovers the true all-play mean <code>E[M]</code> if and only if tracking geometry is conditionally independent of goal conversion given observable PBP shot features:
            <div class="eq-block">Identifiable iff: M<sub>tracking</sub> &perp; G | X<sub>shot</sub> &nbsp;&rArr;&nbsp; Bias(X<sub>shot</sub>) = Cov(M, P(G = 1 | X<sub>shot</sub>, M) | X<sub>shot</sub>, G = 1) / E[&hellip;]</div>
            Observable PBP reweighting removes ~72–83% of shot-distance bias and ~76–85% of <code>xG<sub>obs</sub></code> bias, but cannot observe unrecorded tracking-only confounders (e.g., blown coverage on a shot the goalie saved or the shooter missed).
          </li>
        </ul>
      </div>

      <div class="doc-card" style="grid-column: 1 / -1;">
        <h3>8. Executive 0–100 Relative Strength Composite Weights (5v5)</h3>
        <ul>
          <li><strong>Team Pillars (32 NHL teams, <code>5v5_goalies</code>, all z-scores standardized across all 32 teams with population SD and mapped to <code>0–100</code> empirical percentiles where higher = always better):</strong>
            <div class="eq-block">Offense<sub>z</sub> = 0.50 &middot; z(xGF/60) + 0.50 &middot; z(exp_coupled<sub>for</sub>) &nbsp;|&nbsp; Defense<sub>z</sub> = 0.50 &middot; [&minus;z(xGA/60)] + 0.50 &middot; [&minus;z(exp_coupled<sub>against</sub>)]</div>
            <div class="eq-block">Goaltending<sub>z</sub> = z(GSAx) &nbsp;|&nbsp; Finishing<sub>z</sub> = z(GF &minus; xGF) &nbsp;|&nbsp; Overall<sub>Skater, z</sub> = 0.50 &middot; Offense<sub>z</sub> + 0.50 &middot; Defense<sub>z</sub></div>
            <div class="eq-block">Overall<sub>Total, z</sub> = 0.40 &middot; Offense<sub>z</sub> + 0.40 &middot; Defense<sub>z</sub> + 0.15 &middot; Goaltending<sub>z</sub> + 0.05 &middot; Finishing<sub>z</sub></div>
          </li>
          <li><strong>Skater Pillars (scored separately within Forwards <code>F</code> and Defensemen <code>D</code>; season-scaled qualification &amp; Empirical-Bayes shrinkage):</strong>
            <div class="eq-block">Finishing<sub>z</sub> = 0.50 &middot; z(ixG/60) + 0.30 &middot; z(O<sub>i</sub><sup>ML,EB</sup>) + 0.20 &middot; z(O<sub>i,share</sub><sup>ML,EB</sup>) &nbsp;|&nbsp; PlayDriving<sub>z</sub> = 0.40 &middot; z(On-Ice xGF/60) + 0.35 &middot; z(On-Ice O<sub>A</sub><sup>ML,EB</sup>) + 0.25 &middot; z(B<sub>i</sub><sup>att,EB</sup>)</div>
            <div class="eq-block">Defense<sub>z</sub> = 0.50 &middot; [&minus;z(On-Ice xGA/60)] + 0.25 &middot; [&minus;z(On-Ice B<sub>A</sub><sup>IPW(c=0.03),EB</sup>)] + 0.25 &middot; z(B<sub>i</sub><sup>def,EB</sup>)</div>
            <div class="eq-block">Forward Overall<sub>z</sub> = 0.35 &middot; Finishing<sub>z</sub> + 0.40 &middot; PlayDriving<sub>z</sub> + 0.25 &middot; Defense<sub>z</sub> &nbsp;|&nbsp; Defenseman Overall<sub>z</sub> = 0.10 &middot; Finishing<sub>z</sub> + 0.35 &middot; PlayDriving<sub>z</sub> + 0.55 &middot; Defense<sub>z</sub></div>
            Goal-conditioned tracking inputs are shrunk toward the position-group qualified peer mean via <code>(n &middot; x + 15 &middot; &mu;<sub>prior</sub>) / (n + 15)</code> (<code>n<sub>GF</sub></code> for attacking, <code>n<sub>GA</sub></code> for defending; unconditional 5v5 <code>ixG/60</code>, <code>xGF/60</code>, and <code>xGA/60</code> are unshrunk). Every component and pillar z-score is winsorized to <code>[&minus;3.0, +3.0]</code> before combining. Full-season gates: <strong>High</strong> <code>&ge;500m</code>, <code>&ge;40g</code> total, <code>&ge;12</code> GF &amp; <code>&ge;12</code> GA; <strong>Qualified (Medium)</strong> <code>&ge;300m</code>, <code>&ge;25g</code> total, <code>&ge;8</code> GF &amp; <code>&ge;8</code> GA; <strong>All</strong> <code>&ge;100m</code>, scaled proportionally in partial seasons by <code>season_fraction = clip(max_team_TOI / 4000, 0.25, 1.0)</code> and mapped onto qualified peers via <code>searchsorted</code>.
          </li>
        </ul>
      </div>

      <div class="doc-card" style="grid-column: 1 / -1;">
        <h3>9. Advanced Leaderboard &amp; Diagnostics Column Reference (Tabs 3 &amp; 4)</h3>
        <p style="margin:0 0 8px;color:var(--muted);font-size:12.5px;">
          Exact formula/estimator, population &amp; denominator, support gate, and sign direction for every advanced leaderboard and diagnostic metric in Tabs 3 &amp; 4.
        </p>
        <div class="table-scroll" style="max-height:560px;">
          <table>
            <thead>
              <tr>
                <th>Column / Estimator</th>
                <th>Formula / Estimator</th>
                <th>Population &amp; Denominator</th>
                <th>Support Gate</th>
                <th>Sign Direction</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>B_attack_shootable_oz</code></td>
                <td style="white-space:normal;min-width:210px;"><code>(1/|R<sub>OZ</sub>|) &sum;<sub>z&isin;R<sub>OZ</sub></sub> C<sub>A</sub>(z,t)&middot;q(z)</code>; buildup mean over <code>[t<sub>0</sub>, 0]</code> normalized by <code>&Delta;t<sub>obs</sub></code>.</td>
                <td style="white-space:normal;min-width:175px;">Goal-conditioned tracking clips; denominator = 219 shootable OZ 5-ft cells &times; usable goals.</td>
                <td style="white-space:normal;min-width:130px;">Team: <code>&ge;5</code> usable goals per role &times; stratum.</td>
                <td style="white-space:normal;min-width:140px;"><code>goals_for</code>: Higher = more OZ threat. <code>goals_against</code>: <strong>Lower = tighter</strong>.</td>
              </tr>
              <tr>
                <td><code>avg_q_controlled</code></td>
                <td style="white-space:normal;"><code>B<sub>A</sub>(t) / C&#772;<sub>A</sub>(t)</code>, where <code>C&#772;<sub>A</sub>(t) = (1/|R<sub>OZ</sub>|) &sum; C<sub>A</sub>(z,t)</code> (NaN if <code>C&#772;<sub>A</sub> = 0</code>).</td>
                <td style="white-space:normal;">Goal-conditioned tracking clips; denominator = controlled OZ ice mass <code>&sum; C<sub>A</sub>(z,t)</code>.</td>
                <td style="white-space:normal;">Team: <code>&ge;5</code> usable goals.</td>
                <td style="white-space:normal;">Higher = higher average shot danger per unit of controlled ice (compact rush/slot).</td>
              </tr>
              <tr>
                <td><code>B_attack_slot</code></td>
                <td style="white-space:normal;"><code>(1/|R<sub>slot</sub>|) &sum;<sub>z&isin;R<sub>slot</sub></sub> C<sub>A</sub>(z,t)&middot;q(z)</code> over Statsyuk <code>in_slot</code> cells.</td>
                <td style="white-space:normal;">Goal-conditioned tracking clips; denominator = slot cells &times; usable goals.</td>
                <td style="white-space:normal;">Team: <code>&ge;5</code> usable goals.</td>
                <td style="white-space:normal;"><code>goals_for</code>: Higher = more inner-slot control. <code>goals_against</code>: <strong>Lower = better</strong>.</td>
              </tr>
              <tr>
                <td><code>C_attack_shootable_oz</code></td>
                <td style="white-space:normal;"><code>(1/|R<sub>OZ</sub>|) &sum;<sub>z&isin;R<sub>OZ</sub></sub> C<sub>A</sub>(z,t)</code> (unweighted attacking TTI ice control).</td>
                <td style="white-space:normal;">Goal-conditioned tracking clips; denominator = 219 OZ cells &times; usable goals.</td>
                <td style="white-space:normal;">Team: <code>&ge;5</code> usable goals.</td>
                <td style="white-space:normal;">Higher = larger share of OZ ice reachable first (naturally perimeter-heavy).</td>
              </tr>
              <tr>
                <td><code>O_attack_ml</code></td>
                <td style="white-space:normal;"><code>&sum;<sub>i&isin;A</sub> F<sub>i</sub><sup>ML</sup>(t)&middot;q<sub>i</sub>(t)</code> from 5-fold game-grouped OOF <code>factorized_tree</code> (<code>H=2.0 s</code>).</td>
                <td style="white-space:normal;">Goal-conditioned buildup clips (usable OOF frames); averaged per usable goal.</td>
                <td style="white-space:normal;">Team: <code>&ge;5</code> usable goals.</td>
                <td style="white-space:normal;"><code>goals_for</code>: Higher = higher reachable 2s shot quality. <code>goals_against</code>: Lower = less allowed.</td>
              </tr>
              <tr>
                <td><code>F_attack_total_ml</code></td>
                <td style="white-space:normal;"><code>&sum;<sub>i&isin;A</sub> F<sub>i</sub><sup>ML</sup>(t) = P(attack_shot in 2s | frame)</code> (Stage 1 OOF probability).</td>
                <td style="white-space:normal;">Goal-conditioned buildup clips; bounded in <code>[0, 1]</code>, averaged across usable goals.</td>
                <td style="white-space:normal;">Team: <code>&ge;5</code> usable goals.</td>
                <td style="white-space:normal;">Higher = higher probability that an attacking shot occurs within 2.0 s.</td>
              </tr>
              <tr>
                <td><code>O_i_ml</code></td>
                <td style="white-space:normal;"><code>F<sub>i</sub><sup>ML</sup>(t)&middot;q<sub>i</sub>(t)</code>, duration-normalized over skater <code>i</code>&rsquo;s pre-release buildup frames.</td>
                <td style="white-space:normal;">Skater-team-role buildup stints on <code>attacking_buildup</code>; denominator = skater usable goals.</td>
                <td style="white-space:normal;">Standard: <code>&ge;3</code> goals; High-Support 5v5: <code>&ge;25</code> goals &amp; <code>&ge;300m</code> TOI.</td>
                <td style="white-space:normal;">Higher = greater individual expected scoring chance in next 2.0 s.</td>
              </tr>
              <tr>
                <td><code>O_i_ml_share</code></td>
                <td style="white-space:normal;"><code>O<sub>i</sub><sup>ML</sup> / O<sub>A</sub><sup>ML</sup></code> (skater&rsquo;s share of on-ice attacking ML opportunity).</td>
                <td style="white-space:normal;"><code>attacking_buildup</code> stints with <code>O<sub>A</sub><sup>ML</sup> &gt; 0</code>; denominator = on-ice team ML opportunity.</td>
                <td style="white-space:normal;">Standard: <code>&ge;3</code> goals; High-Support 5v5: <code>&ge;25g</code> &amp; <code>&ge;300m</code>.</td>
                <td style="white-space:normal;">Higher = focal trigger/finisher on ice; lower = off-puck spacer or D-man role.</td>
              </tr>
              <tr>
                <td><code>on_ice_O_attack_ml</code></td>
                <td style="white-space:normal;">Team <code>O<sub>A</sub><sup>ML</sup> = &sum;<sub>k&isin;A</sub> O<sub>k</sub><sup>ML</sup></code> while skater <code>i</code> is on ice for attacking goals.</td>
                <td style="white-space:normal;">Skater-team-role <code>attacking_buildup</code>; averaged over goals with skater <code>i</code> on ice.</td>
                <td style="white-space:normal;">Standard: <code>&ge;3</code> goals; High-Support 5v5: <code>&ge;25g</code> &amp; <code>&ge;300m</code>.</td>
                <td style="white-space:normal;">Higher = line/pairing generates higher total 2s shot quality when skater is on ice.</td>
              </tr>
              <tr>
                <td><code>B_i</code> (att vs. def)</td>
                <td style="white-space:normal;"><code>(1/|R<sub>OZ</sub>|) &sum;<sub>z&isin;R<sub>OZ</sub></sub> C<sub>i</sub>(z,t)&middot;q(z)</code>; sums exactly to <code>B<sub>A</sub></code> over skaters on ice.</td>
                <td style="white-space:normal;">Skater-team-role buildup goals (<code>attacking_buildup</code> or <code>defending_buildup</code>).</td>
                <td style="white-space:normal;">Standard: <code>&ge;3</code> goals; High-Support 5v5: <code>&ge;25g</code> &amp; <code>&ge;300m</code>.</td>
                <td style="white-space:normal;"><strong>Att:</strong> Higher = more OZ danger created. <strong>Def (SIGN FLIP):</strong> <strong>Higher = more OZ danger controlled/denied</strong>.</td>
              </tr>
              <tr>
                <td><code>PS_team_own</code></td>
                <td style="white-space:normal;">Post-stratified H&aacute;jek mean matching each team&rsquo;s 5-bin all-play shot-distance/rush mix <code>&pi;<sub>t,c</sub></code>.</td>
                <td style="white-space:normal;"><code>5v5_goalies</code> ready goals with finite <code>xG<sub>obs</sub></code> reweighted to team&rsquo;s 5v5 PBP shot strata.</td>
                <td style="white-space:normal;">Team: <code>&ge;5</code> usable goals (all 160 team-stratum cells populated).</td>
                <td style="white-space:normal;">Same direction as underlying <code>B<sub>A</sub></code> (<code>goals_against</code>: <strong>Lower = better</strong>).</td>
              </tr>
              <tr>
                <td><code>IPW_c03</code></td>
                <td style="white-space:normal;">Trimmed H&aacute;jek IPW mean: <code>(&sum; w<sub>g</sub> Y<sub>g</sub>)/(&sum; w<sub>g</sub>)</code> with <code>w<sub>g</sub> = 1/clip(xG<sub>obs,g</sub>, 0.03, 1)</code>.</td>
                <td style="white-space:normal;"><code>5v5_goalies</code> usable goals (or skater on-ice goals) with finite <code>xG<sub>obs</sub></code>.</td>
                <td style="white-space:normal;">Teams: 100% <code>ESS &ge; 30</code>; Skaters: <code>ESS &ge; 15</code> &amp; <code>n &ge; 10</code>.</td>
                <td style="white-space:normal;">Same direction as underlying metric (<code>goals_against</code> / <code>on_ice_B_attack</code> def: <strong>Lower = better</strong>).</td>
              </tr>
              <tr>
                <td><code>PS_league_std</code></td>
                <td style="white-space:normal;">Direct post-stratification standardizing every team to league-average 5-bin shot mix <code>&pi;<sub>league,c</sub></code>.</td>
                <td style="white-space:normal;"><code>5v5_goalies</code> ready goals with finite <code>xG<sub>obs</sub></code>; common league reference weights.</td>
                <td style="white-space:normal;">Team: <code>&ge;5</code> usable goals per role.</td>
                <td style="white-space:normal;">Cross-team standardized comparison (<code>goals_against</code>: <strong>Lower = better</strong>).</td>
              </tr>
              <tr>
                <td><code>ipw_stratum5</code></td>
                <td style="white-space:normal;">Global 5-stratum IPW: <code>w<sub>g</sub> = &pi;<sub>league,c(g)</sub> / p<sub>goals,c(g)</sub> &prop; 1/P(G=1|C=c)</code>.</td>
                <td style="white-space:normal;">Skater-team-role <code>5v5_goalies</code> on-ice goals (<code>on_ice_B_attack</code>, <code>on_ice_O_attack</code>).</td>
                <td style="white-space:normal;"><code>meets_ess_support</code>: <code>n_goals &ge; 10</code> &amp; both <code>ESS &ge; 15</code>.</td>
                <td style="white-space:normal;">Attacking: Higher = better. Defending on-ice <code>B<sub>A</sub></code>: <strong>Lower = tighter</strong>.</td>
              </tr>
              <tr>
                <td><code>ESS</code></td>
                <td style="white-space:normal;">Kish Effective Sample Size: <code>(&sum; w<sub>g</sub>)<sup>2</sup> / (&sum; w<sub>g</sub><sup>2</sup>)</code>.</td>
                <td style="white-space:normal;">Weighted goal sample under <code>PS_team_own</code>, <code>IPW_c03</code>, or <code>ipw_stratum5</code>.</td>
                <td style="white-space:normal;">Teams: target <code>ESS &ge; 30</code>; Skaters: gated at <code>ESS &ge; 15</code>.</td>
                <td style="white-space:normal;"><strong>Higher = better</strong> (less weight concentration / lower variance inflation).</td>
              </tr>
              <tr>
                <td><code>exposure_coupled_B_oz</code></td>
                <td style="white-space:normal;"><code>(All-Play 5v5 Shots / Game) &times; B<sub>A</sub><sup>weighted</sup>(OZ)</code> (<code>ps_own</code>, <code>ipw_c03</code>, or <code>raw</code>).</td>
                <td style="white-space:normal;"><code>5v5_goalies</code> teams combining full-season PBP shot pace with reweighted OZ space.</td>
                <td style="white-space:normal;">Team: <code>5v5_goalies</code> support &amp; finite <code>xG<sub>obs</sub></code>.</td>
                <td style="white-space:normal;"><code>goals_for</code>: Higher = stronger. <code>goals_against</code>: <strong>Lower = better</strong> (<code>&rho;=+0.813</code> vs <code>xGA/g</code>).</td>
              </tr>
              <tr>
                <td><code>toi_5v5_min</code></td>
                <td style="white-space:normal;">Total regular-season 5v5 shift-sweep minutes with both goalies in net (<code>seconds / 60</code>).</td>
                <td style="white-space:normal;">All-play 5v5 shift stints across every regular-season game (unconditional).</td>
                <td style="white-space:normal;">Strength table: <code>&ge;100m</code>; Qualified / High-Support: <code>&ge;300m</code>; High Conf: <code>&ge;500m</code>.</td>
                <td style="white-space:normal;">Volume / sample-size denominator (higher = more reliable rate estimates).</td>
              </tr>
              <tr>
                <td><code>GA/60</code></td>
                <td style="white-space:normal;"><code>(Goals Against<sub>5v5</sub> &times; 3600) / TOI<sub>5v5,sec</sub></code> (analogous for <code>GF/60</code>).</td>
                <td style="white-space:normal;">All-play 5v5 PBP goals &amp; shift-sweep TOI (unconditional across all games).</td>
                <td style="white-space:normal;">All-play 5v5; skater high-support <code>&ge;300m</code> TOI.</td>
                <td style="white-space:normal;"><code>GA/60</code>: <strong>Lower = better</strong>. <code>GF/60</code>: <strong>Higher = better</strong>.</td>
              </tr>
              <tr>
                <td><code>xGA/60</code></td>
                <td style="white-space:normal;"><code>(&sum; xG<sub>obs,5v5</sub> &times; 3600) / TOI<sub>5v5,sec</sub></code> over Statsyuk source shots (analogous for <code>xGF/60</code>).</td>
                <td style="white-space:normal;">All-play 5v5 finite-xG source shots (SOG + blocked + goals) &amp; shift-sweep TOI.</td>
                <td style="white-space:normal;">All-play 5v5; skater high-support <code>&ge;300m</code> TOI.</td>
                <td style="white-space:normal;"><code>xGA/60</code>: <strong>Lower = better</strong>. <code>xGF/60</code>: <strong>Higher = better</strong>.</td>
              </tr>
              <tr>
                <td><code>GSAx</code></td>
                <td style="white-space:normal;"><code>xGA<sub>PBP,5v5</sub> &minus; GA<sub>5v5</sub></code> (for offense: <code>Finishing = GF<sub>5v5</sub> &minus; xGF<sub>PBP,5v5</sub></code>).</td>
                <td style="white-space:normal;">All-play 5v5 finite-xG shots &amp; goals across team or skater on-ice 5v5 minutes.</td>
                <td style="white-space:normal;">All-play 5v5 (volatile in small samples; interpret cautiously &lt;40 GP).</td>
                <td style="white-space:normal;"><strong>Higher (positive) = better</strong> (goalie saved above expected / hot finishing).</td>
              </tr>
              <tr>
                <td><code>95% game-cluster CIs</code></td>
                <td style="white-space:normal;">500-rep bootstrap resampling whole games <code>g</code> with replacement via ratio-of-sums <code>(&sum; S<sub>g</sub>)/(&sum; n<sub>g</sub>)</code>.</td>
                <td style="white-space:normal;">Raw tracking means (<code>B<sub>A</sub></code>, <code>O<sub>A</sub></code>, <code>B<sub>i</sub></code>, <code>O<sub>i</sub></code>) grouped by <code>game_id</code>.</td>
                <td style="white-space:normal;">Computed for all usable rows; narrowest when <code>n_games</code> is large.</td>
                <td style="white-space:normal;">Uncertainty band (2.5th–97.5th percentiles); overlapping CIs warn against over-ranking.</td>
              </tr>
              <tr>
                <td><code>calibrated PS bootstrap CIs</code></td>
                <td style="white-space:normal;">500-rep game-cluster bootstrap that recomputes cell means &amp; renormalizes target proportions <code>&pi;<sub>c</sub></code> inside every replicate.</td>
                <td style="white-space:normal;">Reweighted team metrics (<code>PS_team_own</code>, <code>PS_league_std</code>) on <code>5v5_goalies</code>.</td>
                <td style="white-space:normal;">Team <code>5v5_goalies</code> with finite <code>xG<sub>obs</sub></code> (~<code>1.18&times;</code> median width vs. raw).</td>
                <td style="white-space:normal;">Honest uncertainty band accounting for both game clustering &amp; stratum-weight variance.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 5: READER'S GUIDE (NON-TECHNICAL) -->
  <section id="tab-intuitive-guide" class="tab-panel">
    <div class="card">
      <div class="card-title"><span>Reader's Guide (Non-Technical) — Plain-English Hockey Interpretation</span></div>
      <p style="color:var(--muted);margin:0;font-size:13px;">
        How to read Goal Explorer v4 as a coach, scout, or fan — starting with what powers the model, how every 0–100 bar is built, and how not to misread small samples or goal-only clips.
      </p>
    </div>

    <div class="card">
      <div class="card-title"><span>0. What Was Done (Plain-English Walkthrough)</span></div>
      <p style="font-size:13px;margin-top:0;">
        This tool combines <strong>NHL 10 Hz player- and puck-tracking clips</strong> around scored goals with <strong>all-play 5v5 play-by-play (PBP) shots and shift charts</strong> across two seasons: the complete <strong>2024–25</strong> season (82 games per team, 1,312 NHL games) and the in-progress <strong>2026–27</strong> season (~30–34 games per team, 509 games so far). Everything runs in four intuitive steps anchored to full-season 5v5 context:
      </p>
      <div class="doc-grid">
        <div class="doc-card">
          <h3>Steps 1 &amp; 2 — Ice Control + Shot Danger</h3>
          <ul>
            <li><strong>1. Ice Control (Time-to-Ice / TTI):</strong> Using each skater's position, skating speed, and direction <em>strictly before the shot is released</em>, the model asks who can skate to every 5-foot spot in the offensive zone first.</li>
            <li><strong>2. Shot Danger (Statsyuk xG):</strong> Maps how likely a shot from every offensive-zone spot is to become a goal based on historical NHL shot distance, angle, and shot type.</li>
          </ul>
        </div>
        <div class="doc-card">
          <h3>Steps 3 &amp; 4 — Weighted Value + 2s Shot Access ML</h3>
          <ul>
            <li><strong>3. Weighted Value (Default Goal-Analysis Surface):</strong> Multiplies Ice Control by Shot Danger at every spot on the ice so harmless perimeter possession fades out and open slot or net-front ice lights up.</li>
            <li><strong>4. 2-Second Shot Access ML + All-Play 5v5 Anchor:</strong> A machine-learning model asks <em>"How likely is a shot in the next 2 seconds, and which attacker can actually receive a pass and pull the trigger?"</em> — then anchors goal clips to all-play 5v5 shot rates, expected goals, and shift minutes so no team is judged on goal highlights alone.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>1. What Feeds Each Metric in the Simplified View (Tab 1: Overview &amp; Strength)</span></div>
      <div class="doc-grid">
        <div class="doc-card">
          <h3>Team 5v5 Pillars &amp; Overall Composites</h3>
          <ul>
            <li><strong>Team Offense (50% / 50%):</strong> <strong>50%</strong> all-play 5v5 expected goals created per 60 minutes (<code>xGF/60</code>) + <strong>50%</strong> exposure-coupled offensive space (how often the team generates 5v5 shots multiplied by how much dangerous offensive-zone ice it controls before goals).</li>
            <li><strong>Team Defense (50% / 50%):</strong> <strong>50%</strong> all-play 5v5 expected goals allowed per 60 minutes (<code>xGA/60</code>, flipped so fewer chances allowed = higher score) + <strong>50%</strong> exposure-coupled defensive space allowed (flipped so tighter slot coverage &amp; fewer shots allowed = higher score).</li>
            <li><strong>Team Goaltending &amp; Team Finishing:</strong> Goaltending measures 5v5 Goals Saved Above Expected (<code>GSAx = xGA &minus; GA</code>); Finishing measures 5v5 Goals For minus Expected Goals For (<code>GF &minus; xGF</code>).</li>
            <li><strong>Team Overall Modes:</strong> <em>Skater Strength</em> = <strong>50% Offense / 50% Defense</strong> (pure skater process). <em>Total Strength</em> = <strong>40% Offense / 40% Defense / 15% Goaltending / 5% Finishing</strong> (adds results with process still dominating noisy shooting percentage).</li>
          </ul>
        </div>
        <div class="doc-card">
          <h3>Skater 5v5 Pillars (Scored Separately for Forwards vs. Defensemen)</h3>
          <ul>
            <li><strong>Finishing Threat (50% / 30% / 20%):</strong> <strong>50%</strong> all-play 5v5 individual expected goals per 60 minutes (<code>ixG/60</code>) + <strong>30%</strong> Empirical-Bayes-shrunk (<code>k = 15</code>) personal 2-second ML scoring opportunity + <strong>20%</strong> shrunk personal share of the team's on-ice opportunity (balances full-sample 5v5 shooting danger with high-leverage goal-clip timing; falls back to 60%/40% if <code>ixG/60</code> is unavailable).</li>
            <li><strong>Play Driving &amp; Space (40% / 35% / 25%):</strong> <strong>40%</strong> on-ice <code>xGF/60</code> + <strong>35%</strong> EB-shrunk on-ice team ML opportunity + <strong>25%</strong> EB-shrunk personal dangerous space created off-puck (<code>k = 15</code>).</li>
            <li><strong>Defensive Prevention (50% / 25% / 25%):</strong> <strong>50%</strong> on-ice <code>xGA/60</code> (flipped) + <strong>25%</strong> EB-shrunk context-adjusted opponent dangerous space allowed while on ice (flipped) + <strong>25%</strong> EB-shrunk personal dangerous space controlled/denied by that defender (<code>k = 15</code>).</li>
            <li><strong>Position-Specific Overall &amp; Outlier Guardrails:</strong> <em>Forwards</em> = <strong>35%</strong> Finishing / <strong>40%</strong> Play Driving / <strong>25%</strong> Defense. <em>Defensemen</em> = <strong>10%</strong> Finishing / <strong>35%</strong> Play Driving / <strong>55%</strong> Defense. Every component and pillar z-score is capped at <code>[&minus;3, +3]</code> so one noisy outlier stat cannot hijack an overall rating.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>2. How to Read the Dashboard &amp; Why Weighted Value Is Default</span></div>
      <div class="doc-grid">
        <div class="doc-card">
          <h3>0–100 Percentiles, Color Bands, Quadrants &amp; Badges</h3>
          <ul>
            <li><strong>0–100 Percentiles (Higher = Always Better):</strong> <code>50</code> is league or position average; <code>100</code> is #1. Defensive bars on Tab 1 are already flipped so <strong>95th pct Defense = elite suppression</strong> (zero sign flips on Tab 1).</li>
            <li><strong>Color Bands:</strong> <span style="color:#10b981;font-weight:700;">85–100 Emerald</span> (elite), <span style="color:#38bdf8;font-weight:700;">65–85 Sky</span> (above average), <span style="color:#94a3b8;font-weight:700;">45–65 Slate</span> (average), <span style="color:#f59e0b;font-weight:700;">25–45 Amber</span> (below average), <span style="color:#f43f5e;font-weight:700;">0–25 Rose</span> (bottom quartile).</li>
            <li><strong>Power Matrix Quadrants:</strong> Teams plot Offense (X) vs. Defense (Y) with dot color = Goaltending: Top-Right = <em>Two-Way Dominant</em>, Top-Left = <em>Defense-First</em>, Bottom-Right = <em>Run-and-Gun</em>, Bottom-Left = <em>Outplayed Both Ways</em>. Forwards plot Finishing vs. Play Driving; Defensemen plot Play Driving vs. Defense.</li>
            <li><strong>Style &amp; Role Badges:</strong> Quick scouting labels summarizing each team or skater's pillar mix (e.g., <em>Volume Machine</em> = elite offense + defense with below-average saves; <em>Tight Defense + Goalie</em> = strong suppression + saves; <em>Goalie-Carried</em> = weak defense rescued by elite saves; <em>Two-Way Star</em> / <em>Elite Two-Way D</em> = balanced top-end impact).</li>
          </ul>
        </div>
        <div class="doc-card">
          <h3>Why Weighted Value (<i>C</i><sub>A</sub> &middot; <i>q</i>) Is the Default Goal-Analysis Surface</h3>
          <ul>
            <li><strong>Raw ice control concentrates away from the net:</strong> NHL defenses pack 4–5 skaters into the slot/home plate while conceding the blue line and outer boards. Because raw ice control only asks <em>"who can skate there first?"</em>, offenses routinely control <code>85–100%</code> of the perimeter and only <code>20–55%</code> of the crowded slot.</li>
            <li><strong>Perimeter vs. slot in practice:</strong> Weighted Value multiplies dynamic ice control by static shot danger at every spot. Near the blue line, <code>0.95 &times; 0.015 &approx; 0.014</code> (faint). In the slot, even partial control <code>0.45 &times; 0.25 &approx; 0.113</code> — <strong>~8&times; larger threat</strong>.</li>
            <li><strong>Rollup to team threat:</strong> Averaging Weighted Value across all 219 shootable offensive-zone cells produces the clip-level spatial threat metric, making <strong>Weighted Value</strong> the default Tab 2 playback layer and Tab 3 leaderboard baseline.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>3. Uncertainty, Sample Size &amp; Limitations (How Not to Misread It)</span></div>
      <div class="doc-grid">
        <div class="doc-card">
          <h3>Confidence Pills &amp; Full-Season vs. Early-Season Swings</h3>
          <ul>
            <li><strong>Skater Confidence Pills (Season-Scaled + Two-Way Goal Minimums):</strong> Full-season gates (<code>82 GP</code>, e.g. 2024–25): <span class="badge conf-high">High</span> = &ge;500 5v5 min, &ge;40 total goals, and &ge;12 GF &amp; &ge;12 GA; <span class="badge conf-medium">Medium</span> = &ge;300 min, &ge;25 total goals, and &ge;8 GF &amp; &ge;8 GA (qualified); <span class="badge conf-low">Low</span> = down to &ge;100 min or below goal gates. Partial seasons scale proportionally with team 5v5 TOI (e.g. 2026–27 uses &ge;200m / &ge;17g / &ge;5 per side for High, &ge;125m / &ge;11g / &ge;3 per side for Medium, &ge;40m for All). Goal-conditioned metrics are Empirical-Bayes shrunk (<code>k = 15</code>) toward position peers and z-scores are capped at <code>[&minus;3, +3]</code> so tiny samples cannot dominate leaderboards.</li>
            <li><strong>Team Confidence Pills:</strong> <span class="badge conf-high">High</span> requires minimum goal support for &amp; against plus &ge;60% clip coverage; <span class="badge conf-medium">Medium</span> = &ge;1 role supported &amp; &ge;40% coverage; else <span class="badge conf-low">Low</span>.</li>
            <li><strong>2024–25 (82 GP) vs. 2026–27 (~32 GP):</strong> In a 30-to-34-game sample, <strong>Finishing (<code>GF &minus; xGF</code>)</strong> and <strong>Goaltending (<code>GSAx</code>)</strong> swing wildly on a handful of hot or cold shooting/save nights, whereas skating/shot-generation volume (<code>xGF/60</code>, <code>xGA/60</code>) stabilizes much sooner.</li>
          </ul>
        </div>
        <div class="doc-card">
          <h3>Goals-Only Tracking Caveat (Collider Bias) &amp; 5v5 Scope</h3>
          <ul>
            <li><strong>Goals-only tracking caveat (plain English):</strong> Tracking frames only exist for plays that ended in a goal — not shots the goalie saved or shooters missed. On goals against, a low defensive space number by itself is ambiguous: it can mean tight defense forcing low-danger shots, OR soft perimeter goals slipping past a cold goalie.</li>
            <li><strong>Why Tab 1 blends &amp; Tab 3 separates:</strong> Tab 1 pairs goal-clip space with all-play 5v5 <code>xGF/60</code> and <code>xGA/60</code>; Tab 3 puts raw tracking, context-reweighted estimates, and all-play <code>GA/60</code> / <code>GSAx</code> side by side.</li>
            <li><strong>Strictly 5v5 on Tab 1:</strong> Every Tab 1 bar and Power Matrix dot covers <strong>5v5 play with goalies in net</strong> (Power Play, Penalty Kill, 3v3 OT, and empty-net situations are excluded; use Tab 3's Stratum filter to explore PP/SH).</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>4. Plain-English Metric Cheat Sheet</span></div>
      <div class="table-scroll" style="max-height:520px;">
        <table>
          <thead>
            <tr>
              <th>Metric</th>
              <th>Everyday Hockey Translation</th>
              <th>High vs. Low Means...</th>
              <th>Watch Out For...</th>
            </tr>
          </thead>
          <tbody id="cheat-sheet-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>5. Real 2024–25 NHL Archetypes (Full-Season Verified Numbers)</span></div>
      <div class="doc-grid">
        <div class="doc-card">
          <h3>Tab 1 Strength Standouts &amp; Skater Profiles</h3>
          <ul>
            <li><strong>Team Archetypes:</strong> <strong>CAR</strong> (100th pct total &amp; #1 skater strength, 97th Off / 97th Def) earns <em>Volume Machine</em> despite 19th-pct goaltending (<code>-6.2 GSAx</code>); <strong>FLA</strong> ranks #2 (100th Def, <em>Volume Machine</em>); <strong>EDM</strong> ranks #3 (100th Off, <em>Skater-Driven</em>); <strong>LAK</strong> ranks #4 (94th Def / 87th Goalie, <em>Tight Defense + Goalie</em>); <strong>ANA</strong> (0th Def / 94th Goalie, <code>+32.5 GSAx</code>) exemplifies <em>Goalie-Carried</em>.</li>
            <li><strong>High-Share Net-Front Finishers vs. Space Drivers:</strong> <strong>Brady Tkachuk</strong> (OTT, L; 99.7th F, <code>O<sub>i</sub><sup>ML</sup> = 0.0442</code>, <code>42.1%</code> share) and <strong>Zach Hyman</strong> (EDM, L; 99.5th F, <code>O<sub>i</sub><sup>ML</sup> = 0.0375</code>, <code>36.5%</code> share) lead interior finishing gravity; <strong>Nico Hischier</strong> (NJD, C) pairs elite space control (<code>B<sub>i</sub> = 0.0065</code>) with high ML share (<code>38.6%</code>); <strong>Evan Bouchard</strong> (#1 D, 100th pct) &amp; <strong>Miro Heiskanen</strong> (#2 D, 99.5th pct) headline two-way defensemen.</li>
            <li><strong>Jack Quinn (BUF, R) &amp; Pius Suter (VAN, C):</strong> Top attacking <code>B<sub>i</sub></code> space holders (<code>0.0072</code> and <code>0.0069</code>); Suter pairs high space control with <code>40.7%</code> ML share and <code>3.09</code> on-ice GF/60.</li>
          </ul>
        </div>

        <div class="doc-card">
          <h3>Team 5v5 Defense, Goaltending &amp; Situation Contrasts</h3>
          <ul>
            <li><strong>Winnipeg (WPG) &amp; Los Angeles (LAK) — Tight Spatial Defense + Elite Goalies:</strong> Both sit in the bottom-left elite quadrant with low reweighted space allowed (<code>PS<sub>own</sub> B<sub>A</sub> = 0.0235</code>), low 5v5 <code>GA/60</code> (<code>1.74</code> and <code>1.86</code>), and massive positive <code>GSAx</code> (<code>+39.4</code> for WPG, <code>+28.5</code> for LAK).</li>
            <li><strong>Philadelphia (PHI) — Leaky Goaltending / Non-Spatial:</strong> Moderate reweighted <code>B<sub>A</sub> = 0.0242</code>, yet high <code>2.87 GA/60</code> driven by <code>GSAx = -23.7</code>.</li>
            <li><strong>San Jose (SJS) — Perimeter Volume + Below-Avg Saves:</strong> Low <code>PS<sub>own</sub> B<sub>A</sub> = 0.0235</code> on goals against, but <code>3.06 GA/60</code> and <code>GSAx = -6.6</code> because high shot volume &amp; non-spatial breakdowns still beat their goalies.</li>
            <li><strong>Situation Contrast:</strong> <strong>Power Play</strong> averages huge perimeter ice control (<code>B<sub>A</sub>(OZ) = 0.0284</code>, average controlled quality <code>0.0471</code>); <strong>5v5</strong> sits at <code>B<sub>A</sub>(OZ) = 0.0243</code> (<code>0.0486</code>); <strong>Short-Handed</strong> has low total ice (<code>B<sub>A</sub> = 0.0200</code>) but lethal breakaway/rush quality per controlled cell (<code>0.0552</code>).</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>6. How to Read the 2&times;2 Collider Quadrant &amp; Sign Flip</span></div>
      <p style="font-size:13px;color:var(--muted);margin-top:0;">
        On Tab 3, pairing tracking space <code>B<sub>A</sub></code> with All-Play <code>GA/60</code> and <code>GSAx</code> separates defensive structure from goaltending — AND watch the <strong>sign flip</strong> between team <code>goals_against</code> and player <code>defending_buildup</code>!
      </p>
      <div class="caution-box" style="margin-bottom:10px;">
        <strong>Sign-Flip Rule (Tab 3 Advanced Tables):</strong> On <strong>Team <code>goals_against</code></strong>, <code>B<sub>A</sub>(OZ)</code> is <em>attacking ice allowed</em> &rarr; <strong>LOWER is better</strong> (left side of plot). On <strong>Player <code>defending_buildup</code></strong>, <code>B<sub>i</sub>(OZ)</code> is <em>defensive ice controlled/denied by that skater</em> &rarr; <strong>HIGHER is better</strong> (right side of plot). (Remember: Tab 1 already flips everything so higher is always better.)
      </div>
      <div class="quad-guide-grid">
        <div class="quad-guide-cell" style="border-left:3px solid #fbbf24;">
          <strong>Top-Left (Low Team B<sub>A</sub>, High GA/60): Leaky Goaltending / Non-Spatial</strong><br>
          <span style="color:var(--muted);">Opponents aren't controlling huge dangerous OZ space before scoring, yet goals go in at a high rate (often negative <code>GSAx</code> or high shot volume).</span>
        </div>
        <div class="quad-guide-cell" style="border-left:3px solid #ef4444;">
          <strong>Top-Right (High Team B<sub>A</sub>, High GA/60): Structural Coverage Breakdowns</strong><br>
          <span style="color:var(--muted);">Opponents routinely control valuable OZ ice in goal buildups AND convert it into high <code>GA/60</code>. True defensive-zone coverage problem.</span>
        </div>
        <div class="quad-guide-cell" style="border-left:3px solid #34d399;">
          <strong>Bottom-Left (Low Team B<sub>A</sub>, Low GA/60): Tight Spatial Defense</strong><br>
          <span style="color:var(--muted);">Best defensive quadrant for teams: opponents control little dangerous ice on goals allowed AND rarely score at 5v5 (e.g., WPG, LAK).</span>
        </div>
        <div class="quad-guide-cell" style="border-left:3px solid #38bdf8;">
          <strong>Bottom-Right (High Team B<sub>A</sub>, Low GA/60): Goalie Bailing Out Loose Coverage</strong><br>
          <span style="color:var(--muted);">When opponents do score, they control lots of dangerous ice — yet overall <code>GA/60</code> stays low thanks to strong goaltending (<code>GSAx &gt; 0</code>) or low shot volume.</span>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>7. What Reweighted Numbers Can &amp; Cannot Fix — Do / Don't Rules</span></div>
      <p style="font-size:13px;margin-top:0;">
        <strong>Why use <code>PS_team_own</code> or <code>IPW_c03</code> on Tab 3?</strong> Because raw goal clips over-represent close-range shots, rebounds, and soft point-shot leaks compared to all 93,805 5v5 shots. Reweighting down-weights weird tip-ins/rebounds and up-weights perimeter shots, eliminating <strong>72–83%</strong> of shot-distance bias and <strong>76–85%</strong> of observable shot-quality bias. <strong>What it still cannot fix:</strong> tracking frames from saved shots and missed shots are not in our dataset, so if a team gives up wide-open backdoor passes that opponents fan on or goalies rob, neither raw nor reweighted goal-tracking metrics can see those non-goal plays.
      </p>
      <div class="do-dont-grid">
        <div class="do-card">
          <strong style="color:#6ee7b7;">DO (Safe Tactical &amp; Analytical Use)</strong>
          <ul style="margin:6px 0 0;padding-left:18px;font-size:12.8px;display:grid;gap:5px;">
            <li>Start on <strong>Tab 1</strong> for quick 0–100 scouting, then check <strong>Confidence Pills</strong> (especially in partial-season 2026–27).</li>
            <li>On Tab 3, inspect <strong>Play-Context-Reweighted</strong> (<code>PS_team_own</code> / <code>IPW_c03</code>) alongside <strong>All-Play 5v5 <code>GA/60</code> &amp; <code>GSAx</code></strong>.</li>
            <li>Use <strong>High-Support Filter (&ge;25 goals &amp; &ge;300 min 5v5 TOI)</strong> when comparing individual finishers and space drivers.</li>
            <li>Use Tab 2 <strong>ML (<code>factorized_tree OOF</code>)</strong> mode to diagnose pass-vs-shoot threat and off-puck gravity on specific goals.</li>
            <li>Check <strong>95% confidence intervals</strong> and <strong>ESS</strong> before ranking teams or players separated by &lt; 0.001 <code>B<sub>A</sub></code>.</li>
          </ul>
        </div>
        <div class="dont-card">
          <strong style="color:#fca5a5;">DON'T (Common Pitfalls to Avoid)</strong>
          <ul style="margin:6px 0 0;padding-left:18px;font-size:12.8px;display:grid;gap:5px;">
            <li>Do NOT treat goal-conditioned <code>B<sub>A</sub></code> or <code>O<sub>A</sub></code> as true all-play per-60 offensive/defensive rates.</li>
            <li>Do NOT confuse the Tab 3 sign flip: low team <code>goals_against</code> <code>B<sub>A</sub></code> is good, whereas high skater <code>defending_buildup</code> <code>B<sub>i</sub></code> is good.</li>
            <li>Do NOT treat single-player frozen/removal counterfactual deltas as additive or causal WAR/xGAR credit.</li>
            <li>Do NOT compare raw <code>all_situations</code> numbers across teams with wildly different PP/SH/empty-net shares.</li>
          </ul>
        </div>
      </div>
    </div>
  </section>
</div>

<script id="explorer-data" type="application/json">__EXPLORER_JSON__</script>
<script>
(function () {
  "use strict";
  const DATA = JSON.parse(document.getElementById("explorer-data").textContent);
  if (DATA.seasons && DATA.default_season && DATA.seasons[DATA.default_season]) {
    Object.assign(DATA, DATA.seasons[DATA.default_season]);
  }

  const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
  const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : (Number(v) * 100).toFixed(d) + "%";
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));

  const NAME_SUFFIXES = new Set(["jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v"]);
  function playerLastNameKey(name) {
    const parts = String(name ?? "").trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return "";
    while (parts.length > 1 && NAME_SUFFIXES.has(parts[parts.length - 1].toLowerCase())) {
      parts.pop();
    }
    if (parts.length === 1) return parts[0].toLowerCase();
    const last = parts[parts.length - 1].toLowerCase();
    const first = parts.slice(0, -1).join(" ").toLowerCase();
    return `${last}, ${first}`;
  }
  window.playerLastNameKey = playerLastNameKey;

  function tableRowsToObjects(tbl) {
    const cols = tbl?.columns || [];
    const rows = tbl?.rows || [];
    return rows.map((r) => {
      const o = {};
      cols.forEach((c, i) => { o[c] = r[i]; });
      return o;
    });
  }

  // Multi-season registry (backward-compatible if single-season payload)
  const SEASONS = (DATA.seasons && Object.keys(DATA.seasons).length)
    ? DATA.seasons
    : {
        [DATA.default_season || "2024-25"]: {
          id: DATA.default_season || "2024-25",
          label: DATA.default_season || "2024-25",
          status: "ready",
          pending_message: null,
          models: DATA.models,
          stats: DATA.stats,
          team_abbrevs: DATA.team_abbrevs,
          goals: DATA.goals,
          strength: DATA.strength,
          aggregation: DATA.aggregation,
          allplay: DATA.allplay,
          oof_ml: DATA.oof_ml,
          weighting: DATA.weighting,
          model_eval: DATA.model_eval,
        },
      };
  const SEASON_ORDER = (DATA.season_order && DATA.season_order.length)
    ? DATA.season_order.filter((sid) => Boolean(SEASONS[sid]))
    : Object.keys(SEASONS);
  let currentSeasonId = (DATA.default_season && SEASONS[DATA.default_season])
    ? DATA.default_season
    : SEASON_ORDER[0];
  const DATA_TABS = new Set(["tab-overview", "tab-playback", "tab-leaderboards", "tab-methodology"]);

  function buildSeasonCache(sid) {
    const season = SEASONS[sid] || SEASONS[SEASON_ORDER[0]];
    const goals = season.goals || [];
    const strengthTeams = tableRowsToObjects(season.strength?.team_table);
    const strengthPlayers = tableRowsToObjects(season.strength?.player_table);
    const teamRowsAll = tableRowsToObjects(season.aggregation?.team_table);
    const playerRowsAll = tableRowsToObjects(season.aggregation?.player_table);
    const sampleGoalByTeam = {};
    const sampleGoalByPlayer = {};
    goals.forEach((g) => {
      if (g.shooting_team_id && !sampleGoalByTeam[g.shooting_team_id]) sampleGoalByTeam[g.shooting_team_id] = g.goal_key;
      if (g.home_team_id && !sampleGoalByTeam[g.home_team_id]) sampleGoalByTeam[g.home_team_id] = g.goal_key;
      if (g.away_team_id && !sampleGoalByTeam[g.away_team_id]) sampleGoalByTeam[g.away_team_id] = g.goal_key;
      (g.frames || []).forEach((f) => {
        (f.attackers || []).concat(f.defenders || []).forEach((p) => {
          if (p.player_id && !sampleGoalByPlayer[p.player_id]) sampleGoalByPlayer[p.player_id] = g.goal_key;
        });
      });
    });
    return {
      id: sid,
      label: season.label || sid,
      season,
      isPending: season.status === "pending",
      pendingMessage: season.pending_message || `${season.label || sid} data is staged and pending sync/build.`,
      models: season.models || DATA.models || {},
      stats: season.stats || DATA.stats || {},
      teamAbbrevs: season.team_abbrevs || DATA.team_abbrevs || {},
      goals,
      strengthTeams,
      strengthPlayers,
      teamRowsAll,
      playerRowsAll,
      hasTeamAllplay: teamRowsAll.some((r) => r.goals_per_60_5v5 !== null && r.goals_per_60_5v5 !== undefined),
      hasPlayerAllplay: playerRowsAll.some((r) => r.on_ice_goals_per_60 !== null && r.on_ice_goals_per_60 !== undefined),
      hasTeamWeight: teamRowsAll.some((r) => r.B_attack_shootable_oz_ps_team_own !== null && r.B_attack_shootable_oz_ps_team_own !== undefined),
      hasPlayerWeight: playerRowsAll.some((r) => r.on_ice_B_attack_ipw_c03 !== null && r.on_ice_B_attack_ipw_c03 !== undefined),
      hasTeamMl: teamRowsAll.some((r) => r.O_attack_ml_mean !== null && r.O_attack_ml_mean !== undefined),
      hasPlayerMl: playerRowsAll.some((r) => r.O_i_ml_mean !== null && r.O_i_ml_mean !== undefined),
      hasAnyMlBuildup: goals.some((g) => g.has_ml_buildup),
      sampleGoalByTeam,
      sampleGoalByPlayer,
    };
  }
  let S = buildSeasonCache(currentSeasonId);

  // Header setup
  const scopeBanner = document.getElementById("scope-banner");
  scopeBanner.textContent = `${DATA.population_badge} (${DATA.population_label})`;

  function renderHeaderPills() {
    const headerPills = document.getElementById("header-pills");
    const aggGoalCounts = S.season.aggregation?.summary?.goal_counts;
    const pills = [
      `Season: <code>${esc(S.label)}</code> (${esc(S.isPending ? "pending" : "ready")})`,
      `xG: <code>${esc(S.models.xg_version)}</code>`,
      `Control: <code>${esc(S.models.control_model)}</code>`,
      `Access: <code>${esc(S.models.opportunity_heuristic)}</code>`,
      `ML Ref: <code>${esc(S.models.opportunity_ml_summary)}</code>`,
      `Review Goals: <code>${S.stats.n_review_goals ?? 0}</code> (${S.stats.n_frames ?? 0} frames)`
    ];
    if (!S.isPending) {
      if (aggGoalCounts) {
        pills.push(`Cohort Coverage: <code>${aggGoalCounts.metric_usable_goals}/${aggGoalCounts.total_goals}</code> (${pct(aggGoalCounts.overall_coverage_fraction, 1)})`);
      }
      if (S.season.allplay?.available) {
        pills.push(`All-Play 5v5: <code>${S.season.allplay.n_games ?? "?"}g / ${S.season.allplay.n_teams ?? "?"}t</code>`);
      }
      if (S.season.strength?.available) {
        pills.push(`Strength: <code>${S.season.strength.n_teams}t / ${S.season.strength.n_qualified_skaters} qual. skaters</code>`);
      }
      if (S.season.weighting?.available) {
        pills.push(`Weighting: <code>${esc(S.season.weighting.recommendation?.verdict || "available")}</code>`);
      }
    }
    headerPills.innerHTML = pills.map((p) => `<span class="pill">${p}</span>`).join("");
  }

  function renderSeasonButtons() {
    const wrap = document.getElementById("season-buttons");
    wrap.innerHTML = SEASON_ORDER.map((sid) => {
      const sObj = SEASONS[sid];
      const st = sObj.status === "pending" ? "pending" : "ready";
      const act = sid === currentSeasonId ? " active" : "";
      return `<button type="button" class="btn season-btn${act}" data-season="${esc(sid)}"><span class="season-dot ${st}"></span>${esc(sObj.label || sid)}</button>`;
    }).join("");
    wrap.querySelectorAll("button[data-season]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.dataset.season !== currentSeasonId) activateSeason(btn.dataset.season);
      });
    });
  }

  function getActiveTabId() {
    return document.querySelector(".tab-btn.active")?.dataset.tab || "tab-overview";
  }

  function syncPendingView() {
    const pending = S.isPending;
    const banner = document.getElementById("season-pending-banner");
    const activeTab = getActiveTabId();
    if (pending && DATA_TABS.has(activeTab)) {
      banner.innerHTML = `<strong>${esc(S.label)} — Staged / Syncing:</strong> ${esc(S.pendingMessage)} <span style="color:var(--muted);margin-left:6px;">(Switch back to <code>${esc(DATA.default_season || SEASON_ORDER[0])}</code> for live metrics, or read Guides in Tabs 5–6.)</span>`;
      banner.style.display = "block";
    } else {
      banner.style.display = "none";
    }
    const ovIntro = document.getElementById("overview-intro");
    const ovUnavail = document.getElementById("overview-unavailable");
    const ovBody = document.getElementById("overview-body");
    const pbBody = document.getElementById("playback-body");
    const lbBody = document.getElementById("leaderboards-body");
    const methBody = document.getElementById("methodology-body");
    if (pending) {
      if (ovIntro) ovIntro.style.display = "none";
      if (ovUnavail) ovUnavail.style.display = "none";
      if (ovBody) ovBody.style.display = "none";
      if (pbBody) pbBody.style.display = "none";
      if (lbBody) lbBody.style.display = "none";
      if (methBody) methBody.style.display = "none";
    } else {
      if (ovIntro) ovIntro.style.display = "flex";
      if (pbBody) pbBody.style.display = "block";
      if (lbBody) lbBody.style.display = "block";
      if (methBody) methBody.style.display = "block";
    }
  }

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
      syncPendingView();
      if (!S.isPending) {
        if (btn.dataset.tab === "tab-overview") drawPowerMatrix();
        if (btn.dataset.tab === "tab-leaderboards") drawQuadrant();
      }
    });
  });

  // --- TAB 2: PLAYBACK STATE ---
  const state = {
    filteredGoals: S.goals.slice(),
    goalIdx: 0,
    frameIdx: 0,
    layer: "cq",
    zoom: "oz",
    oppMode: S.hasAnyMlBuildup ? "ml" : "heur",
    playing: false,
    timer: null,
  };

  const oppModeBtns = document.querySelectorAll("#opp-mode-btns button");
  function syncOppModeButtons() {
    oppModeBtns.forEach((b) => {
      b.classList.toggle("active", b.dataset.oppmode === state.oppMode);
    });
  }
  syncOppModeButtons();
  oppModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.oppMode = btn.dataset.oppmode;
      syncOppModeButtons();
      applyGoalFilters(currentGoal()?.goal_key || null);
    });
  });

  const elStratum = document.getElementById("filter-stratum");
  const elTeam = document.getElementById("filter-team");
  const elGoalSelect = document.getElementById("goal-select");
  const elSlider = document.getElementById("frame-slider");
  const elTimeLbl = document.getElementById("frame-time-label");
  const elPlayBtn = document.getElementById("btn-play");
  const rinkCanvas = document.getElementById("rink-canvas");
  const rinkCtx = rinkCanvas.getContext("2d");
  const timeCanvas = document.getElementById("timeline-canvas");
  const timeCtx = timeCanvas.getContext("2d");
  const tooltip = document.getElementById("canvas-tooltip");

  function populatePlaybackFilters() {
    elStratum.innerHTML = '<option value="">All Review Strata</option>';
    const strataSet = Array.from(new Set(S.goals.map((g) => g.stratum).filter(Boolean))).sort();
    strataSet.forEach((s) => {
      const o = document.createElement("option");
      o.value = s;
      o.textContent = s;
      elStratum.appendChild(o);
    });
    elTeam.innerHTML = '<option value="">All Teams</option>';
    const teamsSet = Array.from(new Set(S.goals.map((g) => g.shooting_team_abbrev).filter(Boolean))).sort();
    teamsSet.forEach((t) => {
      const o = document.createElement("option");
      o.value = t;
      o.textContent = t;
      elTeam.appendChild(o);
    });
  }

  function stopPlayback() {
    state.playing = false;
    elPlayBtn.textContent = "Play";
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function useMlForFrame(fr) {
    return state.oppMode === "ml" && fr && fr.O_attack_ml !== null && fr.O_attack_ml !== undefined;
  }

  function applyGoalFilters(preserveKey = null) {
    const st = elStratum.value;
    const tm = elTeam.value;
    state.filteredGoals = S.goals.filter((g) => (!st || g.stratum === st) && (!tm || g.shooting_team_abbrev === tm));
    elGoalSelect.innerHTML = "";
    state.filteredGoals.forEach((g, idx) => {
      const o = document.createElement("option");
      o.value = String(idx);
      const bRel = g.release_B_attack_oz !== null ? g.release_B_attack_oz.toFixed(4) : "—";
      const oUse = (state.oppMode === "ml" && g.release_O_attack_ml !== null && g.release_O_attack_ml !== undefined)
        ? g.release_O_attack_ml : g.release_O_attack;
      const oRel = oUse !== null && oUse !== undefined ? oUse.toFixed(4) : "—";
      o.textContent = `${g.game_id} ev${g.event_id} | ${g.shooting_team_abbrev} vs ${g.shooting_team_id === g.home_team_id ? g.away_team_abbrev : g.home_team_abbrev} | ${g.stratum} | ${g.scorer_name} (${g.shot_type}) | Bₐ=${bRel} Oₐ=${oRel}`;
      elGoalSelect.appendChild(o);
    });
    let nextIdx = 0;
    if (preserveKey) {
      const found = state.filteredGoals.findIndex((g) => g.goal_key === preserveKey);
      if (found >= 0) nextIdx = found;
    }
    state.goalIdx = nextIdx;
    elGoalSelect.value = String(nextIdx);
    selectGoal(nextIdx);
  }

  function currentGoal() {
    return state.filteredGoals[state.goalIdx] || null;
  }

  function selectGoal(idx) {
    stopPlayback();
    state.goalIdx = idx;
    const g = currentGoal();
    if (!g) {
      renderEmptyGoal();
      return;
    }
    state.frameIdx = g.frames.length - 1;
    elSlider.min = "0";
    elSlider.max = String(Math.max(0, g.frames.length - 1));
    elSlider.value = String(state.frameIdx);

    const pillsEl = document.getElementById("goal-meta-pills");
    const tags = (g.selection_tags || []).join(", ") || "—";
    const metaPills = [
      `Matchup: <code>${esc(g.away_team_abbrev)} @ ${esc(g.home_team_abbrev)}</code> (${esc(g.game_date)})`,
      `Clock: <code>P${g.period ?? "?"} ${esc(g.time_in_period)}</code>`,
      `Stratum: <code>${esc(g.stratum)}</code> (${esc(g.situation_code)})`,
      `Scorer: <code>${esc(g.scorer_name)}</code> (${esc(g.shot_type)})`,
      `Rel B<sub>A</sub>(OZ): <code>${fmt(g.release_B_attack_oz, 4)}</code>`,
      `Rel O<sub>A</sub>(ML): <code>${fmt(g.release_O_attack_ml, 4)}</code>`,
      `Rel O<sub>A</sub>(Heur): <code>${fmt(g.release_O_attack, 4)}</code>`,
      `Tags: <code>${esc(tags)}</code>`
    ];
    pillsEl.innerHTML = metaPills.map((x) => `<span class="pill">${x}</span>`).join("");

    renderCounterfactuals(g);
    renderFrame();
  }

  function renderEmptyGoal() {
    rinkCtx.clearRect(0, 0, rinkCanvas.width, rinkCanvas.height);
    timeCtx.clearRect(0, 0, timeCanvas.width, timeCanvas.height);
    elSlider.min = "0";
    elSlider.max = "0";
    elSlider.value = "0";
    elTimeLbl.textContent = "t = —";
    document.getElementById("goal-meta-pills").innerHTML = "";
    document.getElementById("frame-kpis").innerHTML = "";
    document.getElementById("cf-content").innerHTML = "";
    document.getElementById("attacker-tbody").innerHTML = '<tr><td colspan="8" style="color:var(--muted);">No matching review goals.</td></tr>';
  }

  function colorForHeat(norm) {
    const t = Math.max(0, Math.min(1, norm));
    if (t <= 0.001) return "rgba(15, 23, 42, 0.0)";
    // Blue -> Cyan -> Amber -> Red-Orange
    const stops = [
      [0.0, 30, 64, 175],
      [0.35, 6, 182, 212],
      [0.7, 245, 158, 11],
      [1.0, 239, 68, 68],
    ];
    let a = stops[0], b = stops[stops.length - 1];
    for (let i = 0; i < stops.length - 1; i++) {
      if (t >= stops[i][0] && t <= stops[i + 1][0]) {
        a = stops[i];
        b = stops[i + 1];
        break;
      }
    }
    const u = (b[0] === a[0]) ? 0 : (t - a[0]) / (b[0] - a[0]);
    const r = Math.round(a[1] + u * (b[1] - a[1]));
    const g = Math.round(a[2] + u * (b[2] - a[2]));
    const bl = Math.round(a[3] + u * (b[3] - a[3]));
    const alpha = 0.18 + 0.62 * Math.pow(t, 0.75);
    return `rgba(${r},${g},${bl},${alpha.toFixed(3)})`;
  }

  function getCoordMapper() {
    const w = rinkCanvas.width;
    const h = rinkCanvas.height;
    const pad = 26;
    const xMin = state.zoom === "oz" ? 20.0 : -100.0;
    const xMax = 100.0;
    const yMin = -42.5;
    const yMax = 42.5;
    const scaleX = (w - 2 * pad) / (xMax - xMin);
    const scaleY = (h - 2 * pad) / (yMax - yMin);
    const scale = Math.min(scaleX, scaleY);
    const drawW = (xMax - xMin) * scale;
    const drawH = (yMax - yMin) * scale;
    const offX = (w - drawW) * 0.5;
    const offY = (h - drawH) * 0.5;
    return {
      xMin, xMax, yMin, yMax, scale, offX, offY,
      toPx: (x, y) => [offX + (x - xMin) * scale, offY + (yMax - y) * scale],
      toIce: (px, py) => [xMin + (px - offX) / scale, yMax - (py - offY) / scale],
    };
  }

  function traceRinkPath(ctx, map) {
    const r = 28.0;
    const cxStart = 72.0;
    const cyStart = 14.5;
    const [xL, yT] = map.toPx(-100, 42.5);
    const [xR, yB] = map.toPx(100, -42.5);
    const rPx = r * map.scale;
    const [xC1] = map.toPx(-cxStart, 0);
    const [xC2] = map.toPx(cxStart, 0);
    const [, yC1] = map.toPx(0, cyStart);
    const [, yC2] = map.toPx(0, -cyStart);

    ctx.beginPath();
    ctx.moveTo(xC1, yT);
    ctx.lineTo(xC2, yT);
    ctx.arc(xC2, yC1, rPx, -Math.PI / 2, 0, false);
    ctx.lineTo(xR, yC2);
    ctx.arc(xC2, yC2, rPx, 0, Math.PI / 2, false);
    ctx.lineTo(xC1, yB);
    ctx.arc(xC1, yC2, rPx, Math.PI / 2, Math.PI, false);
    ctx.lineTo(xL, yC1);
    ctx.arc(xC1, yC1, rPx, Math.PI, 1.5 * Math.PI, false);
    ctx.closePath();
  }

  function drawRinkAndSurface(frame) {
    const ctx = rinkCtx;
    const w = rinkCanvas.width;
    const h = rinkCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const map = getCoordMapper();

    ctx.save();
    traceRinkPath(ctx, map);
    ctx.fillStyle = "#0f1c33";
    ctx.fill();
    ctx.clip();

    // Heatmap layer
    if (state.layer !== "none" && frame) {
      const gx = DATA.grid.x;
      const gy = DATA.grid.y;
      const gq = DATA.grid.q;
      const gc = frame.c_oz;
      const res = DATA.grid.resolution_ft;
      const cellPx = res * map.scale;
      let vals = null;
      let maxVal = 1.0;
      if (state.layer === "q") {
        vals = gq;
        maxVal = 0.30;
      } else if (state.layer === "c") {
        vals = gc;
        maxVal = 1.0;
      } else if (state.layer === "cq") {
        vals = gq.map((q, i) => q * (gc[i] ?? 0));
        maxVal = 0.20;
      }
      for (let i = 0; i < gx.length; i++) {
        if (gx[i] + res * 0.5 < map.xMin) continue;
        const [px, py] = map.toPx(gx[i] - res * 0.5, gy[i] + res * 0.5);
        ctx.fillStyle = colorForHeat((vals[i] ?? 0) / maxVal);
        ctx.fillRect(px, py, cellPx + 0.6, cellPx + 0.6);
      }
    }

    // Rink lines
    const drawVLine = (xFt, color, width = 2) => {
      const [px, py1] = map.toPx(xFt, 42.5);
      const [, py2] = map.toPx(xFt, -42.5);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(px, py1);
      ctx.lineTo(px, py2);
      ctx.stroke();
    };
    drawVLine(0, "rgba(239, 68, 68, 0.55)", 3);
    drawVLine(-25, "rgba(59, 130, 246, 0.6)", 3);
    drawVLine(25, "rgba(59, 130, 246, 0.7)", 3);
    drawVLine(-89, "rgba(239, 68, 68, 0.5)", 2);
    drawVLine(89, "rgba(239, 68, 68, 0.7)", 2);

    // Home plate outline (attacking zone)
    const hp = [[89, -3.5], [89, 3.5], [69, 22], [52, 0], [69, -22]];
    ctx.strokeStyle = "rgba(148, 163, 184, 0.38)";
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    hp.forEach(([x, y], i) => {
      const [px, py] = map.toPx(x, y);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);

    // Goal crease & net at x=89
    const [netPx, netPy] = map.toPx(89, 0);
    ctx.fillStyle = "rgba(56, 189, 248, 0.20)";
    ctx.strokeStyle = "rgba(239, 68, 68, 0.75)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(netPx, netPy, 6.0 * map.scale, Math.PI / 2, 1.5 * Math.PI, false);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    const [nX1, nY1] = map.toPx(89, 3);
    const [nX2, nY2] = map.toPx(92.3, -3);
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 2;
    ctx.strokeRect(nX1, nY1, nX2 - nX1, nY2 - nY1);

    // Faceoff circles in OZ
    [[69, 22], [69, -22]].forEach(([fx, fy]) => {
      const [px, py] = map.toPx(fx, fy);
      ctx.strokeStyle = "rgba(239, 68, 68, 0.35)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(px, py, 15.0 * map.scale, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.fillStyle = "rgba(239, 68, 68, 0.6)";
      ctx.beginPath();
      ctx.arc(px, py, 2.5, 0, 2 * Math.PI);
      ctx.fill();
    });

    if (frame) {
      const [puckPx, puckPy] = map.toPx(frame.puck[0], frame.puck[1]);

      // Passing lanes to receivers
      frame.attackers.forEach((a) => {
        if (a.role === "receiver" && a.pass_lane_clearance !== null) {
          const [ax, ay] = map.toPx(a.x_att, a.y_att);
          const clr = Math.max(0.05, Math.min(1, a.pass_lane_clearance));
          ctx.save();
          ctx.strokeStyle = `rgba(52, 211, 153, ${(0.18 + 0.72 * clr).toFixed(2)})`;
          ctx.lineWidth = 1.2 + 2.2 * clr;
          ctx.setLineDash([6, 5]);
          ctx.beginPath();
          ctx.moveTo(puckPx, puckPy);
          ctx.lineTo(ax, ay);
          ctx.stroke();
          ctx.restore();
        }
      });

      const drawVelocity = (x, y, vx, vy, color) => {
        if (!vx && !vy) return;
        const speed = Math.hypot(vx, vy);
        if (speed < 0.5) return;
        const scaleT = 0.22;
        const [x1, y1] = map.toPx(x, y);
        const [x2, y2] = map.toPx(x + vx * scaleT, y + vy * scaleT);
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        const ang = Math.atan2(y2 - y1, x2 - x1);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - 6 * Math.cos(ang - 0.5), y2 - 6 * Math.sin(ang - 0.5));
        ctx.lineTo(x2 - 6 * Math.cos(ang + 0.5), y2 - 6 * Math.sin(ang + 0.5));
        ctx.closePath();
        ctx.fill();
      };

      // Defenders
      frame.defenders.forEach((d) => {
        drawVelocity(d.x_att, d.y_att, d.vx, d.vy, "rgba(248, 113, 113, 0.85)");
        const [px, py] = map.toPx(d.x_att, d.y_att);
        ctx.fillStyle = "#dc2626";
        ctx.strokeStyle = "#fecaca";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(px, py, 10, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fff";
        ctx.font = "700 10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(d.sweater_number ?? "", px, py + 0.5);
      });

      // Goalies
      frame.goalies.forEach((g) => {
        const [px, py] = map.toPx(g.x_att, g.y_att);
        ctx.fillStyle = g.is_scoring_team ? "#475569" : "#64748b";
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 1.6;
        ctx.fillRect(px - 8, py - 8, 16, 16);
        ctx.strokeRect(px - 8, py - 8, 16, 16);
        ctx.fillStyle = "#fff";
        ctx.font = "700 9.5px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("G", px, py + 0.5);
      });

      // Attackers
      const isMlFrame = useMlForFrame(frame);
      frame.attackers.forEach((a) => {
        const [px, py] = map.toPx(a.x_att, a.y_att);
        const fVal = (isMlFrame && a.F_i_ml !== null && a.F_i_ml !== undefined) ? a.F_i_ml : (a.F_i ?? 0);
        const oVal = (isMlFrame && a.O_i_ml !== null && a.O_i_ml !== undefined) ? a.O_i_ml : a.O_i;
        if (fVal > 0.01) {
          ctx.strokeStyle = a.role === "carrier" ? "rgba(251, 191, 36, 0.85)" : "rgba(56, 189, 248, 0.65)";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(px, py, 12 + 12 * Math.min(1, fVal), 0, 2 * Math.PI);
          ctx.stroke();
        }
        drawVelocity(a.x_att, a.y_att, a.vx, a.vy, "rgba(96, 165, 250, 0.9)");
        ctx.fillStyle = a.role === "carrier" ? "#1d4ed8" : "#2563eb";
        ctx.strokeStyle = a.role === "carrier" ? "#fbbf24" : "#dbeafe";
        ctx.lineWidth = a.role === "carrier" ? 2.4 : 1.6;
        ctx.beginPath();
        ctx.arc(px, py, 10.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fff";
        ctx.font = "700 10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(a.sweater_number ?? "", px, py + 0.5);

        if (oVal !== null && oVal !== undefined && oVal >= 0.005) {
          ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
          ctx.fillRect(px - 23, py + 13, 46, 13);
          ctx.fillStyle = isMlFrame ? "#fde68a" : "#93c5fd";
          ctx.font = "600 9.5px monospace";
          ctx.fillText(`O:${Number(oVal).toFixed(3)}`, px, py + 19.5);
        }
      });

      // Puck
      ctx.fillStyle = "#000";
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(puckPx, puckPy, 5.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore();
    // Outer board border
    traceRinkPath(ctx, map);
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }

  function drawTimeline(g) {
    const ctx = timeCtx;
    const w = timeCanvas.width;
    const h = timeCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const frames = g.frames;
    if (!frames.length) return;

    const pad = { l: 46, r: 46, t: 20, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const tMin = -(S.stats?.window_s ?? DATA.stats?.window_s ?? 5.0);
    const tMax = 0.0;
    const xForT = (t) => pad.l + ((t - tMin) / (tMax - tMin)) * pw;

    const bOz = frames.map((f) => f.B_attack_shootable_oz ?? 0);
    const bSlot = frames.map((f) => f.B_attack_slot ?? 0);
    const oHeur = frames.map((f) => f.O_attack ?? 0);
    const hasMl = frames.some((f) => f.O_attack_ml !== null && f.O_attack_ml !== undefined);
    const oMl = frames.map((f) => f.O_attack_ml ?? 0);

    const bMax = Math.max(0.08, ...bOz, ...bSlot) * 1.12;
    const oMax = Math.max(0.15, ...oHeur, ...(hasMl ? oMl : [0])) * 1.12;
    const yLeft = (v) => pad.t + ph * (1 - v / bMax);
    const yRight = (v) => pad.t + ph * (1 - v / oMax);

    // Axes & grid
    ctx.strokeStyle = "#253558";
    ctx.lineWidth = 1;
    [0, 0.5, 1.0].forEach((f) => {
      const y = pad.t + ph * f;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
    });
    ctx.fillStyle = "#93a4c3";
    ctx.font = "10.5px monospace";
    ctx.textAlign = "right";
    ctx.fillText(bMax.toFixed(3), pad.l - 5, pad.t + 8);
    ctx.fillText("0.000", pad.l - 5, pad.t + ph);
    ctx.textAlign = "left";
    ctx.fillStyle = "#fbbf24";
    ctx.fillText(oMax.toFixed(3), w - pad.r + 5, pad.t + 8);
    ctx.fillText("0.000", w - pad.r + 5, pad.t + ph);

    ctx.fillStyle = "#93a4c3";
    ctx.textAlign = "center";
    [-5, -4, -3, -2, -1, 0].forEach((t) => {
      const x = xForT(t);
      ctx.fillText(`${t}s`, x, h - 8);
    });

    const plotSeries = (arr, yFn, color, dash = [], lw = 2) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash);
      ctx.beginPath();
      frames.forEach((fr, i) => {
        const x = xForT(fr.seconds_to_shot ?? 0);
        const y = yFn(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };
    plotSeries(bOz, yLeft, "#38bdf8", [], 2);
    plotSeries(bSlot, yLeft, "#818cf8", [4, 3], 1.7);
    if (hasMl) {
      plotSeries(oMl, yRight, "#fbbf24", state.oppMode === "ml" ? [] : [2, 2], state.oppMode === "ml" ? 2.4 : 1.5);
      plotSeries(oHeur, yRight, "#fb7185", state.oppMode === "heur" ? [] : [4, 3], state.oppMode === "heur" ? 2.4 : 1.5);
    } else {
      plotSeries(oHeur, yRight, "#fbbf24", [], 2.2);
    }

    // Current frame playhead
    const curT = frames[state.frameIdx]?.seconds_to_shot ?? 0;
    const cx = xForT(curT);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, pad.t);
    ctx.lineTo(cx, pad.t + ph);
    ctx.stroke();

    // Legend
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = "#38bdf8"; ctx.fillText("— Bₐ(OZ)", pad.l + 2, 12);
    ctx.fillStyle = "#818cf8"; ctx.fillText("-- Bₐ(Slot)", pad.l + 70, 12);
    if (hasMl) {
      ctx.fillStyle = "#fbbf24"; ctx.fillText("— Oₐ (ML)", pad.l + 148, 12);
      ctx.fillStyle = "#fb7185"; ctx.fillText("-- Oₐ (heur)", pad.l + 220, 12);
    } else {
      ctx.fillStyle = "#fbbf24"; ctx.fillText("— Oₐ(t) [right]", pad.l + 148, 12);
    }
  }

  function renderFrame() {
    const g = currentGoal();
    if (!g) return;
    const fr = g.frames[state.frameIdx];
    if (!fr) return;
    elSlider.value = String(state.frameIdx);
    elTimeLbl.textContent = `t = ${Number(fr.seconds_to_shot).toFixed(1)} s`;

    const isMl = useMlForFrame(fr);
    const oppBadge = document.getElementById("opp-mode-badge");
    oppBadge.textContent = isMl ? "ML: factorized_tree OOF" : "Heuristic";
    oppBadge.className = "badge " + (isMl ? "good" : "receiver");

    const pBadge = document.getElementById("possession-badge");
    pBadge.textContent = fr.possession_state;
    pBadge.className = "badge " + (fr.possession_state === "attack_possessed" ? "carrier" : "loose");

    const oActive = isMl ? fr.O_attack_ml : fr.O_attack;
    const fActive = isMl ? fr.F_attack_total_ml : fr.F_attack_total;
    const kpis = [
      [isMl ? "O<sub>A</sub> (ML OOF)" : "O<sub>A</sub> (Heur)", fmt(oActive, 4)],
      [isMl ? "O<sub>A</sub> (Heur Ref)" : "O<sub>A</sub> (ML Ref)", fmt(isMl ? fr.O_attack : fr.O_attack_ml, 4)],
      [isMl ? "F<sub>A</sub> (ML)" : "F<sub>A</sub> (Heur)", pct(fActive, 1)],
      ["B<sub>A</sub> (Shootable OZ)", fmt(fr.B_attack_shootable_oz, 4)],
      ["B<sub>A</sub> (Slot)", fmt(fr.B_attack_slot, 4)],
      ["C<sub>A</sub> / Avg q|C", `${pct(fr.C_attack_shootable_oz, 1)} | ${fmt(fr.avg_q_controlled_attack_shootable_oz, 4)}`],
    ];
    document.getElementById("frame-kpis").innerHTML = kpis
      .map(([lbl, val]) => `<div class="kpi"><div class="k-label">${lbl}</div><div class="k-val">${val}</div></div>`)
      .join("");

    document.getElementById("attacker-table-title").innerHTML = isMl
      ? 'Attacking Skaters (Sorted by O<sub>i</sub><sup>ML</sup> = F<sub>i</sub><sup>ML</sup> · q<sub>i</sub>)'
      : 'Attacking Skaters (Sorted by O<sub>i</sub><sup>heur</sup> = F<sub>i</sub><sup>heur</sup> · q<sub>i</sub>)';

    const sortedAtt = fr.attackers.slice().sort((a, b) => {
      const ao = isMl ? (a.O_i_ml ?? a.O_i ?? -1) : (a.O_i ?? -1);
      const bo = isMl ? (b.O_i_ml ?? b.O_i ?? -1) : (b.O_i ?? -1);
      return bo - ao;
    });
    const tbody = document.getElementById("attacker-tbody");
    tbody.innerHTML = sortedAtt.map((a) => {
      const roleCls = a.role === "carrier" ? "carrier" : (a.role === "receiver" ? "receiver" : "loose");
      const fShow = (isMl && a.F_i_ml !== null && a.F_i_ml !== undefined) ? a.F_i_ml : a.F_i;
      const oShow = (isMl && a.O_i_ml !== null && a.O_i_ml !== undefined) ? a.O_i_ml : a.O_i;
      const shShow = (isMl && a.O_i_ml_share !== null && a.O_i_ml_share !== undefined) ? a.O_i_ml_share : a.O_i_share;
      return `<tr>
        <td><strong>#${esc(a.sweater_number ?? "?")} ${esc(a.player_name)}</strong> <span style="color:var(--muted);">(${esc(a.position_code)})</span></td>
        <td><span class="badge ${roleCls}">${esc(a.role)}</span></td>
        <td class="num">${fmt(a.q_i, 4)}</td>
        <td class="num">${fmt(fShow, 3)}</td>
        <td class="num"><strong>${fmt(oShow, 4)}</strong></td>
        <td class="num">${pct(shShow, 1)}</td>
        <td class="num">${fmt(a.pass_lane_clearance, 2)}</td>
        <td class="num">${fmt(a.shot_lane_clearance, 2)}</td>
      </tr>`;
    }).join("");

    drawRinkAndSurface(fr);
    drawTimeline(g);
  }

  function renderCounterfactuals(g) {
    const cf = g.counterfactuals || {};
    const am = cf.attacker_movement || [];
    const dr = cf.defender_reposition || [];
    const drm = cf.defender_removal || [];
    const el = document.getElementById("cf-content");
    if (!am.length && !dr.length && !drm.length) {
      el.innerHTML = '<p style="color:var(--muted);font-size:12px;">No counterfactual diagnostics attached for this goal.</p>';
      return;
    }
    let html = "";
    if (am.length) {
      html += `<h4 style="margin:6px 0;font-size:12.5px;">Attacker Frozen Movement (t = ${am[0].t_anchor_s ?? -2.0}s)</h4>
        <div class="table-scroll" style="max-height:170px;margin-bottom:8px;"><table>
          <thead><tr><th>Player</th><th class="num">Disp(ft)</th><th class="num">&Delta;Team O<sub>A</sub></th><th class="num">&Delta;Self O<sub>i</sub></th><th class="num">&Delta;Teammate Spill</th><th class="num">&Delta;B<sub>A</sub>(Slot)</th></tr></thead>
          <tbody>${am.map((r) => `<tr>
            <td>${esc(r.player_name)} ${r.is_scorer ? '<span class="badge carrier">Scorer</span>' : ''}</td>
            <td class="num">${fmt(r.displacement_ft, 1)}</td>
            <td class="num">${fmt(r.delta_team_O_movement, 4)}</td>
            <td class="num">${fmt(r.delta_self_O_movement, 4)}</td>
            <td class="num">${fmt(r.delta_teammate_O_spillover, 4)}</td>
            <td class="num">${fmt(r.delta_team_B_slot_movement, 4)}</td>
          </tr>`).join("")}</tbody></table></div>`;
    }
    if (dr.length) {
      html += `<h4 style="margin:6px 0;font-size:12.5px;">Defender Repositioning (t = ${dr[0].t_anchor_s ?? -2.0}s)</h4>
        <div class="table-scroll" style="max-height:170px;margin-bottom:8px;"><table>
          <thead><tr><th>Defender</th><th class="num">Disp(ft)</th><th class="num">&Delta;Opp O<sub>A</sub></th><th class="num">&Delta;Opp B<sub>A</sub>(OZ)</th><th class="num">&Delta;Opp B<sub>A</sub>(Slot)</th></tr></thead>
          <tbody>${dr.map((r) => `<tr>
            <td>${esc(r.defender_name)}</td>
            <td class="num">${fmt(r.displacement_ft, 1)}</td>
            <td class="num">${fmt(r.delta_opp_O_reposition, 4)}</td>
            <td class="num">${fmt(r.delta_opp_B_oz_reposition, 4)}</td>
            <td class="num">${fmt(r.delta_opp_B_slot_reposition, 4)}</td>
          </tr>`).join("")}</tbody></table></div>`;
    }
    if (drm.length) {
      html += `<h4 style="margin:6px 0;font-size:12.5px;">Defender Removal (t = ${drm[0].eval_seconds_to_shot ?? 0.0}s)</h4>
        <div class="table-scroll" style="max-height:170px;"><table>
          <thead><tr><th>Defender</th><th class="num">O<sub>A</sub> Actual</th><th class="num">O<sub>A</sub> w/o Def</th><th class="num">O<sub>A</sub> Prevented</th><th class="num">B<sub>A</sub>(Slot) Prev.</th></tr></thead>
          <tbody>${drm.map((r) => `<tr>
            <td>${esc(r.defender_name)}</td>
            <td class="num">${fmt(r.O_attack_actual, 4)}</td>
            <td class="num">${fmt(r.O_attack_without_d, 4)}</td>
            <td class="num">${fmt(r.opp_O_prevented_by_presence, 4)}</td>
            <td class="num">${fmt(r.opp_B_slot_prevented, 4)}</td>
          </tr>`).join("")}</tbody></table></div>`;
    }
    el.innerHTML = html;
  }

  // Tab 1 event handlers
  elStratum.addEventListener("change", () => applyGoalFilters());
  elTeam.addEventListener("change", () => applyGoalFilters());
  elGoalSelect.addEventListener("change", () => selectGoal(Number(elGoalSelect.value)));
  elSlider.addEventListener("input", () => {
    stopPlayback();
    state.frameIdx = Number(elSlider.value);
    renderFrame();
  });
  document.getElementById("btn-prev").addEventListener("click", () => {
    stopPlayback();
    state.frameIdx = Math.max(0, state.frameIdx - 1);
    renderFrame();
  });
  document.getElementById("btn-next").addEventListener("click", () => {
    const g = currentGoal();
    if (!g) return;
    stopPlayback();
    state.frameIdx = Math.min(g.frames.length - 1, state.frameIdx + 1);
    renderFrame();
  });
  elPlayBtn.addEventListener("click", () => {
    const g = currentGoal();
    if (!g || !g.frames.length) return;
    if (state.playing) {
      stopPlayback();
      return;
    }
    state.playing = true;
    elPlayBtn.textContent = "Pause";
    if (state.frameIdx >= g.frames.length - 1) state.frameIdx = 0;
    const ms = Number(document.getElementById("play-speed").value || 500);
    state.timer = setInterval(() => {
      const cur = currentGoal();
      if (!cur) return stopPlayback();
      state.frameIdx = (state.frameIdx + 1) % cur.frames.length;
      renderFrame();
    }, ms);
  });

  document.querySelectorAll("#surface-layer-btns button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#surface-layer-btns button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.layer = btn.dataset.layer;
      renderFrame();
    });
  });
  document.querySelectorAll("#view-zoom-btns button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#view-zoom-btns button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.zoom = btn.dataset.zoom;
      renderFrame();
    });
  });

  // Timeline click-to-jump
  timeCanvas.addEventListener("click", (e) => {
    const g = currentGoal();
    if (!g || !g.frames.length) return;
    const rect = timeCanvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (timeCanvas.width / rect.width);
    const padL = 46, padR = 46;
    const frac = Math.max(0, Math.min(1, (px - padL) / (timeCanvas.width - padL - padR)));
    const targetT = -(S.stats?.window_s ?? DATA.stats?.window_s ?? 5.0) * (1 - frac);
    let bestIdx = 0, bestDiff = Infinity;
    g.frames.forEach((f, i) => {
      const d = Math.abs((f.seconds_to_shot ?? 0) - targetT);
      if (d < bestDiff) { bestDiff = d; bestIdx = i; }
    });
    stopPlayback();
    state.frameIdx = bestIdx;
    renderFrame();
  });

  // Canvas hover tooltip
  rinkCanvas.addEventListener("mousemove", (e) => {
    const g = currentGoal();
    if (!g) return;
    const fr = g.frames[state.frameIdx];
    if (!fr) return;
    const rect = rinkCanvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (rinkCanvas.width / rect.width);
    const py = (e.clientY - rect.top) * (rinkCanvas.height / rect.height);
    const map = getCoordMapper();
    const [ix, iy] = map.toIce(px, py);
    if (ix < -100 || ix > 100 || iy < -42.5 || iy > 42.5) {
      tooltip.style.display = "none";
      return;
    }
    let text = `x=${ix.toFixed(1)}, y=${iy.toFixed(1)}`;
    // Find nearest grid cell in shootable OZ
    const gx = DATA.grid.x, gy = DATA.grid.y, gq = DATA.grid.q, gc = fr.c_oz;
    let bestI = -1, bestD = 3.6;
    for (let i = 0; i < gx.length; i++) {
      const d = Math.max(Math.abs(gx[i] - ix), Math.abs(gy[i] - iy));
      if (d <= 2.5 && d < bestD) { bestD = d; bestI = i; }
    }
    if (bestI >= 0) {
      const qv = gq[bestI], cv = gc[bestI] ?? 0;
      text += ` | q=${qv.toFixed(3)} C<sub>A</sub>=${cv.toFixed(3)} C&middot;q=${(qv * cv).toFixed(4)}`;
    }
    tooltip.innerHTML = text;
    tooltip.style.left = `${Math.min(e.offsetX + 12, rinkCanvas.clientWidth - 220)}px`;
    tooltip.style.top = `${Math.max(8, e.offsetY - 26)}px`;
    tooltip.style.display = "block";
  });
  rinkCanvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });

  // --- TAB 3: LEADERBOARDS ---
  window.jumpToGoal = (goalKey) => {
    elStratum.value = "";
    elTeam.value = "";
    applyGoalFilters(goalKey);
    document.querySelector('.tab-btn[data-tab="tab-playback"]').click();
  };

  const lbState = {
    teamSort: { key: S.hasTeamWeight ? "B_attack_shootable_oz_ps_team_own" : "B_attack_shootable_oz_mean", dir: 1 },
    playerSort: { key: S.hasPlayerMl ? "O_i_ml_mean" : "O_i_heur_mean", dir: -1 },
    playerTeam: "ALL",
    prevSupportPreset: "high_support",
  };

  const quadState = {
    view: "team_ga",
    xMetric: S.hasTeamWeight ? "B_attack_shootable_oz_ps_team_own" : "B_attack_shootable_oz_mean",
    points: [],
    hoveredIdx: -1,
    selectedSearch: "",
  };

  function populateLbPlayerTeamOptions() {
    const sel = document.getElementById("lb-player-team");
    const teams = Array.from(
      new Set(
        S.playerRowsAll
          .map((r) => S.teamAbbrevs[String(r.team_id)] || String(r.team_id || ""))
          .filter(Boolean)
      )
    ).sort();
    sel.innerHTML = '<option value="ALL">All Teams</option>'
      + teams.map((ab) => `<option value="${esc(ab)}">${esc(ab)}</option>`).join("");
    if (teams.includes(lbState.playerTeam)) sel.value = lbState.playerTeam;
    else {
      lbState.playerTeam = "ALL";
      sel.value = "ALL";
    }
  }

  function ciCell(mean, lo, hi, d = 4) {
    if (mean === null || mean === undefined) return "—";
    if (lo === null || lo === undefined || hi === null || hi === undefined) return Number(mean).toFixed(d);
    return `${Number(mean).toFixed(d)}<span class="ci-sub">[${fmt(lo, d)}, ${fmt(hi, d)}]</span>`;
  }

  function passesPlayerSupport(r, stratum, preset) {
    if (preset === "all") return true;
    if (preset === "high_support" && stratum === "5v5_goalies" && S.hasPlayerAllplay) {
      return Number(r.n_goals ?? 0) >= 25 && Number(r.toi_5v5_min ?? 0) >= 300;
    }
    return Boolean(r.meets_min_support);
  }

  function populateQuadXOptions() {
    const sel = document.getElementById("quad-x-metric");
    const v = quadState.view;
    const opts = [];
    if (v === "team_ga") {
      if (S.hasTeamWeight) opts.push(["B_attack_shootable_oz_ps_team_own", "PS Team-Own Bₐ(OZ) [Recommended]"]);
      opts.push(["B_attack_shootable_oz_mean", "Raw Bₐ(OZ)"]);
      if (S.hasTeamWeight) {
        opts.push(["B_attack_shootable_oz_ipw_c03", "IPW c=0.03 Bₐ(OZ)"]);
        opts.push(["B_attack_shootable_oz_ps_league_std", "PS League-Std Bₐ(OZ)"]);
      }
    } else if (v === "team_gf") {
      if (S.hasTeamMl) opts.push(["O_attack_ml_mean", "Oₐ (ML OOF)"]);
      if (S.hasTeamWeight) opts.push(["B_attack_shootable_oz_ps_team_own", "PS Team-Own Bₐ(OZ)"]);
      opts.push(["B_attack_shootable_oz_mean", "Raw Bₐ(OZ)"]);
      if (S.hasTeamWeight) {
        opts.push(["B_attack_shootable_oz_ipw_c03", "IPW c=0.03 Bₐ(OZ)"]);
        opts.push(["B_attack_shootable_oz_ps_league_std", "PS League-Std Bₐ(OZ)"]);
      }
    } else if (v === "player_att") {
      if (S.hasPlayerMl) opts.push(["O_i_ml_mean", "Oᵢ (ML OOF)"]);
      opts.push(["B_i_shootable_oz_mean", "Bᵢ (Shootable OZ)"]);
    } else {
      opts.push(["B_i_shootable_oz_mean", "Bᵢ (Shootable OZ — Space Denied)"]);
    }
    const prev = quadState.xMetric;
    sel.innerHTML = opts.map(([k, lbl]) => `<option value="${k}">${lbl}</option>`).join("");
    if (opts.some(([k]) => k === prev)) sel.value = prev;
    else {
      quadState.xMetric = opts[0][0];
      sel.value = quadState.xMetric;
    }
  }

  function medianVal(arr) {
    if (!arr.length) return 0;
    const s = arr.slice().sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
  }

  function drawQuadrant() {
    const stratum = document.getElementById("lb-stratum").value;
    const preset = document.getElementById("lb-support-preset").value;
    const exclGoalies = document.getElementById("lb-exclude-goalies").checked;
    const pTeam = document.getElementById("lb-player-team")?.value || "ALL";
    const qBody = document.getElementById("quad-body");
    const qUnavail = document.getElementById("quad-unavailable");
    const isTeamView = quadState.view === "team_ga" || quadState.view === "team_gf";
    const avail = stratum === "5v5_goalies" && (isTeamView ? S.hasTeamAllplay : S.hasPlayerAllplay);
    qBody.style.display = avail ? "block" : "none";
    qUnavail.style.display = avail ? "none" : "block";
    if (!avail) {
      quadState.points = [];
      return;
    }

    const xKey = quadState.xMetric;
    const isDef = quadState.view === "team_ga" || quadState.view === "player_def";
    let pts = [];
    let yLabel = "";
    let colorLabel = "";
    let quadLabels = [];
    let subText = "";

    if (quadState.view === "team_ga") {
      yLabel = "All-Play 5v5 GA/60";
      colorLabel = "GSAx (xGA - GA)";
      subText = "Team Defense Collider: lower X = tighter space allowed; lower Y = fewer 5v5 GA/60; emerald = goalie GSAx > 0.";
      quadLabels = [
        "Leaky Goaltending / Non-Spatial",
        "Structural Coverage Breakdowns",
        "Tight Spatial Defense",
        "Goalie Bailing Out Loose Coverage",
      ];
      pts = S.teamRowsAll
        .filter((r) => r.stratum === "5v5_goalies" && r.role === "goals_against" && r[xKey] !== null && r[xKey] !== undefined && r.goals_per_60_5v5 !== null)
        .map((r) => ({
          label: S.teamAbbrevs[String(r.team_id)] || String(r.team_id),
          searchKey: S.teamAbbrevs[String(r.team_id)] || String(r.team_id),
          x: Number(r[xKey]),
          y: Number(r.goals_per_60_5v5),
          c: Number(r.pbp_goals_vs_xG ?? 0),
          ciLow: r[xKey + "_ci_low"] ?? r.B_attack_shootable_oz_ci_low,
          ciHigh: r[xKey + "_ci_high"] ?? r.B_attack_shootable_oz_ci_high,
          toi: r.toi_5v5_min,
          goals: r.metric_usable_count,
          showLabel: true,
        }));
    } else if (quadState.view === "team_gf") {
      yLabel = "All-Play 5v5 GF/60";
      colorLabel = "Finishing (GF - xGF)";
      subText = "Team Offense: higher X = stronger buildup threat/space; higher Y = higher 5v5 GF/60; emerald = finishing above xGF.";
      quadLabels = [
        "Opportunistic / Hot Finishing",
        "High Creation + Strong Finishing",
        "Low Creation & Low Output",
        "High Creation / Cold Finishing",
      ];
      pts = S.teamRowsAll
        .filter((r) => r.stratum === "5v5_goalies" && r.role === "goals_for" && r[xKey] !== null && r[xKey] !== undefined && r.goals_per_60_5v5 !== null)
        .map((r) => ({
          label: S.teamAbbrevs[String(r.team_id)] || String(r.team_id),
          searchKey: S.teamAbbrevs[String(r.team_id)] || String(r.team_id),
          x: Number(r[xKey]),
          y: Number(r.goals_per_60_5v5),
          c: Number(r.pbp_goals_vs_xG ?? 0),
          ciLow: r[xKey + "_ci_low"] ?? r.B_attack_shootable_oz_ci_low,
          ciHigh: r[xKey + "_ci_high"] ?? r.B_attack_shootable_oz_ci_high,
          toi: r.toi_5v5_min,
          goals: r.metric_usable_count,
          showLabel: true,
        }));
    } else if (quadState.view === "player_att") {
      yLabel = "All-Play On-Ice GF/60";
      colorLabel = "Oᵢ (ML) Share (Finisher vs Playmaker)";
      subText = "Attacking Skaters: X = individual threat/space, Y = on-ice 5v5 GF/60, color = finisher share (cyan/emerald = primary shooter, amber = lower share). Click any dot to filter table.";
      quadLabels = [
        "Line-Driven Results / Lower Share",
        "High Threat + High On-Ice GF/60",
        "Depth / Low-Event Minutes",
        "High Threat / Cold Team Finishing",
      ];
      pts = S.playerRowsAll
        .filter((r) => {
          const ab = S.teamAbbrevs[String(r.team_id)] || String(r.team_id);
          return r.stratum === "5v5_goalies"
            && r.role === "attacking_buildup"
            && (!exclGoalies || !r.is_goalie)
            && (pTeam === "ALL" || ab === pTeam)
            && passesPlayerSupport(r, "5v5_goalies", preset)
            && r[xKey] !== null && r[xKey] !== undefined && r.on_ice_goals_per_60 !== null;
        })
        .map((r) => ({
          label: `${r.player_name} (${S.teamAbbrevs[String(r.team_id)] || r.team_id})`,
          shortLabel: String(r.player_name).split(" ").slice(-1)[0],
          searchKey: r.player_name,
          x: Number(r[xKey]),
          y: Number(r.on_ice_goals_per_60),
          c: Number(r.O_i_ml_share_mean ?? 0.2),
          ciLow: r[xKey === "O_i_ml_mean" ? "O_i_ml_ci_low" : "B_i_shootable_oz_ci_low"],
          ciHigh: r[xKey === "O_i_ml_mean" ? "O_i_ml_ci_high" : "B_i_shootable_oz_ci_high"],
          toi: r.toi_5v5_min,
          goals: r.n_goals,
          share: r.O_i_ml_share_mean,
          showLabel: pTeam !== "ALL",
        }));
    } else {
      yLabel = "All-Play On-Ice GA/60";
      colorLabel = "On-Ice GSAx (xGA - GA)";
      subText = "Defending Skaters (SIGN FLIP): higher X (B<sub>i</sub>) = MORE OZ space controlled/denied (better); lower Y = fewer on-ice GA/60. Click any dot to filter table.";
      quadLabels = [
        "Coverage Breakdowns",
        "Good Spacing / Weak Goaltending or Execution",
        "Goalie Bailing Out Coverage",
        "Tight Positioning + Strong Results",
      ];
      pts = S.playerRowsAll
        .filter((r) => {
          const ab = S.teamAbbrevs[String(r.team_id)] || String(r.team_id);
          return r.stratum === "5v5_goalies"
            && r.role === "defending_buildup"
            && (!exclGoalies || !r.is_goalie)
            && (pTeam === "ALL" || ab === pTeam)
            && passesPlayerSupport(r, "5v5_goalies", preset)
            && r[xKey] !== null && r[xKey] !== undefined && r.on_ice_goals_per_60 !== null;
        })
        .map((r) => ({
          label: `${r.player_name} (${S.teamAbbrevs[String(r.team_id)] || r.team_id})`,
          shortLabel: String(r.player_name).split(" ").slice(-1)[0],
          searchKey: r.player_name,
          x: Number(r[xKey]),
          y: Number(r.on_ice_goals_per_60),
          c: Number(r.on_ice_goals_vs_xG ?? 0),
          ciLow: r.B_i_shootable_oz_ci_low,
          ciHigh: r.B_i_shootable_oz_ci_high,
          toi: r.toi_5v5_min,
          goals: r.n_goals,
          showLabel: pTeam !== "ALL",
        }));
    }

    document.getElementById("quad-subtitle").innerHTML = subText;
    const canvas = document.getElementById("quadrant-canvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!pts.length) {
      quadState.points = [];
      ctx.fillStyle = "#93a4c3";
      ctx.font = "14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No points match active filters for this quadrant view.", w / 2, h / 2);
      return;
    }

    const pad = { l: 64, r: 28, t: 32, b: 44 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const xMinRaw = Math.min(...xs), xMaxRaw = Math.max(...xs);
    const yMinRaw = Math.min(...ys), yMaxRaw = Math.max(...ys);
    const xPad = Math.max((xMaxRaw - xMinRaw) * 0.12, 0.0005);
    const yPad = Math.max((yMaxRaw - yMinRaw) * 0.14, 0.15);
    const xMin = xMinRaw - xPad, xMax = xMaxRaw + xPad;
    const yMin = Math.max(0, yMinRaw - yPad), yMax = yMaxRaw + yPad;

    const toPxX = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const toPxY = (y) => pad.t + ph * (1 - (y - yMin) / (yMax - yMin));

    const medX = medianVal(xs);
    const medY = medianVal(ys);
    const mx = toPxX(medX);
    const my = toPxY(medY);

    // Subtle quadrant tints (good quadrant tinted emerald, bad quadrant tinted rose)
    const tint = (rx, ry, rw, rh, col) => {
      ctx.fillStyle = col;
      ctx.fillRect(rx, ry, rw, rh);
    };
    if (quadState.view === "team_ga") {
      tint(pad.l, pad.t, mx - pad.l, my - pad.t, "rgba(245, 158, 11, 0.05)");
      tint(mx, pad.t, pad.l + pw - mx, my - pad.t, "rgba(239, 68, 68, 0.07)");
      tint(pad.l, my, mx - pad.l, pad.t + ph - my, "rgba(16, 185, 129, 0.08)");
      tint(mx, my, pad.l + pw - mx, pad.t + ph - my, "rgba(56, 189, 248, 0.05)");
    } else if (quadState.view === "player_def") {
      tint(pad.l, pad.t, mx - pad.l, my - pad.t, "rgba(239, 68, 68, 0.07)");
      tint(mx, pad.t, pad.l + pw - mx, my - pad.t, "rgba(245, 158, 11, 0.05)");
      tint(pad.l, my, mx - pad.l, pad.t + ph - my, "rgba(56, 189, 248, 0.05)");
      tint(mx, my, pad.l + pw - mx, pad.t + ph - my, "rgba(16, 185, 129, 0.08)");
    } else {
      tint(pad.l, pad.t, mx - pad.l, my - pad.t, "rgba(56, 189, 248, 0.05)");
      tint(mx, pad.t, pad.l + pw - mx, my - pad.t, "rgba(16, 185, 129, 0.08)");
      tint(pad.l, my, mx - pad.l, pad.t + ph - my, "rgba(239, 68, 68, 0.06)");
      tint(mx, my, pad.l + pw - mx, pad.t + ph - my, "rgba(245, 158, 11, 0.05)");
    }

    // Frame & median crosshairs
    ctx.strokeStyle = "#253558";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(mx, pad.t); ctx.lineTo(mx, pad.t + ph);
    ctx.moveTo(pad.l, my); ctx.lineTo(pad.l + pw, my);
    ctx.stroke();
    ctx.restore();

    // Quadrant labels
    ctx.font = "700 11px sans-serif";
    ctx.fillStyle = "rgba(226, 232, 240, 0.72)";
    ctx.textAlign = "left";
    ctx.fillText(quadLabels[0], pad.l + 8, pad.t + 16);
    ctx.fillText(quadLabels[2], pad.l + 8, pad.t + ph - 8);
    ctx.textAlign = "right";
    ctx.fillText(quadLabels[1], pad.l + pw - 8, pad.t + 16);
    ctx.fillText(quadLabels[3], pad.l + pw - 8, pad.t + ph - 8);

    // Axis ticks & titles
    ctx.fillStyle = "#93a4c3";
    ctx.font = "10.5px monospace";
    ctx.textAlign = "right";
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      const yv = yMin + f * (yMax - yMin);
      const yp = toPxY(yv);
      ctx.fillText(yv.toFixed(2), pad.l - 6, yp + 3);
    });
    ctx.textAlign = "center";
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      const xv = xMin + f * (xMax - xMin);
      const xp = toPxX(xv);
      ctx.fillText(xv.toFixed(4), xp, pad.t + ph + 15);
    });
    ctx.font = "600 11.5px sans-serif";
    ctx.fillStyle = "#cbd5e1";
    const xSelEl = document.getElementById("quad-x-metric");
    const xTitle = xSelEl.options[xSelEl.selectedIndex]?.textContent || xKey;
    ctx.fillText(xTitle, pad.l + pw / 2, h - 8);
    ctx.save();
    ctx.translate(16, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    // Color mapper
    const cs = pts.map((p) => p.c);
    const cMin = Math.min(...cs), cMax = Math.max(...cs);
    const dotColor = (cVal) => {
      if (quadState.view === "player_att") {
        const u = cMax > cMin ? (cVal - cMin) / (cMax - cMin) : 0.5;
        const r = Math.round(245 - u * (245 - 52));
        const g = Math.round(158 + u * (211 - 158));
        const b = Math.round(11 + u * (153 - 11));
        return `rgb(${r},${g},${b})`;
      }
      const mag = Math.max(Math.abs(cMin), Math.abs(cMax), 5);
      const u = Math.max(-1, Math.min(1, cVal / mag));
      if (u >= 0) {
        const t = Math.pow(u, 0.75);
        return `rgb(${Math.round(148 - 96 * t)},${Math.round(163 + 48 * t)},${Math.round(184 - 31 * t)})`;
      }
      const t = Math.pow(-u, 0.75);
      return `rgb(${Math.round(148 + 96 * t)},${Math.round(163 - 100 * t)},${Math.round(184 - 90 * t)})`;
    };

    // Flag extreme player outliers to label cleanly
    if (!isTeamView) {
      const xSpan = Math.max(xMax - xMin, 1e-6);
      const ySpan = Math.max(yMax - yMin, 1e-6);
      pts.forEach((p) => {
        p._dist = Math.hypot((p.x - medX) / xSpan, (p.y - medY) / ySpan);
      });
      pts.slice().sort((a, b) => b._dist - a._dist).slice(0, 10).forEach((p) => { p.showLabel = true; });
    }

    const activeSearch = document.getElementById("lb-search").value.trim().toLowerCase();
    quadState.points = pts.map((p) => {
      const px = toPxX(p.x);
      const py = toPxY(p.y);
      const isMatch = activeSearch && p.searchKey.toLowerCase().includes(activeSearch);
      return { ...p, px, py, r: isTeamView ? 6.5 : 4.5, isMatch };
    });

    quadState.points.forEach((p, idx) => {
      const isHov = idx === quadState.hoveredIdx;
      ctx.beginPath();
      ctx.arc(p.px, p.py, isHov || p.isMatch ? p.r + 2.5 : p.r, 0, 2 * Math.PI);
      ctx.fillStyle = dotColor(p.c);
      ctx.fill();
      ctx.lineWidth = isHov || p.isMatch ? 2.2 : 1.1;
      ctx.strokeStyle = isHov || p.isMatch ? "#f8fafc" : "#0b1220";
      ctx.stroke();

      if (p.showLabel || isHov || p.isMatch) {
        ctx.font = isHov || p.isMatch ? "700 11px sans-serif" : "600 10px sans-serif";
        ctx.fillStyle = isHov || p.isMatch ? "#ffffff" : "#e2e8f0";
        ctx.textAlign = "left";
        ctx.fillText(p.shortLabel || p.label, p.px + p.r + 4, p.py + 3);
      }
    });

    const leg = document.getElementById("quad-legend");
    if (quadState.view === "player_att") {
      leg.innerHTML = `<span><span class="swatch" style="background:#34d399;"></span>High <code>O<sub>i</sub><sup>ML</sup></code> Share (Primary Finisher)</span>
        <span><span class="swatch" style="background:#f59e0b;"></span>Lower <code>O<sub>i</sub><sup>ML</sup></code> Share (Playmaker / Space Driver)</span>
        <span>Dashed lines = sample medians (X=${medX.toFixed(4)}, Y=${medY.toFixed(2)}) &bull; ${pts.length} plotted</span>`;
    } else {
      leg.innerHTML = `<span><span class="swatch" style="background:#34d399;"></span>Positive ${esc(colorLabel)}</span>
        <span><span class="swatch" style="background:#f43f5e;"></span>Negative ${esc(colorLabel)}</span>
        <span>Dashed lines = sample medians (X=${medX.toFixed(4)}, Y=${medY.toFixed(2)}) &bull; ${pts.length} plotted &bull; ${isDef ? "Note: " + (quadState.view === "team_ga" ? "lower team B<sub>A</sub> = tighter defense" : "SIGN FLIP: higher defender B<sub>i</sub> = tighter coverage") : "Higher X = stronger buildup"}</span>`;
    }
  }

  const quadCanvas = document.getElementById("quadrant-canvas");
  const quadTip = document.getElementById("quad-tooltip");
  quadCanvas.addEventListener("mousemove", (e) => {
    if (!quadState.points.length) { quadTip.style.display = "none"; return; }
    const rect = quadCanvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (quadCanvas.width / rect.width);
    const py = (e.clientY - rect.top) * (quadCanvas.height / rect.height);
    let bestIdx = -1, bestD = 14;
    quadState.points.forEach((p, i) => {
      const d = Math.hypot(p.px - px, p.py - py);
      if (d < bestD) { bestD = d; bestIdx = i; }
    });
    if (bestIdx !== quadState.hoveredIdx) {
      quadState.hoveredIdx = bestIdx;
      drawQuadrant();
    }
    if (bestIdx >= 0) {
      const p = quadState.points[bestIdx];
      const ciTxt = (p.ciLow !== null && p.ciLow !== undefined) ? ` [${fmt(p.ciLow, 4)}, ${fmt(p.ciHigh, 4)}]` : "";
      const cName = quadState.view === "player_att" ? "Share" : (quadState.view === "team_gf" ? "GF-xGF" : "GSAx");
      const cTxt = quadState.view === "player_att" ? pct(p.c, 1) : fmt(p.c, 1);
      quadTip.innerHTML = `<strong>${esc(p.label)}</strong><br>X=${fmt(p.x, 4)}${ciTxt}<br>Y=${fmt(p.y, 2)} /60 | ${cName}=${cTxt}<br>Goals=${p.goals ?? "—"} | 5v5 TOI=${fmt(p.toi, 0)}m`;
      quadTip.style.left = `${Math.min(e.offsetX + 14, quadCanvas.clientWidth - 230)}px`;
      quadTip.style.top = `${Math.max(8, e.offsetY - 40)}px`;
      quadTip.style.display = "block";
    } else {
      quadTip.style.display = "none";
    }
  });
  quadCanvas.addEventListener("mouseleave", () => {
    quadTip.style.display = "none";
    if (quadState.hoveredIdx !== -1) {
      quadState.hoveredIdx = -1;
      drawQuadrant();
    }
  });
  quadCanvas.addEventListener("click", (e) => {
    if (!quadState.points.length) return;
    const rect = quadCanvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (quadCanvas.width / rect.width);
    const py = (e.clientY - rect.top) * (quadCanvas.height / rect.height);
    let bestIdx = -1, bestD = 14;
    quadState.points.forEach((p, i) => {
      const d = Math.hypot(p.px - px, p.py - py);
      if (d < bestD) { bestD = d; bestIdx = i; }
    });
    if (bestIdx >= 0) {
      const p = quadState.points[bestIdx];
      const searchEl = document.getElementById("lb-search");
      if (searchEl.value.trim().toLowerCase() === String(p.searchKey).toLowerCase()) {
        searchEl.value = "";
        document.getElementById("quad-clear-filter").style.display = "none";
      } else {
        searchEl.value = p.searchKey;
        document.getElementById("quad-clear-filter").style.display = "inline-block";
      }
      renderLeaderboards();
    }
  });
  document.getElementById("quad-clear-filter").addEventListener("click", () => {
    document.getElementById("lb-search").value = "";
    document.getElementById("quad-clear-filter").style.display = "none";
    renderLeaderboards();
  });
  document.getElementById("quad-view").addEventListener("change", (e) => {
    quadState.view = e.target.value;
    if (quadState.view === "team_ga") document.getElementById("lb-team-role").value = "goals_against";
    if (quadState.view === "team_gf") document.getElementById("lb-team-role").value = "goals_for";
    if (quadState.view === "player_att") document.getElementById("lb-player-role").value = "attacking_buildup";
    if (quadState.view === "player_def") document.getElementById("lb-player-role").value = "defending_buildup";
    populateQuadXOptions();
    renderLeaderboards();
  });
  document.getElementById("quad-x-metric").addEventListener("change", (e) => {
    quadState.xMetric = e.target.value;
    drawQuadrant();
  });

  function renderLeaderboards() {
    const stratum = document.getElementById("lb-stratum").value;
    const teamRole = document.getElementById("lb-team-role").value;
    const playerRole = document.getElementById("lb-player-role").value;
    const preset = document.getElementById("lb-support-preset").value;
    const qStr = document.getElementById("lb-search").value.trim().toLowerCase();
    const qTeam = (document.getElementById("lb-team-search")?.value || "").trim().toLowerCase();
    const qPlayer = (document.getElementById("lb-player-search")?.value || "").trim().toLowerCase();
    const pTeam = document.getElementById("lb-player-team")?.value || "ALL";
    const exclGoalies = document.getElementById("lb-exclude-goalies").checked;
    const is5v5 = stratum === "5v5_goalies";

    document.getElementById("quad-clear-filter").style.display = qStr ? "inline-block" : "none";

    const warnEl = document.getElementById("lb-warning");
    if (stratum === "all_situations") {
      warnEl.innerHTML = '<span class="badge warn">Unstratified Pooled View (all_situations): mixes 5v5, PP, SH, OT, and empty-net situations. Prefer stratified rows for comparison.</span>';
    } else if (!is5v5 && preset === "high_support") {
      warnEl.innerHTML = '<span class="badge">Population: observed_goal_buildups_only — Non-5v5 stratum uses Standard min-support threshold (&ge;5 goals) because 5v5 TOI filter applies only to 5v5_goalies.</span>';
    } else {
      warnEl.innerHTML = '<span class="badge">Population: observed_goal_buildups_only — denominators show exact usable vs excluded counts.</span>';
    }

    const cautionEl = document.getElementById("lb-caution-box");
    const defFocus = teamRole === "goals_against" || playerRole === "defending_buildup";
    cautionEl.innerHTML = `<strong>Collider &amp; Sign-Flip Caution${defFocus ? " (Active Defensive View)" : ""}:</strong>
      <strong>(a) Sign Flip:</strong> Team <code>goals_against</code> <code>B<sub>A</sub>(OZ)</code> measures attacking ice allowed (<strong>lower = better</strong>), whereas skater <code>defending_buildup</code> <code>B<sub>i</sub>(OZ)</code> measures defensive space controlled/denied (<strong>higher = better</strong>).
      <strong>(b) Collider Conditioning:</strong> Tracking clips omit saves and missed shots — always read <code>B<sub>A</sub></code> / <code>B<sub>i</sub></code> alongside <strong>All-Play 5v5 <code>GA/60</code> (<code>GF/60</code>)</strong>, <strong><code>GSAx = xGA - GA</code></strong>, and <strong>Play-Context-Reweighted (<code>PS_team_own</code> / <code>IPW_c03</code>)</strong> estimates.`;

    // Team table
    const tFiltered = S.teamRowsAll.filter((r) => {
      if (r.stratum !== stratum || r.role !== teamRole) return false;
      if (preset !== "all" && !r.meets_min_support) return false;
      const ab = (S.teamAbbrevs[String(r.team_id)] || String(r.team_id)).toLowerCase();
      const sb = String(r.style_badge || "").toLowerCase();
      if (qStr && !ab.includes(qStr) && !sb.includes(qStr)) return false;
      if (qTeam && !ab.includes(qTeam) && !sb.includes(qTeam)) return false;
      return true;
    });
    const ts = lbState.teamSort;
    tFiltered.sort((a, b) => {
      const abA = S.teamAbbrevs[String(a.team_id)] || String(a.team_id);
      const abB = S.teamAbbrevs[String(b.team_id)] || String(b.team_id);
      if (ts.key === "team_id") {
        return abA.localeCompare(abB) * ts.dir;
      }
      const av = a[ts.key] ?? (ts.dir === -1 ? -Infinity : Infinity);
      const bv = b[ts.key] ?? (ts.dir === -1 ? -Infinity : Infinity);
      if (av !== bv) return av < bv ? -1 * ts.dir : 1 * ts.dir;
      return abA.localeCompare(abB);
    });
    document.getElementById("team-count-badge").textContent = `${tFiltered.length} teams`;

    const showTeamB = is5v5 && S.hasTeamWeight;
    const showTeamC = is5v5 && S.hasTeamAllplay;
    const teamCols = [
      ["team_id", "Team", false, "id"],
      ["all_goals_count", "All", true, "id"],
      ["metric_usable_count", "Usable", true, "id"],
      ["excluded_goals_count", "Excl.", true, "id"],
      ["coverage_fraction", "Cov.", true, "id"],
      ["n_games", "Games", true, "id"],
      ["B_attack_shootable_oz_mean", "B<sub>A</sub> (OZ) [95% CI]", true, "a"],
      ...(S.hasTeamMl ? [["O_attack_ml_mean", "O<sub>A</sub> (ML) [95% CI]", true, "a"]] : []),
      ["avg_q_controlled_attack_shootable_oz_mean", "Avg q|C [95% CI]", true, "a"],
      ["B_attack_slot_mean", "B<sub>A</sub> (Slot) [95% CI]", true, "a"],
      ["C_attack_shootable_oz_mean", "C<sub>A</sub> (OZ)", true, "a"],
      ["O_attack_heur_mean", "O<sub>A</sub> (Heur)", true, "a"],
      ...(showTeamB ? [
        ["B_attack_shootable_oz_ps_team_own", "PS Team-Own B<sub>A</sub> [95% CI]", true, "b"],
        ["B_attack_shootable_oz_ipw_c03", "IPW c=0.03 B<sub>A</sub> [95% CI]", true, "b"],
        ["exposure_coupled_B_oz_ps_own", "Exp-Coupled B<sub>OZ</sub>", true, "b"],
        ["ess_ps_team_own", "ESS (PS/IPW)", true, "b"],
      ] : []),
      ...(showTeamC ? [
        ["toi_5v5_min", "5v5 TOI", true, "c"],
        ["goals_per_60_5v5", teamRole === "goals_against" ? "GA/60" : "GF/60", true, "c"],
        ["shots_per_60_5v5", "Shots/60", true, "c"],
        ["pbp_xG_per_60_5v5", teamRole === "goals_against" ? "xGA/60" : "xGF/60", true, "c"],
        ["pbp_goals_vs_xG", teamRole === "goals_against" ? "GSAx" : "GF-xGF", true, "c"],
      ] : []),
      ["_sample", "Review", false, "r"],
    ];

    const countGroup = (cols, grp) => cols.filter((c) => c[3] === grp).length;
    const tHead = document.querySelector("#team-lb-table thead");
    const tGrpRow = `<tr class="group-row">
      <th colspan="${countGroup(teamCols, "id")}">Team &amp; Denominators</th>
      <th class="grp-a" colspan="${countGroup(teamCols, "a")}">(A) Goal-Buildup Profile (Tracking, Conditional on Goals)</th>
      ${showTeamB ? `<th class="grp-b" colspan="${countGroup(teamCols, "b")}">(B) Play-Context-Reweighted (PBP-Adjusted, Non-Goal Tracking Unobserved)</th>` : ""}
      ${showTeamC ? `<th class="grp-c" colspan="${countGroup(teamCols, "c")}">(C) All-Play 5v5 Context (PBP + Shifts, Unconditional)</th>` : ""}
      <th colspan="1">Clip</th>
    </tr>`;
    const tColRow = `<tr class="col-row">${teamCols.map(([k, lbl, isNum]) => {
      const arrow = ts.key === k ? (ts.dir === -1 ? " ▼" : " ▲") : "";
      return `<th class="${isNum ? "num " : ""}${k !== "_sample" ? "sortable" : ""}" data-col="${k}">${lbl}${arrow}</th>`;
    }).join("")}</tr>`;
    tHead.innerHTML = tGrpRow + tColRow;
    tHead.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.dataset.col;
        const defDir = k === "team_id" ? 1 : -1;
        lbState.teamSort = { key: k, dir: ts.key === k ? -ts.dir : defDir };
        renderLeaderboards();
      });
    });

    document.querySelector("#team-lb-table tbody").innerHTML = tFiltered.map((r) => {
      const ab = S.teamAbbrevs[String(r.team_id)] || String(r.team_id);
      const gk = S.sampleGoalByTeam[r.team_id];
      const gsax = r.pbp_goals_vs_xG;
      const gsaxStyle = gsax !== null && gsax !== undefined ? (gsax >= 0 ? "color:#34d399;font-weight:700;" : "color:#fb7185;font-weight:700;") : "";
      return `<tr>
        <td><strong>${esc(ab)}</strong> <span style="color:var(--muted);">(${r.team_id})</span></td>
        <td class="num">${r.all_goals_count}</td>
        <td class="num">${r.metric_usable_count}</td>
        <td class="num">${r.excluded_goals_count}</td>
        <td class="num">${pct(r.coverage_fraction, 1)}</td>
        <td class="num">${r.n_games}</td>
        <td class="num">${ciCell(r.B_attack_shootable_oz_mean, r.B_attack_shootable_oz_ci_low, r.B_attack_shootable_oz_ci_high, 4)}</td>
        ${S.hasTeamMl ? `<td class="num">${ciCell(r.O_attack_ml_mean, r.O_attack_ml_ci_low, r.O_attack_ml_ci_high, 4)}</td>` : ""}
        <td class="num">${ciCell(r.avg_q_controlled_attack_shootable_oz_mean, r.avg_q_controlled_attack_shootable_oz_ci_low, r.avg_q_controlled_attack_shootable_oz_ci_high, 4)}</td>
        <td class="num">${ciCell(r.B_attack_slot_mean, r.B_attack_slot_ci_low, r.B_attack_slot_ci_high, 4)}</td>
        <td class="num">${fmt(r.C_attack_shootable_oz_mean, 3)}</td>
        <td class="num">${fmt(r.O_attack_heur_mean, 4)}</td>
        ${showTeamB ? `
          <td class="num">${ciCell(r.B_attack_shootable_oz_ps_team_own, r.B_attack_shootable_oz_ps_team_own_ci_low, r.B_attack_shootable_oz_ps_team_own_ci_high, 4)}</td>
          <td class="num">${ciCell(r.B_attack_shootable_oz_ipw_c03, r.B_attack_shootable_oz_ipw_c03_ci_low, r.B_attack_shootable_oz_ipw_c03_ci_high, 4)}</td>
          <td class="num">${fmt(r.exposure_coupled_B_oz_ps_own, 3)}</td>
          <td class="num">${fmt(r.ess_ps_team_own, 0)} / ${fmt(r.ess_ipw_c03, 0)}</td>
        ` : ""}
        ${showTeamC ? `
          <td class="num">${fmt(r.toi_5v5_min, 0)}m</td>
          <td class="num"><strong>${fmt(r.goals_per_60_5v5, 2)}</strong></td>
          <td class="num">${fmt(r.shots_per_60_5v5, 1)}</td>
          <td class="num">${fmt(r.pbp_xG_per_60_5v5, 2)}</td>
          <td class="num" style="${gsaxStyle}">${gsax !== null && gsax !== undefined ? (gsax >= 0 ? "+" : "") + Number(gsax).toFixed(1) : "—"}</td>
        ` : ""}
        <td>${gk ? `<button class="link-btn" onclick="jumpToGoal('${gk}')">Inspect Goal</button>` : "—"}</td>
      </tr>`;
    }).join("") || `<tr><td colspan="${teamCols.length}" style="color:var(--muted);">No team rows match filters.</td></tr>`;

    // Player table
    const pFiltered = S.playerRowsAll.filter((r) => {
      if (r.stratum !== stratum || r.role !== playerRole) return false;
      const abRaw = S.teamAbbrevs[String(r.team_id)] || String(r.team_id);
      if (pTeam !== "ALL" && abRaw !== pTeam) return false;
      if (!passesPlayerSupport(r, stratum, preset)) return false;
      if (exclGoalies && r.is_goalie) return false;
      const ab = abRaw.toLowerCase();
      const pn = String(r.player_name || "").toLowerCase();
      const pos = String(r.position_code || "").toLowerCase();
      if (qStr && !pn.includes(qStr) && !ab.includes(qStr) && !pos.includes(qStr)) return false;
      if (qPlayer && !pn.includes(qPlayer) && !ab.includes(qPlayer) && !pos.includes(qPlayer)) return false;
      return true;
    });
    const ps = lbState.playerSort;
    pFiltered.sort((a, b) => {
      const cmpLast = () => {
        const ka = playerLastNameKey(a.player_name);
        const kb = playerLastNameKey(b.player_name);
        const c = ka.localeCompare(kb);
        return c !== 0 ? c : String(a.player_name || "").localeCompare(String(b.player_name || ""));
      };
      if (ps.key === "player_name") return cmpLast() * ps.dir;
      if (ps.key === "team_id") {
        const abA = S.teamAbbrevs[String(a.team_id)] || String(a.team_id);
        const abB = S.teamAbbrevs[String(b.team_id)] || String(b.team_id);
        const c = abA.localeCompare(abB) * ps.dir;
        return c !== 0 ? c : cmpLast();
      }
      if (ps.key === "position_code") {
        const c = String(a.position_code || "").localeCompare(String(b.position_code || "")) * ps.dir;
        return c !== 0 ? c : cmpLast();
      }
      const av = a[ps.key] ?? (ps.dir === -1 ? -Infinity : Infinity);
      const bv = b[ps.key] ?? (ps.dir === -1 ? -Infinity : Infinity);
      if (av !== bv) return av < bv ? -1 * ps.dir : 1 * ps.dir;
      return cmpLast();
    });
    document.getElementById("player-count-badge").textContent = `${pFiltered.length} player-stints`;
    const lbTeamNote = document.getElementById("lb-player-team-note");
    if (pTeam !== "ALL") {
      lbTeamNote.textContent = preset === "all"
        ? `Showing all ${pFiltered.length} ${pTeam} players (including <150 min TOI)`
        : `Filtered to ${pTeam} (${preset})`;
    } else {
      lbTeamNote.textContent = "";
    }

    const showPlayerMl = S.hasPlayerMl && playerRole === "attacking_buildup";
    const showPlayerB = is5v5 && S.hasPlayerWeight;
    const showPlayerC = is5v5 && S.hasPlayerAllplay;
    const playerCols = [
      ["player_name", "Player", false, "id"],
      ["team_id", "Team", false, "id"],
      ["position_code", "Pos", false, "id"],
      ["n_goals", "Goals", true, "id"],
      ["n_games", "Games", true, "id"],
      ["total_observed_seconds", "Obs(s)", true, "id"],
      ["B_i_shootable_oz_mean", "B<sub>i</sub> (OZ) [95% CI]", true, "a"],
      ...(showPlayerMl ? [
        ["O_i_ml_mean", "O<sub>i</sub> (ML) [95% CI]", true, "a"],
        ["O_i_ml_share_mean", "ML Share [95% CI]", true, "a"],
        ["F_i_ml_mean", "F<sub>i</sub> (ML)", true, "a"],
      ] : []),
      ["B_i_slot_mean", "B<sub>i</sub> (Slot) [95% CI]", true, "a"],
      ["O_i_heur_mean", "O<sub>i</sub> (Heur)", true, "a"],
      ["q_i_heur_mean", "q<sub>i</sub>", true, "a"],
      ...(showPlayerB ? [
        ["on_ice_B_attack_ipw_c03", "On-Ice B<sub>A</sub> (IPW)", true, "b"],
        ["on_ice_O_attack_ipw_c03", "On-Ice O<sub>A</sub> (IPW)", true, "b"],
        ["ess_ipw_c03", "ESS (IPW/Str5)", true, "b"],
      ] : []),
      ...(showPlayerC ? [
        ["toi_5v5_min", "5v5 TOI", true, "c"],
        ["on_ice_goals_per_60", playerRole === "defending_buildup" ? "On-Ice GA/60" : "On-Ice GF/60", true, "c"],
        ["on_ice_xG_per_60", playerRole === "defending_buildup" ? "On-Ice xGA/60" : "On-Ice xGF/60", true, "c"],
        ["on_ice_goals_vs_xG", playerRole === "defending_buildup" ? "On-Ice GSAx" : "On-Ice GF-xGF", true, "c"],
      ] : []),
      ["_sample", "Review", false, "r"],
    ];
    const pHead = document.querySelector("#player-lb-table thead");
    const pGrpRow = `<tr class="group-row">
      <th colspan="${countGroup(playerCols, "id")}">Skater &amp; Denominators</th>
      <th class="grp-a" colspan="${countGroup(playerCols, "a")}">(A) Goal-Buildup Profile (Tracking, Conditional on Goals)</th>
      ${showPlayerB ? `<th class="grp-b" colspan="${countGroup(playerCols, "b")}">(B) Play-Context-Reweighted (PBP-Adjusted, Non-Goal Tracking Unobserved)</th>` : ""}
      ${showPlayerC ? `<th class="grp-c" colspan="${countGroup(playerCols, "c")}">(C) All-Play 5v5 Context (PBP + Shifts, Unconditional)</th>` : ""}
      <th colspan="1">Clip</th>
    </tr>`;
    const pColRow = `<tr class="col-row">${playerCols.map(([k, lbl, isNum]) => {
      const arrow = ps.key === k ? (ps.dir === -1 ? " ▼" : " ▲") : "";
      return `<th class="${isNum ? "num " : ""}${k !== "_sample" ? "sortable" : ""}" data-col="${k}">${lbl}${arrow}</th>`;
    }).join("")}</tr>`;
    pHead.innerHTML = pGrpRow + pColRow;
    pHead.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.dataset.col;
        const defDir = (k === "player_name" || k === "team_id" || k === "position_code") ? 1 : -1;
        lbState.playerSort = { key: k, dir: ps.key === k ? -ps.dir : defDir };
        renderLeaderboards();
      });
    });

    document.querySelector("#player-lb-table tbody").innerHTML = pFiltered.map((r) => {
      const ab = S.teamAbbrevs[String(r.team_id)] || String(r.team_id);
      const gk = S.sampleGoalByPlayer[r.player_id];
      const diff = r.on_ice_goals_vs_xG;
      const diffStyle = diff !== null && diff !== undefined ? (diff >= 0 ? "color:#34d399;font-weight:700;" : "color:#fb7185;font-weight:700;") : "";
      return `<tr>
        <td><strong>${esc(r.player_name)}</strong></td>
        <td>${esc(ab)}</td>
        <td>${esc(r.position_code)}</td>
        <td class="num">${r.n_goals}</td>
        <td class="num">${r.n_games}</td>
        <td class="num">${fmt(r.total_observed_seconds, 1)}</td>
        <td class="num">${ciCell(r.B_i_shootable_oz_mean, r.B_i_shootable_oz_ci_low, r.B_i_shootable_oz_ci_high, 4)}</td>
        ${showPlayerMl ? `
          <td class="num">${ciCell(r.O_i_ml_mean, r.O_i_ml_ci_low, r.O_i_ml_ci_high, 4)}</td>
          <td class="num">${r.O_i_ml_share_mean !== null && r.O_i_ml_share_mean !== undefined ? `${pct(r.O_i_ml_share_mean, 1)}<span class="ci-sub">[${pct(r.O_i_ml_share_ci_low, 1)}, ${pct(r.O_i_ml_share_ci_high, 1)}]</span>` : "—"}</td>
          <td class="num">${fmt(r.F_i_ml_mean, 3)}</td>
        ` : ""}
        <td class="num">${ciCell(r.B_i_slot_mean, r.B_i_slot_ci_low, r.B_i_slot_ci_high, 4)}</td>
        <td class="num">${fmt(r.O_i_heur_mean, 4)}</td>
        <td class="num">${fmt(r.q_i_heur_mean, 4)}</td>
        ${showPlayerB ? `
          <td class="num">${fmt(r.on_ice_B_attack_ipw_c03, 4)}</td>
          <td class="num">${fmt(r.on_ice_O_attack_ipw_c03, 4)}</td>
          <td class="num">${fmt(r.ess_ipw_c03, 1)} / ${fmt(r.ess_ipw_stratum5, 1)}</td>
        ` : ""}
        ${showPlayerC ? `
          <td class="num">${fmt(r.toi_5v5_min, 0)}m</td>
          <td class="num"><strong>${fmt(r.on_ice_goals_per_60, 2)}</strong></td>
          <td class="num">${fmt(r.on_ice_xG_per_60, 2)}</td>
          <td class="num" style="${diffStyle}">${diff !== null && diff !== undefined ? (diff >= 0 ? "+" : "") + Number(diff).toFixed(1) : "—"}</td>
        ` : ""}
        <td>${gk ? `<button class="link-btn" onclick="jumpToGoal('${gk}')">Inspect Goal</button>` : "—"}</td>
      </tr>`;
    }).join("") || `<tr><td colspan="${playerCols.length}" style="color:var(--muted);">No player rows match filters.</td></tr>`;

    drawQuadrant();
  }

  ["lb-stratum", "lb-team-role", "lb-player-role", "lb-support-preset", "lb-exclude-goalies"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      if (id === "lb-player-role" && document.getElementById(id).value === "defending_buildup" && lbState.playerSort.key === "O_i_ml_mean") {
        lbState.playerSort = { key: "B_i_shootable_oz_mean", dir: -1 };
      } else if (id === "lb-player-role" && document.getElementById(id).value === "attacking_buildup" && S.hasPlayerMl && lbState.playerSort.key === "B_i_shootable_oz_mean") {
        lbState.playerSort = { key: "O_i_ml_mean", dir: -1 };
      }
      renderLeaderboards();
    });
  });
  document.getElementById("lb-search").addEventListener("input", renderLeaderboards);
  document.getElementById("lb-team-search").addEventListener("input", renderLeaderboards);
  document.getElementById("lb-player-search").addEventListener("input", renderLeaderboards);
  document.getElementById("lb-player-team").addEventListener("change", (e) => {
    const nextTeam = e.target.value;
    const prevTeam = lbState.playerTeam;
    const presetEl = document.getElementById("lb-support-preset");
    if (prevTeam === "ALL" && nextTeam !== "ALL") {
      lbState.prevSupportPreset = presetEl.value;
      presetEl.value = "all";
    } else if (prevTeam !== "ALL" && nextTeam === "ALL") {
      presetEl.value = lbState.prevSupportPreset || "high_support";
    }
    lbState.playerTeam = nextTeam;
    renderLeaderboards();
  });

  // --- TAB 4: COVERAGE, WEIGHTING & BENCHMARK ---
  function renderWtTable() {
    const wt = S.season.weighting;
    if (!wt?.available) return;
    const wRole = document.getElementById("weighting-role-select").value;
    const rows = (wt.ground_truth_validation || []).filter((r) => r.role === wRole);
    document.querySelector("#weighting-table thead").innerHTML = `<tr>
      <th>Estimator</th><th class="num">Med ESS</th><th class="num">Min ESS</th><th class="num">CI Infl. (Dist)</th>
      <th class="num">Shot Dist MAE (ft)</th><th class="num">Dist Bias Red %</th><th class="num">In-Slot MAE Red %</th><th class="num">Rebound MAE Red %</th><th class="num">xG<sub>obs</sub> Bias Red %</th>
    </tr>`;
    document.querySelector("#weighting-table tbody").innerHTML = rows.map((r) => `<tr>
      <td><strong>${esc(r.estimator)}</strong></td>
      <td class="num">${fmt(r.median_ess, 1)}</td>
      <td class="num">${fmt(r.min_ess, 1)}</td>
      <td class="num">${fmt(r.ci_width_inflation_shot_distance, 2)}&times;</td>
      <td class="num">${fmt(r.shot_distance_mae, 2)}</td>
      <td class="num">${fmt(r.shot_distance_abs_bias_reduction_pct, 1)}%</td>
      <td class="num">${fmt(r.in_slot_mae_reduction_pct, 1)}%</td>
      <td class="num">${fmt(r.rebound_rate_mae_reduction_pct, 1)}%</td>
      <td class="num">${fmt(r.xg_obs_abs_bias_reduction_pct, 1)}%</td>
    </tr>`).join("") || '<tr><td colspan="9" style="color:var(--muted);">No ground-truth rows for role.</td></tr>';
  }

  function renderEvalHorizon() {
    const me = S.season.model_eval;
    const hSelect = document.getElementById("eval-horizon-select");
    const hk = hSelect.value;
    const hd = me?.horizons?.[hk];
    if (!hd) {
      document.getElementById("eval-splits-pills").innerHTML = "";
      document.querySelector("#eval-table thead").innerHTML = "";
      document.querySelector("#eval-table tbody").innerHTML = "";
      return;
    }
    const sp = hd.splits || {};
    document.getElementById("eval-splits-pills").innerHTML = Object.entries(sp).map(([name, s]) =>
      `<span class="pill">${esc(name)}: <code>${s.n_games}g / ${s.n_goals} goals / ${s.n_anchors} anchors</code> (${esc(s.date_min)} &rarr; ${esc(s.date_max)})</span>`
    ).join("");

    const evalHead = document.querySelector("#eval-table thead");
    const evalBody = document.querySelector("#eval-table tbody");
    evalHead.innerHTML = `<tr><th>Model</th><th class="num">Cond LL</th><th class="num">Cond Brier</th><th class="num">Top-1</th><th class="num">Top-2</th><th class="num">MRR</th><th class="num">Joint LL</th><th class="num">Shot Occ LL</th><th class="num">Shot ECE</th><th class="num">F<sub>i</sub> ECE</th><th class="num">Mean O<sub>A</sub></th></tr>`;
    evalBody.innerHTML = (hd.models || []).map((m) => `<tr>
      <td><strong>${esc(m.model)}</strong></td>
      <td class="num">${fmt(m.cond_log_loss, 4)}</td>
      <td class="num">${fmt(m.cond_brier, 4)}</td>
      <td class="num">${pct(m.top1_acc, 1)}</td>
      <td class="num">${pct(m.top2_acc, 1)}</td>
      <td class="num">${fmt(m.mrr, 3)}</td>
      <td class="num">${fmt(m.full_joint_log_loss, 4)}</td>
      <td class="num">${fmt(m.shot_occ_log_loss, 4)}</td>
      <td class="num">${fmt(m.shot_occ_ece, 4)}</td>
      <td class="num">${fmt(m.F_i_ece, 4)}</td>
      <td class="num">${fmt(m.mean_O_attack_ML, 4)}</td>
    </tr>`).join("");
  }

  document.getElementById("weighting-role-select").addEventListener("change", renderWtTable);
  document.getElementById("eval-horizon-select").addEventListener("change", renderEvalHorizon);

  function renderMethodologyTab() {
    const covRows = S.season.aggregation?.stratum_coverage || [];
    const covHead = document.querySelector("#coverage-table thead");
    const covBody = document.querySelector("#coverage-table tbody");
    covHead.innerHTML = `<tr><th>Stratum</th><th>Unstratified</th><th class="num">All Goals</th><th class="num">Ready</th><th class="num">Review</th><th class="num">Unavailable</th><th class="num">Usable</th><th class="num">Excluded</th><th class="num">Coverage</th><th class="num">Games (Ready/All)</th></tr>`;
    covBody.innerHTML = covRows.map((r) => `<tr>
      <td><strong>${esc(r.stratum)}</strong></td>
      <td>${r.is_unstratified ? '<span class="badge warn">Yes</span>' : 'No'}</td>
      <td class="num">${r.all_goals_count}</td>
      <td class="num">${r.ready_goals_count}</td>
      <td class="num">${r.review_goals_count}</td>
      <td class="num">${r.unavailable_goals_count}</td>
      <td class="num">${r.metric_usable_count}</td>
      <td class="num">${r.excluded_goals_count}</td>
      <td class="num">${pct(r.coverage_fraction, 1)}</td>
      <td class="num">${r.n_games} / ${r.all_games_count}</td>
    </tr>`).join("") || '<tr><td colspan="10" style="color:var(--muted);">No stratum coverage data loaded.</td></tr>';

    // Weighting Feasibility Card
    const wt = S.season.weighting;
    const wtCard = document.getElementById("weighting-card");
    if (!wt?.available) {
      wtCard.style.display = "none";
    } else {
      wtCard.style.display = "block";
      document.getElementById("weighting-verdict-badge").textContent = `Verdict: ${wt.recommendation?.verdict || "Evaluated"}`;
      const sa = wt.source_audit || {};
      const ra = wt.ready_goal_audit || {};
      const ciInf = wt.ci_inflation_summary?.goals_against || {};
      const expRho = wt.team_rank_correlations?.goals_against?.vs_allplay_outcomes?.exposure_coupled_B_oz_ps_own?.allplay_xg_per_game;
      const hm = wt.recommendation?.headline_metrics_ga || {};
      const wtPills = [
        `5v5 Reference Shots: <code>${sa.n_5v5_source_finite_xg ?? "—"}</code> (${sa.n_5v5_allplay_goals_finite_xg ?? "—"} goals)`,
        `Ready 5v5 Goals: <code>${ra.n_usable_5v5_goals_with_finite_xg ?? "—"}/${ra.n_ready_5v5_goals ?? "—"}</code>`,
        `PS_team_own B<sub>A</sub> CI Inflation: <code>${ciInf.median_ci_inflation_ps_team_own ?? "1.18"}&times;</code> (IPW c=0.03: <code>${ciInf.median_ci_inflation_ipw_c03 ?? "1.20"}&times;</code>)`,
        `Exposure-Coupled B<sub>OZ</sub> vs 5v5 xGA/g: <code>&rho; = ${expRho ? "+" + Number(expRho.rho).toFixed(3) : "—"}</code>`,
        `PS Dist5 Shot-Dist Bias Red: <code>${fmt(hm.ps_dist5_shot_dist_mae_reduction_pct, 1)}%</code> | ESS med <code>${fmt(hm.ps_dist5_median_ess, 1)}</code>`,
      ];
      document.getElementById("weighting-pills").innerHTML = wtPills.map((p) => `<span class="pill">${p}</span>`).join("");
      document.getElementById("weighting-caveat-box").innerHTML = `<strong>Irreducible Tracking-Only Caveat:</strong> ${esc(wt.recommendation?.irreducible_caveat || "")}`;
      renderWtTable();
    }

    // OOF ML pills
    const oof = S.season.oof_ml;
    const oofEl = document.getElementById("oof-summary-pills");
    if (oof?.available && oof.oof_metrics) {
      const om = oof.oof_metrics;
      oofEl.innerHTML = [
        `5-Fold OOF Full Season (H=${om.horizon_s}s): <code>${om.n_games}g / ${om.n_goals} goals / ${om.n_anchors} anchors</code>`,
        `OOF Top-1: <code>${pct(om.oof_top1, 1)}</code> | Top-2: <code>${pct(om.oof_top2, 1)}</code>`,
        `OOF Cond LL: <code>${fmt(om.oof_cond_log_loss, 4)}</code> | Shot Occ ECE: <code>${fmt(om.oof_shot_occ_ece, 4)}</code>`,
        `OOF F<sub>i</sub> ECE: <code>${fmt(om.oof_F_i_ece, 4)}</code>`,
      ].map((p) => `<span class="pill">${p}</span>`).join("");
    } else {
      oofEl.innerHTML = "";
    }

    const me = S.season.model_eval;
    const hSelect = document.getElementById("eval-horizon-select");
    if (!me?.available) {
      document.getElementById("eval-note").textContent = "Model evaluation JSON not provided.";
      hSelect.innerHTML = "";
      document.getElementById("eval-splits-pills").innerHTML = "";
      document.querySelector("#eval-table thead").innerHTML = "";
      document.querySelector("#eval-table tbody").innerHTML = "";
      return;
    }
    document.getElementById("eval-note").textContent = me.conditional_framing_note || "";
    const hKeys = Object.keys(me.horizons);
    hSelect.innerHTML = hKeys.map((k) => `<option value="${k}" ${k === `H_${Number(me.primary_horizon_s).toFixed(1)}` ? "selected" : ""}>${k}</option>`).join("");
    renderEvalHorizon();
  }

  // --- TAB 5: INTUITIVE METRIC CHEAT SHEET ---
  function renderCheatSheet() {
    const rows = [
      ["q<sub>i</sub>(t)", "How dangerous a shot would be if this attacker shot right now from their spot.", "High = prime slot/net-front spot; Low = perimeter/boards.", "Doesn't ask whether the puck can actually get to them."],
      ["C<sub>A</sub>(z, t)", "Probability the attacking skaters reach grid cell z before defenders do (raw TTI ice control).", "High = wide-open attacking ice; Low = boxed out.", "Naturally concentrates on the perimeter because defenses pack the slot; use Weighted Value for threat."],
      ["C<sub>A</sub>(z, t)&middot;q(z)", "<strong>Default Goal-Analysis Surface (Weighted Value):</strong> Attacking ice control multiplied by shot danger at cell z.", "Bright = dangerous slot/net-front ice pried open by the offense; Faint = guarded slot or low-danger perimeter.", "Averaging this surface across the 219 OZ cells gives B<sub>A</sub>(t); ignores whether a pass lane is open (see O<sub>A</sub>)."],
      ["B<sub>A</sub>(OZ)", "Offensive-zone average of Weighted Value C<sub>A</sub>(z, t)&middot;q(z) controlled by the attacking team.", "Offense: high = big dangerous footprint. Defense (GA): LOW = tighter defense.", "Goal-conditioned only; low GA B<sub>A</sub> can still pair with high GA/60 if saves are poor."],
      ["avg_q_controlled", "Average shot danger per unit of ice the attacking team controls.", "High = compact rush/slot threats (SH); Low = spread perimeter (PP).", "Measures concentration of quality, not total size of controlled zone."],
      ["F<sub>i</sub><sup>ML</sup>", "ML probability that a shot occurs within 2s AND this skater takes it.", "High = primary puck carrier or open backdoor trigger.", "Conditioned on pre-goal clips; reflects relative threat in goal buildups."],
      ["O<sub>A</sub><sup>ML</sup>", "Expected shot quality available to the team right now given puck + lanes (&sum; F<sub>i</sub><sup>ML</sup> &middot; q<sub>i</sub>).", "High = imminent, reachable high-danger shot; Low = guarded perimeter.", "Can spike sharply in the last 1.0s before release."],
      ["O_i_ml_share", "Fraction of the team's O<sub>A</sub><sup>ML</sup> belonging to this skater (O<sub>i</sub><sup>ML</sup> / O<sub>A</sub><sup>ML</sup>).", "High (&gt;35%) = focal finisher (Tkachuk, Hyman); Low = decoy/space driver.", "A low share doesn't mean low value — check B<sub>i</sub> for off-puck space creation."],
      ["B<sub>i</sub> (defending)", "Valuable OZ ice controlled/denied by this individual defending skater.", "SIGN FLIP: HIGH = strong coverage &amp; gap control; LOW = beaten to dangerous ice.", "Opposite direction from team <code>goals_against</code> B<sub>A</sub>! Always check on-ice GA/60 + GSAx."],
      ["GA/60 (GF/60)", "True all-play 5v5 goals allowed (or scored) per 60 minutes from shift sweeps.", "Unconditional 5v5 rate across all 1,312 games.", "Includes finishing/goaltending luck; pair with xGA/60 and GSAx."],
      ["GSAx (xGA - GA)", "Goals Saved Above Expected during a team/skater's 5v5 minutes.", "Positive = goalie saving above expected (WPG +39.4); Negative = leaky.", "Team/on-ice goalie performance, not skater gap coverage alone."],
      ["PS_team_own", "Post-stratified B<sub>A</sub> reweighted to match the team's own all-play 5v5 shot-distance mix.", "Removes ~83% of distance bias &amp; ~89% of rebound skew with high ESS (~82).", "Still cannot observe tracking frames on saved or missed shots."],
      ["IPW_c03", "Inverse-probability-weighted B<sub>A</sub> (w = 1 / clip(xG<sub>obs</sub>, 0.03, 1)).", "Removes ~72–76% of distance/xG skew continuously across shot danger.", "Wider CIs (~1.20&times; on B<sub>A</sub>); check ESS before trusting small gaps."],
      ["exposure_coupled_B_oz", "All-play 5v5 Shots/60 (or /game) multiplied by weighted B<sub>A</sub>(OZ).", "Combines how often teams bleed shots with spatial looseness (&rho; = +0.813 vs xGA/g).", "Sensitive to shot-volume pace; use alongside standalone B<sub>A</sub> and GA/60."]
    ];
    document.getElementById("cheat-sheet-tbody").innerHTML = rows.map(([m, t, hl, wo]) => `<tr>
      <td><code>${m}</code></td>
      <td style="white-space:normal;min-width:220px;">${t}</td>
      <td style="white-space:normal;min-width:220px;">${hl}</td>
      <td style="white-space:normal;min-width:220px;color:var(--muted);">${wo}</td>
    </tr>`).join("");
  }

  // --- TAB 1: OVERVIEW & EXECUTIVE STRENGTH ---
  const ovState = {
    entity: "teams",
    teamMode: "total",
    conf: "high",
    prevConfBeforeTeam: "high",
    playerTeam: "ALL",
    teamSearch: "",
    playerSearch: "",
    sortKey: "overall_total_pct",
    sortDir: -1,
    selectedId: null,
    hoveredIdx: -1,
    points: [],
  };

  function syncOvConfButtons() {
    document.querySelectorAll("#overview-conf-btns button").forEach((b) => {
      b.classList.toggle("active", b.dataset.conf === ovState.conf);
    });
  }

  function populateOverviewTeamOptions() {
    const sel = document.getElementById("ov-player-team");
    const teams = Array.from(new Set(S.strengthPlayers.map((r) => String(r.team_abbrev || "")).filter(Boolean))).sort();
    sel.innerHTML = '<option value="ALL">All Teams</option>'
      + teams.map((ab) => `<option value="${esc(ab)}">${esc(ab)}</option>`).join("");
    if (teams.includes(ovState.playerTeam)) sel.value = ovState.playerTeam;
    else {
      ovState.playerTeam = "ALL";
      sel.value = "ALL";
    }
  }

  function pctColor(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "#475569";
    const x = Number(v);
    if (x >= 85) return "#10b981";
    if (x >= 65) return "#38bdf8";
    if (x >= 45) return "#94a3b8";
    if (x >= 25) return "#f59e0b";
    return "#f43f5e";
  }

  function matrixDotColor(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "#94a3b8";
    const x = Number(v);
    if (x >= 65) return "#34d399";
    if (x >= 35) return "#94a3b8";
    return "#fb7185";
  }

  function confBadgeHtml(tier) {
    const t = String(tier || "Medium");
    const cls = t === "High" ? "conf-high" : t === "Low" ? "conf-low" : "conf-medium";
    return `<span class="badge ${cls}">${esc(t)}</span>`;
  }

  function ovRowKey(r) {
    return ovState.entity === "teams" ? String(r.team_id) : `${r.player_id}_${r.team_id}`;
  }

  function getFilteredStrengthRows() {
    let rows = [];
    if (ovState.entity === "teams") {
      const q = ovState.teamSearch.trim().toLowerCase();
      rows = S.strengthTeams.filter((r) => {
        if (!q) return true;
        return String(r.team_abbrev || "").toLowerCase().includes(q)
          || String(r.style_badge || "").toLowerCase().includes(q);
      });
    } else {
      const q = ovState.playerSearch.trim().toLowerCase();
      const posTarget = ovState.entity === "forwards" ? "F" : "D";
      rows = S.strengthPlayers.filter((r) => {
        if (r.position_group !== posTarget) return false;
        if (ovState.playerTeam !== "ALL" && String(r.team_abbrev || "") !== ovState.playerTeam) return false;
        if (ovState.conf === "high" && r.confidence_tier !== "High") return false;
        if (ovState.conf === "qualified" && !r.is_qualified) return false;
        if (!q) return true;
        return String(r.player_name || "").toLowerCase().includes(q)
          || String(r.team_abbrev || "").toLowerCase().includes(q)
          || String(r.position_code || "").toLowerCase().includes(q)
          || String(r.role_badge || "").toLowerCase().includes(q);
      });
    }
    const sk = ovState.sortKey;
    const sd = ovState.sortDir;
    return rows.slice().sort((a, b) => {
      const cmpTie = () => {
        if (ovState.entity === "teams") {
          return String(a.team_abbrev || "").localeCompare(String(b.team_abbrev || ""));
        }
        const c = playerLastNameKey(a.player_name).localeCompare(playerLastNameKey(b.player_name));
        return c !== 0 ? c : String(a.player_name || "").localeCompare(String(b.player_name || ""));
      };
      if (sk === "player_name") return cmpTie() * sd;
      const av = a[sk] ?? (sd === -1 ? -Infinity : Infinity);
      const bv = b[sk] ?? (sd === -1 ? -Infinity : Infinity);
      if (typeof av === "string" || typeof bv === "string") {
        const c = String(av).localeCompare(String(bv)) * sd;
        return c !== 0 ? c : cmpTie();
      }
      if (av !== bv) return av < bv ? -1 * sd : 1 * sd;
      return cmpTie();
    });
  }

  function renderSavantBar(label, val) {
    const n = (val === null || val === undefined || Number.isNaN(Number(val))) ? null : Math.max(0, Math.min(100, Number(val)));
    const col = pctColor(n);
    const widthPct = n === null ? 0 : Math.max(4, n);
    const txt = n === null ? "—" : Math.round(n);
    return `<div class="savant-row">
      <span class="savant-label">${esc(label)}</span>
      <div class="savant-track"><div class="savant-fill" style="width:${widthPct}%;background:${col};"></div></div>
      <span class="savant-num" style="background:${col};">${txt}</span>
    </div>`;
  }

  function renderMiniBarCell(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const n = Math.max(0, Math.min(100, Number(val)));
    const col = pctColor(n);
    return `<div class="mini-bar-cell" title="${n.toFixed(1)} pct">
      <div class="mini-track"><div class="mini-fill" style="width:${Math.max(4, n)}%;background:${col};"></div></div>
      <span class="mini-val" style="color:${col};">${Math.round(n)}</span>
    </div>`;
  }

  window.inspectRawFromOverview = (searchStr, needsAllPreset) => {
    document.getElementById("lb-stratum").value = "5v5_goalies";
    if (needsAllPreset) document.getElementById("lb-support-preset").value = "all";
    document.getElementById("lb-search").value = searchStr;
    renderLeaderboards();
    document.querySelector('.tab-btn[data-tab="tab-leaderboards"]').click();
  };

  function populateScoutingSelect(rows) {
    const sel = document.getElementById("ov-scouting-select");
    const lbl = document.getElementById("ov-scouting-select-label");
    if (!rows.length) {
      sel.innerHTML = '<option value="">No matches</option>';
      return;
    }
    const isTeams = ovState.entity === "teams";
    lbl.textContent = isTeams ? "Team Card" : "Player Card";
    const ordered = rows.slice().sort((a, b) => {
      if (isTeams) return String(a.team_abbrev || "").localeCompare(String(b.team_abbrev || ""));
      const c = playerLastNameKey(a.player_name).localeCompare(playerLastNameKey(b.player_name));
      return c !== 0 ? c : String(a.player_name || "").localeCompare(String(b.player_name || ""));
    });
    sel.innerHTML = ordered.map((r) => {
      const k = ovRowKey(r);
      const txt = isTeams
        ? `${r.team_abbrev} — ${r.style_badge || "Balanced"}`
        : `${r.player_name} (${r.team_abbrev} · ${r.position_code})`;
      return `<option value="${esc(k)}">${esc(txt)}</option>`;
    }).join("");
    if (ovState.selectedId && ordered.some((r) => ovRowKey(r) === ovState.selectedId)) {
      sel.value = ovState.selectedId;
    }
  }

  function renderScoutingCard(rows) {
    const body = document.getElementById("scouting-card-body");
    if (!rows.length) {
      ovState.selectedId = null;
      populateScoutingSelect([]);
      body.innerHTML = '<div style="color:var(--muted);padding:16px 0;">No teams or skaters match the current filter.</div>';
      return;
    }
    let row = rows.find((r) => ovRowKey(r) === ovState.selectedId);
    if (!row) {
      row = rows[0];
      ovState.selectedId = ovRowKey(row);
    }
    populateScoutingSelect(rows);
    document.getElementById("ov-scouting-select").value = ovState.selectedId;

    if (ovState.entity === "teams") {
      const isTotal = ovState.teamMode === "total";
      const ovVal = isTotal ? row.overall_total_pct : row.overall_skater_pct;
      const ovRank = isTotal ? row.overall_total_rank : row.overall_skater_rank;
      const gk = S.sampleGoalByTeam[row.team_id];
      const gsax = row.gsax;
      const gsaxTxt = (gsax === null || gsax === undefined) ? "—" : `${gsax >= 0 ? "+" : ""}${Number(gsax).toFixed(1)}`;
      body.innerHTML = `
        <div>
          <div class="scouting-head">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="scouting-rank">#${ovRank ?? "—"} NHL</span>
                <h3 class="scouting-title">${esc(row.team_abbrev)}</h3>
              </div>
              <div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;">
                <span class="badge role-pill">${esc(row.style_badge || "Balanced")}</span>
                ${confBadgeHtml(row.confidence_tier)}
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:11px;color:var(--muted);text-transform:uppercase;">${isTotal ? "Total Strength" : "Skater Only"}</div>
              <div style="font-size:26px;font-weight:800;font-family:var(--mono);color:${pctColor(ovVal)};">${ovVal !== null && ovVal !== undefined ? Math.round(ovVal) : "—"}<span style="font-size:12px;color:var(--muted);font-weight:500;"> pct</span></div>
            </div>
          </div>
          <div class="savant-bars" style="margin-top:12px;">
            ${renderSavantBar("Overall", ovVal)}
            ${renderSavantBar("Offense", row.offense_pct)}
            ${renderSavantBar("Defense", row.defense_pct)}
            ${renderSavantBar("Goaltending", row.goaltending_pct)}
            ${renderSavantBar("Finishing", row.finishing_pct)}
          </div>
          <div class="blurb-box" style="margin-top:12px;">${esc(row.scouting_blurb || "")}</div>
        </div>
        <div>
          <div class="kpi-row" style="margin-bottom:10px;">
            <div class="kpi"><div class="k-label">5v5 GF/60</div><div class="k-val">${fmt(row.gf_per_60, 2)}</div></div>
            <div class="kpi"><div class="k-label">5v5 GA/60</div><div class="k-val">${fmt(row.ga_per_60, 2)}</div></div>
            <div class="kpi"><div class="k-label">5v5 GSAx</div><div class="k-val" style="color:${gsax >= 0 ? "var(--good)" : "#fb7185"};">${gsaxTxt}</div></div>
          </div>
          <div class="btn-group" style="justify-content:flex-end;">
            ${gk ? `<button class="btn primary" id="btn-scouting-clip">Watch Goal Clip &rarr;</button>` : '<span class="pill" style="color:var(--muted);">No clip in review sample</span>'}
            <button class="btn" id="btn-scouting-raw">Inspect Raw Data &rarr;</button>
          </div>
        </div>`;
      const clipBtn = document.getElementById("btn-scouting-clip");
      if (clipBtn && gk) clipBtn.addEventListener("click", () => window.jumpToGoal(gk));
      document.getElementById("btn-scouting-raw").addEventListener("click", () => window.inspectRawFromOverview(String(row.team_abbrev || ""), false));
    } else {
      const posLabel = ovState.entity === "forwards" ? "Forward" : "Defenseman";
      const rankTxt = row.position_rank ? `#${row.position_rank} ${posLabel}` : `Unqualified ${posLabel}`;
      const gk = S.sampleGoalByPlayer[row.player_id];
      const gf60 = row.on_ice_gf_per_60 !== null && row.on_ice_gf_per_60 !== undefined ? fmt(row.on_ice_gf_per_60, 2) : fmt(row.on_ice_xGF_per_60, 2);
      const ga60 = row.on_ice_ga_per_60 !== null && row.on_ice_ga_per_60 !== undefined ? fmt(row.on_ice_ga_per_60, 2) : fmt(row.on_ice_xGA_per_60, 2);
      const needsAll = Number(row.n_goals_for ?? 0) < 25 || !row.is_qualified;
      body.innerHTML = `
        <div>
          <div class="scouting-head">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="scouting-rank">${esc(rankTxt)}</span>
                <h3 class="scouting-title">${esc(row.player_name)}</h3>
              </div>
              <div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;align-items:center;">
                <span class="badge">${esc(row.team_abbrev)} &bull; ${esc(row.position_code)}</span>
                <span class="badge role-pill">${esc(row.role_badge || "Skater")}</span>
                ${confBadgeHtml(row.confidence_tier)}
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:11px;color:var(--muted);text-transform:uppercase;">Overall Pct</div>
              <div style="font-size:26px;font-weight:800;font-family:var(--mono);color:${pctColor(row.overall_pct)};">${row.overall_pct !== null && row.overall_pct !== undefined ? Math.round(row.overall_pct) : "—"}<span style="font-size:12px;color:var(--muted);font-weight:500;"> pct</span></div>
            </div>
          </div>
          <div class="savant-bars" style="margin-top:12px;">
            ${renderSavantBar("Overall", row.overall_pct)}
            ${renderSavantBar("Finishing", row.finishing_pct)}
            ${renderSavantBar("Play Driving", row.play_driving_pct)}
            ${renderSavantBar("Defense", row.defense_pct)}
          </div>
          <div class="blurb-box" style="margin-top:12px;">${esc(row.scouting_blurb || "")}</div>
        </div>
        <div>
          <div class="kpi-row" style="margin-bottom:10px;grid-template-columns:repeat(4,minmax(0,1fr));">
            <div class="kpi"><div class="k-label">5v5 TOI</div><div class="k-val">${fmt(row.toi_5v5_min, 0)}m</div></div>
            <div class="kpi"><div class="k-label">Goals (F+A)</div><div class="k-val">${row.n_goals_total ?? "—"}</div></div>
            <div class="kpi"><div class="k-label">On-Ice GF/60</div><div class="k-val">${gf60}</div></div>
            <div class="kpi"><div class="k-label">On-Ice GA/60</div><div class="k-val">${ga60}</div></div>
          </div>
          <div class="btn-group" style="justify-content:flex-end;">
            ${gk ? `<button class="btn primary" id="btn-scouting-clip">Watch Goal Clip &rarr;</button>` : '<span class="pill" style="color:var(--muted);">No clip in review sample</span>'}
            <button class="btn" id="btn-scouting-raw">Inspect Raw Data &rarr;</button>
          </div>
        </div>`;
      const clipBtn = document.getElementById("btn-scouting-clip");
      if (clipBtn && gk) clipBtn.addEventListener("click", () => window.jumpToGoal(gk));
      document.getElementById("btn-scouting-raw").addEventListener("click", () => window.inspectRawFromOverview(String(row.player_name || ""), needsAll));
    }
  }

  function drawPowerMatrix(rowsInput) {
    const rows = rowsInput || getFilteredStrengthRows();
    const canvas = document.getElementById("power-matrix-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    let xKey, yKey, cKey, xTitle, yTitle, cTitle, qLabels, mTitle, mSub;
    if (ovState.entity === "teams") {
      xKey = "offense_pct";
      yKey = "defense_pct";
      cKey = "goaltending_pct";
      xTitle = "Offensive Creation (0–100 NHL Percentile)";
      yTitle = "Defensive Suppression (0–100 NHL Pct, Higher = Better)";
      cTitle = "Goaltending (GSAx Pct)";
      qLabels = ["Defense-First", "Two-Way Dominant", "Outplayed Both Ways", "Run-and-Gun"];
      mTitle = "5v5 Team Power Matrix";
      mSub = "X = Offensive Creation | Y = Defensive Suppression (higher = better) | Color = Goaltending (GSAx)";
    } else if (ovState.entity === "forwards") {
      xKey = "finishing_pct";
      yKey = "play_driving_pct";
      cKey = "defense_pct";
      xTitle = "Finishing Threat (0–100 Forward Percentile)";
      yTitle = "Play Driving & Space (0–100 Forward Pct)";
      cTitle = "Defensive Prevention Pct";
      qLabels = ["Play Drivers", "Complete Stars", "Depth / Checking", "Net-Front Finishers"];
      mTitle = "5v5 Forward Power Matrix";
      mSub = "X = Finishing Threat | Y = Play Driving & Space | Color = Defensive Prevention";
    } else {
      xKey = "play_driving_pct";
      yKey = "defense_pct";
      cKey = "overall_pct";
      xTitle = "Play Driving & Transition (0–100 Defenseman Pct)";
      yTitle = "Defensive Prevention (0–100 Defenseman Pct)";
      cTitle = "Overall Impact Pct";
      qLabels = ["Shutdown D", "Elite Two-Way D", "Depth D", "Puck-Moving D"];
      mTitle = "5v5 Defenseman Power Matrix";
      mSub = "X = Play Driving & Transition | Y = Defensive Prevention | Color = Overall Impact";
    }

    document.getElementById("power-matrix-title").textContent = mTitle;
    document.getElementById("power-matrix-subtitle").textContent = mSub;

    const valid = rows.filter((r) => r[xKey] !== null && r[xKey] !== undefined && r[yKey] !== null && r[yKey] !== undefined);
    if (!valid.length) {
      ovState.points = [];
      ctx.fillStyle = "#93a4c3";
      ctx.font = "14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No teams or skaters match the current filter.", w / 2, h / 2);
      return;
    }

    const pad = { l: 54, r: 24, t: 28, b: 44 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const xMin = -5, xMax = 105, yMin = -5, yMax = 105;
    const toPxX = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const toPxY = (y) => pad.t + ph * (1 - (y - yMin) / (yMax - yMin));
    const mx = toPxX(50);
    const my = toPxY(50);

    // Quadrant tints: Top-Right emerald, Top-Left sky, Bottom-Right amber, Bottom-Left rose
    ctx.fillStyle = "rgba(56, 189, 248, 0.06)";
    ctx.fillRect(pad.l, pad.t, mx - pad.l, my - pad.t);
    ctx.fillStyle = "rgba(16, 185, 129, 0.09)";
    ctx.fillRect(mx, pad.t, pad.l + pw - mx, my - pad.t);
    ctx.fillStyle = "rgba(244, 63, 94, 0.06)";
    ctx.fillRect(pad.l, my, mx - pad.l, pad.t + ph - my);
    ctx.fillStyle = "rgba(245, 158, 11, 0.06)";
    ctx.fillRect(mx, my, pad.l + pw - mx, pad.t + ph - my);

    ctx.strokeStyle = "#253558";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.65)";
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(mx, pad.t); ctx.lineTo(mx, pad.t + ph);
    ctx.moveTo(pad.l, my); ctx.lineTo(pad.l + pw, my);
    ctx.stroke();
    ctx.restore();

    // Quadrant labels
    ctx.font = "700 11.5px sans-serif";
    ctx.fillStyle = "rgba(226, 232, 240, 0.78)";
    ctx.textAlign = "left";
    ctx.fillText(qLabels[0], pad.l + 10, pad.t + 18);
    ctx.fillText(qLabels[2], pad.l + 10, pad.t + ph - 10);
    ctx.textAlign = "right";
    ctx.fillText(qLabels[1], pad.l + pw - 10, pad.t + 18);
    ctx.fillText(qLabels[3], pad.l + pw - 10, pad.t + ph - 10);

    // Axis ticks & labels
    ctx.fillStyle = "#93a4c3";
    ctx.font = "10.5px monospace";
    [0, 25, 50, 75, 100].forEach((v) => {
      ctx.textAlign = "right";
      ctx.fillText(String(v), pad.l - 7, toPxY(v) + 3);
      ctx.textAlign = "center";
      ctx.fillText(String(v), toPxX(v), pad.t + ph + 16);
    });
    ctx.font = "600 11.5px sans-serif";
    ctx.fillStyle = "#cbd5e1";
    ctx.textAlign = "center";
    ctx.fillText(xTitle, pad.l + pw / 2, h - 8);
    ctx.save();
    ctx.translate(15, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yTitle, 0, 0);
    ctx.restore();

    const isTeams = ovState.entity === "teams";
    const pts = valid.map((r, idx) => {
      const key = ovRowKey(r);
      const x = Number(r[xKey]);
      const y = Number(r[yKey]);
      const c = r[cKey] !== null && r[cKey] !== undefined ? Number(r[cKey]) : 50;
      const shortLabel = isTeams ? r.team_abbrev : String(r.player_name).split(" ").slice(-1)[0];
      const dist = Math.hypot(x - 50, y - 50);
      return {
        row: r,
        key,
        x,
        y,
        c,
        px: toPxX(x),
        py: toPxY(y),
        r: isTeams ? 7 : 4.8,
        shortLabel,
        dist,
        showLabel: isTeams || idx < 6,
      };
    });

    if (!isTeams) {
      pts.slice().sort((a, b) => b.dist - a.dist).slice(0, 8).forEach((p) => { p.showLabel = true; });
    }

    ovState.points = pts;
    // Draw non-selected first, then selected/hovered on top
    const order = pts.map((_, i) => i).sort((ia, ib) => {
      const aSel = pts[ia].key === ovState.selectedId || ia === ovState.hoveredIdx ? 1 : 0;
      const bSel = pts[ib].key === ovState.selectedId || ib === ovState.hoveredIdx ? 1 : 0;
      return aSel - bSel;
    });

    order.forEach((idx) => {
      const p = pts[idx];
      const isSel = p.key === ovState.selectedId;
      const isHov = idx === ovState.hoveredIdx;
      const rad = isSel || isHov ? p.r + 3 : p.r;
      if (isSel) {
        ctx.beginPath();
        ctx.arc(p.px, p.py, rad + 4, 0, 2 * Math.PI);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(p.px, p.py, rad, 0, 2 * Math.PI);
      ctx.fillStyle = matrixDotColor(p.c);
      ctx.fill();
      ctx.lineWidth = isSel || isHov ? 2.2 : 1.1;
      ctx.strokeStyle = isSel || isHov ? "#ffffff" : "#0b1220";
      ctx.stroke();

      if (p.showLabel || isSel || isHov) {
        ctx.font = isSel || isHov ? "700 11px sans-serif" : (isTeams ? "600 10.5px sans-serif" : "600 10px sans-serif");
        ctx.fillStyle = isSel || isHov ? "#ffffff" : "#e2e8f0";
        ctx.textAlign = p.x > 86 ? "right" : "left";
        const dx = p.x > 86 ? -(rad + 4) : (rad + 4);
        ctx.fillText(p.shortLabel, p.px + dx, p.py + 3.5);
      }
    });

    document.getElementById("power-matrix-legend").innerHTML = `
      <span><span class="swatch" style="background:#34d399;"></span>${esc(cTitle)} &ge; 65</span>
      <span><span class="swatch" style="background:#94a3b8;"></span>35–65</span>
      <span><span class="swatch" style="background:#fb7185;"></span>&lt; 35</span>
      <span>Dashed crosshairs = 50th percentile &bull; ${pts.length} plotted</span>`;
  }

  function renderStrengthTable(rows) {
    const thead = document.querySelector("#strength-table thead");
    const tbody = document.querySelector("#strength-table tbody");
    const isTeams = ovState.entity === "teams";
    const sk = ovState.sortKey;
    const sd = ovState.sortDir;

    let cols;
    if (isTeams) {
      const isTotal = ovState.teamMode === "total";
      cols = [
        [isTotal ? "overall_total_rank" : "overall_skater_rank", "Rank", true],
        ["team_abbrev", "Team", false],
        ["style_badge", "Style", false],
        [isTotal ? "overall_total_pct" : "overall_skater_pct", "Overall", true],
        ["offense_pct", "Offense", true],
        ["defense_pct", "Defense", true],
        [isTotal ? "goaltending_pct" : "finishing_pct", isTotal ? "Goalie / Fin." : "Goalie / Fin.", true],
      ];
      document.getElementById("strength-table-title").textContent =
        `${S.label} NHL Team 5v5 Percentile Scorecard (${isTotal ? "Total Strength incl. Goalie" : "Skater Strength Only"})`;
    } else {
      const posName = ovState.entity === "forwards" ? "Forwards" : "Defensemen";
      cols = [
        ["position_rank", "Rank", true],
        ["player_name", "Player", false],
        ["team_abbrev", "Team", false],
        ["role_badge", "Role", false],
        ["confidence_tier", "Confidence", false],
        ["overall_pct", "Overall", true],
        ["finishing_pct", "Finishing", true],
        ["play_driving_pct", "Play Driving", true],
        ["defense_pct", "Defense", true],
      ];
      document.getElementById("strength-table-title").textContent = `${S.label} NHL ${posName} 5v5 Percentile Scorecard`;
    }

    thead.innerHTML = `<tr class="col-row">${cols.map(([k, lbl, isNum]) => {
      const arrow = sk === k ? (sd === -1 ? " ▼" : " ▲") : "";
      return `<th class="${isNum ? "num " : ""}sortable" data-col="${k}">${lbl}${arrow}</th>`;
    }).join("")}</tr>`;
    thead.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.dataset.col;
        const defaultDir = (k.includes("rank") || k === "player_name" || k === "team_abbrev" || k === "style_badge" || k === "role_badge") ? 1 : -1;
        ovState.sortDir = ovState.sortKey === k ? -ovState.sortDir : defaultDir;
        ovState.sortKey = k;
        renderOverviewTab();
      });
    });

    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="${cols.length}" style="color:var(--muted);">No rows match active filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = rows.map((r) => {
      const key = ovRowKey(r);
      const selCls = key === ovState.selectedId ? ' class="selected-row"' : "";
      if (isTeams) {
        const isTotal = ovState.teamMode === "total";
        const rk = isTotal ? r.overall_total_rank : r.overall_skater_rank;
        const ovPct = isTotal ? r.overall_total_pct : r.overall_skater_pct;
        const extraPct = isTotal ? r.goaltending_pct : r.finishing_pct;
        const extraSub = isTotal
          ? `<span style="font-size:10.5px;color:var(--muted);margin-left:4px;" title="Finishing pct">Fin ${r.finishing_pct !== null && r.finishing_pct !== undefined ? Math.round(r.finishing_pct) : "—"}</span>`
          : `<span style="font-size:10.5px;color:var(--muted);margin-left:4px;" title="Goaltending pct">G ${r.goaltending_pct !== null && r.goaltending_pct !== undefined ? Math.round(r.goaltending_pct) : "—"}</span>`;
        return `<tr data-ovkey="${esc(key)}"${selCls}>
          <td class="num"><strong>${rk ?? "—"}</strong></td>
          <td><strong>${esc(r.team_abbrev)}</strong></td>
          <td><span class="badge role-pill">${esc(r.style_badge || "Balanced")}</span></td>
          <td class="num">${renderMiniBarCell(ovPct)}</td>
          <td class="num">${renderMiniBarCell(r.offense_pct)}</td>
          <td class="num">${renderMiniBarCell(r.defense_pct)}</td>
          <td class="num">${renderMiniBarCell(extraPct)}${extraSub}</td>
        </tr>`;
      }
      return `<tr data-ovkey="${esc(key)}"${selCls}>
        <td class="num"><strong>${r.position_rank ?? "—"}</strong></td>
        <td><strong>${esc(r.player_name)}</strong> <span style="color:var(--muted);font-size:11px;">(${esc(r.position_code)})</span></td>
        <td>${esc(r.team_abbrev)}</td>
        <td><span class="badge role-pill">${esc(r.role_badge || "Skater")}</span></td>
        <td>${confBadgeHtml(r.confidence_tier)}</td>
        <td class="num">${renderMiniBarCell(r.overall_pct)}</td>
        <td class="num">${renderMiniBarCell(r.finishing_pct)}</td>
        <td class="num">${renderMiniBarCell(r.play_driving_pct)}</td>
        <td class="num">${renderMiniBarCell(r.defense_pct)}</td>
      </tr>`;
    }).join("");

    tbody.querySelectorAll("tr[data-ovkey]").forEach((tr) => {
      tr.addEventListener("click", () => {
        ovState.selectedId = tr.dataset.ovkey;
        const curRows = getFilteredStrengthRows();
        renderScoutingCard(curRows);
        drawPowerMatrix(curRows);
        tbody.querySelectorAll("tr").forEach((el) => el.classList.toggle("selected-row", el.dataset.ovkey === ovState.selectedId));
      });
    });
  }

  const ARCHETYPE_DEFS = {
    teams: {
      title: "Team Style Archetypes",
      sub: "Assigned in priority order from 0–100 5v5 team percentiles",
      items: [
        ["Complete Two-Way", "Strong offense (≥65th), strong defense (≥65th), and average-or-better goaltending (≥50th)."],
        ["Volume Machine", "Elite offense (≥75th) and elite defense (≥75th) held back only by below-average goaltending (<50th)."],
        ["Skater-Driven", "Strong skater play both ways (Off ≥65th & Def ≥65th) with sub-50th goaltending."],
        ["Tight Defense + Goalie", "Strong defensive suppression (≥65th) backed by strong goaltending (≥70th)."],
        ["Defense-First", "Strong defensive suppression (≥65th) paired with below-median 5v5 offense (<50th)."],
        ["Run-and-Gun", "High-event offensive creation (≥65th) paired with porous defensive coverage (<40th)."],
        ["Goalie-Carried", "Elite goaltending (≥75th) masking weak defensive suppression (<45th)."],
        ["Leaky Coverage", "Bottom-quartile defense (≤25th) paired with below-median 5v5 offense (<50th)."],
        ["Outplayed Both Ways", "Bottom-quartile overall skater strength (≤25th)."],
        ["Balanced", "Near league-average mix across offense, defense, and goaltending without an extreme tilt."]
      ]
    },
    forwards: {
      title: "Forward Role Archetypes",
      sub: "Scored against forward peers (0–100 5v5 percentiles, priority order)",
      items: [
        ["Two-Way Star", "Elite overall impact (≥80th) combined with strong defensive prevention (≥65th)."],
        ["Net-Front Finisher", "Elite personal 2-second ML finishing threat and shot-opportunity share (≥80th Finishing)."],
        ["Play Driver", "Elite 5v5 shot and dangerous-space creation for their line (≥80th Play Driving)."],
        ["Shutdown Forward", "Elite defensive suppression and dangerous-ice denial (≥80th Defense)."],
        ["Scoring Forward", "Above-average offensive impact (≥65th Finishing or Play Driving)."],
        ["Depth Forward", "Bottom-six or depth role below the primary offensive and defensive tiers."]
      ]
    },
    defensemen: {
      title: "Defenseman Role Archetypes",
      sub: "Scored against defenseman peers (0–100 5v5 percentiles, priority order)",
      items: [
        ["Elite Two-Way D", "Elite overall impact (≥80th) with strong play driving (≥65th) and defense (≥65th)."],
        ["Shutdown Defender", "Elite defensive suppression and dangerous-ice denial (≥80th Defense)."],
        ["Puck-Moving D", "Elite offensive transition, space creation, and play driving (≥80th Play Driving)."],
        ["Steady Defender", "Reliable, above-average defensive suppression (≥60th Defense)."],
        ["Depth Defender", "Bottom-pair or depth defender below the primary shutdown or puck-moving tiers."]
      ]
    }
  };

  function renderArchetypeGuide() {
    const cfg = ARCHETYPE_DEFS[ovState.entity] || ARCHETYPE_DEFS.teams;
    const titleEl = document.getElementById("archetype-guide-title");
    const subEl = document.getElementById("archetype-guide-sub");
    const gridEl = document.getElementById("archetype-guide-grid");
    if (!titleEl || !subEl || !gridEl) return;
    titleEl.textContent = cfg.title;
    subEl.textContent = cfg.sub;
    gridEl.innerHTML = cfg.items.map(([name, desc]) => `
      <div class="archetype-item">
        <div class="archetype-head"><span class="badge">${esc(name)}</span></div>
        <div class="archetype-desc">${esc(desc)}</div>
      </div>`).join("");
  }

  function renderOverviewTab() {
    document.getElementById("overview-season-heading").textContent = `${S.label} NHL 5v5 Relative Strength`;
    if (S.isPending) {
      document.getElementById("overview-unavailable").style.display = "none";
      document.getElementById("overview-body").style.display = "none";
      return;
    }
    const avail = Boolean(S.season.strength?.available && (S.strengthTeams.length || S.strengthPlayers.length));
    document.getElementById("overview-unavailable").style.display = avail ? "none" : "block";
    document.getElementById("overview-body").style.display = avail ? "block" : "none";
    if (!avail) return;

    const isTeams = ovState.entity === "teams";
    const th = S.season.strength?.summary?.thresholds || {};
    const hToi = th.high_toi_min ?? 500;
    const hGoals = th.high_goals_total ?? 40;
    const hSide = th.high_goals_side ?? 12;
    const qToi = th.qual_toi_min ?? 300;
    const qGoals = th.qual_goals_total ?? 25;
    const qSide = th.qual_goals_side ?? 8;
    const mToi = th.min_include_toi ?? 100;
    const btnHigh = document.querySelector('#overview-conf-btns button[data-conf="high"]');
    const btnQual = document.querySelector('#overview-conf-btns button[data-conf="qualified"]');
    const btnAll = document.querySelector('#overview-conf-btns button[data-conf="all"]');
    if (btnHigh) {
      btnHigh.textContent = `High Confidence (\u2265${hToi}m & \u2265${hGoals}g)`;
      btnHigh.title = `\u2265${hToi}m 5v5 TOI, \u2265${hGoals} total goals, and \u2265${hSide} GF & \u2265${hSide} GA`;
    }
    if (btnQual) {
      btnQual.textContent = `Qualified (\u2265${qToi}m & \u2265${qGoals}g)`;
      btnQual.title = `\u2265${qToi}m 5v5 TOI, \u2265${qGoals} total goals, and \u2265${qSide} GF & \u2265${qSide} GA`;
    }
    if (btnAll) {
      btnAll.textContent = `All (\u2265${mToi}m)`;
      btnAll.title = `All skaters with \u2265${mToi}m 5v5 TOI`;
    }
    document.getElementById("btn-entity-teams").textContent = `Teams (${S.strengthTeams.length})`;
    document.getElementById("overview-team-ctx-wrap").style.display = isTeams ? "flex" : "none";
    document.getElementById("overview-team-search-wrap").style.display = isTeams ? "flex" : "none";
    document.getElementById("overview-player-team-wrap").style.display = isTeams ? "none" : "flex";
    document.getElementById("overview-player-ctx-wrap").style.display = isTeams ? "none" : "flex";
    document.getElementById("overview-player-search-wrap").style.display = isTeams ? "none" : "flex";

    const rows = getFilteredStrengthRows();
    const label = isTeams ? "teams" : (ovState.entity === "forwards" ? "forwards" : "defensemen");
    document.getElementById("overview-count-badge").textContent = `${rows.length} ${label}`;

    const noteEl = document.getElementById("overview-team-note");
    if (!isTeams && ovState.playerTeam !== "ALL") {
      noteEl.textContent = ovState.conf === "all"
        ? `Showing all ${rows.length} ${ovState.playerTeam} ${label} (incl. unqualified / low-TOI)`
        : `Filtered to ${ovState.playerTeam} (${ovState.conf})`;
    } else {
      noteEl.textContent = "";
    }

    renderScoutingCard(rows);
    drawPowerMatrix(rows);
    renderArchetypeGuide();
    renderStrengthTable(rows);
  }

  function initOverviewTab() {
    document.getElementById("btn-goto-guide").addEventListener("click", () => {
      document.querySelector('.tab-btn[data-tab="tab-intuitive-guide"]').click();
    });
    document.getElementById("btn-goto-advanced").addEventListener("click", () => {
      document.querySelector('.tab-btn[data-tab="tab-leaderboards"]').click();
    });

    document.querySelectorAll("#overview-entity-btns button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#overview-entity-btns button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ovState.entity = btn.dataset.entity;
        ovState.selectedId = null;
        ovState.hoveredIdx = -1;
        ovState.sortDir = -1;
        ovState.sortKey = ovState.entity === "teams"
          ? (ovState.teamMode === "total" ? "overall_total_pct" : "overall_skater_pct")
          : "overall_pct";
        renderOverviewTab();
      });
    });

    document.querySelectorAll("#overview-team-mode-btns button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#overview-team-mode-btns button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ovState.teamMode = btn.dataset.teammode;
        ovState.sortDir = -1;
        ovState.sortKey = ovState.teamMode === "total" ? "overall_total_pct" : "overall_skater_pct";
        renderOverviewTab();
      });
    });

    document.querySelectorAll("#overview-conf-btns button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#overview-conf-btns button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ovState.conf = btn.dataset.conf;
        ovState.hoveredIdx = -1;
        renderOverviewTab();
      });
    });

    document.getElementById("ov-player-team").addEventListener("change", (e) => {
      const nextTeam = e.target.value;
      const prevTeam = ovState.playerTeam;
      if (prevTeam === "ALL" && nextTeam !== "ALL") {
        ovState.prevConfBeforeTeam = ovState.conf;
        ovState.conf = "all";
        syncOvConfButtons();
      } else if (prevTeam !== "ALL" && nextTeam === "ALL") {
        ovState.conf = ovState.prevConfBeforeTeam || "high";
        syncOvConfButtons();
      }
      ovState.playerTeam = nextTeam;
      ovState.selectedId = null;
      ovState.hoveredIdx = -1;
      renderOverviewTab();
    });

    document.getElementById("overview-team-search").addEventListener("input", (e) => {
      ovState.teamSearch = e.target.value;
      ovState.hoveredIdx = -1;
      renderOverviewTab();
    });

    document.getElementById("overview-player-search").addEventListener("input", (e) => {
      ovState.playerSearch = e.target.value;
      ovState.hoveredIdx = -1;
      renderOverviewTab();
    });

    document.getElementById("ov-scouting-select").addEventListener("change", (e) => {
      ovState.selectedId = e.target.value || null;
      const curRows = getFilteredStrengthRows();
      renderScoutingCard(curRows);
      drawPowerMatrix(curRows);
      document.querySelectorAll("#strength-table tbody tr").forEach((el) => {
        el.classList.toggle("selected-row", el.dataset.ovkey === ovState.selectedId);
      });
    });

    const pmCanvas = document.getElementById("power-matrix-canvas");
    const pmTip = document.getElementById("power-matrix-tooltip");
    pmCanvas.addEventListener("mousemove", (e) => {
      if (!ovState.points.length) { pmTip.style.display = "none"; return; }
      const rect = pmCanvas.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (pmCanvas.width / rect.width);
      const py = (e.clientY - rect.top) * (pmCanvas.height / rect.height);
      let bestIdx = -1, bestD = 15;
      ovState.points.forEach((p, i) => {
        const d = Math.hypot(p.px - px, p.py - py);
        if (d < bestD) { bestD = d; bestIdx = i; }
      });
      if (bestIdx !== ovState.hoveredIdx) {
        ovState.hoveredIdx = bestIdx;
        drawPowerMatrix();
      }
      if (bestIdx >= 0) {
        const p = ovState.points[bestIdx];
        const r = p.row;
        if (ovState.entity === "teams") {
          const ov = ovState.teamMode === "total" ? r.overall_total_pct : r.overall_skater_pct;
          pmTip.innerHTML = `<strong>${esc(r.team_abbrev)}</strong> (${esc(r.style_badge)})<br>Overall: ${Math.round(ov)} | Off: ${Math.round(r.offense_pct)} | Def: ${Math.round(r.defense_pct)} | Goalie: ${Math.round(r.goaltending_pct)}<br><span style="color:#cbd5e1;font-family:var(--sans);">${esc(r.scouting_blurb)}</span>`;
        } else {
          pmTip.innerHTML = `<strong>${esc(r.player_name)}</strong> (${esc(r.team_abbrev)} &bull; ${esc(r.role_badge)})<br>Overall: ${Math.round(r.overall_pct)} | Fin: ${Math.round(r.finishing_pct)} | Play: ${Math.round(r.play_driving_pct)} | Def: ${Math.round(r.defense_pct)}<br><span style="color:#cbd5e1;font-family:var(--sans);">${esc(r.scouting_blurb)}</span>`;
        }
        pmTip.style.left = `${Math.min(e.offsetX + 14, pmCanvas.clientWidth - 295)}px`;
        pmTip.style.top = `${Math.max(8, e.offsetY - 56)}px`;
        pmTip.style.display = "block";
      } else {
        pmTip.style.display = "none";
      }
    });
    pmCanvas.addEventListener("mouseleave", () => {
      pmTip.style.display = "none";
      if (ovState.hoveredIdx !== -1) {
        ovState.hoveredIdx = -1;
        drawPowerMatrix();
      }
    });
    pmCanvas.addEventListener("click", (e) => {
      if (!ovState.points.length) return;
      const rect = pmCanvas.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (pmCanvas.width / rect.width);
      const py = (e.clientY - rect.top) * (pmCanvas.height / rect.height);
      let bestIdx = -1, bestD = 15;
      ovState.points.forEach((p, i) => {
        const d = Math.hypot(p.px - px, p.py - py);
        if (d < bestD) { bestD = d; bestIdx = i; }
      });
      if (bestIdx >= 0) {
        ovState.selectedId = ovState.points[bestIdx].key;
        renderOverviewTab();
      }
    });
  }

  function activateSeason(sid) {
    if (!SEASONS[sid]) return;
    currentSeasonId = sid;
    S = buildSeasonCache(sid);
    stopPlayback();

    renderSeasonButtons();
    renderHeaderPills();
    syncPendingView();

    // Reset team filters across tabs on season change
    ovState.selectedId = null;
    ovState.hoveredIdx = -1;
    ovState.playerTeam = "ALL";
    ovState.conf = "high";
    ovState.prevConfBeforeTeam = "high";
    syncOvConfButtons();
    populateOverviewTeamOptions();

    lbState.playerTeam = "ALL";
    lbState.prevSupportPreset = "high_support";
    document.getElementById("lb-support-preset").value = "high_support";
    lbState.teamSort = { key: S.hasTeamWeight ? "B_attack_shootable_oz_ps_team_own" : "B_attack_shootable_oz_mean", dir: 1 };
    lbState.playerSort = { key: S.hasPlayerMl ? "O_i_ml_mean" : "O_i_heur_mean", dir: -1 };
    quadState.xMetric = S.hasTeamWeight ? "B_attack_shootable_oz_ps_team_own" : "B_attack_shootable_oz_mean";
    populateLbPlayerTeamOptions();

    state.oppMode = S.hasAnyMlBuildup ? "ml" : "heur";
    syncOppModeButtons();
    populatePlaybackFilters();

    if (!S.isPending) {
      renderOverviewTab();
      populateQuadXOptions();
      applyGoalFilters();
      renderLeaderboards();
      renderMethodologyTab();
    } else {
      renderEmptyGoal();
    }
  }

  // Initial render
  initOverviewTab();
  renderCheatSheet();
  activateSeason(currentSeasonId);
})();
</script>
</body>
</html>
"""
