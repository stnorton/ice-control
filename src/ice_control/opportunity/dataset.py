"""Leakage-free horizon dataset builder and feature extraction for F_i^ML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ice_control.control import estimate_velocities
from ice_control.opportunity.heuristic import (
    NET_X_FT,
    NET_Y_FT,
    HeuristicParams,
    classify_possession,
    lane_clearance,
    marking_clearance,
)
from ice_control.xg.hypothetical import (
    HOME_PLATE_POLYGON,
    OFFENSIVE_ZONE_BLUE_LINE_X,
    HypotheticalXGScorer,
    vectorized_point_in_polygon,
)

# Columns that encode future outcomes, shooter identity, or post-release context.
# NEVER allowed as model predictors or passed to causal feature extraction.
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "is_scorer",
        "is_assist1",
        "is_assist2",
        "pbp_scorer_id",
        "shot_type",
        "shot_made",
        "seconds_to_goal",
        "seconds_to_shot",
        "goal_frame_idx",
        "shot_frame_idx",
        "post_release",
        "post_goal",
        "frame_abs_seconds_est",
        "home_score_post",
        "away_score_post",
        "shooting_player_id",
        "scoring_player_id",
        "is_goal_frame",
        "is_shot_frame",
    }
)

CANDIDATE_FEATURE_COLS: tuple[str, ...] = (
    # Spatial / shot geometry
    "x_att",
    "y_att",
    "abs_y_att",
    "dist_to_net",
    "abs_angle_to_net",
    "in_slot_flag",
    "in_home_plate_flag",
    "behind_net_flag",
    "q_i",
    "q_i_eligible",
    # Puck & possession relation
    "dist_to_puck",
    "is_nearest_attacker_to_puck",
    "is_carrier_heuristic",
    "possession_attack",
    "possession_loose",
    "possession_defend",
    "puck_x_att",
    "puck_y_att",
    "puck_dist_to_net",
    "puck_speed",
    # Strictly trailing motion
    "speed",
    "vx_toward_net",
    "closing_speed_to_net",
    "closing_speed_to_puck",
    # Lane & pressure geometry
    "pass_lane_clearance",
    "shot_lane_clearance",
    "marking_clearance",
    "nearest_def_dist",
    "n_def_within_10ft",
    # Team shape / relative rank within frame
    "rank_dist_to_puck",
    "rank_q_i",
    "dist_to_puck_minus_min",
    "q_i_minus_max",
    "n_attack_skaters",
    "n_defend_skaters",
    "manpower_diff",
    # Strictly pre-frame game context
    "score_diff_att",
)

FRAME_FEATURE_COLS: tuple[str, ...] = (
    "puck_x_att",
    "puck_dist_to_net",
    "puck_speed",
    "possession_attack",
    "possession_loose",
    "possession_defend",
    "max_q_i",
    "sum_q_i",
    "carrier_q_i",
    "carrier_shot_lane",
    "max_receiver_access",
    "min_att_dist_to_puck",
    "mean_att_x_att",
    "n_attack_in_oz",
    "manpower_diff",
    "score_diff_att",
)

OUTCOME_CLASSES: tuple[str, ...] = ("attack_shot", "opponent_shot", "no_shot")


@dataclass
class OpportunityDataset:
    """Clean horizon-labeled opportunity dataset with anchor and candidate tables."""

    anchors: pd.DataFrame
    candidates: pd.DataFrame
    horizon_s: float
    audit_counts: dict[str, Any]

    def subset_by_games(self, game_ids: set[int] | np.ndarray | list[int]) -> OpportunityDataset:
        """Return a dataset restricted to the specified ``game_id`` values."""
        gid_set = set(int(g) for g in game_ids)
        anc = self.anchors.loc[self.anchors["game_id"].isin(gid_set)].reset_index(drop=True)
        cand = self.candidates.loc[self.candidates["game_id"].isin(gid_set)].reset_index(drop=True)
        return OpportunityDataset(
            anchors=anc,
            candidates=cand,
            horizon_s=self.horizon_s,
            audit_counts={"subset_n_games": len(gid_set), "subset_n_anchors": len(anc)},
        )


def load_cohort_tables(
    cohort_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load read-only ``goal_audit``, ``tracking``, and ``shot_attempts`` parquet files."""
    analysis_dir = Path(cohort_dir) / "analysis"
    goal_audit = pd.read_parquet(analysis_dir / "goal_audit.parquet")
    tracking = pd.read_parquet(analysis_dir / "tracking.parquet")
    shot_attempts = pd.read_parquet(analysis_dir / "shot_attempts.parquet")
    return goal_audit, tracking, shot_attempts


def _resolve_score_diff_att(frame: pd.DataFrame) -> float:
    """Compute pre-frame attacking-minus-defending score difference safely."""
    if not {"context_home_score", "context_away_score"}.issubset(frame.columns):
        return 0.0
    home_s = pd.to_numeric(frame["context_home_score"].iloc[0], errors="coerce")
    away_s = pd.to_numeric(frame["context_away_score"].iloc[0], errors="coerce")
    if not (np.isfinite(home_s) and np.isfinite(away_s)):
        return 0.0
    diff_home = float(home_s - away_s)
    if {"scoring_team_id", "home_team_id"}.issubset(frame.columns):
        sc_tm = frame["scoring_team_id"].iloc[0]
        hm_tm = frame["home_team_id"].iloc[0]
        if pd.notna(sc_tm) and pd.notna(hm_tm):
            return diff_home if int(sc_tm) == int(hm_tm) else -diff_home
    att_rows = frame.loc[
        (frame["entity_type"].astype(str) == "player")
        & frame["is_scoring_team"].astype("boolean").fillna(False)
    ]
    if "is_home" in att_rows.columns and not att_rows.empty:
        is_home = bool(att_rows["is_home"].iloc[0])
        return diff_home if is_home else -diff_home
    return 0.0


def _extract_anchor_arrays(
    *,
    puck_x: float,
    puck_y: float,
    puck_speed: float,
    att_player_ids: np.ndarray,
    att_xy: np.ndarray,
    att_vx: np.ndarray,
    att_vy: np.ndarray,
    att_speed: np.ndarray,
    def_xy: np.ndarray,
    def_vxy: np.ndarray,
    q_raw: np.ndarray,
    q_elig: np.ndarray,
    score_diff_att: float,
    cfg: HeuristicParams,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Shared pure-NumPy causal feature kernel for both single-frame and batch extraction."""
    n_att = len(att_player_ids)
    n_def = len(def_xy)
    puck_xy = np.array([puck_x, puck_y], dtype=np.float64)
    puck_dist_to_net = float(np.hypot(NET_X_FT - puck_x, puck_y - NET_Y_FT))

    possession_state, carrier_idx = classify_possession(puck_xy, att_xy, def_xy, cfg)
    poss_att = 1.0 if possession_state == "attack_possessed" else 0.0
    poss_loose = 1.0 if possession_state == "loose_or_contested" else 0.0
    poss_def = 1.0 if possession_state == "defend_possessed" else 0.0

    q_i = np.where(q_elig, q_raw, 0.0)
    q_i_eligible = q_elig.astype(np.float64)

    net_xy = np.array([NET_X_FT, NET_Y_FT], dtype=np.float64)
    dx_net = NET_X_FT - att_xy[:, 0]
    dy_net = NET_Y_FT - att_xy[:, 1]
    dist_to_net = np.hypot(dx_net, dy_net)
    abs_angle_to_net = np.abs(np.degrees(np.arctan2(att_xy[:, 1], dx_net)))
    in_slot_flag = ((dist_to_net < 25.0) & (abs_angle_to_net < 30.0)).astype(np.float64)
    in_home_plate_flag = vectorized_point_in_polygon(
        att_xy[:, 0], att_xy[:, 1], HOME_PLATE_POLYGON
    ).astype(np.float64)
    behind_net_flag = (att_xy[:, 0] > NET_X_FT).astype(np.float64)

    dx_puck = puck_x - att_xy[:, 0]
    dy_puck = puck_y - att_xy[:, 1]
    dist_to_puck = np.hypot(dx_puck, dy_puck)
    nearest_att_idx = int(np.argmin(dist_to_puck))
    is_nearest = np.zeros(n_att, dtype=np.float64)
    is_nearest[nearest_att_idx] = 1.0

    is_carrier = np.zeros(n_att, dtype=np.float64)
    if possession_state == "attack_possessed" and carrier_idx is not None:
        is_carrier[carrier_idx] = 1.0

    with np.errstate(divide="ignore", invalid="ignore"):
        closing_to_net = np.where(
            dist_to_net > 1e-9,
            (att_vx * dx_net + att_vy * dy_net) / np.maximum(dist_to_net, 1e-9),
            0.0,
        )
        closing_to_puck = np.where(
            dist_to_puck > 1e-9,
            (att_vx * dx_puck + att_vy * dy_puck) / np.maximum(dist_to_puck, 1e-9),
            0.0,
        )

    pass_clearances = np.ones(n_att, dtype=np.float64)
    shot_clearances = np.zeros(n_att, dtype=np.float64)
    mark_clearances = np.zeros(n_att, dtype=np.float64)
    access_raw = np.zeros(n_att, dtype=np.float64)
    nearest_def_dist = np.full(n_att, 100.0, dtype=np.float64)
    n_def_within_10ft = np.zeros(n_att, dtype=np.float64)

    if n_def > 0:
        d_mat = np.hypot(
            att_xy[:, 0:1] - def_xy[None, :, 0],
            att_xy[:, 1:2] - def_xy[None, :, 1],
        )
        nearest_def_dist = np.min(d_mat, axis=1)
        n_def_within_10ft = np.sum(d_mat <= 10.0, axis=1).astype(np.float64)

    for i in range(n_att):
        if not q_elig[i]:
            pass_clearances[i] = 0.0
            shot_clearances[i] = 0.0
            mark_clearances[i] = 0.0
            access_raw[i] = 0.0
            continue

        p_i = att_xy[i]
        shot_lane = lane_clearance(
            p_i,
            net_xy,
            def_xy,
            def_vxy,
            lane_width_ft=cfg.shot_lane_width_ft,
            puck_speed_fps=cfg.puck_speed_fps,
            max_lead_s=cfg.max_intercept_lead_s,
            min_clearance_floor=cfg.min_clearance_floor,
        )
        pressure = marking_clearance(p_i, def_xy, cfg.pressure_radius_ft)
        shot_clearances[i] = shot_lane
        mark_clearances[i] = pressure

        if possession_state == "attack_possessed" and i == carrier_idx:
            pass_clearances[i] = 1.0
            access_raw[i] = cfg.carrier_base_weight * shot_lane * pressure
        elif possession_state == "attack_possessed":
            pass_decay = float(np.exp(-dist_to_puck[i] / cfg.pass_dist_scale_ft))
            pass_lane = lane_clearance(
                puck_xy,
                p_i,
                def_xy,
                def_vxy,
                lane_width_ft=cfg.pass_lane_width_ft,
                puck_speed_fps=cfg.puck_speed_fps,
                max_lead_s=cfg.max_intercept_lead_s,
                min_clearance_floor=cfg.min_clearance_floor,
            )
            pass_clearances[i] = pass_lane
            access_raw[i] = (
                cfg.receiver_base_weight * pass_decay * pass_lane * shot_lane * pressure
            )
        else:
            pass_clearances[i] = 1.0
            recovery_decay = float(np.exp(-dist_to_puck[i] / cfg.loose_puck_dist_scale_ft))
            access_raw[i] = cfg.receiver_base_weight * recovery_decay * shot_lane * pressure

    if possession_state == "attack_possessed":
        a0 = cfg.no_shot_weight_attack_poss
    elif possession_state == "loose_or_contested":
        a0 = cfg.no_shot_weight_loose
    else:
        a0 = cfg.no_shot_weight_defend_poss
    sum_access = float(np.sum(access_raw))
    denom = a0 + sum_access
    f_i_heur = access_raw / denom
    p_cond_heur = access_raw / sum_access if sum_access > 0.0 else np.zeros(n_att, dtype=np.float64)
    o_i_heur = f_i_heur * q_i

    rank_dist = rankdata(dist_to_puck, method="min").astype(np.float64)
    rank_q = rankdata(-q_i, method="min").astype(np.float64)
    min_dist_puck = float(np.min(dist_to_puck))
    max_q = float(np.max(q_i))
    manpower_diff = float(n_att - n_def)

    cand_cols: dict[str, np.ndarray] = {
        "player_id": att_player_ids,
        "x_att": att_xy[:, 0],
        "y_att": att_xy[:, 1],
        "abs_y_att": np.abs(att_xy[:, 1]),
        "dist_to_net": dist_to_net,
        "abs_angle_to_net": abs_angle_to_net,
        "in_slot_flag": in_slot_flag,
        "in_home_plate_flag": in_home_plate_flag,
        "behind_net_flag": behind_net_flag,
        "q_i": q_i,
        "q_i_eligible": q_i_eligible,
        "dist_to_puck": dist_to_puck,
        "is_nearest_attacker_to_puck": is_nearest,
        "is_carrier_heuristic": is_carrier,
        "possession_attack": np.full(n_att, poss_att, dtype=np.float64),
        "possession_loose": np.full(n_att, poss_loose, dtype=np.float64),
        "possession_defend": np.full(n_att, poss_def, dtype=np.float64),
        "puck_x_att": np.full(n_att, puck_x, dtype=np.float64),
        "puck_y_att": np.full(n_att, puck_y, dtype=np.float64),
        "puck_dist_to_net": np.full(n_att, puck_dist_to_net, dtype=np.float64),
        "puck_speed": np.full(n_att, puck_speed, dtype=np.float64),
        "speed": att_speed,
        "vx_toward_net": att_vx,
        "closing_speed_to_net": closing_to_net,
        "closing_speed_to_puck": closing_to_puck,
        "pass_lane_clearance": pass_clearances,
        "shot_lane_clearance": shot_clearances,
        "marking_clearance": mark_clearances,
        "nearest_def_dist": nearest_def_dist,
        "n_def_within_10ft": n_def_within_10ft,
        "rank_dist_to_puck": rank_dist,
        "rank_q_i": rank_q,
        "dist_to_puck_minus_min": dist_to_puck - min_dist_puck,
        "q_i_minus_max": q_i - max_q,
        "n_attack_skaters": np.full(n_att, float(n_att), dtype=np.float64),
        "n_defend_skaters": np.full(n_att, float(n_def), dtype=np.float64),
        "manpower_diff": np.full(n_att, manpower_diff, dtype=np.float64),
        "score_diff_att": np.full(n_att, score_diff_att, dtype=np.float64),
        "F_i_heur": f_i_heur,
        "P_cond_heur": p_cond_heur,
        "O_i_heur": o_i_heur,
    }

    if possession_state == "attack_possessed" and carrier_idx is not None:
        carrier_q = float(q_i[carrier_idx])
        carrier_shot_lane = float(shot_clearances[carrier_idx])
        recv_mask = np.arange(n_att) != carrier_idx
        if np.any(recv_mask):
            recv_access = (
                pass_clearances[recv_mask] * shot_clearances[recv_mask] * mark_clearances[recv_mask]
            )
            max_recv_access = float(np.max(recv_access))
        else:
            max_recv_access = 0.0
    else:
        carrier_q = 0.0
        carrier_shot_lane = 0.0
        max_recv_access = float(np.max(shot_clearances * mark_clearances))

    frame_summary: dict[str, Any] = {
        "puck_x_att": puck_x,
        "puck_dist_to_net": puck_dist_to_net,
        "puck_speed": puck_speed,
        "possession_attack": poss_att,
        "possession_loose": poss_loose,
        "possession_defend": poss_def,
        "max_q_i": max_q,
        "sum_q_i": float(np.sum(q_i)),
        "carrier_q_i": carrier_q,
        "carrier_shot_lane": carrier_shot_lane,
        "max_receiver_access": max_recv_access,
        "min_att_dist_to_puck": min_dist_puck,
        "mean_att_x_att": float(np.mean(att_xy[:, 0])),
        "n_attack_in_oz": float(np.sum(att_xy[:, 0] >= OFFENSIVE_ZONE_BLUE_LINE_X)),
        "manpower_diff": manpower_diff,
        "score_diff_att": score_diff_att,
        "F_attack_total_heur": float(np.sum(f_i_heur)),
        "F_other_heur": float(a0 / denom),
        "O_attack_heur": float(np.sum(o_i_heur)),
        "possession_state": possession_state,
    }
    return frame_summary, cand_cols


def extract_frame_features(
    frame: pd.DataFrame,
    scorer: HypotheticalXGScorer,
    params: HeuristicParams | None = None,
    *,
    precomputed_q: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Extract strictly causal frame-level and candidate-level features for one frame.

    Never reads any column in ``FORBIDDEN_COLUMNS``.
    """
    cfg = params if params is not None else HeuristicParams()

    drop_cols = [c for c in frame.columns if c in FORBIDDEN_COLUMNS]
    clean = frame.drop(columns=drop_cols) if drop_cols else frame

    entity_type = clean["entity_type"].astype(str)
    pucks = clean.loc[entity_type == "puck"]
    if len(pucks) != 1:
        raise ValueError(f"Expected exactly 1 puck row in frame, found {len(pucks)}")

    puck_row = pucks.iloc[0]
    puck_x = float(puck_row["x_att"])
    puck_y = float(puck_row["y_att"])
    if not (np.isfinite(puck_x) and np.isfinite(puck_y)):
        raise ValueError("Puck coordinates must be finite")
    puck_speed = (
        float(puck_row["speed"])
        if "speed" in pucks.columns and np.isfinite(puck_row["speed"])
        else float(np.hypot(float(puck_row.get("vx", 0.0)), float(puck_row.get("vy", 0.0))))
    )

    players = clean.loc[entity_type == "player"]
    is_scoring = players["is_scoring_team"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    is_goalie = players["is_goalie"].astype("boolean").fillna(False).to_numpy(dtype=bool)

    att_skaters = players.loc[is_scoring & (~is_goalie)].reset_index(drop=True)
    def_skaters = players.loc[(~is_scoring) & (~is_goalie)].reset_index(drop=True)
    n_att = len(att_skaters)
    n_def = len(def_skaters)
    if n_att == 0:
        raise ValueError("Frame contains no attacking skaters")

    att_xy = att_skaters[["x_att", "y_att"]].to_numpy(dtype=np.float64)
    att_vx = att_skaters["vx"].to_numpy(dtype=np.float64) if "vx" in att_skaters.columns else np.zeros(n_att)
    att_vy = att_skaters["vy"].to_numpy(dtype=np.float64) if "vy" in att_skaters.columns else np.zeros(n_att)
    att_speed = (
        att_skaters["speed"].to_numpy(dtype=np.float64)
        if "speed" in att_skaters.columns
        else np.hypot(att_vx, att_vy)
    )
    def_xy = def_skaters[["x_att", "y_att"]].to_numpy(dtype=np.float64)
    def_vxy = (
        def_skaters[["vx", "vy"]].to_numpy(dtype=np.float64)
        if {"vx", "vy"}.issubset(def_skaters.columns)
        else np.zeros((n_def, 2), dtype=np.float64)
    )

    if precomputed_q is not None:
        q_raw, q_status = precomputed_q
    else:
        xg_df = scorer.score_points(
            att_xy[:, 0],
            att_xy[:, 1],
            policy="neutral_marginalized",
            is_forward_mode="common_forward",
            rink_tolerance=1.0,
        )
        q_raw = xg_df["q"].to_numpy(dtype=np.float64)
        q_status = xg_df["q_status"].astype(str).to_numpy()
    q_elig = (q_status == "ok") & np.isfinite(q_raw)

    frame_summary, cand_cols = _extract_anchor_arrays(
        puck_x=puck_x,
        puck_y=puck_y,
        puck_speed=puck_speed,
        att_player_ids=att_skaters["player_id"].to_numpy(dtype=np.int64),
        att_xy=att_xy,
        att_vx=att_vx,
        att_vy=att_vy,
        att_speed=att_speed,
        def_xy=def_xy,
        def_vxy=def_vxy,
        q_raw=q_raw,
        q_elig=q_elig,
        score_diff_att=_resolve_score_diff_att(clean),
        cfg=cfg,
    )
    return frame_summary, pd.DataFrame(cand_cols)


def _label_anchor_horizon(
    *,
    t_a: float,
    tau: float,
    horizon_s: float,
    goal_event_id: int,
    goal_shooter_id: int,
    scoring_team_id: int,
    on_ice_att_ids: set[int],
    sa_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[bool, bool, str, int]:
    """Label a single anchor frame over ``(t_a, t_a + H]`` with clock-ambiguity handling.

    Returns ``(clock_ambiguous, shooter_not_on_ice, outcome_type, target_shooter_id)``.
    """
    t_end = t_a + horizon_s
    t_goal = t_a + tau
    is_goal_hz = tau <= horizon_s + 1e-9

    pre_ta_boundary = False
    inside_indices: list[int] = []
    post_tend_boundary: list[float] = []

    if sa_tuple is not None:
        ev_ids, t_ss, tm_ids, sh_ids = sa_tuple
        other_idx = np.flatnonzero(ev_ids != goal_event_id)
        for idx in other_idx:
            t_s = float(t_ss[idx])
            if t_a - 1.0 <= t_s <= t_a:
                pre_ta_boundary = True
            elif t_a < t_s <= t_end:
                inside_indices.append(int(idx))
            elif t_end < t_s <= t_end + 1.0:
                post_tend_boundary.append(t_s)

    if pre_ta_boundary:
        return True, False, "ambiguous", -1

    if inside_indices:
        i0 = inside_indices[0]
        t_first_pbp = float(t_ss[i0])
        if is_goal_hz:
            if abs(t_first_pbp - t_goal) <= 1.0:
                return True, False, "ambiguous", -1
            if t_goal < t_first_pbp - 1.0:
                if any(t_goal >= ts_b - 1.0 for ts_b in post_tend_boundary):
                    return True, False, "ambiguous", -1
            # Otherwise intermediate shot is clearly earlier than eventual goal.
    else:
        if post_tend_boundary:
            if not (is_goal_hz and all(t_goal < ts_b - 1.0 for ts_b in post_tend_boundary)):
                return True, False, "ambiguous", -1

    # Determine mutually exclusive first-shot outcome in (t_a, t_a + H].
    if inside_indices and (not is_goal_hz or float(t_ss[inside_indices[0]]) < t_goal - 1.0):
        i0 = inside_indices[0]
        shot_team = int(tm_ids[i0])
        if shot_team == scoring_team_id:
            shooter_id = int(sh_ids[i0])
            if shooter_id not in on_ice_att_ids:
                return False, True, "attack_shot", shooter_id
            return False, False, "attack_shot", shooter_id
        return False, False, "opponent_shot", -1

    if is_goal_hz:
        if goal_shooter_id not in on_ice_att_ids:
            return False, True, "attack_shot", goal_shooter_id
        return False, False, "attack_shot", goal_shooter_id

    return False, False, "no_shot", -1


def build_opportunity_dataset(
    goal_audit: pd.DataFrame,
    tracking: pd.DataFrame,
    shot_attempts: pd.DataFrame,
    *,
    horizon_s: float = 2.0,
    scorer: HypotheticalXGScorer | None = None,
    heuristic_params: HeuristicParams | None = None,
) -> OpportunityDataset:
    """Build the strictly causal, anti-leakage horizon dataset from cohort tables."""
    if horizon_s <= 0.0:
        raise ValueError(f"horizon_s must be positive, got {horizon_s}")

    xg_scorer = scorer if scorer is not None else HypotheticalXGScorer()
    cfg = heuristic_params if heuristic_params is not None else HeuristicParams()

    ready_goals = goal_audit.loc[goal_audit["quality_status"] == "ready"].copy()
    ready_meta_cols = ["game_id", "event_id"]
    for opt_col in ("game_date", "shooting_team_id", "shooting_player_id", "period"):
        if opt_col in ready_goals.columns:
            ready_meta_cols.append(opt_col)
    ready_meta = ready_goals[ready_meta_cols].drop_duplicates(["game_id", "event_id"])

    # Filter tracking to ready goals and strictly pre-release frames BEFORE velocity estimation
    # so post-release frames can never touch trailing velocities or features.
    pre_mask = tracking["seconds_to_shot"].to_numpy(dtype=np.float64) < 0.0
    if "post_release" in tracking.columns:
        pre_mask &= ~tracking["post_release"].fillna(False).to_numpy(dtype=bool)
    pre_tracking = tracking.loc[pre_mask].merge(
        ready_meta[["game_id", "event_id"]], on=["game_id", "event_id"], how="inner"
    )

    vel_tracking = estimate_velocities(pre_tracking)

    # Identify 0.5s grid anchors strictly pre-release (tau > 0) and deduplicate per (game, event, tau_grid).
    tau_all = -vel_tracking["seconds_to_shot"].to_numpy(dtype=np.float64)
    grid_mask = (tau_all > 0.0) & (np.round(tau_all * 10.0) % 5 == 0)
    grid_df = vel_tracking.loc[grid_mask].copy()
    grid_df["_tau"] = -grid_df["seconds_to_shot"].to_numpy(dtype=np.float64)
    grid_df["_tau_grid"] = np.round(grid_df["_tau"] * 2.0) / 2.0

    # Canonical anchor frames deduplicated per (game_id, event_id, _tau_grid).
    frame_keys_df = (
        grid_df.sort_values(["game_id", "event_id", "frame_idx"])
        .drop_duplicates(["game_id", "event_id", "_tau_grid"])
        [["game_id", "event_id", "frame_idx", "_tau", "_tau_grid"]]
        .copy()
    )
    n_total_grid_anchors = len(frame_keys_df)

    # Restrict grid_df to deduplicated anchor frames.
    grid_df = grid_df.merge(
        frame_keys_df[["game_id", "event_id", "frame_idx"]],
        on=["game_id", "event_id", "frame_idx"],
        how="inner",
    )

    # Pre-index shot_attempts by (game_id, period) sorted by (period_seconds, sequence).
    sa_work = shot_attempts.copy()
    if "shooting_team_id" not in sa_work.columns and "event_owner_team_id" in sa_work.columns:
        sa_work["shooting_team_id"] = sa_work["event_owner_team_id"]
    if "shooting_team_id" in sa_work.columns and "event_owner_team_id" in sa_work.columns:
        sa_work["shooting_team_id"] = sa_work["shooting_team_id"].fillna(
            sa_work["event_owner_team_id"]
        )
    sort_sa = [c for c in ("period_seconds", "sequence") if c in sa_work.columns]
    if sort_sa:
        sa_work = sa_work.sort_values(sort_sa, kind="mergesort")

    sa_map: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if not sa_work.empty:
        for (g_id, per), grp in sa_work.groupby(["game_id", "period"], sort=False):
            sa_map[(int(g_id), int(per))] = (
                grp["event_id"].to_numpy(dtype=np.int64),
                grp["period_seconds"].to_numpy(dtype=np.float64),
                grp["shooting_team_id"].fillna(-1).to_numpy(dtype=np.int64),
                grp["shooting_player_id"].fillna(-1).to_numpy(dtype=np.int64),
            )

    # Merge game_date / goal shooter / team metadata onto frame_keys_df.
    goal_info = ready_meta.copy()
    if "game_date" not in goal_info.columns:
        goal_info["game_date"] = ""
    frame_meta = (
        grid_df.groupby(["game_id", "event_id", "frame_idx"], as_index=False)
        .agg(
            period=("period", "first"),
            frame_period_seconds_est=("frame_period_seconds_est", "first"),
            pbp_scorer_id=("pbp_scorer_id", "first"),
            scoring_team_id=("scoring_team_id", "first"),
            tau=("_tau", "first"),
            tau_grid=("_tau_grid", "first"),
        )
        .merge(
            goal_info[["game_id", "event_id", "game_date"] + (
                ["shooting_player_id"] if "shooting_player_id" in goal_info.columns else []
            )],
            on=["game_id", "event_id"],
            how="left",
        )
    )
    if "shooting_player_id" in frame_meta.columns:
        frame_meta["goal_shooter_id"] = (
            frame_meta["pbp_scorer_id"].fillna(frame_meta["shooting_player_id"]).astype(np.int64)
        )
    else:
        frame_meta["goal_shooter_id"] = frame_meta["pbp_scorer_id"].astype(np.int64)

    # Step 1: Identify clean anchors (valid puck, >=1 attacking skater, unambiguous horizon label,
    # and target shooter on ice at anchor frame).
    puck_counts = (
        grid_df.loc[grid_df["entity_type"].astype(str) == "puck"]
        .groupby(["game_id", "event_id", "frame_idx"])
        .size()
    )
    valid_puck_keys = set(puck_counts.index[puck_counts == 1])

    att_mask_grid = (
        (grid_df["entity_type"].astype(str) == "player")
        & grid_df["is_scoring_team"].astype("boolean").fillna(False)
        & (~grid_df["is_goalie"].astype("boolean").fillna(False))
    )
    on_ice_att_map: dict[tuple[int, int, int], set[int]] = (
        grid_df.loc[att_mask_grid]
        .groupby(["game_id", "event_id", "frame_idx"])["player_id"]
        .agg(set)
        .to_dict()
    )

    n_missing_puck = 0
    n_no_attackers = 0
    n_clock_ambig = 0
    n_shooter_not_on_ice = 0
    clean_meta_rows: list[dict[str, Any]] = []

    for row in frame_meta.itertuples(index=False):
        key = (int(row.game_id), int(row.event_id), int(row.frame_idx))
        if key not in valid_puck_keys:
            n_missing_puck += 1
            continue
        on_ice_set = on_ice_att_map.get(key)
        if not on_ice_set:
            n_no_attackers += 1
            continue

        ambig, not_on_ice, outcome_type, target_shooter = _label_anchor_horizon(
            t_a=float(row.frame_period_seconds_est),
            tau=float(row.tau),
            horizon_s=float(horizon_s),
            goal_event_id=int(row.event_id),
            goal_shooter_id=int(row.goal_shooter_id),
            scoring_team_id=int(row.scoring_team_id),
            on_ice_att_ids={int(pid) for pid in on_ice_set},
            sa_tuple=sa_map.get((int(row.game_id), int(row.period))),
        )
        if ambig:
            n_clock_ambig += 1
            continue
        if not_on_ice:
            n_shooter_not_on_ice += 1
            continue

        clean_meta_rows.append(
            {
                "game_id": int(row.game_id),
                "event_id": int(row.event_id),
                "frame_idx": int(row.frame_idx),
                "game_date": str(row.game_date),
                "period": int(row.period),
                "scoring_team_id": int(row.scoring_team_id),
                "tau": float(row.tau),
                "tau_grid": float(row.tau_grid),
                "outcome_type": outcome_type,
                "target_shooter_id": int(target_shooter),
            }
        )

    clean_meta = pd.DataFrame(clean_meta_rows)
    if clean_meta.empty:
        raise ValueError("No clean anchor frames remained after filtering")

    clean_meta = clean_meta.sort_values(["game_id", "event_id", "frame_idx"]).reset_index(drop=True)
    clean_meta["anchor_id"] = np.arange(len(clean_meta), dtype=np.int64)
    goal_anchor_counts = clean_meta.groupby(["game_id", "event_id"])["anchor_id"].transform("count")
    clean_meta["anchor_weight"] = 1.0 / goal_anchor_counts.to_numpy(dtype=np.float64)

    # Step 2: Strip all forbidden columns BEFORE causal feature extraction.
    drop_forbidden = [c for c in grid_df.columns if c in FORBIDDEN_COLUMNS or c in {"_tau", "_tau_grid"}]
    causal_grid = (
        grid_df.drop(columns=drop_forbidden)
        .merge(
            clean_meta[["game_id", "event_id", "frame_idx", "anchor_id"]],
            on=["game_id", "event_id", "frame_idx"],
            how="inner",
        )
        .sort_values("anchor_id", kind="mergesort")
        .reset_index(drop=True)
    )

    # Batch-score hypothetical xG across all attacking skaters in one vectorized C++ call.
    ent_str = causal_grid["entity_type"].astype(str).to_numpy()
    is_puck_arr = ent_str == "puck"
    is_player_arr = ent_str == "player"
    is_sc_arr = causal_grid["is_scoring_team"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    is_gk_arr = causal_grid["is_goalie"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    is_att_sk = is_player_arr & is_sc_arr & (~is_gk_arr)
    is_def_sk = is_player_arr & (~is_sc_arr) & (~is_gk_arr)

    att_indices = np.flatnonzero(is_att_sk)
    batch_xg = xg_scorer.score_points(
        causal_grid.loc[att_indices, "x_att"].to_numpy(dtype=np.float64),
        causal_grid.loc[att_indices, "y_att"].to_numpy(dtype=np.float64),
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=1.0,
    )
    q_all = np.full(len(causal_grid), np.nan, dtype=np.float64)
    q_elig_all = np.zeros(len(causal_grid), dtype=bool)
    q_vals_batch = batch_xg["q"].to_numpy(dtype=np.float64)
    q_stat_batch = batch_xg["q_status"].astype(str).to_numpy()
    q_all[att_indices] = q_vals_batch
    q_elig_all[att_indices] = (q_stat_batch == "ok") & np.isfinite(q_vals_batch)

    # Pre-extract raw NumPy columns once for fast O(N) slicing across anchors.
    aid_arr = causal_grid["anchor_id"].to_numpy(dtype=np.int64)
    pid_arr = causal_grid["player_id"].fillna(-1).to_numpy(dtype=np.int64)
    x_arr = causal_grid["x_att"].to_numpy(dtype=np.float64)
    y_arr = causal_grid["y_att"].to_numpy(dtype=np.float64)
    vx_arr = causal_grid["vx"].to_numpy(dtype=np.float64)
    vy_arr = causal_grid["vy"].to_numpy(dtype=np.float64)
    spd_arr = causal_grid["speed"].to_numpy(dtype=np.float64)

    has_ctx_scores = {"context_home_score", "context_away_score"}.issubset(causal_grid.columns)
    if has_ctx_scores:
        hs_arr = pd.to_numeric(causal_grid["context_home_score"], errors="coerce").to_numpy(dtype=np.float64)
        as_arr = pd.to_numeric(causal_grid["context_away_score"], errors="coerce").to_numpy(dtype=np.float64)
        if {"scoring_team_id", "home_team_id"}.issubset(causal_grid.columns):
            st_arr = pd.to_numeric(causal_grid["scoring_team_id"], errors="coerce").to_numpy(dtype=np.float64)
            ht_arr = pd.to_numeric(causal_grid["home_team_id"], errors="coerce").to_numpy(dtype=np.float64)
            diff_arr = np.where(
                np.isfinite(hs_arr) & np.isfinite(as_arr) & np.isfinite(st_arr) & np.isfinite(ht_arr),
                np.where(st_arr == ht_arr, hs_arr - as_arr, as_arr - hs_arr),
                0.0,
            )
        else:
            diff_arr = np.zeros(len(causal_grid), dtype=np.float64)
    else:
        diff_arr = np.zeros(len(causal_grid), dtype=np.float64)

    splits = np.flatnonzero(np.diff(aid_arr)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(aid_arr)]))

    # Step 3: Extract frame-level and candidate-level causal features per anchor.
    anchor_records: list[dict[str, Any]] = []
    cand_col_chunks: dict[str, list[np.ndarray]] = {}

    clean_aids = clean_meta["anchor_id"].to_numpy(dtype=np.int64)
    clean_gids = clean_meta["game_id"].to_numpy(dtype=np.int64)
    clean_eids = clean_meta["event_id"].to_numpy(dtype=np.int64)
    clean_fidxs = clean_meta["frame_idx"].to_numpy(dtype=np.int64)
    clean_dates = clean_meta["game_date"].astype(str).to_numpy()
    clean_periods = clean_meta["period"].to_numpy(dtype=np.int64)
    clean_teams = clean_meta["scoring_team_id"].to_numpy(dtype=np.int64)
    clean_taus = clean_meta["tau"].to_numpy(dtype=np.float64)
    clean_tau_grids = clean_meta["tau_grid"].to_numpy(dtype=np.float64)
    clean_weights = clean_meta["anchor_weight"].to_numpy(dtype=np.float64)
    clean_outcomes = clean_meta["outcome_type"].astype(str).to_numpy()
    clean_shooters = clean_meta["target_shooter_id"].to_numpy(dtype=np.int64)

    for j in range(len(starts)):
        lo, hi = int(starts[j]), int(ends[j])
        aid = int(aid_arr[lo])
        assert aid == int(clean_aids[j])

        p_pos = lo + int(np.flatnonzero(is_puck_arr[lo:hi])[0])
        att_sl = lo + np.flatnonzero(is_att_sk[lo:hi])
        def_sl = lo + np.flatnonzero(is_def_sk[lo:hi])

        att_xy = np.column_stack((x_arr[att_sl], y_arr[att_sl]))
        def_xy = np.column_stack((x_arr[def_sl], y_arr[def_sl])) if len(def_sl) else np.empty((0, 2), dtype=np.float64)
        def_vxy = np.column_stack((vx_arr[def_sl], vy_arr[def_sl])) if len(def_sl) else np.empty((0, 2), dtype=np.float64)

        frame_summary, cand_cols = _extract_anchor_arrays(
            puck_x=float(x_arr[p_pos]),
            puck_y=float(y_arr[p_pos]),
            puck_speed=float(spd_arr[p_pos]) if np.isfinite(spd_arr[p_pos]) else 0.0,
            att_player_ids=pid_arr[att_sl],
            att_xy=att_xy,
            att_vx=vx_arr[att_sl],
            att_vy=vy_arr[att_sl],
            att_speed=spd_arr[att_sl],
            def_xy=def_xy,
            def_vxy=def_vxy,
            q_raw=q_all[att_sl],
            q_elig=q_elig_all[att_sl],
            score_diff_att=float(diff_arr[lo]),
            cfg=cfg,
        )

        n_att = len(att_sl)
        outcome_type = str(clean_outcomes[j])
        target_shooter = int(clean_shooters[j])
        cand_cols["anchor_id"] = np.full(n_att, aid, dtype=np.int64)
        cand_cols["game_id"] = np.full(n_att, int(clean_gids[j]), dtype=np.int64)
        cand_cols["event_id"] = np.full(n_att, int(clean_eids[j]), dtype=np.int64)
        cand_cols["frame_idx"] = np.full(n_att, int(clean_fidxs[j]), dtype=np.int64)
        cand_cols["anchor_weight"] = np.full(n_att, float(clean_weights[j]), dtype=np.float64)
        cand_cols["outcome_type"] = np.full(n_att, outcome_type, dtype=object)
        cand_cols["is_target_shooter"] = (
            (outcome_type == "attack_shot") & (cand_cols["player_id"] == target_shooter)
        )

        if not cand_col_chunks:
            cand_col_chunks = {k: [v] for k, v in cand_cols.items()}
        else:
            for k, v in cand_cols.items():
                cand_col_chunks[k].append(v)

        anc_rec: dict[str, Any] = {
            "anchor_id": aid,
            "game_id": int(clean_gids[j]),
            "event_id": int(clean_eids[j]),
            "frame_idx": int(clean_fidxs[j]),
            "game_date": str(clean_dates[j]),
            "period": int(clean_periods[j]),
            "scoring_team_id": int(clean_teams[j]),
            "tau": float(clean_taus[j]),
            "tau_grid": float(clean_tau_grids[j]),
            "anchor_weight": float(clean_weights[j]),
            "outcome_type": outcome_type,
            "target_shooter_id": target_shooter,
            "n_attack_skaters": n_att,
        }
        anc_rec.update(frame_summary)
        anchor_records.append(anc_rec)

    anchors_df = pd.DataFrame(anchor_records)
    cand_col_order = [
        "anchor_id",
        "game_id",
        "event_id",
        "frame_idx",
        "player_id",
        *CANDIDATE_FEATURE_COLS,
        "F_i_heur",
        "P_cond_heur",
        "O_i_heur",
        "anchor_weight",
        "outcome_type",
        "is_target_shooter",
    ]
    candidates_df = pd.DataFrame(
        {col: np.concatenate(cand_col_chunks[col]) for col in cand_col_order}
    )
    candidates_df["outcome_type"] = candidates_df["outcome_type"].astype(str)

    outcome_counts = {str(k): int(v) for k, v in anchors_df["outcome_type"].value_counts().items()}
    audit_counts = {
        "horizon_s": float(horizon_s),
        "n_ready_goals_input": int(len(ready_meta)),
        "n_ready_goals_clean": int(anchors_df[["game_id", "event_id"]].drop_duplicates().shape[0]),
        "n_ready_games_clean": int(anchors_df["game_id"].nunique()),
        "n_total_grid_anchors": int(n_total_grid_anchors),
        "n_excluded_missing_puck": int(n_missing_puck),
        "n_excluded_no_attackers": int(n_no_attackers),
        "n_excluded_clock_ambiguous": int(n_clock_ambig),
        "n_excluded_shooter_not_on_ice": int(n_shooter_not_on_ice),
        "n_clean_anchors": int(len(anchors_df)),
        "n_clean_candidate_rows": int(len(candidates_df)),
        "outcome_counts": outcome_counts,
        "anchor_weight_sum": float(anchors_df["anchor_weight"].sum()),
    }

    return OpportunityDataset(
        anchors=anchors_df,
        candidates=candidates_df,
        horizon_s=float(horizon_s),
        audit_counts=audit_counts,
    )


def split_by_game_chronological(
    dataset: OpportunityDataset,
    *,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> dict[str, OpportunityDataset]:
    """Chronologically partition games into disjoint ``train``, ``val``, and ``test`` splits."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    games = (
        dataset.anchors[["game_id", "game_date"]]
        .drop_duplicates("game_id")
        .sort_values(["game_date", "game_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    n_games = len(games)
    if n_games < 3:
        raise ValueError(f"Need at least 3 games for train/val/test split, got {n_games}")

    n_train = max(1, int(round(n_games * train_frac)))
    n_val = max(1, int(round(n_games * val_frac)))
    if n_train + n_val >= n_games:
        n_val = max(1, n_games - n_train - 1)
        if n_train + n_val >= n_games:
            n_train = max(1, n_games - 2)
            n_val = 1

    train_games = games["game_id"].iloc[:n_train].to_numpy(dtype=np.int64)
    val_games = games["game_id"].iloc[n_train : n_train + n_val].to_numpy(dtype=np.int64)
    test_games = games["game_id"].iloc[n_train + n_val :].to_numpy(dtype=np.int64)

    # Assert strict disjointness.
    assert len(set(train_games) & set(val_games)) == 0
    assert len(set(train_games) & set(test_games)) == 0
    assert len(set(val_games) & set(test_games)) == 0

    return {
        "train": dataset.subset_by_games(train_games),
        "val": dataset.subset_by_games(val_games),
        "test": dataset.subset_by_games(test_games),
    }
