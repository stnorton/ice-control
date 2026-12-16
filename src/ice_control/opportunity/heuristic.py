"""Deterministic geometric access heuristic F_i^heur and pilot O_A^heur prototype.

Strictly causal single-frame scoring:
- Possession state is determined purely from instantaneous puck-to-skater distances
  (never from TTI open-ice control or future/outcome fields).
- Attacking and defending goalies are excluded from skater possession assignment,
  passing/shooting lane clearance, and marking pressure because Statsyuk's
  baseline ``q_i`` already conditions on the defending goalie in the net.
- Attacking skaters outside the offensive half or behind the goal line
  (``q_status != "ok"``) receive zero access weight and zero opportunity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ice_control.xg.hypothetical import HypotheticalXGScorer

NET_X_FT = 89.0
NET_Y_FT = 0.0

PossessionState = Literal["attack_possessed", "defend_possessed", "loose_or_contested"]


@dataclass(frozen=True)
class HeuristicParams:
    """Configuration constants for the deterministic geometric access heuristic."""

    carrier_radius_ft: float = 5.0
    carrier_margin_ft: float = 1.0
    puck_speed_fps: float = 65.0
    max_intercept_lead_s: float = 0.35
    pass_dist_scale_ft: float = 35.0
    pass_lane_width_ft: float = 4.0
    shot_lane_width_ft: float = 3.0
    pressure_radius_ft: float = 5.0
    carrier_base_weight: float = 1.0
    receiver_base_weight: float = 0.65
    loose_puck_dist_scale_ft: float = 12.0
    no_shot_weight_attack_poss: float = 0.50
    no_shot_weight_loose: float = 1.25
    no_shot_weight_defend_poss: float = 2.50
    min_clearance_floor: float = 0.02

    def __post_init__(self) -> None:
        positive_fields = (
            "carrier_radius_ft",
            "puck_speed_fps",
            "pass_dist_scale_ft",
            "pass_lane_width_ft",
            "shot_lane_width_ft",
            "pressure_radius_ft",
            "carrier_base_weight",
            "receiver_base_weight",
            "loose_puck_dist_scale_ft",
            "no_shot_weight_attack_poss",
            "no_shot_weight_loose",
            "no_shot_weight_defend_poss",
        )
        for name in positive_fields:
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.carrier_margin_ft < 0.0:
            raise ValueError(f"carrier_margin_ft must be >= 0, got {self.carrier_margin_ft}")
        if self.max_intercept_lead_s < 0.0:
            raise ValueError(
                f"max_intercept_lead_s must be >= 0, got {self.max_intercept_lead_s}"
            )
        if not (0.0 <= self.min_clearance_floor < 1.0):
            raise ValueError(
                f"min_clearance_floor must be in [0, 1), got {self.min_clearance_floor}"
            )


@dataclass
class OpportunityResult:
    """Single-frame geometric access probabilities and expected-goal opportunity."""

    possession_state: PossessionState
    carrier_player_id: int | None
    F_attack_total: float
    F_other_or_no_shot: float
    O_attack: float
    player_table: pd.DataFrame


def point_to_segment_distances(
    points_xy: np.ndarray,
    seg_start_xy: np.ndarray,
    seg_end_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clamped perpendicular distance and unclamped projection ``s`` to a segment.

    Parameters
    ----------
    points_xy:
        Array of shape ``(N, 2)`` (or ``(2,)`` for a single point).
    seg_start_xy:
        Segment start ``(2,)`` corresponding to ``s = 0``.
    seg_end_xy:
        Segment end ``(2,)`` corresponding to ``s = 1``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(perp_dist, proj_s)``, each of shape ``(N,)``.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_xy must have shape (N, 2), got {pts.shape}")

    start = np.asarray(seg_start_xy, dtype=np.float64).reshape(2)
    end = np.asarray(seg_end_xy, dtype=np.float64).reshape(2)
    n = pts.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    seg_vec = end - start
    seg_len_sq = float(np.dot(seg_vec, seg_vec))
    diff = pts - start[None, :]
    if seg_len_sq <= 1e-12:
        proj_s = np.zeros(n, dtype=np.float64)
        perp_dist = np.hypot(diff[:, 0], diff[:, 1])
        return perp_dist, proj_s

    proj_s = (diff @ seg_vec) / seg_len_sq
    s_clamped = np.clip(proj_s, 0.0, 1.0)
    closest = start[None, :] + s_clamped[:, None] * seg_vec[None, :]
    perp_dist = np.hypot(pts[:, 0] - closest[:, 0], pts[:, 1] - closest[:, 1])
    return perp_dist, proj_s


def lane_clearance(
    seg_start_xy: np.ndarray,
    seg_end_xy: np.ndarray,
    defenders_xy: np.ndarray,
    defenders_vxy: np.ndarray,
    *,
    lane_width_ft: float,
    puck_speed_fps: float,
    max_lead_s: float,
    interior_min_s: float = 0.05,
    interior_max_s: float = 0.95,
    min_clearance_floor: float = 0.02,
) -> float:
    """Compute smooth multiplicative lane clearance in ``[min_clearance_floor^k, 1.0]``.

    Each defending skater is evaluated at both current position ``p_def`` and brief
    projected position ``p_def + v_def * min(seg_len / puck_speed_fps, max_lead_s)``.
    Only positions whose unclamped segment projection falls in
    ``[interior_min_s, interior_max_s]`` contribute to blocking.
    """
    def_xy = np.asarray(defenders_xy, dtype=np.float64)
    def_vxy = np.asarray(defenders_vxy, dtype=np.float64)
    if def_xy.size == 0:
        return 1.0
    def_xy = def_xy.reshape(-1, 2)
    def_vxy = def_vxy.reshape(-1, 2)
    if def_xy.shape[0] != def_vxy.shape[0]:
        raise ValueError("defenders_xy and defenders_vxy must have the same row count")

    start = np.asarray(seg_start_xy, dtype=np.float64).reshape(2)
    end = np.asarray(seg_end_xy, dtype=np.float64).reshape(2)
    seg_len = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    if seg_len <= 1e-12:
        return 1.0

    lead_s = min(seg_len / puck_speed_fps, max_lead_s)
    proj_xy = def_xy + def_vxy * lead_s

    d_curr, s_curr = point_to_segment_distances(def_xy, start, end)
    d_proj, s_proj = point_to_segment_distances(proj_xy, start, end)

    in_curr = (s_curr >= interior_min_s) & (s_curr <= interior_max_s)
    in_proj = (s_proj >= interior_min_s) & (s_proj <= interior_max_s)

    d_eff_curr = np.where(in_curr, d_curr, np.inf)
    d_eff_proj = np.where(in_proj, d_proj, np.inf)
    d_eff = np.minimum(d_eff_curr, d_eff_proj)

    active = np.isfinite(d_eff)
    if not np.any(active):
        return 1.0

    block_kernel = np.exp(-((d_eff[active] / lane_width_ft) ** 2))
    factors = 1.0 - (1.0 - min_clearance_floor) * block_kernel
    return float(np.prod(factors))


def marking_clearance(
    target_xy: np.ndarray,
    defenders_xy: np.ndarray,
    pressure_radius_ft: float,
) -> float:
    """Compute smooth marking clearance in ``[0.25, 1.0]`` from nearest defending skater."""
    def_xy = np.asarray(defenders_xy, dtype=np.float64)
    if def_xy.size == 0:
        return 1.0
    def_xy = def_xy.reshape(-1, 2)
    target = np.asarray(target_xy, dtype=np.float64).reshape(2)
    dists = np.hypot(def_xy[:, 0] - target[0], def_xy[:, 1] - target[1])
    d_min = float(np.min(dists))
    return float(0.25 + 0.75 * (1.0 - np.exp(-((d_min / pressure_radius_ft) ** 2))))


def classify_possession(
    puck_xy: np.ndarray,
    att_xy: np.ndarray,
    def_xy: np.ndarray,
    params: HeuristicParams,
) -> tuple[PossessionState, int | None]:
    """Classify instantaneous skater-only puck possession from puck proximity.

    Goalies must be excluded from ``att_xy`` and ``def_xy`` by the caller so a
    crease-bound goaltender near a rebound is never assigned skater possession.
    """
    puck = np.asarray(puck_xy, dtype=np.float64).reshape(2)
    att = np.asarray(att_xy, dtype=np.float64).reshape(-1, 2) if np.asarray(att_xy).size else np.empty((0, 2))
    defn = np.asarray(def_xy, dtype=np.float64).reshape(-1, 2) if np.asarray(def_xy).size else np.empty((0, 2))

    if att.shape[0] > 0:
        d_att = np.hypot(att[:, 0] - puck[0], att[:, 1] - puck[1])
        best_att_idx = int(np.argmin(d_att))
        min_att = float(d_att[best_att_idx])
    else:
        best_att_idx = None
        min_att = np.inf

    if defn.shape[0] > 0:
        d_def = np.hypot(defn[:, 0] - puck[0], defn[:, 1] - puck[1])
        min_def = float(np.min(d_def))
    else:
        min_def = np.inf

    margin = params.carrier_margin_ft
    att_clear = (
        best_att_idx is not None
        and min_att <= params.carrier_radius_ft
        and ((min_def - min_att >= margin) if margin > 0.0 else (min_def > min_att))
    )
    def_clear = (
        np.isfinite(min_def)
        and min_def <= params.carrier_radius_ft
        and ((min_att - min_def >= margin) if margin > 0.0 else (min_att > min_def))
    )

    if att_clear:
        return "attack_possessed", best_att_idx
    if def_clear:
        return "defend_possessed", None
    return "loose_or_contested", None


def _no_shot_weight(state: PossessionState, params: HeuristicParams) -> float:
    if state == "attack_possessed":
        return params.no_shot_weight_attack_poss
    if state == "loose_or_contested":
        return params.no_shot_weight_loose
    return params.no_shot_weight_defend_poss


def score_frame_opportunity(
    frame: pd.DataFrame,
    scorer: HypotheticalXGScorer,
    params: HeuristicParams | None = None,
) -> OpportunityResult:
    """Score attacking skaters' geometric access ``F_i^heur`` and opportunity ``O_i^heur``."""
    cfg = params if params is not None else HeuristicParams()

    required = {"entity_type", "player_id", "is_goalie", "is_scoring_team", "x_att", "y_att", "vx", "vy"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Frame missing required columns: {', '.join(missing)}")

    entity_type = frame["entity_type"].astype(str)
    pucks = frame.loc[entity_type == "puck"]
    if len(pucks) != 1:
        raise ValueError(f"Expected exactly 1 puck row in frame, found {len(pucks)}")
    puck_xy = np.array([float(pucks["x_att"].iloc[0]), float(pucks["y_att"].iloc[0])], dtype=np.float64)
    if not np.all(np.isfinite(puck_xy)):
        raise ValueError("Puck coordinates must be finite")

    players = frame.loc[entity_type == "player"]
    if players.empty:
        raise ValueError("Frame contains no player rows")
    if players["is_scoring_team"].isna().any():
        raise ValueError("Player rows contain missing is_scoring_team values")

    is_scoring = players["is_scoring_team"].astype("boolean").to_numpy(dtype=bool)
    is_goalie = players["is_goalie"].astype("boolean").fillna(False).to_numpy(dtype=bool)

    att_skaters = players.loc[is_scoring & (~is_goalie)].reset_index(drop=True)
    def_skaters = players.loc[(~is_scoring) & (~is_goalie)].reset_index(drop=True)

    att_xy = att_skaters[["x_att", "y_att"]].to_numpy(dtype=np.float64)
    def_xy = def_skaters[["x_att", "y_att"]].to_numpy(dtype=np.float64)
    def_vxy = def_skaters[["vx", "vy"]].to_numpy(dtype=np.float64)

    if att_xy.size > 0 and not np.all(np.isfinite(att_xy)):
        raise ValueError("Attacking skater coordinates must be finite")
    if def_xy.size > 0 and (not np.all(np.isfinite(def_xy)) or not np.all(np.isfinite(def_vxy))):
        raise ValueError("Defending skater coordinates and velocities must be finite")

    possession_state, carrier_idx = classify_possession(puck_xy, att_xy, def_xy, cfg)
    carrier_player_id = (
        int(att_skaters["player_id"].iloc[carrier_idx]) if carrier_idx is not None else None
    )

    n_att = len(att_skaters)
    if n_att == 0:
        a0 = _no_shot_weight(possession_state, cfg)
        empty_table = pd.DataFrame(
            {
                "player_id": pd.Series(dtype="int64"),
                "role": pd.Series(dtype="string"),
                "x_att": pd.Series(dtype="float64"),
                "y_att": pd.Series(dtype="float64"),
                "dist_to_puck_ft": pd.Series(dtype="float64"),
                "q_status": pd.Series(dtype="string"),
                "q_i": pd.Series(dtype="float64"),
                "pass_lane_clearance": pd.Series(dtype="float64"),
                "shot_lane_clearance": pd.Series(dtype="float64"),
                "marking_clearance": pd.Series(dtype="float64"),
                "access_raw": pd.Series(dtype="float64"),
                "F_i": pd.Series(dtype="float64"),
                "P_cond_shooter": pd.Series(dtype="float64"),
                "O_i": pd.Series(dtype="float64"),
            }
        )
        return OpportunityResult(
            possession_state=possession_state,
            carrier_player_id=None,
            F_attack_total=0.0,
            F_other_or_no_shot=a0 / a0,
            O_attack=0.0,
            player_table=empty_table,
        )

    # Strictly causal hypothetical xG scoring using only current attacker coordinates.
    xg_df = scorer.score_points(
        att_xy[:, 0],
        att_xy[:, 1],
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=1.0,
    )
    q_vals = xg_df["q"].to_numpy(dtype=np.float64)
    q_status = xg_df["q_status"].astype(str).to_numpy()
    net_xy = np.array([NET_X_FT, NET_Y_FT], dtype=np.float64)

    dist_to_puck = np.hypot(att_xy[:, 0] - puck_xy[0], att_xy[:, 1] - puck_xy[1])
    roles = np.empty(n_att, dtype=object)
    pass_clearances = np.ones(n_att, dtype=np.float64)
    shot_clearances = np.zeros(n_att, dtype=np.float64)
    mark_clearances = np.zeros(n_att, dtype=np.float64)
    access_raw = np.zeros(n_att, dtype=np.float64)

    for i in range(n_att):
        if q_status[i] != "ok":
            roles[i] = "ineligible"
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
            roles[i] = "carrier"
            pass_clearances[i] = 1.0
            access_raw[i] = cfg.carrier_base_weight * shot_lane * pressure
        elif possession_state == "attack_possessed":
            roles[i] = "receiver"
            d_pass = float(dist_to_puck[i])
            pass_decay = float(np.exp(-d_pass / cfg.pass_dist_scale_ft))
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
            access_raw[i] = cfg.receiver_base_weight * pass_decay * pass_lane * shot_lane * pressure
        else:
            roles[i] = "loose_candidate"
            pass_clearances[i] = 1.0
            d_puck = float(dist_to_puck[i])
            recovery_decay = float(np.exp(-d_puck / cfg.loose_puck_dist_scale_ft))
            access_raw[i] = cfg.receiver_base_weight * recovery_decay * shot_lane * pressure

    a0 = _no_shot_weight(possession_state, cfg)
    sum_access = float(np.sum(access_raw))
    denom = a0 + sum_access

    f_i = access_raw / denom
    f_other = float(a0 / denom)
    p_cond = access_raw / sum_access if sum_access > 0.0 else np.zeros(n_att, dtype=np.float64)
    o_i = np.where(np.isfinite(q_vals), f_i * q_vals, 0.0)

    f_attack_total = float(np.sum(f_i))
    o_attack = float(np.sum(o_i))

    player_table = pd.DataFrame(
        {
            "player_id": att_skaters["player_id"].to_numpy(dtype=np.int64),
            "role": pd.Series(roles, dtype="string"),
            "x_att": att_xy[:, 0],
            "y_att": att_xy[:, 1],
            "dist_to_puck_ft": dist_to_puck,
            "q_status": pd.Series(q_status, dtype="string"),
            "q_i": q_vals,
            "pass_lane_clearance": pass_clearances,
            "shot_lane_clearance": shot_clearances,
            "marking_clearance": mark_clearances,
            "access_raw": access_raw,
            "F_i": f_i,
            "P_cond_shooter": p_cond,
            "O_i": o_i,
        }
    )

    return OpportunityResult(
        possession_state=possession_state,
        carrier_player_id=carrier_player_id,
        F_attack_total=f_attack_total,
        F_other_or_no_shot=f_other,
        O_attack=o_attack,
        player_table=player_table,
    )
