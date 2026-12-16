"""Unweighted spatial ice-control models: geometric Voronoi and Spearman-style TTI."""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .grid import ATTACKED_NET_X_FT, DEFENDED_NET_X_FT, RinkGrid

GoaliePolicy = Literal["exclude", "crease_only", "include"]
VALID_GOALIE_POLICIES: tuple[GoaliePolicy, ...] = ("exclude", "crease_only", "include")


@dataclass(frozen=True)
class ControlParams:
    """Configuration for unweighted ice-control evaluation."""

    reaction_time_s: float = 0.35
    skater_max_speed_fps: float = 28.0
    puck_speed_fps: float = 65.0
    tti_sigma_s: float = 0.45
    lambda_control: float = 4.3
    dt_int: float = 0.05
    t_max_extra: float = 6.0
    convergence_tol: float = 1e-4
    goalie_policy: GoaliePolicy = "exclude"
    crease_radius_ft: float = 8.0

    def __post_init__(self) -> None:
        if self.reaction_time_s < 0:
            raise ValueError("reaction_time_s must be non-negative")
        if self.skater_max_speed_fps <= 0:
            raise ValueError("skater_max_speed_fps must be positive")
        if self.puck_speed_fps <= 0:
            raise ValueError("puck_speed_fps must be positive")
        if self.tti_sigma_s <= 0:
            raise ValueError("tti_sigma_s must be positive")
        if self.lambda_control <= 0:
            raise ValueError("lambda_control must be positive")
        if self.dt_int <= 0:
            raise ValueError("dt_int must be positive")
        if self.t_max_extra <= 0:
            raise ValueError("t_max_extra must be positive")
        if self.convergence_tol < 0:
            raise ValueError("convergence_tol must be non-negative")
        if self.goalie_policy not in VALID_GOALIE_POLICIES:
            raise ValueError(
                f"goalie_policy must be one of {VALID_GOALIE_POLICIES}, got {self.goalie_policy!r}"
            )
        if self.crease_radius_ft < 0:
            raise ValueError("crease_radius_ft must be non-negative")


@dataclass
class ControlResult:
    """Single-frame ice-control surface and summary metrics."""

    model_name: str
    player_control: np.ndarray
    attack_control: np.ndarray
    defend_control: np.ndarray
    residual_prob: np.ndarray
    player_ids: np.ndarray
    entity_ids: np.ndarray
    is_scoring_team: np.ndarray
    is_goalie: np.ndarray
    C_attack_rink: float
    C_attack_oz: float
    C_attack_shootable_oz: float
    C_attack_slot: float
    C_attack_home_plate: float
    C_attack_puck: float
    C_defend_puck: float
    residual_puck: float
    max_residual_prob: float
    mean_residual_prob: float
    converged: bool
    n_steps_run: int
    player_shares: pd.DataFrame


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-free logistic sigmoid with exact antisymmetry around 0."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _eligibility_mask(
    target_x: np.ndarray,
    target_y: np.ndarray,
    is_scoring_team: np.ndarray,
    is_goalie: np.ndarray,
    params: ControlParams,
) -> np.ndarray:
    """Return boolean (N, M) mask indicating which players contest each target cell."""
    n_players = is_goalie.shape[0]
    n_targets = target_x.shape[0]
    eligible = np.ones((n_players, n_targets), dtype=bool)
    if not np.any(is_goalie):
        return eligible

    if params.goalie_policy == "exclude":
        eligible[is_goalie, :] = False
    elif params.goalie_policy == "crease_only":
        goal_x = np.where(is_scoring_team[is_goalie], DEFENDED_NET_X_FT, ATTACKED_NET_X_FT)
        dist_goal = np.hypot(target_x[None, :] - goal_x[:, None], target_y[None, :])
        eligible[is_goalie, :] = dist_goal <= params.crease_radius_ft
    return eligible


def _extract_frame_entities(
    frame: pd.DataFrame, require_velocity: bool
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
]:
    """Validate and extract player and puck arrays from a single frame DataFrame."""
    required = {"entity_type", "x_att", "y_att", "is_scoring_team", "is_goalie"}
    if require_velocity:
        required |= {"vx", "vy"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Frame missing required columns: {', '.join(missing)}")

    entity_type = frame["entity_type"].astype(str)
    pucks = frame.loc[entity_type == "puck"]
    if len(pucks) != 1:
        raise ValueError(f"Expected exactly 1 puck row in frame, found {len(pucks)}")
    puck_x = float(pucks["x_att"].iloc[0])
    puck_y = float(pucks["y_att"].iloc[0])

    players = frame.loc[entity_type == "player"]
    if players.empty:
        raise ValueError("Frame contains no player rows")
    if players["is_scoring_team"].isna().any():
        raise ValueError("Player rows contain missing is_scoring_team values")

    px = players["x_att"].to_numpy(dtype=np.float64)
    py = players["y_att"].to_numpy(dtype=np.float64)
    if require_velocity:
        vx = players["vx"].to_numpy(dtype=np.float64)
        vy = players["vy"].to_numpy(dtype=np.float64)
    else:
        vx = np.zeros_like(px)
        vy = np.zeros_like(py)

    is_scoring = players["is_scoring_team"].astype("boolean").to_numpy(dtype=bool)
    is_goalie = players["is_goalie"].astype("boolean").fillna(False).to_numpy(dtype=bool)

    if "player_id" in players.columns:
        player_ids = players["player_id"].fillna(-1).to_numpy(dtype=np.int64)
    else:
        player_ids = np.arange(len(players), dtype=np.int64)
    if "entity_id" in players.columns:
        entity_ids = players["entity_id"].fillna(-1).to_numpy(dtype=np.int64)
    else:
        entity_ids = np.arange(len(players), dtype=np.int64)

    return px, py, vx, vy, is_scoring, is_goalie, player_ids, entity_ids, puck_x, puck_y


def _area_weighted_mean(values: np.ndarray, area: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute area-weighted mean along the last axis over boolean region mask."""
    if not np.any(mask):
        return np.zeros(values.shape[:-1], dtype=np.float64)
    weights = area[mask]
    total_area = float(weights.sum())
    if total_area <= 0:
        return np.zeros(values.shape[:-1], dtype=np.float64)
    return (values[..., mask] @ weights) / total_area


def _build_result(
    model_name: str,
    player_control: np.ndarray,
    puck_player_control: np.ndarray,
    grid: RinkGrid,
    player_ids: np.ndarray,
    entity_ids: np.ndarray,
    is_scoring_team: np.ndarray,
    is_goalie: np.ndarray,
    converged: bool,
    n_steps_run: int,
) -> ControlResult:
    """Assemble ControlResult and exact additive player shares from cell probabilities."""
    attack_control = player_control[is_scoring_team].sum(axis=0)
    defend_control = player_control[~is_scoring_team].sum(axis=0)
    total_control = attack_control + defend_control
    residual_prob = np.maximum(0.0, 1.0 - total_control)

    attack_puck = float(puck_player_control[is_scoring_team].sum())
    defend_puck = float(puck_player_control[~is_scoring_team].sum())
    residual_puck = float(max(0.0, 1.0 - attack_puck - defend_puck))

    area = grid.area_sqft
    all_mask = np.ones(grid.n_cells, dtype=bool)
    p_rink = _area_weighted_mean(player_control, area, all_mask)
    p_oz = _area_weighted_mean(player_control, area, grid.in_offensive_zone)
    p_shoot = _area_weighted_mean(player_control, area, grid.in_shootable_oz)
    p_slot = _area_weighted_mean(player_control, area, grid.in_slot)
    p_hp = _area_weighted_mean(player_control, area, grid.in_home_plate)

    # Compute team totals directly as sums of player shares so additivity holds identically.
    c_attack_rink = float(p_rink[is_scoring_team].sum())
    c_attack_oz = float(p_oz[is_scoring_team].sum())
    c_attack_shoot = float(p_shoot[is_scoring_team].sum())
    c_attack_slot = float(p_slot[is_scoring_team].sum())
    c_attack_hp = float(p_hp[is_scoring_team].sum())

    player_shares = pd.DataFrame(
        {
            "entity_id": entity_ids,
            "player_id": player_ids,
            "is_scoring_team": is_scoring_team,
            "is_goalie": is_goalie,
            "share_rink": p_rink,
            "share_oz": p_oz,
            "share_shootable_oz": p_shoot,
            "share_slot": p_slot,
            "share_home_plate": p_hp,
            "control_puck": puck_player_control,
        }
    )

    return ControlResult(
        model_name=model_name,
        player_control=player_control,
        attack_control=attack_control,
        defend_control=defend_control,
        residual_prob=residual_prob,
        player_ids=player_ids,
        entity_ids=entity_ids,
        is_scoring_team=is_scoring_team,
        is_goalie=is_goalie,
        C_attack_rink=c_attack_rink,
        C_attack_oz=c_attack_oz,
        C_attack_shootable_oz=c_attack_shoot,
        C_attack_slot=c_attack_slot,
        C_attack_home_plate=c_attack_hp,
        C_attack_puck=attack_puck,
        C_defend_puck=defend_puck,
        residual_puck=residual_puck,
        max_residual_prob=float(np.max(residual_prob)) if residual_prob.size else 0.0,
        mean_residual_prob=float(_area_weighted_mean(residual_prob, area, all_mask)),
        converged=converged,
        n_steps_run=n_steps_run,
        player_shares=player_shares,
    )


def _solve_geometric_targets(
    px: np.ndarray,
    py: np.ndarray,
    is_scoring_team: np.ndarray,
    is_goalie: np.ndarray,
    target_x: np.ndarray,
    target_y: np.ndarray,
    params: ControlParams,
) -> np.ndarray:
    """Assign nearest-player Voronoi control over (N, M) targets, splitting ties evenly."""
    eligible = _eligibility_mask(target_x, target_y, is_scoring_team, is_goalie, params)
    dist = np.hypot(target_x[None, :] - px[:, None], target_y[None, :] - py[:, None])
    masked_dist = np.where(eligible, dist, np.inf)
    min_dist = np.min(masked_dist, axis=0, keepdims=True)
    is_winner = np.isfinite(min_dist) & (masked_dist <= min_dist + 1e-12)
    tie_count = is_winner.sum(axis=0, keepdims=True)
    return np.where(tie_count > 0, is_winner / np.maximum(tie_count, 1), 0.0)


def _solve_tti_targets(
    px: np.ndarray,
    py: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    is_scoring_team: np.ndarray,
    is_goalie: np.ndarray,
    puck_x: float,
    puck_y: float,
    target_x: np.ndarray,
    target_y: np.ndarray,
    params: ControlParams,
) -> tuple[np.ndarray, bool, int]:
    """Integrate Spearman-style TTI control probabilities over (N, M) targets."""
    eligible = _eligibility_mask(target_x, target_y, is_scoring_team, is_goalie, params)
    n_players, n_targets = eligible.shape

    p_react_x = px + vx * params.reaction_time_s
    p_react_y = py + vy * params.reaction_time_s
    dist_player = np.hypot(
        target_x[None, :] - p_react_x[:, None], target_y[None, :] - p_react_y[:, None]
    )
    t_intercept = params.reaction_time_s + dist_player / params.skater_max_speed_fps
    t_puck = np.hypot(target_x - puck_x, target_y - puck_y) / params.puck_speed_fps

    logistic_scale = math.pi / (math.sqrt(3.0) * params.tti_sigma_s)
    rate_dt = params.lambda_control * params.dt_int
    base_arg = logistic_scale * (t_puck[None, :] - t_intercept)
    step_arg = logistic_scale * params.dt_int

    C = np.zeros((n_players, n_targets), dtype=np.float64)
    has_any_eligible = np.any(eligible, axis=0)
    if not np.any(has_any_eligible):
        return C, False, 0

    n_max_steps = int(math.ceil(params.t_max_extra / params.dt_int))
    converged = False
    steps_run = 0

    for k in range(n_max_steps):
        steps_run = k + 1
        p_rem = np.maximum(0.0, 1.0 - C.sum(axis=0))
        if np.max(p_rem[has_any_eligible]) <= params.convergence_tol:
            converged = True
            steps_run = k
            break

        f_k = _sigmoid(base_arg + k * step_arg)
        raw_dC = (p_rem[None, :] * rate_dt) * f_k
        raw_dC = np.where(eligible, raw_dC, 0.0)

        step_sum = raw_dC.sum(axis=0)
        overshoot = step_sum > p_rem
        if np.any(overshoot):
            scale = np.where(overshoot, p_rem / np.maximum(step_sum, 1e-15), 1.0)
            raw_dC *= scale[None, :]

        C += raw_dC

    # Final guard against 1-ULP sum > 1.0 and final convergence check.
    total = C.sum(axis=0)
    over = total > 1.0
    if np.any(over):
        C[:, over] /= total[over][None, :]
        total = C.sum(axis=0)

    if not converged and np.any(has_any_eligible):
        final_rem = np.maximum(0.0, 1.0 - total)
        if np.max(final_rem[has_any_eligible]) <= params.convergence_tol:
            converged = True

    return C, converged, steps_run


def geometric_control(
    frame: pd.DataFrame,
    grid: RinkGrid,
    params: ControlParams | None = None,
) -> ControlResult:
    """Compute nearest-skater Voronoi control on ``grid`` and at the puck location."""
    cfg = params or ControlParams()
    px, py, _, _, is_scoring, is_goalie, player_ids, entity_ids, puck_x, puck_y = (
        _extract_frame_entities(frame, require_velocity=False)
    )
    player_control = _solve_geometric_targets(
        px, py, is_scoring, is_goalie, grid.x, grid.y, cfg
    )
    puck_control = _solve_geometric_targets(
        px,
        py,
        is_scoring,
        is_goalie,
        np.array([puck_x], dtype=np.float64),
        np.array([puck_y], dtype=np.float64),
        cfg,
    )[:, 0]
    return _build_result(
        model_name="geometric",
        player_control=player_control,
        puck_player_control=puck_control,
        grid=grid,
        player_ids=player_ids,
        entity_ids=entity_ids,
        is_scoring_team=is_scoring,
        is_goalie=is_goalie,
        converged=True,
        n_steps_run=1,
    )


def tti_control(
    frame: pd.DataFrame,
    grid: RinkGrid,
    params: ControlParams | None = None,
) -> ControlResult:
    """Compute Spearman-style probabilistic TTI ice control on ``grid`` and at puck."""
    cfg = params or ControlParams()
    px, py, vx, vy, is_scoring, is_goalie, player_ids, entity_ids, puck_x, puck_y = (
        _extract_frame_entities(frame, require_velocity=True)
    )
    player_control, converged, steps_run = _solve_tti_targets(
        px, py, vx, vy, is_scoring, is_goalie, puck_x, puck_y, grid.x, grid.y, cfg
    )
    puck_control, _, _ = _solve_tti_targets(
        px,
        py,
        vx,
        vy,
        is_scoring,
        is_goalie,
        puck_x,
        puck_y,
        np.array([puck_x], dtype=np.float64),
        np.array([puck_y], dtype=np.float64),
        cfg,
    )
    return _build_result(
        model_name="tti",
        player_control=player_control,
        puck_player_control=puck_control[:, 0],
        grid=grid,
        player_ids=player_ids,
        entity_ids=entity_ids,
        is_scoring_team=is_scoring,
        is_goalie=is_goalie,
        converged=converged,
        n_steps_run=steps_run,
    )


def evaluate_frames(
    tracking: pd.DataFrame,
    grid: RinkGrid,
    params: ControlParams | None = None,
    models: tuple[Literal["geometric", "tti"], ...] = ("geometric", "tti"),
) -> pd.DataFrame:
    """Evaluate frame-level ice-control summaries across all frames in ``tracking``."""
    cfg = params or ControlParams()
    rows: list[dict] = []
    group_cols = ["game_id", "event_id", "frame_idx"]
    for (game_id, event_id, frame_idx), frame in tracking.groupby(group_cols, sort=True):
        base: dict[str, object] = {
            "game_id": int(game_id),
            "event_id": int(event_id),
            "frame_idx": int(frame_idx),
            "resolution_ft": grid.resolution_ft,
            "goalie_policy": cfg.goalie_policy,
        }
        if "seconds_to_shot" in frame.columns:
            base["seconds_to_shot"] = float(frame["seconds_to_shot"].iloc[0])
        if "is_shot_frame" in frame.columns:
            base["is_shot_frame"] = bool(frame["is_shot_frame"].iloc[0])

        for model_name in models:
            if model_name == "geometric":
                res = geometric_control(frame, grid, cfg)
            elif model_name == "tti":
                res = tti_control(frame, grid, cfg)
            else:
                raise ValueError(f"Unknown control model: {model_name!r}")
            rows.append(
                {
                    **base,
                    "model": model_name,
                    "n_players": len(res.player_ids),
                    "n_attack_players": int(res.is_scoring_team.sum()),
                    "n_defend_players": int((~res.is_scoring_team).sum()),
                    "C_attack_rink": res.C_attack_rink,
                    "C_attack_oz": res.C_attack_oz,
                    "C_attack_shootable_oz": res.C_attack_shootable_oz,
                    "C_attack_slot": res.C_attack_slot,
                    "C_attack_home_plate": res.C_attack_home_plate,
                    "C_attack_puck": res.C_attack_puck,
                    "C_defend_puck": res.C_defend_puck,
                    "residual_puck": res.residual_puck,
                    "max_residual_prob": res.max_residual_prob,
                    "mean_residual_prob": res.mean_residual_prob,
                    "converged": res.converged,
                    "n_steps_run": res.n_steps_run,
                }
            )
    return pd.DataFrame(rows)
