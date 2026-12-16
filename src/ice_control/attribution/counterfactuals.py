"""Targeted single-intervention model counterfactual diagnostics and rank sensitivity.

All counterfactual outputs are strictly labeled as ``model_counterfactual_diagnostic``:
they evaluate model sensitivity under single-entity perturbations holding all other
entities fixed, are NOT causal effects, and MUST NOT be summed as additive shares.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ice_control.control import ControlParams, RinkGrid, geometric_control, tti_control
from ice_control.opportunity import HeuristicParams, score_frame_opportunity
from ice_control.spatial import compute_frame_spatial_baseline
from ice_control.xg.hypothetical import HypotheticalXGScorer

from .buildup import OpportunityFn, aggregate_buildup_attribution

DIAGNOSTIC_TYPE = "model_counterfactual_diagnostic"
ATTACKER_MOVEMENT_CAVEAT = "single_player_frozen_model_diagnostic_not_causal_non_additive"
DEFENDER_REMOVAL_CAVEAT = "manpower_change_model_diagnostic_not_causal"
DEFENDER_REPOSITION_CAVEAT = "constant_manpower_reposition_model_diagnostic_not_causal_non_additive"


def _resolve_opp_scorer(
    opportunity_fn: OpportunityFn | None,
    opportunity_params: HeuristicParams | None,
) -> OpportunityFn:
    opp_cfg = opportunity_params or HeuristicParams()
    if opportunity_fn is not None:
        return opportunity_fn
    return lambda frm, sc: score_frame_opportunity(frm, sc, opp_cfg)


def _evaluate_single_frame(
    frame: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    scorer: HypotheticalXGScorer,
    control_params: ControlParams,
    control_model: Literal["tti", "geometric"],
    opp_scorer: OpportunityFn,
) -> tuple[Any, Any]:
    """Evaluate spatial baseline and opportunity scoring on one tracking frame."""
    ctrl = (
        tti_control(frame, grid, control_params)
        if control_model == "tti"
        else geometric_control(frame, grid, control_params)
    )
    spatial = compute_frame_spatial_baseline(ctrl, grid, q_grid)
    opp = opp_scorer(frame, scorer)
    return spatial, opp


def _select_prerelease_frame(
    goal_pre_df: pd.DataFrame,
    target_seconds: float,
    tol_s: float,
) -> tuple[pd.DataFrame | None, float]:
    """Return the unique valid pre-release frame closest to ``target_seconds`` within ``tol_s``."""
    etype = goal_pre_df["entity_type"].astype(str)
    puck_counts = (
        goal_pre_df.assign(_is_puck=(etype == "puck").astype(np.int64))
        .groupby("frame_idx", as_index=False)["_is_puck"]
        .sum()
    )
    valid_fids = set(puck_counts.loc[puck_counts["_is_puck"] == 1, "frame_idx"].astype(int).tolist())
    unique = (
        goal_pre_df.loc[goal_pre_df["frame_idx"].astype(int).isin(valid_fids), ["frame_idx", "_sec_f64"]]
        .drop_duplicates(subset=["frame_idx"])
    )
    if unique.empty:
        return None, float("nan")
    diffs = np.abs(unique["_sec_f64"].to_numpy(dtype=np.float64) - float(target_seconds))
    best_pos = int(np.argmin(diffs))
    if diffs[best_pos] > tol_s + 1e-9:
        return None, float("nan")
    best_fid = int(unique["frame_idx"].iloc[best_pos])
    best_sec = float(unique["_sec_f64"].iloc[best_pos])
    return goal_pre_df.loc[goal_pre_df["frame_idx"] == best_fid].copy(), best_sec


def _select_release_frame(goal_pre_df: pd.DataFrame, tol_s: float = 0.15) -> pd.DataFrame | None:
    """Return the shot-release frame (``is_shot_frame`` or ``seconds_to_shot == 0.0``)."""
    if "is_shot_frame" in goal_pre_df.columns:
        shot_mask = goal_pre_df["is_shot_frame"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        if np.any(shot_mask):
            fids = goal_pre_df.loc[shot_mask, "frame_idx"].unique()
            return goal_pre_df.loc[goal_pre_df["frame_idx"] == int(fids[-1])].copy()
    frame, _ = _select_prerelease_frame(goal_pre_df, target_seconds=0.0, tol_s=tol_s)
    return frame


def _filter_prerelease(tracking_with_vel: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and strictly filter to ``seconds_to_shot <= 0.0``."""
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
    sec = pd.to_numeric(tracking_with_vel["seconds_to_shot"], errors="coerce")
    pre = tracking_with_vel.loc[sec.notna() & (sec <= 0.0)].copy()
    if not pre.empty:
        pre["_sec_f64"] = pd.to_numeric(pre["seconds_to_shot"], errors="coerce").astype(float)
    return pre


def attacker_frozen_movement_diagnostic(
    tracking_with_vel: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    scorer: HypotheticalXGScorer,
    *,
    t_anchor_s: float = -2.0,
    anchor_tol_s: float = 0.25,
    control_params: ControlParams | None = None,
    control_model: Literal["tti", "geometric"] = "tti",
    opportunity_fn: OpportunityFn | None = None,
    opportunity_params: HeuristicParams | None = None,
) -> pd.DataFrame:
    """Single-attacker frozen-position counterfactual diagnostic at release (``t = 0``).

    For each attacking skater ``i`` on ice at release, holds all teammates,
    defenders, goalies, and the puck at their actual ``t = 0`` states while
    freezing ONLY skater ``i`` at their earlier position ``p_i(t_anchor_s)`` with
    ``vx_i = vy_i = 0.0``. Quantifies self opportunity change, teammate spillover,
    and team spatial control deltas.
    """
    if t_anchor_s >= 0.0:
        raise ValueError(f"t_anchor_s must be strictly negative, got {t_anchor_s}")

    pre = _filter_prerelease(tracking_with_vel)
    if pre.empty:
        return pd.DataFrame()

    cfg = control_params or ControlParams()
    opp_scorer = _resolve_opp_scorer(opportunity_fn, opportunity_params)
    rows: list[dict[str, Any]] = []

    for (game_id, event_id), goal_df in pre.groupby(["game_id", "event_id"], sort=True):
        rel_frame = _select_release_frame(goal_df)
        if rel_frame is None or rel_frame.empty:
            continue

        actual_sp, actual_opp = _evaluate_single_frame(
            rel_frame, grid, q_grid, scorer, cfg, control_model, opp_scorer
        )
        anchor_frame, actual_anchor_sec = _select_prerelease_frame(
            goal_df, target_seconds=t_anchor_s, tol_s=anchor_tol_s
        )

        # Map actual player values at release.
        sp_atk = actual_sp.player_shares.set_index("player_id")
        opp_tbl = actual_opp.player_table.set_index("player_id")

        rel_players = rel_frame.loc[rel_frame["entity_type"].astype(str) == "player"]
        atk_skaters = rel_players.loc[
            rel_players["is_scoring_team"].astype("boolean").fillna(False)
            & (~rel_players["is_goalie"].astype("boolean").fillna(False))
        ]

        anchor_skaters = pd.DataFrame()
        if anchor_frame is not None and not anchor_frame.empty:
            anc_p = anchor_frame.loc[anchor_frame["entity_type"].astype(str) == "player"]
            anchor_skaters = anc_p.loc[
                anc_p["is_scoring_team"].astype("boolean").fillna(False)
                & (~anc_p["is_goalie"].astype("boolean").fillna(False))
            ].set_index("player_id")

        for p_row in atk_skaters.itertuples(index=False):
            pid = int(p_row.player_id)
            x_act = float(p_row.x_att)
            y_act = float(p_row.y_att)
            vx_act = float(p_row.vx)
            vy_act = float(p_row.vy)

            o_i_act = float(opp_tbl.loc[pid, "O_i"]) if pid in opp_tbl.index else 0.0
            f_i_act = float(opp_tbl.loc[pid, "F_i"]) if pid in opp_tbl.index else 0.0
            q_i_act = float(opp_tbl.loc[pid, "q_i"]) if pid in opp_tbl.index else float("nan")
            b_i_oz_act = float(sp_atk.loc[pid, "B_i_shootable_oz"])
            b_i_slot_act = float(sp_atk.loc[pid, "B_i_slot"])
            teammate_o_act = float(actual_opp.O_attack - o_i_act)

            base_record: dict[str, Any] = {
                "game_id": int(game_id),
                "event_id": int(event_id),
                "player_id": pid,
                "is_scorer": (
                    bool(p_row.is_scorer) if hasattr(p_row, "is_scorer") and pd.notna(p_row.is_scorer) else False
                ),
                "diagnostic_type": DIAGNOSTIC_TYPE,
                "diagnostic_caveat": ATTACKER_MOVEMENT_CAVEAT,
                "t_anchor_s": float(t_anchor_s),
                "actual_anchor_seconds_to_shot": actual_anchor_sec,
                "x_actual": x_act,
                "y_actual": y_act,
                "vx_actual": vx_act,
                "vy_actual": vy_act,
                "O_attack_actual": float(actual_opp.O_attack),
                "O_i_actual": o_i_act,
                "teammate_O_actual": teammate_o_act,
                "F_i_actual": f_i_act,
                "q_i_actual": q_i_act,
                "B_attack_oz_actual": float(actual_sp.B_attack_shootable_oz),
                "B_attack_slot_actual": float(actual_sp.B_attack_slot),
                "B_i_oz_actual": b_i_oz_act,
                "B_i_slot_actual": b_i_slot_act,
            }

            if anchor_frame is None or pid not in anchor_skaters.index:
                status = (
                    "no_anchor_frame_in_window"
                    if anchor_frame is None
                    else "player_absent_at_anchor"
                )
                rows.append(
                    {
                        **base_record,
                        "anchor_available": False,
                        "anchor_status": status,
                        "x_frozen": float("nan"),
                        "y_frozen": float("nan"),
                        "displacement_ft": float("nan"),
                        "O_attack_frozen_i": float("nan"),
                        "O_i_frozen_i": float("nan"),
                        "teammate_O_frozen_i": float("nan"),
                        "F_i_frozen_i": float("nan"),
                        "q_i_frozen_i": float("nan"),
                        "B_attack_oz_frozen_i": float("nan"),
                        "B_attack_slot_frozen_i": float("nan"),
                        "B_i_oz_frozen_i": float("nan"),
                        "B_i_slot_frozen_i": float("nan"),
                        "delta_team_O_movement": float("nan"),
                        "delta_self_O_movement": float("nan"),
                        "delta_teammate_O_spillover": float("nan"),
                        "delta_team_B_oz_movement": float("nan"),
                        "delta_team_B_slot_movement": float("nan"),
                        "delta_self_B_oz_movement": float("nan"),
                        "delta_self_B_slot_movement": float("nan"),
                    }
                )
                continue

            anc_row = anchor_skaters.loc[pid]
            if isinstance(anc_row, pd.DataFrame):
                anc_row = anc_row.iloc[0]
            x_frz = float(anc_row["x_att"])
            y_frz = float(anc_row["y_att"])

            cf_frame = rel_frame.copy()
            target_mask = (cf_frame["entity_type"].astype(str) == "player") & (
                pd.to_numeric(cf_frame["player_id"], errors="coerce") == pid
            )
            cf_frame.loc[target_mask, "x_att"] = x_frz
            cf_frame.loc[target_mask, "y_att"] = y_frz
            cf_frame.loc[target_mask, "vx"] = 0.0
            cf_frame.loc[target_mask, "vy"] = 0.0

            cf_sp, cf_opp = _evaluate_single_frame(
                cf_frame, grid, q_grid, scorer, cfg, control_model, opp_scorer
            )
            cf_sp_tbl = cf_sp.player_shares.set_index("player_id")
            cf_opp_tbl = cf_opp.player_table.set_index("player_id")

            o_i_frz = float(cf_opp_tbl.loc[pid, "O_i"]) if pid in cf_opp_tbl.index else 0.0
            f_i_frz = float(cf_opp_tbl.loc[pid, "F_i"]) if pid in cf_opp_tbl.index else 0.0
            q_i_frz = float(cf_opp_tbl.loc[pid, "q_i"]) if pid in cf_opp_tbl.index else float("nan")
            b_i_oz_frz = float(cf_sp_tbl.loc[pid, "B_i_shootable_oz"])
            b_i_slot_frz = float(cf_sp_tbl.loc[pid, "B_i_slot"])
            teammate_o_frz = float(cf_opp.O_attack - o_i_frz)

            rows.append(
                {
                    **base_record,
                    "anchor_available": True,
                    "anchor_status": "ok",
                    "x_frozen": x_frz,
                    "y_frozen": y_frz,
                    "displacement_ft": float(np.hypot(x_act - x_frz, y_act - y_frz)),
                    "O_attack_frozen_i": float(cf_opp.O_attack),
                    "O_i_frozen_i": o_i_frz,
                    "teammate_O_frozen_i": teammate_o_frz,
                    "F_i_frozen_i": f_i_frz,
                    "q_i_frozen_i": q_i_frz,
                    "B_attack_oz_frozen_i": float(cf_sp.B_attack_shootable_oz),
                    "B_attack_slot_frozen_i": float(cf_sp.B_attack_slot),
                    "B_i_oz_frozen_i": b_i_oz_frz,
                    "B_i_slot_frozen_i": b_i_slot_frz,
                    "delta_team_O_movement": float(actual_opp.O_attack - cf_opp.O_attack),
                    "delta_self_O_movement": float(o_i_act - o_i_frz),
                    "delta_teammate_O_spillover": float(teammate_o_act - teammate_o_frz),
                    "delta_team_B_oz_movement": float(
                        actual_sp.B_attack_shootable_oz - cf_sp.B_attack_shootable_oz
                    ),
                    "delta_team_B_slot_movement": float(
                        actual_sp.B_attack_slot - cf_sp.B_attack_slot
                    ),
                    "delta_self_B_oz_movement": float(b_i_oz_act - b_i_oz_frz),
                    "delta_self_B_slot_movement": float(b_i_slot_act - b_i_slot_frz),
                }
            )

    return pd.DataFrame(rows)


def defender_removal_diagnostic(
    tracking_with_vel: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    scorer: HypotheticalXGScorer,
    *,
    eval_seconds_to_shot: Sequence[float] = (0.0,),
    frame_tol_s: float = 0.15,
    control_params: ControlParams | None = None,
    control_model: Literal["tti", "geometric"] = "tti",
    opportunity_fn: OpportunityFn | None = None,
    opportunity_params: HeuristicParams | None = None,
) -> pd.DataFrame:
    """Single-defender removal diagnostic (manpower-changing model sensitivity).

    Removes ONLY defending skater ``d`` from the evaluation frame while holding
    all other entities fixed, and measures ``opp_O_prevented_by_presence =
    O_without_d - O_actual`` and spatial control prevented.
    """
    pre = _filter_prerelease(tracking_with_vel)
    if pre.empty:
        return pd.DataFrame()

    cfg = control_params or ControlParams()
    opp_scorer = _resolve_opp_scorer(opportunity_fn, opportunity_params)
    rows: list[dict[str, Any]] = []

    for (game_id, event_id), goal_df in pre.groupby(["game_id", "event_id"], sort=True):
        for t_eval in eval_seconds_to_shot:
            if abs(float(t_eval)) <= 1e-6:
                frame = _select_release_frame(goal_df, tol_s=frame_tol_s)
                actual_sec = float(frame["_sec_f64"].iloc[0]) if frame is not None else float("nan")
            else:
                frame, actual_sec = _select_prerelease_frame(goal_df, float(t_eval), frame_tol_s)

            if frame is None or frame.empty:
                continue

            actual_sp, actual_opp = _evaluate_single_frame(
                frame, grid, q_grid, scorer, cfg, control_model, opp_scorer
            )
            players = frame.loc[frame["entity_type"].astype(str) == "player"]
            def_skaters = players.loc[
                (~players["is_scoring_team"].astype("boolean").fillna(False))
                & (~players["is_goalie"].astype("boolean").fillna(False))
            ]

            for d_row in def_skaters.itertuples(index=False):
                did = int(d_row.player_id)
                cf_frame = frame.loc[
                    ~(
                        (frame["entity_type"].astype(str) == "player")
                        & (pd.to_numeric(frame["player_id"], errors="coerce") == did)
                    )
                ].copy()

                cf_sp, cf_opp = _evaluate_single_frame(
                    cf_frame, grid, q_grid, scorer, cfg, control_model, opp_scorer
                )

                rows.append(
                    {
                        "game_id": int(game_id),
                        "event_id": int(event_id),
                        "defender_player_id": did,
                        "eval_seconds_to_shot": float(t_eval),
                        "actual_seconds_to_shot": actual_sec,
                        "diagnostic_type": DIAGNOSTIC_TYPE,
                        "diagnostic_caveat": DEFENDER_REMOVAL_CAVEAT,
                        "defender_x": float(d_row.x_att),
                        "defender_y": float(d_row.y_att),
                        "defender_vx": float(d_row.vx),
                        "defender_vy": float(d_row.vy),
                        "O_attack_actual": float(actual_opp.O_attack),
                        "O_attack_without_d": float(cf_opp.O_attack),
                        "opp_O_prevented_by_presence": float(
                            cf_opp.O_attack - actual_opp.O_attack
                        ),
                        "B_attack_oz_actual": float(actual_sp.B_attack_shootable_oz),
                        "B_attack_oz_without_d": float(cf_sp.B_attack_shootable_oz),
                        "opp_B_oz_prevented": float(
                            cf_sp.B_attack_shootable_oz - actual_sp.B_attack_shootable_oz
                        ),
                        "B_attack_slot_actual": float(actual_sp.B_attack_slot),
                        "B_attack_slot_without_d": float(cf_sp.B_attack_slot),
                        "opp_B_slot_prevented": float(
                            cf_sp.B_attack_slot - actual_sp.B_attack_slot
                        ),
                    }
                )

    return pd.DataFrame(rows)


def defender_repositioning_diagnostic(
    tracking_with_vel: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    scorer: HypotheticalXGScorer,
    *,
    baseline_mode: Literal["frozen_earlier", "slot_anchor"] = "frozen_earlier",
    t_anchor_s: float = -2.0,
    anchor_tol_s: float = 0.25,
    slot_anchor_xy: tuple[float, float] = (75.0, 0.0),
    control_params: ControlParams | None = None,
    control_model: Literal["tti", "geometric"] = "tti",
    opportunity_fn: OpportunityFn | None = None,
    opportunity_params: HeuristicParams | None = None,
) -> pd.DataFrame:
    """Constant-manpower defender repositioning diagnostic at release (``t = 0``).

    Shifts ONLY defending skater ``d`` to a neutral baseline state (either their
    own earlier position at ``t_anchor_s`` with zero velocity when
    ``baseline_mode='frozen_earlier'``, or ``slot_anchor_xy`` with zero velocity
    when ``baseline_mode='slot_anchor'``), holding manpower constant.
    """
    if baseline_mode not in ("frozen_earlier", "slot_anchor"):
        raise ValueError(f"Unsupported baseline_mode: {baseline_mode!r}")
    if baseline_mode == "frozen_earlier" and t_anchor_s >= 0.0:
        raise ValueError(f"t_anchor_s must be strictly negative, got {t_anchor_s}")

    pre = _filter_prerelease(tracking_with_vel)
    if pre.empty:
        return pd.DataFrame()

    cfg = control_params or ControlParams()
    opp_scorer = _resolve_opp_scorer(opportunity_fn, opportunity_params)
    rows: list[dict[str, Any]] = []

    for (game_id, event_id), goal_df in pre.groupby(["game_id", "event_id"], sort=True):
        rel_frame = _select_release_frame(goal_df)
        if rel_frame is None or rel_frame.empty:
            continue

        actual_sp, actual_opp = _evaluate_single_frame(
            rel_frame, grid, q_grid, scorer, cfg, control_model, opp_scorer
        )

        anchor_frame = None
        actual_anchor_sec = float("nan")
        anchor_def = pd.DataFrame()
        if baseline_mode == "frozen_earlier":
            anchor_frame, actual_anchor_sec = _select_prerelease_frame(
                goal_df, target_seconds=t_anchor_s, tol_s=anchor_tol_s
            )
            if anchor_frame is not None and not anchor_frame.empty:
                anc_p = anchor_frame.loc[anchor_frame["entity_type"].astype(str) == "player"]
                anchor_def = anc_p.loc[
                    (~anc_p["is_scoring_team"].astype("boolean").fillna(False))
                    & (~anc_p["is_goalie"].astype("boolean").fillna(False))
                ].set_index("player_id")

        rel_players = rel_frame.loc[rel_frame["entity_type"].astype(str) == "player"]
        def_skaters = rel_players.loc[
            (~rel_players["is_scoring_team"].astype("boolean").fillna(False))
            & (~rel_players["is_goalie"].astype("boolean").fillna(False))
        ]

        for d_row in def_skaters.itertuples(index=False):
            did = int(d_row.player_id)
            x_act = float(d_row.x_att)
            y_act = float(d_row.y_att)

            base_rec: dict[str, Any] = {
                "game_id": int(game_id),
                "event_id": int(event_id),
                "defender_player_id": did,
                "baseline_mode": baseline_mode,
                "t_anchor_s": float(t_anchor_s) if baseline_mode == "frozen_earlier" else float("nan"),
                "actual_anchor_seconds_to_shot": actual_anchor_sec,
                "diagnostic_type": DIAGNOSTIC_TYPE,
                "diagnostic_caveat": DEFENDER_REPOSITION_CAVEAT,
                "defender_x_actual": x_act,
                "defender_y_actual": y_act,
                "defender_vx_actual": float(d_row.vx),
                "defender_vy_actual": float(d_row.vy),
                "O_attack_actual": float(actual_opp.O_attack),
                "B_attack_oz_actual": float(actual_sp.B_attack_shootable_oz),
                "B_attack_slot_actual": float(actual_sp.B_attack_slot),
            }

            if baseline_mode == "frozen_earlier":
                if anchor_frame is None or did not in anchor_def.index:
                    status = (
                        "no_anchor_frame_in_window"
                        if anchor_frame is None
                        else "player_absent_at_anchor"
                    )
                    rows.append(
                        {
                            **base_rec,
                            "anchor_available": False,
                            "anchor_status": status,
                            "defender_x_repositioned": float("nan"),
                            "defender_y_repositioned": float("nan"),
                            "displacement_ft": float("nan"),
                            "O_attack_repositioned_d": float("nan"),
                            "delta_opp_O_reposition": float("nan"),
                            "B_attack_oz_repositioned_d": float("nan"),
                            "delta_opp_B_oz_reposition": float("nan"),
                            "B_attack_slot_repositioned_d": float("nan"),
                            "delta_opp_B_slot_reposition": float("nan"),
                        }
                    )
                    continue
                anc_row = anchor_def.loc[did]
                if isinstance(anc_row, pd.DataFrame):
                    anc_row = anc_row.iloc[0]
                x_rep = float(anc_row["x_att"])
                y_rep = float(anc_row["y_att"])
            else:
                x_rep = float(slot_anchor_xy[0])
                y_rep = float(slot_anchor_xy[1])

            cf_frame = rel_frame.copy()
            target_mask = (cf_frame["entity_type"].astype(str) == "player") & (
                pd.to_numeric(cf_frame["player_id"], errors="coerce") == did
            )
            cf_frame.loc[target_mask, "x_att"] = x_rep
            cf_frame.loc[target_mask, "y_att"] = y_rep
            cf_frame.loc[target_mask, "vx"] = 0.0
            cf_frame.loc[target_mask, "vy"] = 0.0

            cf_sp, cf_opp = _evaluate_single_frame(
                cf_frame, grid, q_grid, scorer, cfg, control_model, opp_scorer
            )
            rows.append(
                {
                    **base_rec,
                    "anchor_available": True,
                    "anchor_status": "ok",
                    "defender_x_repositioned": x_rep,
                    "defender_y_repositioned": y_rep,
                    "displacement_ft": float(np.hypot(x_act - x_rep, y_act - y_rep)),
                    "O_attack_repositioned_d": float(cf_opp.O_attack),
                    "delta_opp_O_reposition": float(cf_opp.O_attack - actual_opp.O_attack),
                    "B_attack_oz_repositioned_d": float(cf_sp.B_attack_shootable_oz),
                    "delta_opp_B_oz_reposition": float(
                        cf_sp.B_attack_shootable_oz - actual_sp.B_attack_shootable_oz
                    ),
                    "B_attack_slot_repositioned_d": float(cf_sp.B_attack_slot),
                    "delta_opp_B_slot_reposition": float(
                        cf_sp.B_attack_slot - actual_sp.B_attack_slot
                    ),
                }
            )

    return pd.DataFrame(rows)


def _spearman_matrix(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    """Compute pairwise Spearman rank correlation matrix for ``cols``."""
    out: dict[str, dict[str, float]] = {}
    for c1 in cols:
        out[c1] = {}
        for c2 in cols:
            valid = df[c1].notna() & df[c2].notna()
            if int(valid.sum()) < 3:
                out[c1][c2] = float("nan")
            elif c1 == c2:
                out[c1][c2] = 1.0
            else:
                out[c1][c2] = float(spearmanr(df.loc[valid, c1], df.loc[valid, c2]).statistic)
    return out


def _top_k_overlap_matrix(
    df: pd.DataFrame,
    cols: list[str],
    id_col: str,
    k: int = 10,
) -> dict[str, dict[str, float]]:
    """Compute top-k overlap fraction between rankings induced by ``cols``."""
    top_sets: dict[str, set[Any]] = {}
    for c in cols:
        valid = df[[id_col, c]].dropna().sort_values(c, ascending=False).head(k)
        top_sets[c] = set(valid[id_col].tolist())

    out: dict[str, dict[str, float]] = {}
    for c1 in cols:
        out[c1] = {}
        for c2 in cols:
            denom = min(len(top_sets[c1]), len(top_sets[c2]), k)
            out[c1][c2] = float(len(top_sets[c1] & top_sets[c2]) / denom) if denom > 0 else float("nan")
    return out


def compute_rank_sensitivity(
    frame_team_df: pd.DataFrame,
    frame_player_df: pd.DataFrame,
    *,
    windows: Sequence[float] = (2.0, 3.0, 5.0),
    min_player_buildups: int = 5,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compare release vs. buildup-mean rankings across window lengths (2s, 3s, 5s)."""
    if frame_team_df.empty or frame_player_df.empty:
        return {}

    agg_by_w = {
        float(w): aggregate_buildup_attribution(frame_team_df, frame_player_df, window_s=float(w))
        for w in windows
    }
    sorted_ws = sorted(agg_by_w.keys())
    max_w = sorted_ws[-1]

    window_cohort_counts: dict[str, dict[str, int]] = {}
    for w in sorted_ws:
        gdf = agg_by_w[w].goal_attribution_df
        window_cohort_counts[f"{w:g}s"] = {
            "n_goals": int(len(gdf)),
            "n_full_window": int(gdf["is_full_window"].sum()),
            "n_truncated_clip": int((~gdf["is_full_window"]).sum()),
        }

    # Build aligned goal-level comparison table using release from max_w.
    base_goal = agg_by_w[max_w].goal_attribution_df[
        ["game_id", "event_id", "release_O_attack", "release_B_attack_shootable_oz", "release_B_attack_slot"]
    ].copy()
    for w in sorted_ws:
        tag = f"{w:g}s"
        gdf = agg_by_w[w].goal_attribution_df[
            ["game_id", "event_id", "mean_O_attack", "mean_B_attack_shootable_oz", "mean_B_attack_slot"]
        ].rename(
            columns={
                "mean_O_attack": f"mean_{tag}_O_attack",
                "mean_B_attack_shootable_oz": f"mean_{tag}_B_attack_oz",
                "mean_B_attack_slot": f"mean_{tag}_B_attack_slot",
            }
        )
        base_goal = base_goal.merge(gdf, on=["game_id", "event_id"], how="inner")

    # Build aligned player-goal comparison table for attacking skaters.
    base_pl = agg_by_w[max_w].player_attribution_df
    base_pl = base_pl.loc[base_pl["is_scoring_team"] & (~base_pl["is_goalie"])].copy()
    pg_df = base_pl[
        [
            "game_id",
            "event_id",
            "player_id",
            "release_O_i",
            "release_B_i_shootable_oz",
            "release_B_i_slot",
        ]
    ].copy()
    for w in sorted_ws:
        tag = f"{w:g}s"
        pdf = agg_by_w[w].player_attribution_df
        pdf = pdf.loc[pdf["is_scoring_team"] & (~pdf["is_goalie"])][
            ["game_id", "event_id", "player_id", "mean_O_i", "mean_B_i_shootable_oz", "mean_B_i_slot"]
        ].rename(
            columns={
                "mean_O_i": f"mean_{tag}_O_i",
                "mean_B_i_shootable_oz": f"mean_{tag}_B_i_oz",
                "mean_B_i_slot": f"mean_{tag}_B_i_slot",
            }
        )
        pg_df = pg_df.merge(pdf, on=["game_id", "event_id", "player_id"], how="inner")

    # Player-season / player-cohort aggregated mean across qualifying buildups.
    player_agg = pg_df.groupby("player_id", as_index=False).agg(
        n_buildups=("event_id", "count"),
        **{
            col: (col, "mean")
            for col in pg_df.columns
            if col not in ("game_id", "event_id", "player_id")
        },
    )
    player_qual = player_agg.loc[player_agg["n_buildups"] >= min_player_buildups].copy()

    goal_o_cols = ["release_O_attack"] + [f"mean_{w:g}s_O_attack" for w in sorted_ws]
    goal_b_cols = ["release_B_attack_shootable_oz"] + [f"mean_{w:g}s_B_attack_oz" for w in sorted_ws]
    pg_o_cols = ["release_O_i"] + [f"mean_{w:g}s_O_i" for w in sorted_ws]
    pg_b_cols = ["release_B_i_shootable_oz"] + [f"mean_{w:g}s_B_i_oz" for w in sorted_ws]
    pg_bslot_cols = ["release_B_i_slot"] + [f"mean_{w:g}s_B_i_slot" for w in sorted_ws]

    return {
        "windows_s": sorted_ws,
        "window_cohort_counts": window_cohort_counts,
        "n_goals_aligned": int(len(base_goal)),
        "n_attacker_goal_rows_aligned": int(len(pg_df)),
        "n_unique_attackers": int(len(player_agg)),
        "min_player_buildups": int(min_player_buildups),
        "n_qualifying_attackers": int(len(player_qual)),
        "goal_level_spearman_O_attack": _spearman_matrix(base_goal, goal_o_cols),
        "goal_level_spearman_B_attack_oz": _spearman_matrix(base_goal, goal_b_cols),
        "player_goal_spearman_O_i": _spearman_matrix(pg_df, pg_o_cols),
        "player_goal_spearman_B_i_oz": _spearman_matrix(pg_df, pg_b_cols),
        "player_goal_spearman_B_i_slot": _spearman_matrix(pg_df, pg_bslot_cols),
        "player_cohort_mean_spearman_O_i": _spearman_matrix(player_qual, pg_o_cols),
        "player_cohort_mean_spearman_B_i_oz": _spearman_matrix(player_qual, pg_b_cols),
        "player_cohort_top_k_overlap_O_i": _top_k_overlap_matrix(
            player_qual, pg_o_cols, id_col="player_id", k=top_k
        ),
    }
