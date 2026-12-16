"""Run Step 8 additive buildup attribution and targeted counterfactual diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.attribution import (  # noqa: E402
    aggregate_buildup_attribution,
    attacker_frozen_movement_diagnostic,
    compute_rank_sensitivity,
    defender_removal_diagnostic,
    defender_repositioning_diagnostic,
    score_buildup_frames,
)
from ice_control.control import (  # noqa: E402
    ControlParams,
    RinkGrid,
    build_rink_grid,
    estimate_velocities,
)
from ice_control.opportunity import HeuristicParams, score_frame_opportunity  # noqa: E402
from ice_control.spatial import build_grid_xg_weights  # noqa: E402
from ice_control.xg.hypothetical import HypotheticalXGScorer  # noqa: E402


def _load_ready_cohort(cohort_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ready goals, velocity-estimated tracking, and roster names for a cohort."""
    analysis_dir = cohort_dir / "analysis"
    audit = pd.read_parquet(analysis_dir / "goal_audit.parquet")
    tracking = pd.read_parquet(analysis_dir / "tracking.parquet")
    rosters = (
        pd.read_parquet(analysis_dir / "rosters.parquet")[
            ["game_id", "player_id", "player_name"]
        ].drop_duplicates(subset=["game_id", "player_id"])
        if (analysis_dir / "rosters.parquet").exists()
        else pd.DataFrame(columns=["game_id", "player_id", "player_name"])
    )

    ready_goals = audit.loc[audit["quality_status"] == "ready"].copy()
    ready_keys = ready_goals[["game_id", "event_id"]]
    ready_tracking = tracking.merge(ready_keys, on=["game_id", "event_id"], how="inner")
    vel_tracking = estimate_velocities(ready_tracking)
    return ready_goals, vel_tracking, rosters


def _run_cohort_buildup(
    name: str,
    cohort_dir: Path,
    grid: RinkGrid,
    q_grid: np.ndarray,
    scorer: HypotheticalXGScorer,
    control_params: ControlParams,
    opp_params: HeuristicParams,
) -> dict[str, Any]:
    """Run 5.0 s buildup attribution + 2.0 s / 3.0 s rank sensitivity for one cohort."""
    t0 = time.perf_counter()
    ready_goals, vel_tracking, rosters = _load_ready_cohort(cohort_dir)
    t_load = time.perf_counter() - t0

    t_score0 = time.perf_counter()
    frame_team_df, frame_player_df = score_buildup_frames(
        vel_tracking,
        grid,
        q_grid,
        scorer,
        window_s=5.0,
        sample_step_s=0.5,
        control_params=control_params,
        control_model="tti",
        opportunity_params=opp_params,
    )
    t_score = time.perf_counter() - t_score0

    t_agg0 = time.perf_counter()
    res_5s = aggregate_buildup_attribution(frame_team_df, frame_player_df, window_s=5.0)
    res_2s = aggregate_buildup_attribution(frame_team_df, frame_player_df, window_s=2.0)
    rank_sens = compute_rank_sensitivity(
        frame_team_df, frame_player_df, windows=(2.0, 3.0, 5.0), min_player_buildups=5
    )
    t_agg = time.perf_counter() - t_agg0

    # Attach 2.0 s sensitivity columns + goal/roster metadata onto 5.0 s player attribution.
    p5 = res_5s.player_attribution_df.copy()
    p2_cols = res_2s.player_attribution_df[
        [
            "game_id",
            "event_id",
            "player_id",
            "is_scoring_team",
            "is_goalie",
            "is_full_window",
            "mean_O_i",
            "mean_B_i_shootable_oz",
            "mean_B_i_slot",
        ]
    ].rename(
        columns={
            "is_full_window": "is_full_window_2s",
            "mean_O_i": "mean_2s_O_i",
            "mean_B_i_shootable_oz": "mean_2s_B_i_shootable_oz",
            "mean_B_i_slot": "mean_2s_B_i_slot",
        }
    )
    p5 = p5.merge(
        p2_cols, on=["game_id", "event_id", "player_id", "is_scoring_team", "is_goalie"], how="left"
    )
    goal_meta_cols = [
        c
        for c in ("game_id", "event_id", "shot_type", "situation", "empty_net", "selected_for_review")
        if c in ready_goals.columns
    ]
    p5 = p5.merge(ready_goals[goal_meta_cols], on=["game_id", "event_id"], how="left")
    if not rosters.empty:
        p5 = p5.merge(rosters, on=["game_id", "player_id"], how="left")

    g5 = res_5s.goal_attribution_df.merge(
        ready_goals[goal_meta_cols], on=["game_id", "event_id"], how="left"
    )

    return {
        "name": name,
        "ready_goals": ready_goals,
        "vel_tracking": vel_tracking,
        "rosters": rosters,
        "frame_team_df": frame_team_df,
        "frame_player_df": frame_player_df,
        "goal_df": g5,
        "player_df": p5,
        "res_5s": res_5s,
        "rank_sensitivity": rank_sens,
        "timings_seconds": {
            "load_and_velocity": float(t_load),
            "frame_scoring": float(t_score),
            "aggregation_and_sensitivity": float(t_agg),
            "total": float(time.perf_counter() - t0),
            "ms_per_frame": float(1000.0 * t_score / len(frame_team_df)) if len(frame_team_df) else 0.0,
        },
    }


def _select_target_review_goals(
    ready_goals: pd.DataFrame,
    goal_df: pd.DataFrame,
) -> pd.DataFrame:
    """Select eligible review goals plus top-5 and bottom-5 release O_attack outliers."""
    review_mask = ready_goals["selected_for_review"].astype("boolean").fillna(False)
    review_keys = set(
        zip(
            ready_goals.loc[review_mask, "game_id"].astype(int),
            ready_goals.loc[review_mask, "event_id"].astype(int),
            strict=False,
        )
    )

    valid_g = goal_df.loc[goal_df["release_O_attack"].notna()].sort_values(
        ["release_O_attack", "game_id", "event_id"], ascending=[False, True, True]
    )
    top5_keys = set(
        zip(
            valid_g.head(5)["game_id"].astype(int),
            valid_g.head(5)["event_id"].astype(int),
            strict=False,
        )
    )
    bot5_keys = set(
        zip(
            valid_g.tail(5)["game_id"].astype(int),
            valid_g.tail(5)["event_id"].astype(int),
            strict=False,
        )
    )

    all_keys = sorted(review_keys | top5_keys | bot5_keys)
    records = []
    for gid, eid in all_keys:
        reasons = []
        if (gid, eid) in review_keys:
            reasons.append("selected_for_review")
        if (gid, eid) in top5_keys:
            reasons.append("top5_O_attack")
        if (gid, eid) in bot5_keys:
            reasons.append("bottom5_O_attack")
        records.append(
            {
                "game_id": gid,
                "event_id": eid,
                "is_selected_for_review": (gid, eid) in review_keys,
                "is_top5_O_attack": (gid, eid) in top5_keys,
                "is_bottom5_O_attack": (gid, eid) in bot5_keys,
                "review_selection_reason": ";".join(reasons),
            }
        )
    return pd.DataFrame(records)


def _draw_oz_rink(ax: plt.Axes) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (-100.0, -42.5),
            200.0,
            85.0,
            boxstyle="round,pad=0,rounding_size=28",
            fill=False,
            edgecolor="#1e293b",
            linewidth=1.2,
            zorder=2,
        )
    )
    ax.plot([25.0, 25.0], [-42.5, 42.5], color="#2563eb", linewidth=1.1, alpha=0.55, zorder=1)
    ax.plot([89.0, 89.0], [-36.5, 36.5], color="#dc2626", linewidth=0.9, alpha=0.35, zorder=1)
    ax.plot([89.0, 89.0], [-3.0, 3.0], color="#b91c1c", linewidth=2.8, zorder=3)
    ax.set_xlim(20.0, 101.0)
    ax.set_ylim(-44.0, 44.0)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6.5)


def _plot_frame_entities(
    ax: plt.Axes,
    frame: pd.DataFrame,
    scorer: HypotheticalXGScorer,
    opp_params: HeuristicParams,
    highlight_pid: int | None = None,
    highlight_color: str = "#f59e0b",
) -> None:
    _draw_oz_rink(ax)
    res = score_frame_opportunity(frame, scorer, opp_params)
    tbl = res.player_table
    puck = frame.loc[frame["entity_type"].astype(str) == "puck"].iloc[0]
    px, py = float(puck["x_att"]), float(puck["y_att"])

    for row in tbl.itertuples(index=False):
        if row.role == "receiver":
            ax.plot(
                [px, row.x_att],
                [py, row.y_att],
                linestyle="--",
                color="#0284c7",
                linewidth=1.0 + 1.8 * row.pass_lane_clearance,
                alpha=0.25 + 0.65 * row.pass_lane_clearance,
                zorder=2,
            )
        if row.F_i >= 0.06:
            ax.plot(
                [row.x_att, 89.0],
                [row.y_att, 0.0],
                linestyle=":",
                color="#0f766e",
                linewidth=1.0 + 2.2 * row.F_i,
                alpha=0.30 + 0.60 * row.shot_lane_clearance,
                zorder=2,
            )

    players = frame.loc[frame["entity_type"].astype(str) == "player"]
    defn = players.loc[~players["is_scoring_team"].astype("boolean").fillna(False)]
    def_sk = defn.loc[~defn["is_goalie"].astype("boolean").fillna(False)]
    def_gk = defn.loc[defn["is_goalie"].astype("boolean").fillna(False)]

    for d_row in def_sk.itertuples(index=False):
        is_hl = highlight_pid is not None and int(d_row.player_id) == highlight_pid
        ax.scatter(
            [d_row.x_att],
            [d_row.y_att],
            c=highlight_color if is_hl else "#dc2626",
            marker="^",
            s=95 if is_hl else 55,
            edgecolors="#0f172a" if is_hl else "white",
            linewidths=1.5 if is_hl else 0.7,
            zorder=6 if is_hl else 5,
        )
    if not def_gk.empty:
        ax.scatter(
            def_gk["x_att"],
            def_gk["y_att"],
            c="#991b1b",
            marker="s",
            s=45,
            edgecolors="white",
            linewidths=0.7,
            zorder=5,
        )

    for row in tbl.itertuples(index=False):
        is_hl = highlight_pid is not None and int(row.player_id) == highlight_pid
        size = 65.0 + 320.0 * float(row.F_i)
        ax.scatter(
            [row.x_att],
            [row.y_att],
            c=highlight_color if is_hl else ("#94a3b8" if row.role == "ineligible" else "#1d4ed8"),
            s=size,
            edgecolors="#0f172a" if is_hl else "white",
            linewidths=1.8 if is_hl else 0.8,
            zorder=7 if is_hl else 6,
        )
        if row.x_att >= 20.0 and (row.F_i >= 0.08 or is_hl):
            ax.annotate(
                f"F={row.F_i:.2f}\nO={row.O_i:.3f}",
                (row.x_att, row.y_att),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=6.2,
                color="#0f172a",
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "alpha": 0.80, "ec": "none"},
                zorder=8,
            )

    ax.scatter(
        [px],
        [py],
        c="#facc15",
        marker="o",
        s=38,
        edgecolors="#0f172a",
        linewidths=0.9,
        zorder=8,
    )


def _plot_example_decompositions(
    target_tracking: pd.DataFrame,
    move_cf: pd.DataFrame,
    rem_cf: pd.DataFrame,
    rep_cf: pd.DataFrame,
    scorer: HypotheticalXGScorer,
    opp_params: HeuristicParams,
    out_path: Path,
) -> dict[str, Any]:
    """Render 3 side-by-side counterfactual before/after decomposition panels."""
    valid_move = move_cf.loc[move_cf["anchor_available"] & move_cf["delta_team_O_movement"].notna()]
    ex_move = valid_move.sort_values("delta_team_O_movement", ascending=False).iloc[0]

    ex_rem = rem_cf.sort_values("opp_O_prevented_by_presence", ascending=False).iloc[0]

    valid_rep = rep_cf.loc[rep_cf["anchor_available"] & rep_cf["delta_opp_O_reposition"].notna()]
    ex_rep = valid_rep.sort_values("delta_opp_O_reposition", ascending=False).iloc[0]

    def _get_release_frame(gid: int, eid: int) -> pd.DataFrame:
        sub = target_tracking.loc[
            (target_tracking["game_id"] == gid) & (target_tracking["event_id"] == eid)
        ]
        shot = sub.loc[sub["is_shot_frame"].astype("boolean").fillna(False)]
        fid = int(shot["frame_idx"].iloc[-1])
        return sub.loc[sub["frame_idx"] == fid].copy()

    fig, axes = plt.subplots(3, 2, figsize=(12.8, 13.8), layout="constrained")

    # Row 1: Attacker frozen movement counterfactual
    m_gid, m_eid, m_pid = int(ex_move["game_id"]), int(ex_move["event_id"]), int(ex_move["player_id"])
    m_rel = _get_release_frame(m_gid, m_eid)
    m_cf = m_rel.copy()
    m_mask = (m_cf["entity_type"].astype(str) == "player") & (
        pd.to_numeric(m_cf["player_id"], errors="coerce") == m_pid
    )
    m_cf.loc[m_mask, "x_att"] = float(ex_move["x_frozen"])
    m_cf.loc[m_mask, "y_att"] = float(ex_move["y_frozen"])
    m_cf.loc[m_mask, "vx"] = 0.0
    m_cf.loc[m_mask, "vy"] = 0.0

    _plot_frame_entities(axes[0, 0], m_cf, scorer, opp_params, highlight_pid=m_pid)
    axes[0, 0].set_title(
        f"1A. Counterfactual: Attacker {ex_move.get('player_name', m_pid)} Frozen at t=-2.0s\n"
        f"O_A={ex_move['O_attack_frozen_i']:.4f} | B_A(slot)={ex_move['B_attack_slot_frozen_i']:.4f}",
        fontsize=9,
    )
    _plot_frame_entities(axes[0, 1], m_rel, scorer, opp_params, highlight_pid=m_pid)
    axes[0, 1].annotate(
        "",
        xy=(float(ex_move["x_actual"]), float(ex_move["y_actual"])),
        xytext=(float(ex_move["x_frozen"]), float(ex_move["y_frozen"])),
        arrowprops={"arrowstyle": "->", "color": "#f59e0b", "lw": 2.0},
        zorder=9,
    )
    axes[0, 1].set_title(
        f"1B. Actual Release ({m_gid}/{m_eid}): d={ex_move['displacement_ft']:.1f} ft\n"
        f"dO_team={ex_move['delta_team_O_movement']:+.4f} "
        f"(self={ex_move['delta_self_O_movement']:+.4f}, spill={ex_move['delta_teammate_O_spillover']:+.4f})",
        fontsize=9,
    )

    # Row 2: Defender removal counterfactual
    r_gid, r_eid, r_did = (
        int(ex_rem["game_id"]),
        int(ex_rem["event_id"]),
        int(ex_rem["defender_player_id"]),
    )
    r_rel = _get_release_frame(r_gid, r_eid)
    r_cf = r_rel.loc[
        ~(
            (r_rel["entity_type"].astype(str) == "player")
            & (pd.to_numeric(r_rel["player_id"], errors="coerce") == r_did)
        )
    ].copy()

    _plot_frame_entities(axes[1, 0], r_rel, scorer, opp_params, highlight_pid=r_did, highlight_color="#a855f7")
    axes[1, 0].set_title(
        f"2A. Actual Release ({r_gid}/{r_eid}): Defender {ex_rem.get('defender_name', r_did)} Present\n"
        f"Opp O_A={ex_rem['O_attack_actual']:.4f} | Opp B_A(slot)={ex_rem['B_attack_slot_actual']:.4f}",
        fontsize=9,
    )
    _plot_frame_entities(axes[1, 1], r_cf, scorer, opp_params)
    axes[1, 1].scatter(
        [float(ex_rem["defender_x"])],
        [float(ex_rem["defender_y"])],
        marker="x",
        s=90,
        c="#a855f7",
        linewidths=2.0,
        zorder=9,
    )
    axes[1, 1].set_title(
        f"2B. Counterfactual: Defender Removed (Manpower Diagnostic)\n"
        f"Opp O_A={ex_rem['O_attack_without_d']:.4f} "
        f"(prevented={ex_rem['opp_O_prevented_by_presence']:+.4f}, "
        f"B_slot={ex_rem['opp_B_slot_prevented']:+.4f})",
        fontsize=9,
    )

    # Row 3: Constant-manpower defender repositioning counterfactual
    p_gid, p_eid, p_did = (
        int(ex_rep["game_id"]),
        int(ex_rep["event_id"]),
        int(ex_rep["defender_player_id"]),
    )
    p_rel = _get_release_frame(p_gid, p_eid)
    p_cf = p_rel.copy()
    p_mask = (p_cf["entity_type"].astype(str) == "player") & (
        pd.to_numeric(p_cf["player_id"], errors="coerce") == p_did
    )
    p_cf.loc[p_mask, "x_att"] = float(ex_rep["defender_x_repositioned"])
    p_cf.loc[p_mask, "y_att"] = float(ex_rep["defender_y_repositioned"])
    p_cf.loc[p_mask, "vx"] = 0.0
    p_cf.loc[p_mask, "vy"] = 0.0

    _plot_frame_entities(axes[2, 0], p_cf, scorer, opp_params, highlight_pid=p_did, highlight_color="#a855f7")
    axes[2, 0].set_title(
        f"3A. Counterfactual: Defender {ex_rep.get('defender_name', p_did)} Frozen at t=-2.0s\n"
        f"Opp O_A={ex_rep['O_attack_repositioned_d']:.4f} | "
        f"Opp B_A(slot)={ex_rep['B_attack_slot_repositioned_d']:.4f}",
        fontsize=9,
    )
    _plot_frame_entities(axes[2, 1], p_rel, scorer, opp_params, highlight_pid=p_did, highlight_color="#a855f7")
    axes[2, 1].annotate(
        "",
        xy=(float(ex_rep["defender_x_actual"]), float(ex_rep["defender_y_actual"])),
        xytext=(float(ex_rep["defender_x_repositioned"]), float(ex_rep["defender_y_repositioned"])),
        arrowprops={"arrowstyle": "->", "color": "#a855f7", "lw": 2.0},
        zorder=9,
    )
    axes[2, 1].set_title(
        f"3B. Actual Release ({p_gid}/{p_eid}): Constant-Manpower Reposition\n"
        f"dOpp_O={ex_rep['delta_opp_O_reposition']:+.4f} | "
        f"dOpp_B_slot={ex_rep['delta_opp_B_slot_reposition']:+.4f} | "
        f"d={ex_rep['displacement_ft']:.1f} ft",
        fontsize=9,
    )

    fig.suptitle(
        "Targeted Model Counterfactual Diagnostics (NOT Causal Effects, Non-Additive)\n"
        "Blue=Attackers (sized by F_i), Red=Defenders, Yellow=Puck, Highlight=Perturbed Skater",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "attacker_movement_example": {
            "game_id": m_gid,
            "event_id": m_eid,
            "player_id": m_pid,
            "player_name": str(ex_move.get("player_name", m_pid)),
            "displacement_ft": float(ex_move["displacement_ft"]),
            "delta_team_O_movement": float(ex_move["delta_team_O_movement"]),
            "delta_self_O_movement": float(ex_move["delta_self_O_movement"]),
            "delta_teammate_O_spillover": float(ex_move["delta_teammate_O_spillover"]),
            "delta_team_B_slot_movement": float(ex_move["delta_team_B_slot_movement"]),
        },
        "defender_removal_example": {
            "game_id": r_gid,
            "event_id": r_eid,
            "defender_player_id": r_did,
            "defender_name": str(ex_rem.get("defender_name", r_did)),
            "opp_O_prevented_by_presence": float(ex_rem["opp_O_prevented_by_presence"]),
            "opp_B_oz_prevented": float(ex_rem["opp_B_oz_prevented"]),
            "opp_B_slot_prevented": float(ex_rem["opp_B_slot_prevented"]),
        },
        "defender_reposition_example": {
            "game_id": p_gid,
            "event_id": p_eid,
            "defender_player_id": p_did,
            "defender_name": str(ex_rep.get("defender_name", p_did)),
            "displacement_ft": float(ex_rep["displacement_ft"]),
            "delta_opp_O_reposition": float(ex_rep["delta_opp_O_reposition"]),
            "delta_opp_B_oz_reposition": float(ex_rep["delta_opp_B_oz_reposition"]),
            "delta_opp_B_slot_reposition": float(ex_rep["delta_opp_B_slot_reposition"]),
        },
    }


def _series_stats(s: pd.Series) -> dict[str, float | int]:
    vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p10": float("nan"), "p90": float("nan")}
    return {
        "n": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "p10": float(np.percentile(vals, 10)),
        "p90": float(np.percentile(vals, 90)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        default=ROOT / "data" / "nhl" / "bench-100g-20242025",
        help="Primary cohort directory for buildup attribution (default: bench-100g-20242025).",
    )
    parser.add_argument(
        "--review-cohort-dir",
        type=Path,
        default=ROOT / "data" / "nhl" / "pilot-20242025",
        help="Cohort directory providing pilot buildup and eligible review goals.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "attribution",
        help="Output directory for Parquets, summary JSON, and decomposition plots.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()

    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer()
    q_grid = build_grid_xg_weights(grid, scorer)
    control_params = ControlParams(goalie_policy="exclude")
    opp_params = HeuristicParams()

    # 1. Pilot buildup attribution (152 ready goals)
    pilot_run = _run_cohort_buildup(
        "pilot-20242025", args.review_cohort_dir, grid, q_grid, scorer, control_params, opp_params
    )
    pilot_run["player_df"].to_parquet(out_dir / "pilot_player_attribution.parquet", index=False)

    # 2. Bench-100g buildup attribution (469 ready goals)
    bench_run = _run_cohort_buildup(
        args.cohort_dir.name, args.cohort_dir, grid, q_grid, scorer, control_params, opp_params
    )
    bench_run["player_df"].to_parquet(out_dir / "bench100_player_attribution.parquet", index=False)

    # 3. Targeted counterfactual diagnostics on eligible review goals + top/bottom-5 O_attack outliers
    t_cf0 = time.perf_counter()
    target_meta = _select_target_review_goals(pilot_run["ready_goals"], pilot_run["goal_df"])
    target_keys = target_meta[["game_id", "event_id"]]
    target_tracking = pilot_run["vel_tracking"].merge(target_keys, on=["game_id", "event_id"], how="inner")

    move_cf = attacker_frozen_movement_diagnostic(
        target_tracking,
        grid,
        q_grid,
        scorer,
        t_anchor_s=-2.0,
        control_params=control_params,
        opportunity_params=opp_params,
    ).merge(target_meta, on=["game_id", "event_id"], how="left")

    rem_cf = defender_removal_diagnostic(
        target_tracking,
        grid,
        q_grid,
        scorer,
        eval_seconds_to_shot=(0.0,),
        control_params=control_params,
        opportunity_params=opp_params,
    ).merge(target_meta, on=["game_id", "event_id"], how="left")

    rep_cf = defender_repositioning_diagnostic(
        target_tracking,
        grid,
        q_grid,
        scorer,
        baseline_mode="frozen_earlier",
        t_anchor_s=-2.0,
        control_params=control_params,
        opportunity_params=opp_params,
    ).merge(target_meta, on=["game_id", "event_id"], how="left")

    rosters_pilot = pilot_run["rosters"]
    if not rosters_pilot.empty:
        move_cf = move_cf.merge(rosters_pilot, on=["game_id", "player_id"], how="left")
        rem_cf = rem_cf.merge(
            rosters_pilot.rename(columns={"player_id": "defender_player_id", "player_name": "defender_name"}),
            on=["game_id", "defender_player_id"],
            how="left",
        )
        rep_cf = rep_cf.merge(
            rosters_pilot.rename(columns={"player_id": "defender_player_id", "player_name": "defender_name"}),
            on=["game_id", "defender_player_id"],
            how="left",
        )

    move_cf.to_parquet(out_dir / "review_attacker_movement_cf.parquet", index=False)
    rem_cf.to_parquet(out_dir / "review_defender_removal_cf.parquet", index=False)
    rep_cf.to_parquet(out_dir / "review_defender_reposition_cf.parquet", index=False)
    cf_elapsed = time.perf_counter() - t_cf0

    # 4. Visual example decompositions
    examples = _plot_example_decompositions(
        target_tracking,
        move_cf,
        rem_cf,
        rep_cf,
        scorer,
        opp_params,
        out_dir / "example_decompositions.png",
    )

    def _cohort_summary(run: dict[str, Any]) -> dict[str, Any]:
        res = run["res_5s"]
        gdf = run["goal_df"]
        pdf = run["player_df"]
        atk_sk = pdf.loc[pdf["is_scoring_team"] & (~pdf["is_goalie"])]
        return {
            "n_ready_goals": int(len(gdf)),
            "n_sampled_frames": int(len(run["frame_team_df"])),
            "n_player_goal_rows": int(len(pdf)),
            "n_attacker_goal_rows": int(len(atk_sk)),
            "n_full_window_5s": int(gdf["is_full_window"].sum()),
            "n_truncated_clip_5s": int((~gdf["is_full_window"]).sum()),
            "observed_window_min_s": float(gdf["observed_window_seconds"].min()),
            "observed_window_median_s": float(gdf["observed_window_seconds"].median()),
            "additivity_max_error": {
                "frame_B": float(res.max_frame_additivity_error_B),
                "frame_O": float(res.max_frame_additivity_error_O),
                "mean_B": float(res.max_mean_additivity_error_B),
                "mean_O": float(res.max_mean_additivity_error_O),
            },
            "team_5s_means": {
                "mean_O_attack": _series_stats(gdf["mean_O_attack"]),
                "release_O_attack": _series_stats(gdf["release_O_attack"]),
                "mean_B_attack_shootable_oz": _series_stats(gdf["mean_B_attack_shootable_oz"]),
                "mean_B_attack_slot": _series_stats(gdf["mean_B_attack_slot"]),
            },
            "rank_sensitivity": run["rank_sensitivity"],
            "timings_seconds": run["timings_seconds"],
        }

    summary = {
        "cohorts": {
            "pilot": _cohort_summary(pilot_run),
            "bench100": _cohort_summary(bench_run),
        },
        "targeted_counterfactuals": {
            "diagnostic_label": "model_counterfactual_diagnostic (NOT causal, non-additive)",
            "n_target_goals": int(len(target_meta)),
            "n_selected_for_review_ready": int(target_meta["is_selected_for_review"].sum()),
            "n_top5_O_attack": int(target_meta["is_top5_O_attack"].sum()),
            "n_bottom5_O_attack": int(target_meta["is_bottom5_O_attack"].sum()),
            "runtime_seconds": float(cf_elapsed),
            "attacker_frozen_movement": {
                "n_rows": int(len(move_cf)),
                "n_anchor_available": int(move_cf["anchor_available"].sum()),
                "displacement_ft": _series_stats(move_cf["displacement_ft"]),
                "delta_team_O_movement": _series_stats(move_cf["delta_team_O_movement"]),
                "delta_self_O_movement": _series_stats(move_cf["delta_self_O_movement"]),
                "delta_teammate_O_spillover": _series_stats(move_cf["delta_teammate_O_spillover"]),
                "delta_team_B_oz_movement": _series_stats(move_cf["delta_team_B_oz_movement"]),
                "delta_team_B_slot_movement": _series_stats(move_cf["delta_team_B_slot_movement"]),
            },
            "defender_removal": {
                "n_rows": int(len(rem_cf)),
                "caveat": str(rem_cf["diagnostic_caveat"].iloc[0]),
                "opp_O_prevented_by_presence": _series_stats(rem_cf["opp_O_prevented_by_presence"]),
                "opp_B_oz_prevented": _series_stats(rem_cf["opp_B_oz_prevented"]),
                "opp_B_slot_prevented": _series_stats(rem_cf["opp_B_slot_prevented"]),
            },
            "defender_repositioning_frozen_earlier": {
                "n_rows": int(len(rep_cf)),
                "n_anchor_available": int(rep_cf["anchor_available"].sum()),
                "caveat": str(rep_cf["diagnostic_caveat"].iloc[0]),
                "displacement_ft": _series_stats(rep_cf["displacement_ft"]),
                "delta_opp_O_reposition": _series_stats(rep_cf["delta_opp_O_reposition"]),
                "delta_opp_B_oz_reposition": _series_stats(rep_cf["delta_opp_B_oz_reposition"]),
                "delta_opp_B_slot_reposition": _series_stats(rep_cf["delta_opp_B_slot_reposition"]),
            },
            "explainable_examples": examples,
        },
        "total_script_elapsed_seconds": float(time.perf_counter() - t_total0),
    }

    (out_dir / "attribution_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
