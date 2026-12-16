"""Pilot benchmark, sensitivity checks, and diagnostic plots for unweighted ice control."""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.control import (  # noqa: E402
    ControlParams,
    build_rink_grid,
    estimate_velocities,
    evaluate_frames,
    geometric_control,
    tti_control,
)

DATA_DIR = ROOT / "data/nhl/pilot-20242025/analysis"
OUTPUT_DIR = ROOT / "outputs/ice_control"


def _speed_stats(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute speed percentiles and clamping counts for non-segment-start frames."""
    active = df.loc[~df["velocity_segment_start"]]
    raw = active["speed_raw"].to_numpy(dtype=np.float64)
    smooth = active["speed"].to_numpy(dtype=np.float64)
    return {
        "n_rows_total": int(len(df)),
        "n_segment_starts": int(df["velocity_segment_start"].sum()),
        "n_active_frames": int(len(active)),
        "raw_p50": float(np.percentile(raw, 50)),
        "raw_p95": float(np.percentile(raw, 95)),
        "raw_p99": float(np.percentile(raw, 99)),
        "raw_max": float(np.max(raw)),
        "smooth_p50": float(np.percentile(smooth, 50)),
        "smooth_p95": float(np.percentile(smooth, 95)),
        "smooth_p99": float(np.percentile(smooth, 99)),
        "smooth_max": float(np.max(smooth)),
        "clamped_count": int(active["speed_clamped"].sum()),
        "clamped_pct": float(100.0 * active["speed_clamped"].mean()),
    }


def _draw_rink_overlay(ax: plt.Axes) -> None:
    """Draw attack-oriented NHL rink markings over a control heatmap."""
    ax.add_patch(
        FancyBboxPatch(
            (-100.0, -42.5),
            200.0,
            85.0,
            boxstyle="round,pad=0,rounding_size=28",
            fill=False,
            edgecolor="#1e293b",
            linewidth=1.2,
            zorder=4,
        )
    )
    for x_line, color, alpha in [(-25.0, "#1d4ed8", 0.35), (0.0, "#dc2626", 0.35), (25.0, "#1d4ed8", 0.35)]:
        ax.plot([x_line, x_line], [-42.5, 42.5], color=color, alpha=alpha, linewidth=1.0, zorder=3)
    for x_goal in [-89.0, 89.0]:
        ax.plot([x_goal, x_goal], [-3.0, 3.0], color="#b91c1c", linewidth=2.5, zorder=4)
    # Slot arc & rays at attacked net (+89, 0)
    angles = np.linspace(-np.radians(30.0), np.radians(30.0), 60)
    arc_x = 89.0 - 25.0 * np.cos(angles)
    arc_y = 25.0 * np.sin(angles)
    ax.plot([89.0, arc_x[0]], [0.0, arc_y[0]], "--", color="#475569", linewidth=0.8, alpha=0.7, zorder=3)
    ax.plot([89.0, arc_x[-1]], [0.0, arc_y[-1]], "--", color="#475569", linewidth=0.8, alpha=0.7, zorder=3)
    ax.plot(arc_x, arc_y, "--", color="#475569", linewidth=0.8, alpha=0.7, zorder=3)
    ax.set_xlim(-102.0, 102.0)
    ax.set_ylim(-44.5, 44.5)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)


def _plot_sample_surfaces(
    goals_meta: pd.DataFrame,
    release_frames: pd.DataFrame,
    grid_5ft,
    params: ControlParams,
    out_path: Path,
) -> list[dict[str, object]]:
    """Render side-by-side geometric vs. TTI control surfaces for 3 pilot review goals."""
    review_ready = goals_meta.loc[goals_meta["selected_for_review"]].sort_values(
        ["game_id", "event_id"]
    )
    if len(review_ready) >= 3:
        # Pick 3 spread across the review set for variety in situation/shot type.
        indices = [0, len(review_ready) // 2, len(review_ready) - 1]
        chosen = review_ready.iloc[indices]
    else:
        chosen = goals_meta.sort_values(["game_id", "event_id"]).head(3)

    fig, axes = plt.subplots(len(chosen), 2, figsize=(13.5, 3.6 * len(chosen)), layout="constrained")
    if len(chosen) == 1:
        axes = np.array([axes])

    res_half = grid_5ft.resolution_ft / 2.0
    extent = (
        float(grid_5ft.xs[0] - res_half),
        float(grid_5ft.xs[-1] + res_half),
        float(grid_5ft.ys[0] - res_half),
        float(grid_5ft.ys[-1] + res_half),
    )

    plotted_goals: list[dict[str, object]] = []
    last_im = None
    for row_idx, goal in enumerate(chosen.itertuples(index=False)):
        frame = release_frames.loc[
            (release_frames["game_id"] == goal.game_id)
            & (release_frames["event_id"] == goal.event_id)
        ]
        geo_res = geometric_control(frame, grid_5ft, params)
        tti_res = tti_control(frame, grid_5ft, params)
        plotted_goals.append(
            {
                "game_id": int(goal.game_id),
                "event_id": int(goal.event_id),
                "shot_type": str(goal.shot_type),
                "situation": str(goal.situation),
                "geo_C_attack_oz": geo_res.C_attack_oz,
                "tti_C_attack_oz": tti_res.C_attack_oz,
                "geo_C_attack_slot": geo_res.C_attack_slot,
                "tti_C_attack_slot": tti_res.C_attack_slot,
            }
        )

        players = frame.loc[frame["entity_type"] == "player"]
        puck = frame.loc[frame["entity_type"] == "puck"].iloc[0]

        for col_idx, (res, label) in enumerate(
            [(geo_res, "Geometric Voronoi"), (tti_res, "Probabilistic TTI")]
        ):
            ax = axes[row_idx, col_idx]
            surface_2d = grid_5ft.to_2d(res.attack_control, fill_value=np.nan)
            cmap = plt.get_cmap("RdBu").copy()
            cmap.set_bad("#f8fafc")
            last_im = ax.imshow(
                surface_2d,
                origin="lower",
                extent=extent,
                vmin=0.0,
                vmax=1.0,
                cmap=cmap,
                interpolation="nearest",
                alpha=0.88,
                zorder=1,
            )
            _draw_rink_overlay(ax)

            att = players.loc[players["is_scoring_team"].astype("boolean").fillna(False)]
            defn = players.loc[~players["is_scoring_team"].astype("boolean").fillna(False)]
            for subset, color in [(att, "#1d4ed8"), (defn, "#dc2626")]:
                sk = subset.loc[~subset["is_goalie"].astype("boolean").fillna(False)]
                gk = subset.loc[subset["is_goalie"].astype("boolean").fillna(False)]
                ax.scatter(
                    sk["x_att"],
                    sk["y_att"],
                    c=color,
                    s=45,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=5,
                )
                ax.quiver(
                    sk["x_att"],
                    sk["y_att"],
                    sk["vx"] * 0.35,
                    sk["vy"] * 0.35,
                    angles="xy",
                    scale_units="xy",
                    scale=1.0,
                    color=color,
                    width=0.004,
                    zorder=5,
                )
                if not gk.empty:
                    ax.scatter(
                        gk["x_att"],
                        gk["y_att"],
                        c=color,
                        marker="s",
                        s=45,
                        edgecolors="white",
                        linewidths=0.8,
                        zorder=5,
                    )

            ax.scatter(
                [puck["x_att"]],
                [puck["y_att"]],
                c="#0f172a",
                s=36,
                edgecolors="#facc15",
                linewidths=0.9,
                zorder=6,
            )
            ax.set_title(
                f"{label} | {goal.game_id}/{goal.event_id} ({goal.shot_type}, {goal.situation})\n"
                f"C_OZ={res.C_attack_oz:.3f}, C_slot={res.C_attack_slot:.3f}, "
                f"C_puck={res.C_attack_puck:.3f}",
                fontsize=9,
            )

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes, shrink=0.85, pad=0.02)
        cbar.set_label("Attacking Team Control C_attack(z)", fontsize=9)
    fig.suptitle(
        "Unweighted Spatial Ice Control at Shot Release (Blue: Attacking, Red: Defending, Arrows: 0.35s Velocity)",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return plotted_goals


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audit = pd.read_parquet(DATA_DIR / "goal_audit.parquet")
    tracking = pd.read_parquet(DATA_DIR / "tracking.parquet")

    ready_goals = audit.loc[audit["quality_status"] == "ready"].copy()
    ready_keys = ready_goals[["game_id", "event_id"]]
    ready_tracking = tracking.merge(ready_keys, on=["game_id", "event_id"], how="inner")

    # 1. Causal velocity estimation across all ready tracking frames.
    t0 = time.perf_counter()
    vel_tracking = estimate_velocities(ready_tracking)
    vel_elapsed = time.perf_counter() - t0

    skaters_vel = vel_tracking.loc[
        (vel_tracking["entity_type"] == "player") & (~vel_tracking["is_goalie"].fillna(False))
    ]
    goalies_vel = vel_tracking.loc[
        (vel_tracking["entity_type"] == "player") & (vel_tracking["is_goalie"].fillna(False))
    ]
    puck_vel = vel_tracking.loc[vel_tracking["entity_type"] == "puck"]

    velocity_diagnostics = {
        "n_ready_goals": int(len(ready_goals)),
        "n_ready_tracking_rows": int(len(vel_tracking)),
        "elapsed_seconds": float(vel_elapsed),
        "skaters": _speed_stats(skaters_vel),
        "goalies": _speed_stats(goalies_vel),
        "puck": _speed_stats(puck_vel),
    }

    # 2. Release-frame geometric & TTI ice control at 5 ft resolution.
    release_frames = vel_tracking.loc[vel_tracking["is_shot_frame"].fillna(False)].copy()
    grid_5ft = build_rink_grid(5.0)
    default_params = ControlParams()

    t_geo0 = time.perf_counter()
    geo_summary = evaluate_frames(release_frames, grid_5ft, default_params, models=("geometric",))
    geo_elapsed = time.perf_counter() - t_geo0

    t_tti0 = time.perf_counter()
    tti_summary = evaluate_frames(release_frames, grid_5ft, default_params, models=("tti",))
    tti_elapsed = time.perf_counter() - t_tti0

    # Verify numerical invariants on every release frame.
    max_prob_sum_err = 0.0
    max_share_additivity_err = 0.0
    for (_, _), frame in release_frames.groupby(["game_id", "event_id"], sort=True):
        res = tti_control(frame, grid_5ft, default_params)
        prob_err = float(
            np.max(np.abs(res.attack_control + res.defend_control + res.residual_prob - 1.0))
        )
        max_prob_sum_err = max(max_prob_sum_err, prob_err)
        att_shares = res.player_shares.loc[res.player_shares["is_scoring_team"]]
        share_err = max(
            abs(float(att_shares["share_rink"].sum()) - res.C_attack_rink),
            abs(float(att_shares["share_oz"].sum()) - res.C_attack_oz),
            abs(float(att_shares["share_shootable_oz"].sum()) - res.C_attack_shootable_oz),
            abs(float(att_shares["share_slot"].sum()) - res.C_attack_slot),
            abs(float(att_shares["share_home_plate"].sum()) - res.C_attack_home_plate),
        )
        max_share_additivity_err = max(max_share_additivity_err, share_err)

    release_summary = pd.concat([geo_summary, tti_summary], ignore_index=True)
    meta_cols = ["game_id", "event_id", "shot_type", "situation", "selected_for_review", "empty_net"]
    release_summary = release_summary.merge(ready_goals[meta_cols], on=["game_id", "event_id"], how="left")
    release_summary.to_parquet(OUTPUT_DIR / "release_control_summary.parquet", index=False)

    # 3. Grid convergence check: 5 ft vs 2 ft on 10 pilot goals.
    subset_goals = (
        ready_goals.sort_values(["selected_for_review", "game_id", "event_id"], ascending=[False, True, True])
        .head(10)[["game_id", "event_id"]]
    )
    subset_release = release_frames.merge(subset_goals, on=["game_id", "event_id"], how="inner")
    grid_2ft = build_rink_grid(2.0)

    t_2ft0 = time.perf_counter()
    tti_2ft = evaluate_frames(subset_release, grid_2ft, default_params, models=("tti",))
    tti_2ft_elapsed = time.perf_counter() - t_2ft0

    tti_5ft_sub = tti_summary.merge(subset_goals, on=["game_id", "event_id"], how="inner").sort_values(
        ["game_id", "event_id"]
    )
    tti_2ft_sub = tti_2ft.sort_values(["game_id", "event_id"])
    grid_diff_metrics = {}
    for col in [
        "C_attack_rink",
        "C_attack_oz",
        "C_attack_shootable_oz",
        "C_attack_slot",
        "C_attack_home_plate",
    ]:
        diff = tti_2ft_sub[col].to_numpy() - tti_5ft_sub[col].to_numpy()
        grid_diff_metrics[col] = {
            "mean_diff_2ft_minus_5ft": float(np.mean(diff)),
            "mean_abs_diff": float(np.mean(np.abs(diff))),
            "max_abs_diff": float(np.max(np.abs(diff))),
        }

    # 4. Goalie-policy sensitivity on the same 10 pilot goals at 5 ft resolution.
    goalie_sensitivity: dict[str, dict[str, float]] = {}
    policy_frames: dict[str, pd.DataFrame] = {}
    for policy in ("exclude", "crease_only", "include"):
        p_cfg = ControlParams(goalie_policy=policy)
        df_pol = evaluate_frames(subset_release, grid_5ft, p_cfg, models=("tti",)).sort_values(
            ["game_id", "event_id"]
        )
        policy_frames[policy] = df_pol
        goalie_sensitivity[policy] = {
            "mean_C_attack_rink": float(df_pol["C_attack_rink"].mean()),
            "mean_C_attack_oz": float(df_pol["C_attack_oz"].mean()),
            "mean_C_attack_shootable_oz": float(df_pol["C_attack_shootable_oz"].mean()),
            "mean_C_attack_slot": float(df_pol["C_attack_slot"].mean()),
            "mean_C_attack_puck": float(df_pol["C_attack_puck"].mean()),
        }
    for policy in ("crease_only", "include"):
        for col in ["C_attack_oz", "C_attack_slot", "C_attack_puck"]:
            diff = policy_frames[policy][col].to_numpy() - policy_frames["exclude"][col].to_numpy()
            goalie_sensitivity[policy][f"mean_diff_vs_exclude_{col}"] = float(np.mean(diff))
            goalie_sensitivity[policy][f"max_abs_diff_vs_exclude_{col}"] = float(
                np.max(np.abs(diff))
            )

    # 5. Plot side-by-side sample surfaces.
    plotted_goals = _plot_sample_surfaces(
        ready_goals, release_frames, grid_5ft, default_params, OUTPUT_DIR / "sample_surfaces.png"
    )

    diagnostics = {
        "velocity_estimation": velocity_diagnostics,
        "grid_5ft": {
            "resolution_ft": grid_5ft.resolution_ft,
            "n_cells": grid_5ft.n_cells,
            "total_area_sqft": grid_5ft.total_area_sqft,
            "n_oz_cells": int(grid_5ft.in_offensive_zone.sum()),
            "n_shootable_oz_cells": int(grid_5ft.in_shootable_oz.sum()),
            "n_slot_cells": int(grid_5ft.in_slot.sum()),
            "n_home_plate_cells": int(grid_5ft.in_home_plate.sum()),
        },
        "grid_2ft": {
            "resolution_ft": grid_2ft.resolution_ft,
            "n_cells": grid_2ft.n_cells,
            "total_area_sqft": grid_2ft.total_area_sqft,
        },
        "release_benchmark_5ft": {
            "n_frames": int(len(tti_summary)),
            "geometric_total_seconds": float(geo_elapsed),
            "geometric_ms_per_frame": float(1000.0 * geo_elapsed / len(geo_summary)),
            "tti_total_seconds": float(tti_elapsed),
            "tti_ms_per_frame": float(1000.0 * tti_elapsed / len(tti_summary)),
            "tti_converged_count": int(tti_summary["converged"].sum()),
            "tti_converged_pct": float(100.0 * tti_summary["converged"].mean()),
            "tti_mean_steps_run": float(tti_summary["n_steps_run"].mean()),
            "tti_max_residual_prob": float(tti_summary["max_residual_prob"].max()),
            "tti_mean_residual_prob": float(tti_summary["mean_residual_prob"].mean()),
            "max_prob_sum_error": float(max_prob_sum_err),
            "max_share_additivity_error": float(max_share_additivity_err),
            "geometric_means": {
                col: float(geo_summary[col].mean())
                for col in [
                    "C_attack_rink",
                    "C_attack_oz",
                    "C_attack_shootable_oz",
                    "C_attack_slot",
                    "C_attack_puck",
                ]
            },
            "tti_means": {
                col: float(tti_summary[col].mean())
                for col in [
                    "C_attack_rink",
                    "C_attack_oz",
                    "C_attack_shootable_oz",
                    "C_attack_slot",
                    "C_attack_puck",
                ]
            },
        },
        "grid_convergence_10_goals": {
            "tti_2ft_total_seconds": float(tti_2ft_elapsed),
            "tti_2ft_ms_per_frame": float(1000.0 * tti_2ft_elapsed / len(tti_2ft)),
            "metrics": grid_diff_metrics,
        },
        "goalie_policy_sensitivity_10_goals": goalie_sensitivity,
        "plotted_sample_goals": plotted_goals,
    }

    (OUTPUT_DIR / "pilot_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
