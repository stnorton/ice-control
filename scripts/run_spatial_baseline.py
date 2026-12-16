"""Pilot spatial baseline runner: B_A, B_i, quality decomposition, buildup, and QA overlays."""

from __future__ import annotations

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
from matplotlib.patches import Polygon
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.control import (  # noqa: E402
    ControlParams,
    RinkGrid,
    build_rink_grid,
    estimate_velocities,
    geometric_control,
    tti_control,
)
from ice_control.spatial import (  # noqa: E402
    REGIONS,
    build_grid_xg_weights,
    compute_frame_spatial_baseline,
    evaluate_buildup_spatial_baseline,
)
from ice_control.xg.hypothetical import HOME_PLATE_POLYGON, HypotheticalXGScorer  # noqa: E402

DATA_DIR = ROOT / "data" / "nhl" / "pilot-20242025" / "analysis"
MODEL_DIR = ROOT / "models" / "statsyuk"
OUTPUT_DIR = ROOT / "outputs" / "spatial_baseline"
QA_DIR = OUTPUT_DIR / "qa_overlays"


def _summarize_series(series: pd.Series) -> dict[str, float | int]:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan")}
    return {
        "n": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "p90": float(np.percentile(vals, 90)),
    }


def _compute_spearman_matrix(
    df: pd.DataFrame,
    cols: list[str],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, int]]]:
    corr_matrix: dict[str, dict[str, float]] = {}
    n_matrix: dict[str, dict[str, int]] = {}
    for c1 in cols:
        corr_matrix[c1] = {}
        n_matrix[c1] = {}
        for c2 in cols:
            valid = df[c1].notna() & df[c2].notna()
            n_valid = int(valid.sum())
            n_matrix[c1][c2] = n_valid
            if n_valid < 3:
                corr_matrix[c1][c2] = float("nan")
            elif c1 == c2:
                corr_matrix[c1][c2] = 1.0
            else:
                rho = float(spearmanr(df.loc[valid, c1], df.loc[valid, c2]).statistic)
                corr_matrix[c1][c2] = rho
    return corr_matrix, n_matrix


def _select_six_diverse_review_goals(review_ready: pd.DataFrame) -> pd.DataFrame:
    """Deterministically pick 6 diverse pilot review goals across situations and shot archetypes."""
    df = review_ready.sort_values(["game_id", "event_id"]).copy()
    tags_str = df["selection_tags"].astype(str)

    buckets = [
        ("rebound", df["rebound_proxy"].fillna(False)),
        ("rush", df["rush_proxy"].fillna(False)),
        ("power_play", df["situation"].eq("power_play")),
        ("short_handed", df["situation"].eq("short_handed") & (~df["empty_net"].fillna(False))),
        ("wrap_around", tags_str.str.contains("wrap-around", regex=False)),
        ("overtime_or_even", tags_str.str.contains("overtime", regex=False)),
    ]

    picked_keys: list[tuple[int, int]] = []
    for _, mask in buckets:
        cand = df.loc[mask]
        for row in cand.itertuples(index=False):
            key = (int(row.game_id), int(row.event_id))
            if key not in picked_keys:
                picked_keys.append(key)
                break

    if len(picked_keys) < 6:
        for row in df.itertuples(index=False):
            key = (int(row.game_id), int(row.event_id))
            if key not in picked_keys:
                picked_keys.append(key)
            if len(picked_keys) == 6:
                break

    key_df = pd.DataFrame(picked_keys[:6], columns=["game_id", "event_id"])
    return key_df.merge(df, on=["game_id", "event_id"], how="left")


def _draw_oz_rink(ax: plt.Axes) -> None:
    """Draw offensive-zone rink markings, slot sector, and home plate."""
    y_board = np.linspace(-42.5, 42.5, 400)
    x_board = np.where(
        np.abs(y_board) <= 14.5,
        100.0,
        72.0 + np.sqrt(np.maximum(0.0, 28.0**2 - (np.abs(y_board) - 14.5) ** 2)),
    )
    ax.plot([20.0, 72.0], [42.5, 42.5], color="#0f172a", linewidth=1.6, zorder=4)
    ax.plot([20.0, 72.0], [-42.5, -42.5], color="#0f172a", linewidth=1.6, zorder=4)
    ax.plot(x_board, y_board, color="#0f172a", linewidth=1.6, zorder=4)
    ax.axvline(25.0, color="#1d4ed8", linewidth=1.5, alpha=0.75, zorder=3)
    ax.axvline(89.0, color="#b91c1c", linewidth=1.1, linestyle="--", alpha=0.65, zorder=3)
    ax.plot([89.0, 89.0], [-3.0, 3.0], color="#dc2626", linewidth=3.0, zorder=5)

    # Slot sector (r = 25 ft, |angle| <= 30 deg)
    angles = np.linspace(-np.radians(30.0), np.radians(30.0), 60)
    arc_x = 89.0 - 25.0 * np.cos(angles)
    arc_y = 25.0 * np.sin(angles)
    ax.plot([89.0, arc_x[0]], [0.0, arc_y[0]], "--", color="#64748b", linewidth=0.9, zorder=3)
    ax.plot([89.0, arc_x[-1]], [0.0, arc_y[-1]], "--", color="#64748b", linewidth=0.9, zorder=3)
    ax.plot(arc_x, arc_y, "--", color="#64748b", linewidth=0.9, zorder=3)

    # Home plate outline
    hp = Polygon(
        HOME_PLATE_POLYGON,
        closed=True,
        fill=False,
        edgecolor="#10b981",
        linewidth=1.1,
        linestyle=":",
        zorder=4,
    )
    ax.add_patch(hp)

    ax.set_xlim(22.0, 101.5)
    ax.set_ylim(-44.0, 44.0)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)


def _overlay_entities(ax: plt.Axes, frame: pd.DataFrame) -> None:
    """Plot attacking skaters (blue), defenders (red), goalies (squares), and puck (black)."""
    players = frame.loc[frame["entity_type"] == "player"]
    puck = frame.loc[frame["entity_type"] == "puck"].iloc[0]

    att = players.loc[players["is_scoring_team"].astype("boolean").fillna(False)]
    defn = players.loc[~players["is_scoring_team"].astype("boolean").fillna(False)]

    for subset, color in [(att, "#1d4ed8"), (defn, "#dc2626")]:
        sk = subset.loc[~subset["is_goalie"].astype("boolean").fillna(False)]
        gk = subset.loc[subset["is_goalie"].astype("boolean").fillna(False)]
        if not sk.empty:
            ax.scatter(
                sk["x_att"],
                sk["y_att"],
                c=color,
                s=46,
                edgecolors="white",
                linewidths=0.9,
                zorder=6,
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
                width=0.005,
                zorder=6,
            )
        if not gk.empty:
            ax.scatter(
                gk["x_att"],
                gk["y_att"],
                c=color,
                marker="s",
                s=48,
                edgecolors="white",
                linewidths=0.9,
                zorder=6,
            )

    ax.scatter(
        [puck["x_att"]],
        [puck["y_att"]],
        c="#0f172a",
        s=42,
        edgecolors="#facc15",
        linewidths=1.1,
        zorder=7,
    )


def _plot_qa_overlay(
    goal_meta: pd.Series,
    frame: pd.DataFrame,
    grid: RinkGrid,
    q_grid: np.ndarray,
    params: ControlParams,
    out_path: Path,
    max_qi: float,
) -> dict[str, Any]:
    """Render 3-panel offensive-zone QA overlay: q(z), TTI C_A(z), and C_A(z)*q(z)."""
    tti_res = tti_control(frame, grid, params)
    base_res = compute_frame_spatial_baseline(tti_res, grid, q_grid)

    res_half = grid.resolution_ft / 2.0
    extent = (
        float(grid.xs[0] - res_half),
        float(grid.xs[-1] + res_half),
        float(grid.ys[0] - res_half),
        float(grid.ys[-1] + res_half),
    )

    q_oz_1d = np.where(grid.in_shootable_oz, q_grid, np.nan)
    q_2d = grid.to_2d(q_oz_1d, fill_value=np.nan)
    ca_2d = grid.to_2d(tti_res.attack_control, fill_value=np.nan)
    wq_2d = grid.to_2d(base_res.weighted_attack_surface, fill_value=np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), layout="constrained")
    panels = [
        (
            axes[0],
            q_2d,
            "magma",
            0.0,
            float(np.nanmax(q_oz_1d)),
            "1. Hypothetical Shot Quality q(z)",
            "q(z)",
        ),
        (
            axes[1],
            ca_2d,
            "RdBu",
            0.0,
            1.0,
            "2. TTI Attack Control C_A(z, t_rel)",
            "C_A(z)",
        ),
        (
            axes[2],
            wq_2d,
            "viridis",
            0.0,
            float(np.nanmax(q_oz_1d)),
            "3. xG-Weighted Control C_A(z) * q(z)",
            "C_A(z) * q(z)",
        ),
    ]

    for ax, arr_2d, cmap_name, vmin, vmax, title, cbar_label in panels:
        cmap = matplotlib.colormaps.get_cmap(cmap_name).copy()
        cmap.set_bad("#f1f5f9")
        im = ax.imshow(
            arr_2d,
            origin="lower",
            extent=extent,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            interpolation="nearest",
            alpha=0.90,
            zorder=1,
        )
        _draw_oz_rink(ax)
        _overlay_entities(ax, frame)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("x_att (ft)", fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel("y_att (ft)", fontsize=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(cbar_label, fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    gid = int(goal_meta["game_id"])
    eid = int(goal_meta["event_id"])
    readout = (
        f"Goal {gid}/{eid} | {goal_meta['situation']} | {goal_meta['shot_type']} | "
        f"B_A(OZ)={base_res.B_attack_shootable_oz:.4f}, "
        f"avg_q(OZ)={base_res.avg_q_controlled_attack_shootable_oz:.4f}, "
        f"danger_share(OZ)={base_res.danger_share_attack_shootable_oz:.3f}, "
        f"C_A(OZ)={base_res.C_attack_shootable_oz:.3f} | "
        f"B_A(slot)={base_res.B_attack_slot:.4f}, B_A(HP)={base_res.B_attack_home_plate:.4f}, "
        f"max_q_i={max_qi:.3f}"
    )
    fig.suptitle(readout, fontsize=10.5, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "game_id": gid,
        "event_id": eid,
        "situation": str(goal_meta["situation"]),
        "shot_type": str(goal_meta["shot_type"]),
        "empty_net": bool(goal_meta["empty_net"]),
        "selection_tags": [str(x) for x in goal_meta["selection_tags"]],
        "plot_path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "B_attack_shootable_oz": base_res.B_attack_shootable_oz,
        "avg_q_controlled_attack_shootable_oz": base_res.avg_q_controlled_attack_shootable_oz,
        "danger_share_attack_shootable_oz": base_res.danger_share_attack_shootable_oz,
        "C_attack_shootable_oz": base_res.C_attack_shootable_oz,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    t_total0 = time.perf_counter()
    audit = pd.read_parquet(DATA_DIR / "goal_audit.parquet")
    tracking = pd.read_parquet(DATA_DIR / "tracking.parquet")

    ready_goals = audit.loc[audit["quality_status"] == "ready"].copy()
    ready_keys = ready_goals[["game_id", "event_id"]]
    ready_tracking = tracking.merge(ready_keys, on=["game_id", "event_id"], how="inner")

    # 1. Causal velocities, 5-ft grid, and cached q_grid
    t_vel0 = time.perf_counter()
    vel_tracking = estimate_velocities(ready_tracking)
    vel_elapsed = time.perf_counter() - t_vel0

    t_grid0 = time.perf_counter()
    grid = build_rink_grid(5.0)
    scorer = HypotheticalXGScorer(MODEL_DIR)
    q_grid = build_grid_xg_weights(
        grid, scorer, policy="neutral_marginalized", is_forward_mode="common_forward"
    )
    q_grid_elapsed = time.perf_counter() - t_grid0

    params = ControlParams(goalie_policy="exclude")
    release_frames = vel_tracking.loc[vel_tracking["is_shot_frame"].fillna(False)].copy()

    # 2. Score attacking skaters' current-position q_i at release
    t_atk0 = time.perf_counter()
    scored_atk = scorer.score_attackers(
        release_frames,
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=1.0,
    )
    atk_only = scored_atk.loc[
        scored_atk["entity_type"].eq("player")
        & (~scored_atk["is_goalie"].fillna(False))
        & scored_atk["is_scoring_team"].fillna(False)
    ].copy()
    atk_summary = (
        atk_only.groupby(["game_id", "event_id"], as_index=False)
        .agg(
            n_eligible_attackers=("q", "count"),
            max_attacker_qi=("q", "max"),
            sum_attacker_qi=("q", lambda s: float(s.sum()) if s.notna().any() else float("nan")),
        )
    )
    atk_qi_elapsed = time.perf_counter() - t_atk0

    # 3. Release-frame baseline under TTI and Geometric
    release_rows: list[dict[str, Any]] = []
    player_release_chunks: list[pd.DataFrame] = []
    timings: dict[str, float] = {}

    for model_name, ctrl_fn in [("tti", tti_control), ("geometric", geometric_control)]:
        t_m0 = time.perf_counter()
        for (game_id, event_id), frame in release_frames.groupby(["game_id", "event_id"], sort=True):
            ctrl = ctrl_fn(frame, grid, params)
            base = compute_frame_spatial_baseline(ctrl, grid, q_grid)
            release_rows.append(
                {
                    "game_id": int(game_id),
                    "event_id": int(event_id),
                    "frame_idx": int(frame["frame_idx"].iloc[0]),
                    "seconds_to_shot": float(frame["seconds_to_shot"].iloc[0]),
                    "resolution_ft": grid.resolution_ft,
                    "goalie_policy": params.goalie_policy,
                    "n_players": len(ctrl.player_ids),
                    "n_attack_players": int(ctrl.is_scoring_team.sum()),
                    "n_defend_players": int((~ctrl.is_scoring_team).sum()),
                    "converged": bool(ctrl.converged),
                    "n_steps_run": int(ctrl.n_steps_run),
                    **base.to_summary_dict(),
                }
            )
            p_df = base.player_shares.copy()
            p_df.insert(0, "model", model_name)
            p_df.insert(0, "event_id", int(event_id))
            p_df.insert(0, "game_id", int(game_id))
            player_release_chunks.append(p_df)
        timings[model_name] = time.perf_counter() - t_m0

    meta_cols = ["game_id", "event_id", "shot_type", "situation", "selected_for_review", "empty_net"]
    release_df = (
        pd.DataFrame(release_rows)
        .merge(atk_summary, on=["game_id", "event_id"], how="left")
        .merge(ready_goals[meta_cols], on=["game_id", "event_id"], how="left")
    )
    player_release_df = pd.concat(player_release_chunks, ignore_index=True)

    release_df.to_parquet(OUTPUT_DIR / "release_baseline.parquet", index=False)
    player_release_df.to_parquet(OUTPUT_DIR / "player_release_shares.parquet", index=False)

    # 4. Final 5-second buildup (0.5 s cadence) under TTI for all 152 ready goals
    t_build0 = time.perf_counter()
    buildup_frames_df, buildup_players_df, buildup_goal_df = evaluate_buildup_spatial_baseline(
        vel_tracking,
        grid,
        q_grid,
        params=params,
        model="tti",
        window_seconds=5.0,
        sample_step_seconds=0.5,
    )
    buildup_elapsed = time.perf_counter() - t_build0

    buildup_goal_df = buildup_goal_df.merge(
        ready_goals[meta_cols], on=["game_id", "event_id"], how="left"
    ).merge(atk_summary, on=["game_id", "event_id"], how="left")
    buildup_goal_df.to_parquet(OUTPUT_DIR / "buildup_baseline.parquet", index=False)
    buildup_frames_df.to_parquet(OUTPUT_DIR / "buildup_frames.parquet", index=False)

    # 5. Summary statistics, Spearman rank-correlation matrix, and divergence examples
    tti_rel = release_df.loc[release_df["model"] == "tti"].copy()
    geo_rel = release_df.loc[release_df["model"] == "geometric"].copy()

    corr_cols = [
        "C_attack_shootable_oz",
        "B_attack_shootable_oz",
        "avg_q_controlled_attack_shootable_oz",
        "danger_share_attack_shootable_oz",
        "max_attacker_qi",
        "sum_attacker_qi",
    ]
    spearman_tti, spearman_tti_n = _compute_spearman_matrix(tti_rel, corr_cols)
    spearman_geo, spearman_geo_n = _compute_spearman_matrix(geo_rel, corr_cols)

    # Divergence between B_attack (amount) and avg_q_controlled_attack (average quality)
    div_df = tti_rel.loc[
        tti_rel["B_attack_shootable_oz"].notna()
        & tti_rel["avg_q_controlled_attack_shootable_oz"].notna()
    ].copy()
    div_df["pct_rank_B"] = div_df["B_attack_shootable_oz"].rank(pct=True)
    div_df["pct_rank_avg_q"] = div_df["avg_q_controlled_attack_shootable_oz"].rank(pct=True)
    div_df["rank_diff_B_minus_avg_q"] = div_df["pct_rank_B"] - div_df["pct_rank_avg_q"]

    div_cols = [
        "game_id",
        "event_id",
        "shot_type",
        "situation",
        "empty_net",
        "C_attack_shootable_oz",
        "B_attack_shootable_oz",
        "avg_q_controlled_attack_shootable_oz",
        "danger_share_attack_shootable_oz",
        "pct_rank_B",
        "pct_rank_avg_q",
        "rank_diff_B_minus_avg_q",
    ]
    top5_high_amount_low_q = (
        div_df.sort_values("rank_diff_B_minus_avg_q", ascending=False)
        .head(5)[div_cols]
        .to_dict(orient="records")
    )
    bottom5_low_amount_high_q = (
        div_df.sort_values("rank_diff_B_minus_avg_q", ascending=True)
        .head(5)[div_cols]
        .to_dict(orient="records")
    )

    # 6. QA Overlays for 6 diverse pilot review goals
    review_ready = ready_goals.loc[ready_goals["selected_for_review"].fillna(False)].copy()
    chosen_6 = _select_six_diverse_review_goals(review_ready)
    qa_records: list[dict[str, Any]] = []
    for _, goal_row in chosen_6.iterrows():
        gid = int(goal_row["game_id"])
        eid = int(goal_row["event_id"])
        frame = release_frames.loc[
            (release_frames["game_id"] == gid) & (release_frames["event_id"] == eid)
        ]
        qi_match = atk_summary.loc[
            (atk_summary["game_id"] == gid) & (atk_summary["event_id"] == eid), "max_attacker_qi"
        ]
        max_qi = float(qi_match.iloc[0]) if not qi_match.empty else float("nan")
        out_png = QA_DIR / f"goal_{gid}_{eid}.png"
        qa_records.append(_plot_qa_overlay(goal_row, frame, grid, q_grid, params, out_png, max_qi))

    total_elapsed = time.perf_counter() - t_total0

    def _model_metric_block(df: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for region in REGIONS:
            out[region] = {
                prefix: _summarize_series(df[f"{prefix}_{region}"])
                for prefix in (
                    "B_attack",
                    "B_defend",
                    "total_xg_density",
                    "avg_q_controlled_attack",
                    "avg_q_controlled_defend",
                    "danger_share_attack",
                    "C_attack",
                    "C_defend",
                )
            }
        return out

    summary = {
        "n_ready_goals": int(len(ready_goals)),
        "grid": {
            "resolution_ft": grid.resolution_ft,
            "n_cells": grid.n_cells,
            "n_shootable_oz_cells": int(grid.in_shootable_oz.sum()),
            "n_slot_cells": int(grid.in_slot.sum()),
            "n_home_plate_cells": int(grid.in_home_plate.sum()),
        },
        "runtimes_seconds": {
            "velocity_estimation": float(vel_elapsed),
            "grid_and_q_scoring": float(q_grid_elapsed),
            "attacker_qi_scoring": float(atk_qi_elapsed),
            "release_tti_152_goals": float(timings["tti"]),
            "release_geometric_152_goals": float(timings["geometric"]),
            "buildup_tti_5s_0p5s": float(buildup_elapsed),
            "total_script_elapsed": float(total_elapsed),
        },
        "additivity_max_error": {
            "release_tti": float(tti_rel["max_additivity_error"].max()),
            "release_geometric": float(geo_rel["max_additivity_error"].max()),
            "buildup_tti": float(buildup_goal_df["max_additivity_error"].max()),
        },
        "release_metrics_tti": _model_metric_block(tti_rel),
        "release_metrics_geometric": _model_metric_block(geo_rel),
        "buildup_tti_summary": {
            "n_goals": int(len(buildup_goal_df)),
            "n_frames_total": int(len(buildup_frames_df)),
            "n_frames_sampled_min": int(buildup_goal_df["n_frames_sampled"].min()),
            "n_frames_sampled_median": float(buildup_goal_df["n_frames_sampled"].median()),
            "n_frames_sampled_max": int(buildup_goal_df["n_frames_sampled"].max()),
            "observed_window_min_s": float(buildup_goal_df["observed_window_seconds"].min()),
            "observed_window_median_s": float(buildup_goal_df["observed_window_seconds"].median()),
            "all_pre_release_only": bool((buildup_frames_df["seconds_to_shot"] <= 0.0).all()),
            "buildup_mean_shootable_oz": {
                prefix: _summarize_series(buildup_goal_df[f"buildup_mean_{prefix}_shootable_oz"])
                for prefix in (
                    "B_attack",
                    "B_defend",
                    "avg_q_controlled_attack",
                    "danger_share_attack",
                    "C_attack",
                )
            },
            "buildup_mean_slot": {
                prefix: _summarize_series(buildup_goal_df[f"buildup_mean_{prefix}_slot"])
                for prefix in (
                    "B_attack",
                    "avg_q_controlled_attack",
                    "danger_share_attack",
                    "C_attack",
                )
            },
        },
        "spearman_release_tti": {
            "columns": corr_cols,
            "r": spearman_tti,
            "n": spearman_tti_n,
        },
        "spearman_release_geometric": {
            "columns": corr_cols,
            "r": spearman_geo,
            "n": spearman_geo_n,
        },
        "amount_vs_avg_quality_divergence_tti": {
            "top5_high_amount_low_avg_q": top5_high_amount_low_q,
            "bottom5_low_amount_high_q": bottom5_low_amount_high_q,
        },
        "qa_overlays": qa_records,
    }

    (OUTPUT_DIR / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
