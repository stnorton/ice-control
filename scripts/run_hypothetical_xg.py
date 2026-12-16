"""Generate hypothetical-shot xG surfaces, sensitivity comparisons, and visual QA."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from ice_control.xg.hypothetical import (  # noqa: E402
    CANONICAL_GRID_X_OFFENSIVE,
    CANONICAL_GRID_Y,
    DEFAULT_MODEL_DIR,
    DEFAULT_SHOT_TYPE_WEIGHTS,
    HOME_PLATE_POLYGON,
    HypotheticalXGScorer,
    compute_shot_type_weights,
)

DEFAULT_ANALYSIS_DIR = ROOT / "data" / "nhl" / "pilot-20242025" / "analysis"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "hypothetical_xg"


def _pairwise_metrics(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
) -> dict[str, float | int]:
    valid = df[col_a].notna() & df[col_b].notna()
    a = df.loc[valid, col_a].to_numpy(dtype=float)
    b = df.loc[valid, col_b].to_numpy(dtype=float)
    if len(a) == 0:
        return {"n": 0, "spearman_r": float("nan"), "mad": float("nan"), "max_abs_diff": float("nan")}
    rho = float(spearmanr(a, b).statistic)
    diff = np.abs(a - b)
    return {
        "n": int(len(a)),
        "spearman_r": rho,
        "mad": float(np.mean(diff)),
        "max_abs_diff": float(np.max(diff)),
        "mean_signed_diff": float(np.mean(b - a)),
    }


def _plot_heatmap(grid_2ft: pd.DataFrame, out_path: Path) -> None:
    eligible = grid_2ft.copy()
    pivot = eligible.pivot(index="y_att", columns="x_att", values="q")
    xs = pivot.columns.to_numpy(dtype=float)
    ys = pivot.index.to_numpy(dtype=float)
    dx = float(np.median(np.diff(xs)))
    dy = float(np.median(np.diff(ys)))
    extent = [xs[0] - dx / 2.0, xs[-1] + dx / 2.0, ys[0] - dy / 2.0, ys[-1] + dy / 2.0]

    fig, ax = plt.subplots(figsize=(9.0, 6.8), dpi=160)
    cmap = matplotlib.colormaps.get_cmap("magma").copy()
    cmap.set_bad(color="#e6eaef")

    img = ax.imshow(
        pivot.to_numpy(dtype=float),
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap=cmap,
        vmin=0.0,
        vmax=float(np.nanmax(pivot.to_numpy(dtype=float))),
    )
    cbar = fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Hypothetical xG  q(z)  [neutral_marginalized, common_forward]")

    # Draw rink boundary in offensive zone (x >= 25): straight boards + rounded corners.
    y_board = np.linspace(-42.5, 42.5, 400)
    x_board = np.where(
        np.abs(y_board) <= 14.5,
        100.0,
        72.0 + np.sqrt(np.maximum(0.0, 28.0**2 - (np.abs(y_board) - 14.5) ** 2)),
    )
    ax.plot([25.0, 72.0], [42.5, 42.5], color="#1f2937", linewidth=2.0)
    ax.plot([25.0, 72.0], [-42.5, -42.5], color="#1f2937", linewidth=2.0)
    ax.plot(x_board, y_board, color="#1f2937", linewidth=2.0, label="Rink boards")
    ax.axvline(25.0, color="#2563eb", linewidth=2.0, linestyle="-", label="Blue line (x=25)")
    ax.axvline(89.0, color="#dc2626", linewidth=1.8, linestyle="--", label="Goal line (x=89)")

    # Goal crease / net marker at (89, 0)
    ax.plot([89.0, 89.0], [-3.0, 3.0], color="#dc2626", linewidth=4.0)
    ax.scatter([89.0], [0.0], color="white", edgecolor="#dc2626", s=45, zorder=5)

    # Home plate outline
    hp = Polygon(
        HOME_PLATE_POLYGON,
        closed=True,
        fill=False,
        edgecolor="#10b981",
        linewidth=1.5,
        linestyle=":",
        label="Home plate",
    )
    ax.add_patch(hp)

    ax.set_xlim(23.0, 101.0)
    ax.set_ylim(-44.0, 44.0)
    ax.set_xlabel("x_att (ft, attacked net at +89.0)")
    ax.set_ylabel("y_att (ft)")
    ax.set_title("Offensive-Zone Hypothetical Shot Quality Surface q(z) (2-ft grid)")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--nthread", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    shot_attempts = pd.read_parquet(args.analysis_dir / "shot_attempts.parquet")
    tracking = pd.read_parquet(args.analysis_dir / "tracking.parquet")
    goal_audit = pd.read_parquet(args.analysis_dir / "goal_audit.parquet")
    release_context = pd.read_parquet(args.analysis_dir / "release_context.parquet")

    source_weights = compute_shot_type_weights(shot_attempts, population="source_population")
    unblocked_weights = compute_shot_type_weights(shot_attempts, population="unblocked")

    scorer = HypotheticalXGScorer(
        model_dir=args.model_dir,
        nthread=args.nthread,
        shot_type_weights=source_weights,
    )

    # 1. Benchmark vectorized scoring speed on 10,000 points.
    rng = np.random.default_rng(20242025)
    bench_x = rng.uniform(25.0, 89.0, size=10_000)
    bench_y = rng.uniform(-35.0, 35.0, size=10_000)
    t0 = time.perf_counter()
    bench_res = scorer.score_points(bench_x, bench_y, policy="neutral_marginalized")
    bench_10k_seconds = time.perf_counter() - t0

    # 2. Generate canonical 5-ft and fine 2-ft offensive-zone spatial surfaces.
    t0 = time.perf_counter()
    grid_5ft = scorer.build_spatial_surface(
        x_centers=CANONICAL_GRID_X_OFFENSIVE,
        y_centers=CANONICAL_GRID_Y,
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=0.0,
        offensive_zone_only=True,
        cache=False,
    )
    grid_5ft_seconds = time.perf_counter() - t0

    fine_x = np.arange(25.0, 90.0, 2.0)
    fine_y = np.arange(-42.0, 44.0, 2.0)
    t0 = time.perf_counter()
    grid_2ft = scorer.build_spatial_surface(
        x_centers=fine_x,
        y_centers=fine_y,
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=0.0,
        offensive_zone_only=True,
        cache=False,
    )
    grid_2ft_seconds = time.perf_counter() - t0

    # Also evaluate full-rink 5-ft grid for summary diagnostics (defensive-half & behind-net masks).
    grid_5ft_full = scorer.build_spatial_surface(
        offensive_zone_only=False,
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=0.0,
        cache=False,
    )

    grid_5ft.to_parquet(args.output_dir / "qz_grid_5ft.parquet", index=False)
    grid_2ft.to_parquet(args.output_dir / "qz_grid_2ft.parquet", index=False)
    _plot_heatmap(grid_2ft, args.output_dir / "qz_heatmap.png")

    # 3. Score attacking skaters at release frames on the 152 ready pilot goals.
    ready_goals = goal_audit.loc[goal_audit["quality_status"].eq("ready"), ["game_id", "event_id"]]
    release_attackers = tracking.loc[
        tracking["is_shot_frame"]
        & tracking["entity_type"].eq("player")
        & (~tracking["is_goalie"])
        & tracking["is_scoring_team"]
    ].merge(ready_goals, on=["game_id", "event_id"], how="inner")

    s_neutral_fwd = scorer.score_attackers(
        release_attackers,
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=1.0,
    )
    s_neutral_pos = scorer.score_attackers(
        release_attackers,
        policy="neutral_marginalized",
        is_forward_mode="roster_position",
        rink_tolerance=1.0,
    )
    s_wrist_fwd = scorer.score_attackers(
        release_attackers,
        policy="single_wrist",
        is_forward_mode="common_forward",
        rink_tolerance=1.0,
    )
    s_frame_fwd = scorer.score_attackers(
        release_attackers,
        policy="frame_context",
        is_forward_mode="common_forward",
        rink_tolerance=1.0,
        release_context_df=release_context,
    )
    s_behind_net_qa = scorer.score_attackers(
        release_attackers,
        policy="neutral_marginalized",
        is_forward_mode="common_forward",
        rink_tolerance=1.0,
        allow_behind_net=True,
    )

    comparison = release_attackers[
        [
            "game_id",
            "event_id",
            "frame_idx",
            "player_id",
            "position_code",
            "is_scorer",
            "x_att",
            "y_att",
        ]
    ].copy()
    comparison["q_neutral_common_forward"] = s_neutral_fwd["q"].to_numpy()
    comparison["status_neutral_common_forward"] = s_neutral_fwd["q_status"].to_numpy()
    comparison["q_neutral_roster_position"] = s_neutral_pos["q"].to_numpy()
    comparison["q_single_wrist_common_forward"] = s_wrist_fwd["q"].to_numpy()
    comparison["q_frame_context_common_forward"] = s_frame_fwd["q"].to_numpy()
    comparison["status_frame_context"] = s_frame_fwd["q_status"].to_numpy()
    comparison["q_behind_net_qa"] = s_behind_net_qa["q"].to_numpy()
    comparison.to_parquet(args.output_dir / "attacker_release_scores.parquet", index=False)

    status_counts = s_neutral_fwd["q_status"].value_counts().to_dict()
    status_counts_qa = s_behind_net_qa["q_status"].value_counts().to_dict()

    grid_5ft_ok = grid_5ft.loc[grid_5ft["q_status"].eq("ok"), "q"]
    grid_2ft_ok = grid_2ft.loc[grid_2ft["q_status"].eq("ok"), "q"]

    summary = {
        "model_id": scorer.version,
        "ready_goal_count": int(len(ready_goals)),
        "release_attacker_rows": int(len(release_attackers)),
        "shot_type_weights": {
            "default_pinned_source_population": DEFAULT_SHOT_TYPE_WEIGHTS,
            "pilot_source_population": source_weights,
            "pilot_unblocked": unblocked_weights,
            "max_diff_from_pinned": float(
                max(abs(source_weights[k] - DEFAULT_SHOT_TYPE_WEIGHTS[k]) for k in source_weights)
            ),
        },
        "benchmarks": {
            "points_10k_seconds": round(bench_10k_seconds, 6),
            "points_10k_eligible_count": int(bench_res["q_status"].eq("ok").sum()),
            "grid_5ft_oz_seconds": round(grid_5ft_seconds, 6),
            "grid_2ft_oz_seconds": round(grid_2ft_seconds, 6),
        },
        "grids": {
            "grid_5ft_oz": {
                "total_cells": int(len(grid_5ft)),
                "eligible_cells": int(grid_5ft["q_status"].eq("ok").sum()),
                "outside_rink_cells": int(grid_5ft["q_status"].eq("outside_rink").sum()),
                "q_min": float(grid_5ft_ok.min()),
                "q_median": float(grid_5ft_ok.median()),
                "q_mean": float(grid_5ft_ok.mean()),
                "q_max": float(grid_5ft_ok.max()),
            },
            "grid_2ft_oz": {
                "total_cells": int(len(grid_2ft)),
                "eligible_cells": int(grid_2ft["q_status"].eq("ok").sum()),
                "outside_rink_cells": int(grid_2ft["q_status"].eq("outside_rink").sum()),
                "q_min": float(grid_2ft_ok.min()),
                "q_median": float(grid_2ft_ok.median()),
                "q_mean": float(grid_2ft_ok.mean()),
                "q_max": float(grid_2ft_ok.max()),
            },
            "grid_5ft_full_status_counts": {
                str(k): int(v) for k, v in grid_5ft_full["q_status"].value_counts().items()
            },
        },
        "release_attacker_status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "release_attacker_qa_allow_behind_net_status_counts": {
            str(k): int(v) for k, v in status_counts_qa.items()
        },
        "policy_sensitivity": {
            "neutral_common_forward_vs_roster_position": _pairwise_metrics(
                comparison, "q_neutral_common_forward", "q_neutral_roster_position"
            ),
            "neutral_common_forward_vs_single_wrist": _pairwise_metrics(
                comparison, "q_neutral_common_forward", "q_single_wrist_common_forward"
            ),
            "neutral_common_forward_vs_frame_context": _pairwise_metrics(
                comparison, "q_neutral_common_forward", "q_frame_context_common_forward"
            ),
            "single_wrist_vs_frame_context": _pairwise_metrics(
                comparison, "q_single_wrist_common_forward", "q_frame_context_common_forward"
            ),
        },
    }

    summary_path = args.output_dir / "sensitivity_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
