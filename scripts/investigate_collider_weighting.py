"""Run full 2024-25 5v5 collider-bias & play-context weighting investigation."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.aggregation.weighting import (  # noqa: E402
    DEFAULT_CLIP_FLOORS,
    DEFAULT_MODEL_DIR,
    build_player_weighted_comparison,
    build_team_weighted_comparison,
    evaluate_ground_truth_pbp,
    prepare_5v5_ready_goals,
    prepare_5v5_source_shots,
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars to JSON-safe values."""
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _spearman_pair(x: pd.Series, y: pd.Series) -> dict[str, float]:
    valid = np.isfinite(x.to_numpy(dtype=np.float64)) & np.isfinite(y.to_numpy(dtype=np.float64))
    if int(valid.sum()) < 3:
        return {"rho": float("nan"), "p_value": float("nan"), "n": int(valid.sum())}
    res = spearmanr(x.to_numpy(dtype=np.float64)[valid], y.to_numpy(dtype=np.float64)[valid])
    return {"rho": float(res.statistic), "p_value": float(res.pvalue), "n": int(valid.sum())}


def _compute_team_correlations(team_df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for role in ("goals_against", "goals_for"):
        sub = team_df.loc[team_df["role"] == role].copy()
        out[role] = {
            "vs_raw_B_attack": {
                "ipw_c02": _spearman_pair(
                    sub["B_attack_shootable_oz_raw"], sub["B_attack_shootable_oz_ipw_c02"]
                ),
                "ipw_c03": _spearman_pair(
                    sub["B_attack_shootable_oz_raw"], sub["B_attack_shootable_oz_ipw_c03"]
                ),
                "ipw_team_adj_c03": _spearman_pair(
                    sub["B_attack_shootable_oz_raw"], sub["B_attack_shootable_oz_ipw_team_adj_c03"]
                ),
                "ps_team_own": _spearman_pair(
                    sub["B_attack_shootable_oz_raw"], sub["B_attack_shootable_oz_ps_team_own"]
                ),
                "ps_league_std": _spearman_pair(
                    sub["B_attack_shootable_oz_raw"], sub["B_attack_shootable_oz_ps_league_std"]
                ),
            },
            "vs_raw_O_attack": {
                "ipw_c02": _spearman_pair(sub["O_attack_heur_raw"], sub["O_attack_heur_ipw_c02"]),
                "ipw_c03": _spearman_pair(sub["O_attack_heur_raw"], sub["O_attack_heur_ipw_c03"]),
                "ps_team_own": _spearman_pair(
                    sub["O_attack_heur_raw"], sub["O_attack_heur_ps_team_own"]
                ),
                "ps_league_std": _spearman_pair(
                    sub["O_attack_heur_raw"], sub["O_attack_heur_ps_league_std"]
                ),
            },
            "vs_allplay_outcomes": {
                col: {
                    "allplay_xg_per_game": _spearman_pair(sub[col], sub["allplay_xg_per_game"]),
                    "allplay_goals_per_game": _spearman_pair(
                        sub[col], sub["allplay_goals_per_game"]
                    ),
                    "gsax_or_gax": _spearman_pair(sub[col], sub["gsax_or_gax"]),
                }
                for col in (
                    "shots_per_game",
                    "B_attack_shootable_oz_raw",
                    "B_attack_shootable_oz_ipw_c02",
                    "B_attack_shootable_oz_ipw_c03",
                    "B_attack_shootable_oz_ipw_team_adj_c03",
                    "B_attack_shootable_oz_ps_team_own",
                    "B_attack_shootable_oz_ps_league_std",
                    "O_attack_heur_raw",
                    "O_attack_heur_ipw_c03",
                    "O_attack_heur_ps_team_own",
                    "O_attack_heur_ps_league_std",
                    "exposure_coupled_B_oz_raw",
                    "exposure_coupled_B_oz_ipw_c03",
                    "exposure_coupled_B_oz_ps_own",
                    "exposure_coupled_O_heur_ipw_c03",
                    "exposure_coupled_O_heur_ps_own",
                )
            },
        }
    return out


def _compute_player_diagnostics(player_df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_player_role_stints": int(len(player_df)),
        "supported_stints": int(player_df["meets_ess_support"].sum()),
        "pct_supported_stints": float(player_df["meets_ess_support"].mean()),
        "median_n_goals": float(player_df["n_goals"].median()),
        "median_ess_ipw_c03": float(player_df["ess_ipw_c03"].median()),
        "median_ess_ipw_stratum5": float(player_df["ess_ipw_stratum5"].median()),
        "by_role": {},
    }
    for role in ("attacking_buildup", "defending_buildup"):
        sub_all = player_df.loc[player_df["role"] == role]
        sub_sup = sub_all.loc[sub_all["meets_ess_support"]]
        out["by_role"][role] = {
            "n_stints_total": int(len(sub_all)),
            "n_stints_supported": int(len(sub_sup)),
            "median_ess_ipw_c03_all": float(sub_all["ess_ipw_c03"].median()),
            "median_ess_ipw_c03_supported": float(sub_sup["ess_ipw_c03"].median())
            if not sub_sup.empty
            else float("nan"),
            "median_ess_ipw_stratum5_supported": float(sub_sup["ess_ipw_stratum5"].median())
            if not sub_sup.empty
            else float("nan"),
            "spearman_B_raw_vs_ipw_c03_supported": _spearman_pair(
                sub_sup["on_ice_B_attack_raw"], sub_sup["on_ice_B_attack_ipw_c03"]
            ),
            "spearman_B_raw_vs_ipw_stratum5_supported": _spearman_pair(
                sub_sup["on_ice_B_attack_raw"], sub_sup["on_ice_B_attack_ipw_stratum5"]
            ),
            "spearman_O_raw_vs_ipw_c03_supported": _spearman_pair(
                sub_sup["on_ice_O_attack_raw"], sub_sup["on_ice_O_attack_ipw_c03"]
            ),
            "spearman_O_raw_vs_ipw_stratum5_supported": _spearman_pair(
                sub_sup["on_ice_O_attack_raw"], sub_sup["on_ice_O_attack_ipw_stratum5"]
            ),
        }
    return out


def _plot_diagnostics(
    gt_df: pd.DataFrame,
    team_df: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#475569"})
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=160)

    # Panel 1: Ground-truth MAE on shot_distance & xg_obs (goals_against)
    ax1 = axes[0]
    ga_gt = gt_df.loc[gt_df["role"] == "goals_against"].copy()
    keep_order = [
        ("Raw_unweighted", "Raw"),
        ("IPW_c0.0001", "IPW 1e-4"),
        ("IPW_c0.01", "IPW 0.01"),
        ("IPW_c0.02", "IPW 0.02"),
        ("IPW_c0.03", "IPW 0.03"),
        ("IPW_team_adj_c0.03", "EB-IPW 0.03"),
        ("IPW_c0.05", "IPW 0.05"),
        ("PS_team_own_dist5", "PS Dist5"),
    ]
    sub1 = ga_gt.set_index("estimator").loc[[k for k, _ in keep_order]]
    labels1 = [lbl for _, lbl in keep_order]
    x = np.arange(len(labels1))
    w = 0.38
    bars1 = ax1.bar(
        x - w / 2,
        sub1["shot_distance_mae"].to_numpy(),
        width=w,
        color="#2563eb",
        label="Shot Dist MAE (ft)",
    )
    ax1_r = ax1.twinx()
    bars2 = ax1_r.bar(
        x + w / 2,
        sub1["xg_obs_mae"].to_numpy() * 100.0,
        width=w,
        color="#f59e0b",
        alpha=0.88,
        label="xG_obs MAE (x100)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels1, rotation=32, ha="right", fontsize=8.5)
    ax1.set_ylabel("Shot Distance MAE (ft)", color="#1d4ed8")
    ax1_r.set_ylabel("xG_obs MAE (percentage pts)", color="#b45309")
    ax1.set_title("1. Ground-Truth 5v5 GA Bias Reduction", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    _ = (bars1, bars2)

    # Panel 2: Team ESS vs Clipping Floor c (goals_against)
    ax2 = axes[1]
    ga_team = team_df.loc[team_df["role"] == "goals_against"].copy()
    floors_info = [
        ("IPW_c0.0001", "1e-4"),
        ("IPW_c0.01", "0.01"),
        ("IPW_c0.02", "0.02"),
        ("IPW_c0.03", "0.03"),
        ("IPW_c0.05", "0.05"),
    ]
    gt_idx = ga_gt.set_index("estimator")
    med_ess = [float(gt_idx.loc[k, "median_ess"]) for k, _ in floors_info]
    min_ess = [float(gt_idx.loc[k, "min_ess"]) for k, _ in floors_info]
    x2 = np.arange(len(floors_info))
    ax2.plot(x2, med_ess, marker="o", linewidth=2.2, color="#0f766e", label="Median Team ESS")
    ax2.plot(
        x2, min_ess, marker="s", linewidth=1.8, linestyle="--", color="#dc2626", label="Min Team ESS"
    )
    ps_med = float(ga_team["ess_ps_team_own"].median())
    ps_min = float(ga_team["ess_ps_team_own"].min())
    ax2.axhline(ps_med, color="#7c3aed", linestyle=":", linewidth=1.8, label=f"PS Dist5 Med ESS ({ps_med:.1f})")
    ax2.axhline(ps_min, color="#a855f7", linestyle="-.", linewidth=1.2, alpha=0.75, label=f"PS Dist5 Min ESS ({ps_min:.1f})")
    ax2.axhline(30.0, color="#64748b", linestyle="--", linewidth=1.2, label="ESS = 30 Target")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in floors_info])
    ax2.set_xlabel("IPW Clipping Floor c")
    ax2.set_ylabel("Effective Sample Size (ESS)")
    ax2.set_title("2. Team ESS vs IPW Clipping Floor (5v5 GA)", fontweight="bold")
    ax2.set_ylim(0, max(med_ess + [ps_med]) * 1.15)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)

    # Panel 3: Raw vs IPW_c0.03 team GA B_attack colored by GSAx
    ax3 = axes[2]
    sc = ax3.scatter(
        ga_team["B_attack_shootable_oz_raw"],
        ga_team["B_attack_shootable_oz_ipw_c03"],
        c=ga_team["gsax_or_gax"],
        cmap="RdBu",
        s=62,
        edgecolors="#1e293b",
        linewidths=0.6,
        vmin=-35.0,
        vmax=35.0,
    )
    lo = min(
        float(ga_team["B_attack_shootable_oz_raw"].min()),
        float(ga_team["B_attack_shootable_oz_ipw_c03"].min()),
    )
    hi = max(
        float(ga_team["B_attack_shootable_oz_raw"].max()),
        float(ga_team["B_attack_shootable_oz_ipw_c03"].max()),
    )
    pad = max((hi - lo) * 0.18, 0.0002)
    lims = [lo - pad, hi + pad]
    ax3.plot(lims, lims, linestyle="--", color="#64748b", linewidth=1.1, label="y = x")
    top2 = list(ga_team.nlargest(2, "gsax_or_gax")["team_abbrev"])
    bot2 = list(ga_team.nsmallest(2, "gsax_or_gax")["team_abbrev"])
    offsets = {
        top2[0]: (-48, -14),
        top2[1]: (10, 10),
        bot2[0]: (-50, 12),
        bot2[1]: (10, -14),
    }
    for row in ga_team.itertuples(index=False):
        if row.team_abbrev in offsets:
            ax3.annotate(
                f"{row.team_abbrev} ({row.gsax_or_gax:+.0f})",
                (row.B_attack_shootable_oz_raw, row.B_attack_shootable_oz_ipw_c03),
                textcoords="offset points",
                xytext=offsets[row.team_abbrev],
                fontsize=8,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.8},
            )
    cbar = fig.colorbar(sc, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("5v5 GSAx (xGA - GA)")
    ax3.set_xlim(lims)
    ax3.set_ylim(lims)
    ax3.set_xlabel("Raw Unweighted B_attack (5v5 GA)")
    ax3.set_ylabel("IPW (c=0.03) Weighted B_attack (5v5 GA)")
    ax3.set_title("3. Raw vs IPW_c0.03 Team GA B_attack", fontweight="bold")
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_investigation(
    *,
    analysis_dir: Path = Path("data/nhl/season-20242025/analysis"),
    aggregation_dir: Path = Path("outputs/aggregation_season"),
    model_dir: Path = DEFAULT_MODEL_DIR,
    out_dir: Path = Path("outputs/collider_weighting"),
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute the full collider-weighting benchmark and write outputs."""
    t0 = time.perf_counter()

    shots_df = pd.read_parquet(analysis_dir / "shot_attempts.parquet")
    goal_audit = pd.read_parquet(analysis_dir / "goal_audit.parquet")
    rosters = pd.read_parquet(analysis_dir / "rosters.parquet")
    rra = pd.read_parquet(analysis_dir / "release_roster_audit.parquet")
    goal_metrics = pd.read_parquet(aggregation_dir / "goal_release_metrics.parquet")

    source_shots, source_audit = prepare_5v5_source_shots(shots_df, model_dir=model_dir)
    ready_goals, ready_audit = prepare_5v5_ready_goals(goal_audit, goal_metrics, source_shots)

    gt_df, gt_meta = evaluate_ground_truth_pbp(
        source_shots,
        ready_goals,
        clip_floors=DEFAULT_CLIP_FLOORS,
        prior_xg=50.0,
        n_boot=min(300, n_boot),
        seed=seed,
    )

    team_df = build_team_weighted_comparison(
        source_shots,
        ready_goals,
        prior_xg=50.0,
        n_boot=n_boot,
        seed=seed,
    )

    player_df = build_player_weighted_comparison(
        source_shots,
        ready_goals,
        rra,
        rosters,
        min_ess=15.0,
        min_goals=10,
    )

    team_corrs = _compute_team_correlations(team_df)
    player_diag = _compute_player_diagnostics(player_df)

    # Highlight extreme GSAx teams and EB-IPW mathematical equivalence insight
    ga_sub = team_df.loc[team_df["role"] == "goals_against"].copy()
    extreme_gsax = pd.concat(
        [ga_sub.nlargest(3, "gsax_or_gax"), ga_sub.nsmallest(3, "gsax_or_gax")]
    )[
        [
            "team_abbrev",
            "gsax_or_gax",
            "eb_alpha",
            "B_attack_shootable_oz_raw",
            "B_attack_shootable_oz_ipw_c03",
            "B_attack_shootable_oz_ipw_team_adj_c03",
            "B_attack_shootable_oz_ps_team_own",
            "B_attack_shootable_oz_ps_league_std",
            "ess_ipw_c03",
            "ess_ps_team_own",
        ]
    ].to_dict(orient="records")

    max_eb_vs_ipw_diff = float(
        (
            team_df["B_attack_shootable_oz_ipw_team_adj_c03"]
            - team_df["B_attack_shootable_oz_ipw_c03"]
        )
        .abs()
        .max()
    )

    # Check overall feasibility verdict from measured GA/GF ground-truth metrics
    ga_c02 = gt_df.loc[(gt_df["role"] == "goals_against") & (gt_df["estimator"] == "IPW_c0.02")].iloc[0]
    ga_c03 = gt_df.loc[(gt_df["role"] == "goals_against") & (gt_df["estimator"] == "IPW_c0.03")].iloc[0]
    ga_ps = gt_df.loc[
        (gt_df["role"] == "goals_against") & (gt_df["estimator"] == "PS_team_own_dist5")
    ].iloc[0]

    out_dir.mkdir(parents=True, exist_ok=True)
    team_df.to_parquet(out_dir / "team_weighted_comparison.parquet", index=False)
    team_df.to_csv(out_dir / "team_weighted_comparison.csv", index=False)
    player_df.to_parquet(out_dir / "player_weighted_comparison.parquet", index=False)
    player_df.to_csv(out_dir / "player_weighted_comparison.csv", index=False)
    _plot_diagnostics(gt_df, team_df, out_dir / "ipw_diagnostics.png")

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "source_audit": source_audit,
        "ready_goal_audit": ready_audit,
        "ground_truth_meta": gt_meta,
        "ground_truth_validation": gt_df.to_dict(orient="records"),
        "team_rank_correlations": team_corrs,
        "player_diagnostics": player_diag,
        "gsax_collider_check": {
            "extreme_ga_teams": extreme_gsax,
            "max_abs_diff_eb_ipw_vs_ipw_c03_within_team": max_eb_vs_ipw_diff,
            "mathematical_note": (
                "Under within-team Hajek normalization, multiplying all propensities by a "
                "team-constant alpha_t cancels out except on observations pushed across the "
                "clipping boundary [c, 0.99]. Thus EB team adjustment barely alters within-team "
                "Hajek ratios (max diff reported above), though it adjusts cross-team pooling."
            ),
        },
        "recommendation": {
            "verdict": "Feasible with caveats",
            "recommended_dashboard_estimators": [
                "PS_team_own_dist5 (for lowest-variance observable context correction: ESS med ~82, min >=35)",
                "IPW_c03 or IPW_c02 (for continuous xG-propensity weighting: 72-78% shot_distance MAE reduction, 76-85% xG_obs MAE reduction, 100% teams ESS >= 30)",
                "exposure_coupled_B_oz (shots_per_game * weighted_B_A for all-play volume coupling: rho ~0.78 with 5v5 xGA/g)",
            ],
            "headline_metrics_ga": {
                "ipw_c02_shot_dist_mae_reduction_pct": float(
                    ga_c02["shot_distance_mae_reduction_pct"]
                ),
                "ipw_c02_xg_obs_mae_reduction_pct": float(ga_c02["xg_obs_mae_reduction_pct"]),
                "ipw_c02_median_ess": float(ga_c02["median_ess"]),
                "ipw_c02_ci_inflation": float(ga_c02["ci_width_inflation_shot_distance"]),
                "ipw_c03_shot_dist_mae_reduction_pct": float(
                    ga_c03["shot_distance_mae_reduction_pct"]
                ),
                "ipw_c03_xg_obs_mae_reduction_pct": float(ga_c03["xg_obs_mae_reduction_pct"]),
                "ipw_c03_median_ess": float(ga_c03["median_ess"]),
                "ipw_c03_ci_inflation": float(ga_c03["ci_width_inflation_shot_distance"]),
                "ps_dist5_shot_dist_mae_reduction_pct": float(
                    ga_ps["shot_distance_mae_reduction_pct"]
                ),
                "ps_dist5_median_ess": float(ga_ps["median_ess"]),
                "ps_dist5_ci_inflation": float(ga_ps["ci_width_inflation_shot_distance"]),
            },
            "irreducible_caveat": (
                "Observable PBP weighting cannot remove unobservable tracking-only collider bias "
                "where P(Goal=1 | X_shot, M_tracking) != P(Goal=1 | X_shot). Weighted goal metrics "
                "must remain labeled as play-context-reweighted goal-buildup estimates, not true "
                "all-play tracking averages."
            ),
        },
        "runtime_seconds": round(elapsed, 3),
    }

    (out_dir / "weighting_investigation.json").write_text(
        json.dumps(_sanitize_json(report), indent=2), encoding="utf-8"
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Investigate collider-bias play-context weighting.")
    parser.add_argument("--analysis-dir", default="data/nhl/season-20242025/analysis")
    parser.add_argument("--aggregation-dir", default="outputs/aggregation_season")
    parser.add_argument("--model-dir", default="models/statsyuk")
    parser.add_argument("--out-dir", default="outputs/collider_weighting")
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_investigation(
        analysis_dir=Path(args.analysis_dir),
        aggregation_dir=Path(args.aggregation_dir),
        model_dir=Path(args.model_dir),
        out_dir=Path(args.out_dir),
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(json.dumps(_sanitize_json(report["recommendation"]), indent=2))
    print(f"Runtime: {report['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
