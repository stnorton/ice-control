"""Tests for collider-bias play-context weighting and full-season artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ice_control.aggregation.weighting import (
    assign_play_context_strata,
    compute_hajek_ipw_weights,
    compute_post_stratification_weights,
    compute_team_adjusted_ipw_weights,
    effective_sample_size,
    estimate_team_eb_multipliers,
    hajek_mean,
    max_weight_share,
    ps_cluster_bootstrap_ci,
    weighted_cluster_bootstrap_ci,
)


def test_synthetic_hajek_ipw_and_post_stratify_recover_allplay_mean() -> None:
    """When M _|_ Goal | X holds, IPW and post-stratification recover E[M | Shot]."""
    rng = np.random.default_rng(42)
    n_shots = 20_000

    # Observable shot context X in 3 strata (close, mid, perimeter)
    shot_distance = rng.uniform(5.0, 60.0, size=n_shots)
    rush_or_rebound = rng.random(n_shots) < 0.15

    # True propensity depends ONLY on X (and stays >= 0.02 so clipping is inactive)
    p_x = np.clip(0.28 * np.exp(-0.045 * (shot_distance - 5.0)) + 0.04 * rush_or_rebound, 0.02, 0.85)

    # Tracking metric M depends strongly on X (higher closer to net & on rush/rebound),
    # plus independent zero-mean noise -> M _|_ Goal | X holds strictly.
    m_all = (
        0.55 - 0.008 * shot_distance + 0.12 * rush_or_rebound + rng.normal(0.0, 0.04, size=n_shots)
    )
    true_all_shot_mean = float(np.mean(m_all))

    goals = rng.random(n_shots) < p_x
    df_all = pd.DataFrame(
        {
            "shot_distance": shot_distance,
            "rush_or_rebound": rush_or_rebound,
            "p_x": p_x,
            "M": m_all,
            "goal": goals,
        }
    )
    df_all["stratum"] = assign_play_context_strata(df_all, scheme="dist_rush_collapsed")
    pi_all = df_all["stratum"].value_counts(normalize=True).to_dict()

    df_goals = df_all.loc[df_all["goal"]].copy()
    raw_goal_mean = float(df_goals["M"].mean())

    w_ipw = compute_hajek_ipw_weights(df_goals["p_x"], clip_floor=0.01)
    ipw_mean = hajek_mean(df_goals["M"], w_ipw)

    w_ps = compute_post_stratification_weights(df_goals["stratum"], pi_all)
    ps_mean = hajek_mean(df_goals["M"], w_ps)

    raw_bias = abs(raw_goal_mean - true_all_shot_mean)
    ipw_bias = abs(ipw_mean - true_all_shot_mean)
    ps_bias = abs(ps_mean - true_all_shot_mean)

    # Raw goal mean is heavily biased upward; IPW & PS recover true all-shot mean closely
    assert raw_bias > 0.08
    assert ipw_bias < 0.015
    assert ps_bias < 0.025
    assert ipw_bias < 0.2 * raw_bias
    assert ps_bias < 0.3 * raw_bias


def test_unobservable_collider_negative_control() -> None:
    """When Goal also depends directly on M (unobserved by PBP), IPW cannot remove all bias."""
    rng = np.random.default_rng(123)
    n_shots = 20_000

    shot_distance = rng.uniform(5.0, 60.0, size=n_shots)
    p_pbp = np.clip(0.22 * np.exp(-0.04 * (shot_distance - 5.0)), 0.03, 0.80)

    # Latent tracking factor M has variance independent of X that strongly drives Goal=1
    u_tracking = rng.normal(0.0, 1.0, size=n_shots)
    m_all = 0.35 - 0.004 * shot_distance + 0.15 * u_tracking
    true_all_shot_mean = float(np.mean(m_all))

    # True goal probability depends directly on u_tracking (hence M) conditional on X
    logits = np.log(p_pbp / (1.0 - p_pbp)) + 1.4 * u_tracking
    p_true = 1.0 / (1.0 + np.exp(-logits))
    goals = rng.random(n_shots) < p_true

    df_goals = pd.DataFrame({"p_pbp": p_pbp, "M": m_all})[goals].copy()
    w_ipw_pbp = compute_hajek_ipw_weights(df_goals["p_pbp"], clip_floor=0.01)
    ipw_mean = hajek_mean(df_goals["M"], w_ipw_pbp)

    # Substantial irreducible bias remains because M _|_ Goal | X fails
    residual_bias = abs(ipw_mean - true_all_shot_mean)
    assert residual_bias > 0.08


def test_ess_clipping_and_cluster_bootstrap_invariants() -> None:
    """Verify Kish ESS bounds, clipping monotonicity, and deterministic cluster bootstrap."""
    n = 40
    uniform = np.ones(n)
    assert effective_sample_size(uniform) == float(n)
    assert max_weight_share(uniform) == 1.0 / n

    xg = np.linspace(0.005, 0.30, n)
    w_loose = compute_hajek_ipw_weights(xg, clip_floor=0.005)
    w_mid = compute_hajek_ipw_weights(xg, clip_floor=0.02)
    w_tight = compute_hajek_ipw_weights(xg, clip_floor=0.05)

    ess_loose = effective_sample_size(w_loose)
    ess_mid = effective_sample_size(w_mid)
    ess_tight = effective_sample_size(w_tight)

    assert 1.0 <= ess_loose < ess_mid < ess_tight <= float(n)
    assert 1.0 / n <= max_weight_share(w_tight) < max_weight_share(w_loose) <= 1.0

    df = pd.DataFrame(
        {
            "game_id": np.repeat(np.arange(1, 21), 2),
            "val": np.linspace(0.1, 0.5, n),
            "w": w_mid,
        }
    )
    ci_a = weighted_cluster_bootstrap_ci(df, "val", weight_col="w", n_boot=200, seed=99)
    ci_b = weighted_cluster_bootstrap_ci(df, "val", weight_col="w", n_boot=200, seed=99)
    assert ci_a == ci_b
    assert np.isfinite(ci_a["mean"])
    assert np.isfinite(ci_a["ci_low"]) and np.isfinite(ci_a["ci_high"])
    assert ci_a["ci_low"] <= ci_a["mean"] <= ci_a["ci_high"]
    assert ci_a["n_clusters"] == 20


def test_ps_cluster_bootstrap_recalibrates_weights() -> None:
    """Verify ps_cluster_bootstrap_ci eliminates between-stratum composition variance."""
    rng = np.random.default_rng(7)
    n_clusters = 30
    rows = []
    for g in range(n_clusters):
        # Cluster composition varies randomly, but within each stratum values are tightly concentrated
        n_a = int(rng.integers(1, 5))
        n_b = int(rng.integers(1, 5))
        for _ in range(n_a):
            rows.append({"game_id": g, "stratum": "A", "val": 0.10 + rng.normal(0.0, 0.005)})
        for _ in range(n_b):
            rows.append({"game_id": g, "stratum": "B", "val": 0.90 + rng.normal(0.0, 0.005)})
    df = pd.DataFrame(rows)
    target = {"A": 0.6, "B": 0.4}
    df["w_fixed"] = compute_post_stratification_weights(df["stratum"], target)

    ci_fixed = weighted_cluster_bootstrap_ci(df, "val", weight_col="w_fixed", n_boot=300, seed=11)
    ci_recal_a = ps_cluster_bootstrap_ci(df, "val", "stratum", target, n_boot=300, seed=11)
    ci_recal_b = ps_cluster_bootstrap_ci(df, "val", "stratum", target, n_boot=300, seed=11)

    assert ci_recal_a == ci_recal_b
    assert abs(ci_recal_a["mean"] - ci_fixed["mean"]) < 1e-12
    # Fixed-weight bootstrap includes between-stratum composition noise (A=0.1 vs B=0.9),
    # whereas re-calibrated PS bootstrap recovers the true ~0.42 mean with much tighter CI.
    assert ci_recal_a["ci_width"] < 0.25 * ci_fixed["ci_width"]


def test_team_eb_multipliers_and_adjusted_weights() -> None:
    """Verify Empirical-Bayes conversion shrinkage and team-adjusted IPW weights."""
    shots = pd.DataFrame(
        {
            "game_id": [1, 1, 2, 2, 3, 3],
            "shooting_team_id": [1, 1, 2, 2, 1, 2],
            "defending_team_id": [2, 2, 1, 1, 2, 1],
            "xg_obs": [0.10, 0.20, 0.15, 0.05, 0.10, 0.20],
            "is_goal": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        }
    )
    eb = estimate_team_eb_multipliers(shots, prior_xg=50.0)
    assert set(eb["role"]) == {"goals_for", "goals_against"}
    assert (eb["eb_alpha"] > 0.0).all()

    ga_map = dict(
        zip(
            eb.loc[eb["role"] == "goals_against", "team_id"],
            eb.loc[eb["role"] == "goals_against", "eb_alpha"],
        )
    )
    w_adj = compute_team_adjusted_ipw_weights(
        shots["xg_obs"], shots["defending_team_id"], ga_map, clip_floor=0.02
    )
    assert np.isfinite(w_adj).all()
    assert (w_adj >= 1.0 / 0.99 - 1e-9).all()
    assert (w_adj <= 1.0 / 0.02 + 1e-9).all()


def test_full_season_collider_weighting_artifacts() -> None:
    """Verify generated 2024-25 season artifacts exist with expected rows and invariants."""
    out_dir = Path("outputs/collider_weighting")
    json_path = out_dir / "weighting_investigation.json"
    team_pq = out_dir / "team_weighted_comparison.parquet"
    player_pq = out_dir / "player_weighted_comparison.parquet"
    plot_path = out_dir / "ipw_diagnostics.png"

    assert json_path.exists()
    assert team_pq.exists()
    assert player_pq.exists()
    assert plot_path.exists() and plot_path.stat().st_size > 10_000

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["source_audit"]["n_5v5_source_finite_xg"] > 90_000
    assert payload["ready_goal_audit"]["n_ready_5v5_goals"] == 3852
    assert payload["ready_goal_audit"]["n_usable_5v5_goals_with_finite_xg"] >= 3845
    assert "recommendation" in payload

    team_df = pd.read_parquet(team_pq)
    assert len(team_df) == 64
    assert set(team_df["role"]) == {"goals_against", "goals_for"}
    assert team_df["team_id"].nunique() == 32
    assert (team_df["ess_ipw_c03"] >= 1.0).all()
    assert (team_df["ess_ipw_c03"] <= team_df["n_ready_usable_goals"] + 1e-9).all()
    assert (team_df["ess_ps_team_own"] >= 1.0).all()

    player_df = pd.read_parquet(player_pq)
    assert not player_df.empty
    assert {"on_ice_B_attack_ipw_stratum5", "on_ice_O_attack_ipw_stratum5", "ess_ipw_stratum5"}.issubset(
        player_df.columns
    )
    assert (player_df["ess_ipw_c03"] >= 1.0).all()
    assert (player_df["ess_ipw_c03"] <= player_df["n_goals"] + 1e-9).all()
    assert (player_df["ess_ipw_stratum5"] >= 1.0).all()
    assert (player_df["ess_ipw_stratum5"] <= player_df["n_goals"] + 1e-9).all()
