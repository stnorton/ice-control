"""Collider-bias & play-context weighting investigation for 5v5 NHL goal metrics.

Evaluates whether observable play-context reweighting (Hajek IPW, empirical-Bayes
team/goalie-adjusted IPW, post-stratified standardization, and exposure-coupled
volume proxies) can produce comparable team and player tracking metrics despite
goal-only selection (collider bias).

Key invariants:
- Self-contained: scores observed shots directly via ``StatsyukScorer`` without
  depending on any sibling aggregation modules beyond ``tables.classify_goal_stratum``.
- Honest observability boundary: observable PBP weighting can only adjust for
  selection mediated by observed shot features ``X_shot``; unobservable tracking-only
  collider bias where ``P(Goal=1 | X_shot, M_tracking) != P(Goal=1 | X_shot)``
  remains non-identifiable without non-goal tracking frames.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ice_control.aggregation.tables import classify_goal_stratum
from ice_control.xg.model import StatsyukScorer

DEFAULT_MODEL_DIR = Path("models/statsyuk")
SOURCE_EVENT_TYPES: tuple[str, ...] = ("shot-on-goal", "blocked-shot", "goal")
DEFAULT_CLIP_FLOORS: tuple[float, ...] = (1e-4, 0.01, 0.02, 0.03, 0.05)
GROUND_TRUTH_PBP_COLS: tuple[str, ...] = (
    "shot_distance",
    "in_slot",
    "rush_rate",
    "rebound_rate",
    "xg_obs",
)

DEFAULT_NHL_TEAM_ABBREVS: dict[int, str] = {
    1: "NJD",
    2: "NYI",
    3: "NYR",
    4: "PHI",
    5: "PIT",
    6: "BOS",
    7: "BUF",
    8: "MTL",
    9: "OTT",
    10: "TOR",
    12: "CAR",
    13: "FLA",
    14: "TBL",
    15: "WSH",
    16: "CHI",
    17: "DET",
    18: "NSH",
    19: "STL",
    20: "CGY",
    21: "COL",
    22: "EDM",
    23: "VAN",
    24: "ANA",
    25: "DAL",
    26: "LAK",
    28: "SJS",
    29: "CBJ",
    30: "MIN",
    52: "WPG",
    54: "VGK",
    55: "SEA",
    59: "UTA",
    68: "UTA",
}


def effective_sample_size(weights: np.ndarray | pd.Series) -> float:
    """Compute Kish's effective sample size ``(sum w)^2 / sum(w^2)``."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w)]
    if w.size == 0:
        return 0.0
    if np.any(w < 0.0):
        raise ValueError("Weights must be non-negative")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return 0.0
    w_sq_sum = float(np.sum(w * w))
    return float((w_sum * w_sum) / w_sq_sum) if w_sq_sum > 0.0 else 0.0


def max_weight_share(weights: np.ndarray | pd.Series) -> float:
    """Return ``max(w) / sum(w)`` over finite non-negative weights."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w)]
    if w.size == 0:
        return 0.0
    if np.any(w < 0.0):
        raise ValueError("Weights must be non-negative")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return 0.0
    return float(np.max(w) / w_sum)


def hajek_mean(
    values: np.ndarray | pd.Series,
    weights: np.ndarray | pd.Series | None = None,
) -> float:
    """Compute weighted Hajek mean ``sum(w * y) / sum(w)`` over finite entries."""
    y = np.asarray(values, dtype=np.float64)
    if weights is None:
        w = np.ones_like(y, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    if y.shape != w.shape:
        raise ValueError(f"values shape {y.shape} does not match weights shape {w.shape}")
    if np.any(w[np.isfinite(w)] < 0.0):
        raise ValueError("Weights must be non-negative")
    valid = np.isfinite(y) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        return float("nan")
    w_v = w[valid]
    y_v = y[valid]
    return float(np.sum(w_v * y_v) / np.sum(w_v))


def weighted_cluster_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str,
    weight_col: str | None = None,
    cluster_col: str = "game_id",
    *,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute game-cluster bootstrap 95% CI for a weighted Hajek mean.

    Resamples unique ``cluster_col`` clusters with replacement while keeping
    observation weights attached to each cluster's rows.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    req = [value_col, cluster_col] + ([weight_col] if weight_col is not None else [])
    missing = sorted(set(req) - set(df.columns))
    if missing:
        raise ValueError(f"df missing required columns: {', '.join(missing)}")

    vals_raw = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64)
    if weight_col is None:
        w_raw = np.ones(len(df), dtype=np.float64)
    else:
        w_raw = pd.to_numeric(df[weight_col], errors="coerce").to_numpy(dtype=np.float64)
    clusters_raw = df[cluster_col].to_numpy()

    if np.any(w_raw[np.isfinite(w_raw)] < 0.0):
        raise ValueError("Weights must be non-negative")

    valid = np.isfinite(vals_raw) & np.isfinite(w_raw) & (w_raw > 0.0) & pd.notna(clusters_raw)
    vals = vals_raw[valid]
    w = w_raw[valid]
    clusters = clusters_raw[valid]
    n_obs = int(vals.size)
    if n_obs == 0:
        return {
            "mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_width": float("nan"),
            "ess": 0.0,
            "max_weight_share": 0.0,
            "n_obs": 0,
            "n_clusters": 0,
        }

    obs_mean = float(np.sum(w * vals) / np.sum(w))
    ess = effective_sample_size(w)
    mws = max_weight_share(w)

    _, inv = np.unique(clusters, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    if n_clusters < 2:
        return {
            "mean": obs_mean,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_width": float("nan"),
            "ess": ess,
            "max_weight_share": mws,
            "n_obs": n_obs,
            "n_clusters": n_clusters,
        }

    if float(np.ptp(vals)) == 0.0:
        v = float(vals[0])
        return {
            "mean": v,
            "ci_low": v,
            "ci_high": v,
            "ci_width": 0.0,
            "ess": ess,
            "max_weight_share": mws,
            "n_obs": n_obs,
            "n_clusters": n_clusters,
        }

    cluster_wy = np.bincount(inv, weights=w * vals, minlength=n_clusters).astype(np.float64)
    cluster_w = np.bincount(inv, weights=w, minlength=n_clusters).astype(np.float64)

    rng = np.random.default_rng(seed)
    draw_idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_wy = cluster_wy[draw_idx].sum(axis=1)
    boot_w = cluster_w[draw_idx].sum(axis=1)
    boot_means = boot_wy / boot_w

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": obs_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_width": ci_high - ci_low,
        "ess": ess,
        "max_weight_share": mws,
        "n_obs": n_obs,
        "n_clusters": n_clusters,
    }


def ps_cluster_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str,
    stratum_col: str,
    target_proportions: dict[str, float],
    cluster_col: str = "game_id",
    *,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute game-cluster bootstrap 95% CI with within-replicate PS re-calibration.

    Unlike fixed-weight ``weighted_cluster_bootstrap_ci`` (which treats post-stratification
    weights as fixed and therefore includes between-stratum sample-composition variance,
    yielding conservative CIs), this estimator re-computes stratum cell means and
    renormalizes ``target_proportions`` over observed strata inside every resampled
    cluster replicate.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    missing = sorted({value_col, stratum_col, cluster_col} - set(df.columns))
    if missing:
        raise ValueError(f"df missing required columns: {', '.join(missing)}")

    vals_raw = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64)
    strata_raw = df[stratum_col].astype(str).to_numpy()
    clusters_raw = df[cluster_col].to_numpy()

    valid = np.isfinite(vals_raw) & pd.notna(clusters_raw) & pd.notna(df[stratum_col].to_numpy())
    vals = vals_raw[valid]
    strata = strata_raw[valid]
    clusters = clusters_raw[valid]
    n_obs = int(vals.size)
    if n_obs == 0:
        return {
            "mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_width": float("nan"),
            "ess": 0.0,
            "max_weight_share": 0.0,
            "n_obs": 0,
            "n_clusters": 0,
        }

    # Map strata to integer indices 0..K-1
    uniq_strata, s_inv = np.unique(strata, return_inverse=True)
    n_strata = int(len(uniq_strata))
    pi_vec = np.array([float(target_proportions.get(str(s), 0.0)) for s in uniq_strata], dtype=np.float64)
    if float(pi_vec.sum()) <= 0.0:
        pi_vec = np.ones(n_strata, dtype=np.float64) / float(n_strata)
    else:
        pi_vec = pi_vec / float(pi_vec.sum())

    # Point estimate & fixed-equivalent ESS / max weight share on observed sample
    obs_counts = np.bincount(s_inv, minlength=n_strata).astype(np.float64)
    obs_sums = np.bincount(s_inv, weights=vals, minlength=n_strata).astype(np.float64)
    obs_means_c = obs_sums / np.maximum(obs_counts, 1.0)
    obs_mean = float(np.sum(pi_vec * obs_means_c))

    p_sample_c = obs_counts / float(n_obs)
    w_obs = pi_vec[s_inv] / p_sample_c[s_inv]
    ess = effective_sample_size(w_obs)
    mws = max_weight_share(w_obs)

    _, c_inv = np.unique(clusters, return_inverse=True)
    n_clusters = int(c_inv.max()) + 1
    if n_clusters < 2:
        return {
            "mean": obs_mean,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_width": float("nan"),
            "ess": ess,
            "max_weight_share": mws,
            "n_obs": n_obs,
            "n_clusters": n_clusters,
        }

    if float(np.ptp(vals)) == 0.0:
        v = float(vals[0])
        return {
            "mean": v,
            "ci_low": v,
            "ci_high": v,
            "ci_width": 0.0,
            "ess": ess,
            "max_weight_share": mws,
            "n_obs": n_obs,
            "n_clusters": n_clusters,
        }

    # Build (n_clusters, n_strata) count and sum matrices for vectorized cluster resampling
    flat_idx = c_inv * n_strata + s_inv
    n_gc = np.bincount(flat_idx, minlength=n_clusters * n_strata).reshape(n_clusters, n_strata).astype(
        np.float64
    )
    s_gc = np.bincount(flat_idx, weights=vals, minlength=n_clusters * n_strata).reshape(
        n_clusters, n_strata
    ).astype(np.float64)

    rng = np.random.default_rng(seed)
    draw_idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_n = n_gc[draw_idx].sum(axis=1)
    boot_s = s_gc[draw_idx].sum(axis=1)

    present = boot_n > 0.0
    eff_pi = np.where(present, pi_vec[None, :], 0.0)
    pi_row_sum = eff_pi.sum(axis=1, keepdims=True)
    eff_pi = np.where(pi_row_sum > 0.0, eff_pi / np.maximum(pi_row_sum, 1e-12), 0.0)
    boot_mu_c = np.where(present, boot_s / np.maximum(boot_n, 1.0), 0.0)
    boot_means = np.sum(eff_pi * boot_mu_c, axis=1)

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": obs_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_width": ci_high - ci_low,
        "ess": ess,
        "max_weight_share": mws,
        "n_obs": n_obs,
        "n_clusters": n_clusters,
    }


def compute_hajek_ipw_weights(
    xg_obs: np.ndarray | pd.Series,
    *,
    clip_floor: float = 0.03,
    clip_ceil: float = 1.0,
) -> np.ndarray:
    """Compute trimmed inverse-propensity weights ``1 / clip(xg_obs, clip_floor, clip_ceil)``."""
    if not (0.0 < clip_floor <= clip_ceil <= 1.0):
        raise ValueError(
            f"Require 0 < clip_floor <= clip_ceil <= 1.0, got {clip_floor}, {clip_ceil}"
        )
    p = np.asarray(xg_obs, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    out[valid] = 1.0 / np.clip(p[valid], clip_floor, clip_ceil)
    return out


def estimate_team_eb_multipliers(
    shots_df: pd.DataFrame,
    *,
    prior_xg: float = 50.0,
) -> pd.DataFrame:
    """Estimate Empirical-Bayes team conversion multipliers ``alpha_t`` at 5v5.

    For each ``(team_id, role)`` in ``{"goals_for", "goals_against"}``:
        ``alpha_t = (G_t + prior_xg * r_bar) / (sum_xg_t + prior_xg)``
    where ``r_bar = sum(G) / sum(xG)`` is the league calibration factor.
    """
    if prior_xg < 0.0:
        raise ValueError(f"prior_xg must be >= 0, got {prior_xg}")
    req = ["shooting_team_id", "defending_team_id", "xg_obs", "is_goal"]
    missing = sorted(set(req) - set(shots_df.columns))
    if missing:
        raise ValueError(f"shots_df missing required columns: {', '.join(missing)}")

    valid = shots_df["xg_obs"].notna() & np.isfinite(shots_df["xg_obs"].to_numpy(dtype=np.float64))
    work = shots_df.loc[valid].copy()
    if work.empty:
        return pd.DataFrame()

    total_goals = float(work["is_goal"].sum())
    total_xg = float(work["xg_obs"].sum())
    league_r = total_goals / total_xg if total_xg > 0.0 else 1.0

    rows: list[dict[str, Any]] = []
    for role, team_col in (("goals_for", "shooting_team_id"), ("goals_against", "defending_team_id")):
        grouped = work.groupby(team_col, sort=True).agg(
            n_shots=("xg_obs", "size"),
            n_goals=("is_goal", "sum"),
            sum_xg=("xg_obs", "sum"),
            n_games=("game_id", "nunique") if "game_id" in work.columns else ("xg_obs", "size"),
        )
        for team_id, rec in grouped.iterrows():
            g_t = float(rec["n_goals"])
            xg_t = float(rec["sum_xg"])
            alpha_t = (g_t + prior_xg * league_r) / (xg_t + prior_xg) if (xg_t + prior_xg) > 0 else league_r
            raw_r = g_t / xg_t if xg_t > 0.0 else float("nan")
            gsax_or_gax = (xg_t - g_t) if role == "goals_against" else (g_t - xg_t)
            rows.append(
                {
                    "team_id": int(team_id),
                    "role": role,
                    "n_shots": int(rec["n_shots"]),
                    "n_goals": int(round(g_t)),
                    "sum_xg": xg_t,
                    "n_games": int(rec["n_games"]),
                    "league_calib_rate": league_r,
                    "raw_conv_ratio": raw_r,
                    "eb_alpha": float(alpha_t),
                    "gsax_or_gax": float(gsax_or_gax),
                }
            )
    return pd.DataFrame(rows).sort_values(["role", "team_id"]).reset_index(drop=True)


def compute_team_adjusted_ipw_weights(
    xg_obs: np.ndarray | pd.Series,
    team_ids: np.ndarray | pd.Series,
    alpha_map: dict[int, float],
    *,
    clip_floor: float = 0.03,
    clip_ceil: float = 0.99,
) -> np.ndarray:
    """Compute team/goalie-adjusted IPW weights ``1 / clip(alpha_t * xg_obs, c, 0.99)``."""
    if not (0.0 < clip_floor <= clip_ceil <= 1.0):
        raise ValueError(
            f"Require 0 < clip_floor <= clip_ceil <= 1.0, got {clip_floor}, {clip_ceil}"
        )
    xg = np.asarray(xg_obs, dtype=np.float64)
    tids = np.asarray(team_ids, dtype=np.int64)
    if xg.shape != tids.shape:
        raise ValueError("xg_obs and team_ids must have identical shape")

    alphas = np.array([alpha_map.get(int(t), 1.0) for t in tids], dtype=np.float64)
    out = np.full(xg.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(xg) & np.isfinite(alphas) & (alphas > 0.0)
    p_adj = np.clip(alphas[valid] * xg[valid], clip_floor, clip_ceil)
    out[valid] = 1.0 / p_adj
    return out


def assign_play_context_strata(
    df: pd.DataFrame,
    *,
    scheme: str = "dist_rush_collapsed",
    xg_edges: Sequence[float] | None = None,
) -> pd.Series:
    """Partition shots/goals into dense observable play-context strata.

    Supported schemes:
    - ``"dist_rush_collapsed"`` (5 dense strata, 0 empty team cells at 5v5):
      ``close_settled`` (<=15 ft), ``close_rush_reb``, ``mid_settled`` (15-35 ft),
      ``mid_rush_reb``, and ``perim_all`` (>35 ft).
    - ``"xg_rush_collapsed"`` (5 dense strata, 0 empty team cells at 5v5):
      ``Q12_all`` (bottom 40% xG), ``Q3_all``, ``Q4_all``, ``Q5_settled``, ``Q5_rush_reb``.
    """
    if scheme == "dist_rush_collapsed":
        missing = sorted({"shot_distance", "rush_or_rebound"} - set(df.columns))
        if missing:
            raise ValueError(f"df missing columns for dist_rush_collapsed: {missing}")
        d = pd.to_numeric(df["shot_distance"], errors="coerce").to_numpy(dtype=np.float64)
        rr = df["rush_or_rebound"].fillna(False).to_numpy(dtype=bool)
        zone = np.where(d <= 15.0, "close", np.where(d <= 35.0, "mid", "perim"))
        labels = np.where(
            zone == "perim",
            "perim_all",
            np.where(rr, np.char.add(zone, "_rush_reb"), np.char.add(zone, "_settled")),
        )
        return pd.Series(labels, index=df.index, dtype="object", name="context_stratum")

    if scheme == "xg_rush_collapsed":
        missing = sorted({"xg_obs", "rush_or_rebound"} - set(df.columns))
        if missing:
            raise ValueError(f"df missing columns for xg_rush_collapsed: {missing}")
        xg = pd.to_numeric(df["xg_obs"], errors="coerce").to_numpy(dtype=np.float64)
        rr = df["rush_or_rebound"].fillna(False).to_numpy(dtype=bool)
        if xg_edges is None:
            finite_xg = xg[np.isfinite(xg)]
            edges = np.quantile(finite_xg, [0.0, 0.4, 0.6, 0.8, 1.0])
        else:
            edges = np.asarray(xg_edges, dtype=np.float64)
        # Bins: <=q40 -> Q12, (q40, q60] -> Q3, (q60, q80] -> Q4, >q80 -> Q5
        q40, q60, q80 = float(edges[1]), float(edges[2]), float(edges[3])
        labels = np.where(
            ~np.isfinite(xg),
            "unknown",
            np.where(
                xg <= q40,
                "Q12_all",
                np.where(
                    xg <= q60,
                    "Q3_all",
                    np.where(
                        xg <= q80,
                        "Q4_all",
                        np.where(rr, "Q5_rush_reb", "Q5_settled"),
                    ),
                ),
            ),
        )
        return pd.Series(labels, index=df.index, dtype="object", name="context_stratum")

    raise ValueError(f"Unknown play-context strata scheme: {scheme!r}")


def compute_post_stratification_weights(
    sample_strata: pd.Series | np.ndarray,
    target_proportions: dict[str, float] | pd.DataFrame,
    *,
    group_ids: pd.Series | np.ndarray | None = None,
) -> np.ndarray:
    """Compute post-stratification weights matching target stratum shares.

    When ``group_ids`` is provided, ``target_proportions`` may be either a global
    ``dict[str, float]`` (standardizing every group to the same league context mix)
    or a DataFrame indexed by ``group_id`` with columns for each stratum (e.g.,
    each team's own all-play shot-context distribution).

    Within each group, if any stratum has ``n_{g,c} == 0``, target weights are
    renormalized over the observed strata ``{c : n_{g,c} > 0}``.
    """
    strata_arr = np.asarray(sample_strata, dtype=object)
    n = len(strata_arr)
    if n == 0:
        return np.array([], dtype=np.float64)

    if group_ids is None:
        g_arr = np.zeros(n, dtype=np.int64)
    else:
        g_arr = np.asarray(group_ids)
        if len(g_arr) != n:
            raise ValueError("sample_strata and group_ids must have identical length")

    weights = np.full(n, np.nan, dtype=np.float64)
    is_global_dict = isinstance(target_proportions, dict)

    tmp = pd.DataFrame({"_g": g_arr, "_c": strata_arr})
    for gid, idx in tmp.groupby("_g", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        sub_c = strata_arr[pos]
        counts = pd.Series(sub_c).value_counts().to_dict()
        n_group = len(pos)

        if is_global_dict:
            raw_pi = {str(k): float(v) for k, v in target_proportions.items()}
        else:
            if gid not in target_proportions.index:
                raise KeyError(f"Group {gid!r} missing from target_proportions DataFrame")
            raw_pi = {str(c): float(v) for c, v in target_proportions.loc[gid].items()}

        obs_mass = sum(raw_pi.get(str(c), 0.0) for c in counts)
        if obs_mass <= 0.0:
            weights[pos] = 1.0
            continue

        for i_pos, c_val in zip(pos, sub_c):
            c_key = str(c_val)
            pi_c = raw_pi.get(c_key, 0.0) / obs_mass
            p_sample_c = counts[c_val] / n_group
            weights[i_pos] = pi_c / p_sample_c if p_sample_c > 0.0 else 0.0

    return weights


def prepare_5v5_source_shots(
    shots_df: pd.DataFrame,
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter ``shot_attempts`` to ``5v5_goalies`` source shots and score ``xg_obs``.

    Restricts to ``stratum == "5v5_goalies"`` and ``event_type in SOURCE_EVENT_TYPES``
    before running ``StatsyukScorer`` and extracting observable PBP features
    (``shot_distance``, ``shot_angle``, ``in_slot``, ``rush_rate``, ``rebound_rate``).
    """
    work = shots_df.copy()
    work["stratum"] = classify_goal_stratum(work)
    source_mask = (work["stratum"] == "5v5_goalies") & work["event_type"].isin(SOURCE_EVENT_TYPES)
    s5 = work.loc[source_mask].reset_index(drop=True).copy()
    n_source_raw = int(len(s5))

    scorer = StatsyukScorer(model_dir)
    scored = scorer.score(s5)

    s5["xg_obs"] = pd.to_numeric(scored["xg"], errors="coerce")
    s5["xg_status"] = scored["xg_status"].astype(str)

    x_raw = pd.to_numeric(s5["xCoord"], errors="coerce").to_numpy(dtype=np.float64)
    y_raw = pd.to_numeric(s5["yCoord"], errors="coerce").to_numpy(dtype=np.float64)
    mirror_mask = x_raw < 0.0
    x_mir = np.where(mirror_mask, -x_raw, x_raw)
    y_mir = np.where(mirror_mask, -y_raw, y_raw)
    shot_dist = np.sqrt((89.0 - np.abs(x_mir)) ** 2 + y_mir ** 2)
    shot_angle = np.degrees(np.arctan2(y_mir, 89.0 - x_mir))
    s5["shot_distance"] = shot_dist
    s5["shot_angle"] = shot_angle
    s5["in_slot"] = ((shot_dist < 25.0) & (np.abs(shot_angle) < 30.0)).astype(np.float64)

    s5["is_goal"] = s5["event_type"].eq("goal").astype(np.float64)
    s5["rush_rate"] = s5["rush_proxy"].fillna(False).astype(np.float64)
    s5["rebound_rate"] = s5["rebound_proxy"].fillna(False).astype(np.float64)
    s5["rush_or_rebound"] = (s5["rush_rate"] > 0.0) | (s5["rebound_rate"] > 0.0)
    s5["defending_team_id"] = np.where(
        s5["shooting_team_id"] == s5["home_team_id"],
        s5["away_team_id"],
        s5["home_team_id"],
    ).astype(np.int64)
    s5["shooting_team_id"] = s5["shooting_team_id"].astype(np.int64)
    if "home_score_pre" in s5.columns and "away_score_pre" in s5.columns:
        s5["score_diff"] = (
            pd.to_numeric(s5["home_score_pre"], errors="coerce").fillna(0.0)
            - pd.to_numeric(s5["away_score_pre"], errors="coerce").fillna(0.0)
        )
        s5["close_game"] = s5["score_diff"].abs() <= 1.0

    finite_mask = np.isfinite(s5["xg_obs"].to_numpy(dtype=np.float64))
    s5_valid = s5.loc[finite_mask].reset_index(drop=True).copy()

    status_counts = {str(k): int(v) for k, v in s5["xg_status"].value_counts().items()}
    audit = {
        "n_shot_attempts_total": int(len(shots_df)),
        "n_5v5_source_raw": n_source_raw,
        "n_5v5_source_finite_xg": int(len(s5_valid)),
        "n_5v5_source_excluded_nonfinite": n_source_raw - int(len(s5_valid)),
        "n_5v5_allplay_goals_raw": int((s5["is_goal"] == 1.0).sum()),
        "n_5v5_allplay_goals_finite_xg": int((s5_valid["is_goal"] == 1.0).sum()),
        "xg_status_counts": status_counts,
        "league_mean_xg_obs": float(s5_valid["xg_obs"].mean()),
        "league_goal_rate": float(s5_valid["is_goal"].mean()),
        "league_calib_ratio": float(s5_valid["is_goal"].sum() / s5_valid["xg_obs"].sum()),
    }
    return s5_valid, audit


def prepare_5v5_ready_goals(
    goal_audit: pd.DataFrame,
    goal_release_metrics: pd.DataFrame,
    source_shots: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join ``5v5_goalies`` ready goal tracking metrics with scored ``source_shots``."""
    ga_work = goal_audit.copy()
    ga_work["stratum"] = classify_goal_stratum(ga_work)
    ga_5v5 = ga_work.loc[ga_work["stratum"] == "5v5_goalies", ["game_id", "event_id"]].copy()

    metric_cols = [
        "game_id",
        "event_id",
        "B_attack_shootable_oz",
        "avg_q_controlled_attack_shootable_oz",
        "B_attack_slot",
        "C_attack_shootable_oz",
        "O_attack_heur",
        "F_attack_total_heur",
    ]
    ready_5v5 = ga_5v5.merge(
        goal_release_metrics[metric_cols], on=["game_id", "event_id"], how="inner"
    )
    n_ready_5v5 = int(len(ready_5v5))

    shot_cols = [
        "game_id",
        "event_id",
        "shooting_team_id",
        "defending_team_id",
        "xg_obs",
        "shot_distance",
        "shot_angle",
        "in_slot",
        "rush_rate",
        "rebound_rate",
        "rush_or_rebound",
    ]
    merged = ready_5v5.merge(source_shots[shot_cols], on=["game_id", "event_id"], how="inner")
    n_usable_5v5 = int(len(merged))

    audit = {
        "n_ready_5v5_goals": n_ready_5v5,
        "n_usable_5v5_goals_with_finite_xg": n_usable_5v5,
        "n_excluded_missing_xg": n_ready_5v5 - n_usable_5v5,
    }
    return merged.reset_index(drop=True), audit


def evaluate_ground_truth_pbp(
    source_shots: pd.DataFrame,
    ready_goals: pd.DataFrame,
    *,
    pbp_cols: Sequence[str] = GROUND_TRUTH_PBP_COLS,
    clip_floors: Sequence[float] = DEFAULT_CLIP_FLOORS,
    prior_xg: float = 50.0,
    n_boot: int = 300,
    seed: int = 2026,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Benchmark candidate estimators against exact all-play 5v5 PBP ground truth.

    Evaluates across all 32 NHL teams for both ``role = "goals_against"`` and
    ``role = "goals_for"``:
    - Raw unweighted goal mean (baseline collider bias)
    - Trimmed Hajek IPW across ``clip_floors``
    - Team/Goalie-Adjusted EB IPW at ``c in (0.02, 0.03)``
    - Post-Stratified ``PS_team_own`` under ``dist_rush_collapsed`` and ``xg_rush_collapsed``
    """
    cols = list(pbp_cols)
    eb_df = estimate_team_eb_multipliers(source_shots, prior_xg=prior_xg)

    # Compute global xG edges from source_shots for xg_rush_collapsed
    xg_edges = np.quantile(
        source_shots["xg_obs"].to_numpy(dtype=np.float64), [0.0, 0.4, 0.6, 0.8, 1.0]
    )

    s_work = source_shots.copy()
    g_work = ready_goals.copy()
    s_work["ps_dist"] = assign_play_context_strata(s_work, scheme="dist_rush_collapsed")
    g_work["ps_dist"] = assign_play_context_strata(g_work, scheme="dist_rush_collapsed")
    s_work["ps_xg"] = assign_play_context_strata(
        s_work, scheme="xg_rush_collapsed", xg_edges=xg_edges
    )
    g_work["ps_xg"] = assign_play_context_strata(
        g_work, scheme="xg_rush_collapsed", xg_edges=xg_edges
    )

    summary_rows: list[dict[str, Any]] = []

    for role, team_col in (("goals_against", "defending_team_id"), ("goals_for", "shooting_team_id")):
        gt = s_work.groupby(team_col, sort=True)[cols].mean()

        alpha_map = {
            int(r.team_id): float(r.eb_alpha)
            for r in eb_df.loc[eb_df["role"] == role, ["team_id", "eb_alpha"]].itertuples(
                index=False
            )
        }

        pi_dist = s_work.groupby([team_col, "ps_dist"]).size().unstack(fill_value=0)
        pi_dist = pi_dist.div(pi_dist.sum(axis=1), axis=0)

        pi_xg = s_work.groupby([team_col, "ps_xg"]).size().unstack(fill_value=0)
        pi_xg = pi_xg.div(pi_xg.sum(axis=1), axis=0)

        weight_specs: list[tuple[str, np.ndarray]] = [
            ("Raw_unweighted", np.ones(len(g_work), dtype=np.float64))
        ]
        for c in clip_floors:
            lbl = f"IPW_c{c:g}"
            weight_specs.append(
                (lbl, compute_hajek_ipw_weights(g_work["xg_obs"], clip_floor=float(c)))
            )
        for c in (0.02, 0.03):
            lbl = f"IPW_team_adj_c{c:g}"
            weight_specs.append(
                (
                    lbl,
                    compute_team_adjusted_ipw_weights(
                        g_work["xg_obs"],
                        g_work[team_col],
                        alpha_map,
                        clip_floor=float(c),
                    ),
                )
            )
        weight_specs.append(
            (
                "PS_team_own_dist5",
                compute_post_stratification_weights(
                    g_work["ps_dist"], pi_dist, group_ids=g_work[team_col]
                ),
            )
        )
        weight_specs.append(
            (
                "PS_team_own_xg5",
                compute_post_stratification_weights(
                    g_work["ps_xg"], pi_xg, group_ids=g_work[team_col]
                ),
            )
        )

        raw_ci_widths: dict[int, float] | None = None
        raw_mae_by_col: dict[str, float] | None = None
        raw_abs_bias_by_col: dict[str, float] | None = None

        for est_name, w_arr in weight_specs:
            tmp = g_work.copy()
            tmp["_w"] = w_arr

            team_means: dict[int, dict[str, float]] = {}
            ess_list: list[float] = []
            mws_list: list[float] = []
            ci_widths: dict[int, float] = {}

            for tid, grp in tmp.groupby(team_col, sort=True):
                tid_i = int(tid)
                team_means[tid_i] = {col: hajek_mean(grp[col], grp["_w"]) for col in cols}
                ess_list.append(effective_sample_size(grp["_w"]))
                mws_list.append(max_weight_share(grp["_w"]))
                if est_name == "PS_team_own_dist5":
                    ci = ps_cluster_bootstrap_ci(
                        grp,
                        "shot_distance",
                        "ps_dist",
                        pi_dist.loc[tid_i].to_dict(),
                        n_boot=n_boot,
                        seed=seed,
                    )
                elif est_name == "PS_team_own_xg5":
                    ci = ps_cluster_bootstrap_ci(
                        grp,
                        "shot_distance",
                        "ps_xg",
                        pi_xg.loc[tid_i].to_dict(),
                        n_boot=n_boot,
                        seed=seed,
                    )
                else:
                    ci = weighted_cluster_bootstrap_ci(
                        grp, "shot_distance", weight_col="_w", n_boot=n_boot, seed=seed
                    )
                ci_widths[tid_i] = float(ci["ci_width"])

            if raw_ci_widths is None:
                raw_ci_widths = ci_widths
                ci_infl_median = 1.0
            else:
                ratios = [
                    ci_widths[t] / raw_ci_widths[t]
                    for t in ci_widths
                    if raw_ci_widths[t] > 0.0 and np.isfinite(ci_widths[t])
                ]
                ci_infl_median = float(np.median(ratios)) if ratios else float("nan")

            est_df = pd.DataFrame.from_dict(team_means, orient="index").reindex(gt.index)
            err = est_df - gt
            mae_dict = {col: float(err[col].abs().mean()) for col in cols}
            rmse_dict = {col: float(np.sqrt(np.mean(err[col] ** 2))) for col in cols}
            bias_dict = {col: float(err[col].mean()) for col in cols}

            if raw_mae_by_col is None:
                raw_mae_by_col = mae_dict
                raw_abs_bias_by_col = {col: abs(bias_dict[col]) for col in cols}

            ess_arr = np.asarray(ess_list, dtype=np.float64)
            row: dict[str, Any] = {
                "role": role,
                "estimator": est_name,
                "n_teams": int(len(ess_arr)),
                "median_ess": float(np.median(ess_arr)),
                "min_ess": float(np.min(ess_arr)),
                "pct_teams_ess_ge_30": float(np.mean(ess_arr >= 30.0)),
                "median_max_weight_share": float(np.median(mws_list)),
                "ci_width_inflation_shot_distance": ci_infl_median,
            }
            for col in cols:
                row[f"{col}_mae"] = mae_dict[col]
                row[f"{col}_rmse"] = rmse_dict[col]
                row[f"{col}_signed_bias"] = bias_dict[col]
                r_mae = raw_mae_by_col[col]
                row[f"{col}_mae_reduction_pct"] = (
                    100.0 * (1.0 - mae_dict[col] / r_mae) if r_mae > 0.0 else 0.0
                )
                r_bias = raw_abs_bias_by_col[col]
                row[f"{col}_abs_bias_reduction_pct"] = (
                    100.0 * (1.0 - abs(bias_dict[col]) / r_bias) if r_bias > 0.0 else 0.0
                )
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    meta = {
        "xg_quintile_edges": [float(x) for x in xg_edges],
        "prior_xg": float(prior_xg),
        "n_boot": int(n_boot),
    }
    return summary_df, meta


def build_team_weighted_comparison(
    source_shots: pd.DataFrame,
    ready_goals: pd.DataFrame,
    *,
    team_abbrevs: dict[int, str] | None = None,
    prior_xg: float = 50.0,
    n_boot: int = 500,
    seed: int = 2026,
) -> pd.DataFrame:
    """Build 64-row (32 teams x 2 roles) 5v5 comparison of raw vs weighted tracking metrics."""
    abbrevs = team_abbrevs if team_abbrevs is not None else DEFAULT_NHL_TEAM_ABBREVS
    eb_df = estimate_team_eb_multipliers(source_shots, prior_xg=prior_xg)

    s_work = source_shots.copy()
    g_work = ready_goals.copy()
    s_work["ps_dist"] = assign_play_context_strata(s_work, scheme="dist_rush_collapsed")
    g_work["ps_dist"] = assign_play_context_strata(g_work, scheme="dist_rush_collapsed")

    pi_league_dist = s_work["ps_dist"].value_counts(normalize=True).to_dict()

    metrics_to_eval = ("B_attack_shootable_oz", "O_attack_heur", "B_attack_slot")
    rows: list[dict[str, Any]] = []

    for role, team_col in (("goals_against", "defending_team_id"), ("goals_for", "shooting_team_id")):
        eb_role = eb_df.loc[eb_df["role"] == role].set_index("team_id")
        alpha_map = {int(tid): float(val) for tid, val in eb_role["eb_alpha"].items()}

        pi_team_dist = s_work.groupby([team_col, "ps_dist"]).size().unstack(fill_value=0)
        pi_team_dist = pi_team_dist.div(pi_team_dist.sum(axis=1), axis=0)

        work_g = g_work.copy()
        work_g["w_raw"] = 1.0
        work_g["w_ipw_c01"] = compute_hajek_ipw_weights(work_g["xg_obs"], clip_floor=0.01)
        work_g["w_ipw_c02"] = compute_hajek_ipw_weights(work_g["xg_obs"], clip_floor=0.02)
        work_g["w_ipw_c03"] = compute_hajek_ipw_weights(work_g["xg_obs"], clip_floor=0.03)
        work_g["w_ipw_c05"] = compute_hajek_ipw_weights(work_g["xg_obs"], clip_floor=0.05)
        work_g["w_ipw_team_adj_c03"] = compute_team_adjusted_ipw_weights(
            work_g["xg_obs"], work_g[team_col], alpha_map, clip_floor=0.03
        )
        work_g["w_ps_team_own"] = compute_post_stratification_weights(
            work_g["ps_dist"], pi_team_dist, group_ids=work_g[team_col]
        )
        work_g["w_ps_league_std"] = compute_post_stratification_weights(
            work_g["ps_dist"], pi_league_dist, group_ids=work_g[team_col]
        )

        for tid, grp in work_g.groupby(team_col, sort=True):
            tid_i = int(tid)
            eb_rec = eb_role.loc[tid_i]
            n_games = int(eb_rec["n_games"])
            n_shots = int(eb_rec["n_shots"])
            n_all_goals = int(eb_rec["n_goals"])
            sum_xg = float(eb_rec["sum_xg"])
            shots_pg = float(n_shots / n_games) if n_games > 0 else float("nan")
            xg_pg = float(sum_xg / n_games) if n_games > 0 else float("nan")
            g_pg = float(n_all_goals / n_games) if n_games > 0 else float("nan")

            row: dict[str, Any] = {
                "team_id": tid_i,
                "team_abbrev": abbrevs.get(tid_i, str(tid_i)),
                "role": role,
                "stratum": "5v5_goalies",
                "n_allplay_shots": n_shots,
                "n_allplay_goals": n_all_goals,
                "n_games": n_games,
                "shots_per_game": shots_pg,
                "allplay_xg_total": sum_xg,
                "allplay_xg_per_game": xg_pg,
                "allplay_goals_per_game": g_pg,
                "gsax_or_gax": float(eb_rec["gsax_or_gax"]),
                "eb_alpha": float(eb_rec["eb_alpha"]),
                "n_ready_usable_goals": int(len(grp)),
                "ess_raw": effective_sample_size(grp["w_raw"]),
                "ess_ipw_c01": effective_sample_size(grp["w_ipw_c01"]),
                "ess_ipw_c02": effective_sample_size(grp["w_ipw_c02"]),
                "ess_ipw_c03": effective_sample_size(grp["w_ipw_c03"]),
                "ess_ipw_c05": effective_sample_size(grp["w_ipw_c05"]),
                "ess_ipw_team_adj_c03": effective_sample_size(grp["w_ipw_team_adj_c03"]),
                "ess_ps_team_own": effective_sample_size(grp["w_ps_team_own"]),
                "ess_ps_league_std": effective_sample_size(grp["w_ps_league_std"]),
                "max_weight_share_ipw_c03": max_weight_share(grp["w_ipw_c03"]),
            }

            est_cols = (
                ("raw", "w_raw"),
                ("ipw_c02", "w_ipw_c02"),
                ("ipw_c03", "w_ipw_c03"),
                ("ipw_team_adj_c03", "w_ipw_team_adj_c03"),
                ("ps_team_own", "w_ps_team_own"),
                ("ps_league_std", "w_ps_league_std"),
            )
            for m in metrics_to_eval:
                raw_w_ci = None
                for est_key, w_col in est_cols:
                    if est_key == "ps_team_own":
                        ci = ps_cluster_bootstrap_ci(
                            grp,
                            m,
                            "ps_dist",
                            pi_team_dist.loc[tid_i].to_dict(),
                            n_boot=n_boot,
                            seed=seed,
                        )
                    elif est_key == "ps_league_std":
                        ci = ps_cluster_bootstrap_ci(
                            grp,
                            m,
                            "ps_dist",
                            pi_league_dist,
                            n_boot=n_boot,
                            seed=seed,
                        )
                    else:
                        ci = weighted_cluster_bootstrap_ci(
                            grp, m, weight_col=w_col, n_boot=n_boot, seed=seed
                        )
                    row[f"{m}_{est_key}"] = ci["mean"]
                    row[f"{m}_{est_key}_ci_low"] = ci["ci_low"]
                    row[f"{m}_{est_key}_ci_high"] = ci["ci_high"]
                    if est_key == "raw":
                        raw_w_ci = ci["ci_width"]
                    elif m == "B_attack_shootable_oz" and est_key in ("ipw_c03", "ps_team_own"):
                        row[f"ci_inflation_{est_key}"] = (
                            float(ci["ci_width"] / raw_w_ci)
                            if raw_w_ci and raw_w_ci > 0.0
                            else float("nan")
                        )

            row["exposure_coupled_B_oz_raw"] = shots_pg * row["B_attack_shootable_oz_raw"]
            row["exposure_coupled_B_oz_ipw_c03"] = shots_pg * row["B_attack_shootable_oz_ipw_c03"]
            row["exposure_coupled_B_oz_ps_own"] = shots_pg * row["B_attack_shootable_oz_ps_team_own"]
            row["exposure_coupled_O_heur_ipw_c03"] = shots_pg * row["O_attack_heur_ipw_c03"]
            row["exposure_coupled_O_heur_ps_own"] = shots_pg * row["O_attack_heur_ps_team_own"]
            rows.append(row)

    return pd.DataFrame(rows).sort_values(["role", "team_id"]).reset_index(drop=True)


def build_player_weighted_comparison(
    source_shots: pd.DataFrame,
    ready_goals: pd.DataFrame,
    release_roster_audit: pd.DataFrame,
    rosters: pd.DataFrame,
    *,
    min_ess: float = 15.0,
    min_goals: int = 10,
) -> pd.DataFrame:
    """Compute weighted on-ice team ``B_attack`` and ``O_attack`` per 5v5 skater stint.

    Joins goal-level weights (``raw``, ``ipw_c03``, ``ipw_stratum5``) onto
    on-ice skaters from ``release_roster_audit`` + ``rosters`` across all usable
    ``5v5_goalies`` ready goals, keeping traded players' team tenures separate.

    Note: ``w_ipw_stratum5`` applies global 5-stratum inverse-propensity weights
    ``pi_league[c] / p_league_goals[c]`` (proportional to ``1 / P(Goal=1 | C=c)``),
    estimating each player's own all-play shot-context expectation while avoiding
    sparse-cell weight blowup on small-sample player stints.
    """
    s_work = source_shots.copy()
    s_work["ps_dist"] = assign_play_context_strata(s_work, scheme="dist_rush_collapsed")
    pi_league_dist = s_work["ps_dist"].value_counts(normalize=True).to_dict()

    g_work = ready_goals.copy()
    g_work["ps_dist"] = assign_play_context_strata(g_work, scheme="dist_rush_collapsed")
    g_work["w_raw"] = 1.0
    g_work["w_ipw_c03"] = compute_hajek_ipw_weights(g_work["xg_obs"], clip_floor=0.03)
    # Coarse 5-stratum global IPW: proportional to 1 / P(Goal=1 | C=c(g)).
    # Avoids sparse-cell blowup on individual players with few perimeter goals.
    g_work["w_ipw_stratum5"] = compute_post_stratification_weights(
        g_work["ps_dist"], pi_league_dist, group_ids=None
    )

    goal_sub = g_work[
        [
            "game_id",
            "event_id",
            "shooting_team_id",
            "defending_team_id",
            "B_attack_shootable_oz",
            "O_attack_heur",
            "w_raw",
            "w_ipw_c03",
            "w_ipw_stratum5",
        ]
    ].copy()

    rra = release_roster_audit.copy()
    if "shift_membership" in rra.columns:
        rra = rra.loc[rra["shift_membership"].astype(str) != "outside"].copy()
    rra = rra.drop_duplicates(subset=["game_id", "event_id", "player_id"])

    roster_meta = rosters[
        ["game_id", "player_id", "team_id", "position_code", "player_name"]
    ].drop_duplicates(subset=["game_id", "player_id"])

    merged = rra[["game_id", "event_id", "player_id"]].merge(
        roster_meta, on=["game_id", "player_id"], how="inner"
    )
    merged = merged.loc[merged["position_code"].astype(str) != "G"].copy()
    merged = merged.merge(goal_sub, on=["game_id", "event_id"], how="inner")

    merged["team_id"] = merged["team_id"].astype(np.int64)
    merged["role"] = np.where(
        merged["team_id"] == merged["shooting_team_id"],
        "attacking_buildup",
        np.where(
            merged["team_id"] == merged["defending_team_id"],
            "defending_buildup",
            "unknown",
        ),
    )
    merged = merged.loc[merged["role"] != "unknown"].copy()

    rows: list[dict[str, Any]] = []
    grp_cols = ["player_id", "team_id", "role"]
    for (player_id, team_id, role), grp in merged.groupby(grp_cols, sort=True):
        n_goals = int(len(grp))
        n_games = int(grp["game_id"].nunique())
        ess_ipw = effective_sample_size(grp["w_ipw_c03"])
        ess_stratum5 = effective_sample_size(grp["w_ipw_stratum5"])
        player_name = str(grp["player_name"].dropna().iloc[0]) if grp["player_name"].notna().any() else ""
        pos_code = str(grp["position_code"].dropna().iloc[0]) if grp["position_code"].notna().any() else ""

        rows.append(
            {
                "player_id": int(player_id),
                "player_name": player_name,
                "position_code": pos_code,
                "team_id": int(team_id),
                "team_abbrev": DEFAULT_NHL_TEAM_ABBREVS.get(int(team_id), str(team_id)),
                "role": str(role),
                "stratum": "5v5_goalies",
                "n_goals": n_goals,
                "n_games": n_games,
                "ess_raw": float(n_goals),
                "ess_ipw_c03": ess_ipw,
                "ess_ipw_stratum5": ess_stratum5,
                "meets_ess_support": bool(
                    (n_goals >= min_goals) and (ess_ipw >= min_ess) and (ess_stratum5 >= min_ess)
                ),
                "on_ice_B_attack_raw": hajek_mean(grp["B_attack_shootable_oz"], grp["w_raw"]),
                "on_ice_B_attack_ipw_c03": hajek_mean(
                    grp["B_attack_shootable_oz"], grp["w_ipw_c03"]
                ),
                "on_ice_B_attack_ipw_stratum5": hajek_mean(
                    grp["B_attack_shootable_oz"], grp["w_ipw_stratum5"]
                ),
                "on_ice_O_attack_raw": hajek_mean(grp["O_attack_heur"], grp["w_raw"]),
                "on_ice_O_attack_ipw_c03": hajek_mean(grp["O_attack_heur"], grp["w_ipw_c03"]),
                "on_ice_O_attack_ipw_stratum5": hajek_mean(
                    grp["O_attack_heur"], grp["w_ipw_stratum5"]
                ),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["role", "n_goals", "player_id"], ascending=[True, False, True]).reset_index(
        drop=True
    )
