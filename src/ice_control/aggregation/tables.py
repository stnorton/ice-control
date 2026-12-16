"""Honest-denominator team and player aggregation with game-cluster bootstrap CIs.

Scientific & denominator invariants enforced across all tables:
1. Every table and summary carries ``population_label = "observed_goal_buildups_only"``.
   Nothing here estimates full-season per-60 rates or all-play defensive quality.
2. One goal = one observation in team summaries (never weighted by player/frame count).
3. Explicit strata separate ``5v5_goalies`` from ``power_play``, ``short_handed``,
   ``empty_net``, ``overtime``, and ``other_even_strength``. A pooled ``all_situations``
   row is also emitted and explicitly flagged with ``is_unstratified = True``.
4. Team goals scored (``role = "goals_for"``) and conceded (``role = "goals_against"``)
   are always aggregated separately.
5. Player tenures are grouped by ``(season, player_id, team_id, role, stratum)`` so
   traded players' team stints are never merged.
6. Uncertainty intervals use game-level cluster bootstrap (resampling ``game_id`` with
   replacement) rather than assuming within-game goals are independent.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

POPULATION_LABEL = "observed_goal_buildups_only"
STRATA_ORDER: tuple[str, ...] = (
    "5v5_goalies",
    "power_play",
    "short_handed",
    "empty_net",
    "overtime",
    "other_even_strength",
)
ALL_SITUATIONS_STRATUM = "all_situations"

_GOAL_KEYS = ["game_id", "event_id"]
_PLAYER_GOAL_KEYS = ["game_id", "event_id", "player_id"]
_ROSTER_KEYS = ["game_id", "player_id"]


def _check_unique_keys(df: pd.DataFrame, key_cols: list[str], name: str) -> None:
    """Validate required key columns exist and contain zero nulls or duplicates."""
    missing = sorted(set(key_cols) - set(df.columns))
    if missing:
        raise ValueError(f"{name} missing required key columns: {', '.join(missing)}")
    if df[key_cols].isna().any().any():
        raise ValueError(f"{name} contains null values in key columns {key_cols}")
    dups = df.duplicated(subset=key_cols)
    if dups.any():
        n_dups = int(dups.sum())
        raise ValueError(f"{name} contains {n_dups} duplicate rows on key {key_cols}")


def _check_columns(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    """Validate required columns exist in ``df``."""
    missing = sorted(set(cols) - set(df.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {', '.join(missing)}")


def classify_goal_stratum(goal_audit: pd.DataFrame) -> pd.Series:
    """Classify every goal into a mutually exclusive strength/context stratum.

    Strata precedence:
    1. ``empty_net``: ``empty_net == True``
    2. ``overtime``: ``period_type == "OT"`` and ``empty_net == False``
    3. ``5v5_goalies``: ``situation == "even_strength"``, ``empty_net == False``,
       ``period_type == "REG"``, and ``situation_code == "1551"`` (when present)
    4. ``other_even_strength``: regulation non-5v5 even strength (e.g., 4v4, 3v3)
    5. ``power_play``: ``situation == "power_play"`` and ``empty_net == False``
    6. ``short_handed``: ``situation == "short_handed"`` and ``empty_net == False``
    """
    _check_columns(goal_audit, ["situation", "empty_net", "period_type"], "goal_audit")
    if goal_audit.empty:
        return pd.Series(dtype="object", index=goal_audit.index, name="stratum")

    empty_net = goal_audit["empty_net"].fillna(False).astype(bool).to_numpy()
    period_type = (
        goal_audit["period_type"].fillna("").astype(str).str.strip().str.upper().to_numpy()
    )
    situation = goal_audit["situation"].fillna("").astype(str).str.strip().to_numpy()

    if "situation_code" in goal_audit.columns:
        code = goal_audit["situation_code"].fillna("").astype(str).str.strip().to_numpy()
        is_5v5_code = code == "1551"
    else:
        is_5v5_code = np.ones(len(goal_audit), dtype=bool)

    is_ot = (period_type == "OT") & (~empty_net)
    is_reg = (period_type == "REG") & (~empty_net)
    is_even = situation == "even_strength"

    conditions = [
        empty_net,
        is_ot,
        is_reg & is_even & is_5v5_code,
        (~empty_net) & (~is_ot) & is_even & (~(is_reg & is_5v5_code)),
        (~empty_net) & (~is_ot) & (situation == "power_play"),
        (~empty_net) & (~is_ot) & (situation == "short_handed"),
    ]
    choices = [
        "empty_net",
        "overtime",
        "5v5_goalies",
        "other_even_strength",
        "power_play",
        "short_handed",
    ]
    out = np.select(conditions, choices, default="unknown")
    return pd.Series(out, index=goal_audit.index, name="stratum", dtype="object")


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str,
    cluster_col: str = "game_id",
    *,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute game-cluster bootstrap 95% CI for the observation mean.

    Resamples unique ``cluster_col`` clusters with replacement so within-game
    correlation across multiple goals or players in the same game is respected.
    Returns ``mean``, ``median``, ``ci_low``, ``ci_high``, ``n_obs``, ``n_clusters``.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    _check_columns(df, [value_col, cluster_col], "df")

    vals_raw = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64)
    clusters_raw = df[cluster_col].to_numpy()
    valid = np.isfinite(vals_raw) & pd.notna(clusters_raw)

    vals = vals_raw[valid]
    clusters = clusters_raw[valid]
    n_obs = int(vals.size)
    if n_obs == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_obs": 0,
            "n_clusters": 0,
        }

    obs_mean = float(np.mean(vals))
    obs_median = float(np.median(vals))

    _, inv = np.unique(clusters, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    if n_clusters < 2:
        return {
            "mean": obs_mean,
            "median": obs_median,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_obs": n_obs,
            "n_clusters": n_clusters,
        }

    if float(np.ptp(vals)) == 0.0:
        v = float(vals[0])
        return {
            "mean": v,
            "median": v,
            "ci_low": v,
            "ci_high": v,
            "n_obs": n_obs,
            "n_clusters": n_clusters,
        }

    cluster_sums = np.bincount(inv, weights=vals, minlength=n_clusters).astype(np.float64)
    cluster_counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)

    rng = np.random.default_rng(seed)
    draw_idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_sums = cluster_sums[draw_idx].sum(axis=1)
    boot_counts = cluster_counts[draw_idx].sum(axis=1)
    boot_means = boot_sums / boot_counts

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    return {
        "mean": obs_mean,
        "median": obs_median,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_obs": n_obs,
        "n_clusters": n_clusters,
    }


def build_common_complete_cohort(
    goal_df: pd.DataFrame,
    metric_cols: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter ``goal_df`` to rows where all ``metric_cols`` are finite.

    Enforces 1-row-per-``(game_id, event_id)`` uniqueness and returns
    ``(filtered_df, exclusion_report)``.
    """
    _check_unique_keys(goal_df, _GOAL_KEYS, "goal_df")
    cols = list(metric_cols)
    _check_columns(goal_df, cols, "goal_df")

    n_input = int(len(goal_df))
    if n_input == 0:
        return goal_df.copy(), {
            "population_label": POPULATION_LABEL,
            "input_goals": 0,
            "complete_goals": 0,
            "excluded_goals": 0,
            "coverage_fraction": 0.0,
            "metric_cols": cols,
            "excluded_by_metric": {m: 0 for m in cols},
            "excluded_goal_keys": [],
        }

    common_mask = np.ones(n_input, dtype=bool)
    excluded_by_metric: dict[str, int] = {}
    for col in cols:
        arr = pd.to_numeric(goal_df[col], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(arr)
        excluded_by_metric[col] = int((~finite).sum())
        common_mask &= finite

    filtered_df = goal_df.loc[common_mask].copy()
    excluded_df = goal_df.loc[~common_mask, _GOAL_KEYS]
    excluded_keys = [
        {"game_id": int(r.game_id), "event_id": int(r.event_id)}
        for r in excluded_df.head(100).itertuples(index=False)
    ]

    n_complete = int(len(filtered_df))
    n_excluded = n_input - n_complete
    report: dict[str, Any] = {
        "population_label": POPULATION_LABEL,
        "input_goals": n_input,
        "complete_goals": n_complete,
        "excluded_goals": n_excluded,
        "coverage_fraction": float(n_complete / n_input),
        "metric_cols": cols,
        "excluded_by_metric": excluded_by_metric,
        "excluded_goal_keys": excluded_keys,
    }
    return filtered_df, report


def _prepare_goal_audit_and_metrics(
    goal_audit: pd.DataFrame,
    goal_metrics: pd.DataFrame,
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    """Validate inputs and left-join ``goal_metrics`` onto ``goal_audit``."""
    _check_unique_keys(goal_audit, _GOAL_KEYS, "goal_audit")
    _check_unique_keys(goal_metrics, _GOAL_KEYS, "goal_metrics")
    cols = list(metric_cols)
    _check_columns(goal_metrics, cols, "goal_metrics")
    _check_columns(
        goal_audit,
        [
            "season",
            "game_id",
            "event_id",
            "home_team_id",
            "away_team_id",
            "shooting_team_id",
            "situation",
            "empty_net",
            "period_type",
            "quality_status",
        ],
        "goal_audit",
    )

    audit_keys = set(zip(goal_audit["game_id"].astype(int), goal_audit["event_id"].astype(int)))
    metric_keys = set(
        zip(goal_metrics["game_id"].astype(int), goal_metrics["event_id"].astype(int))
    )
    extra_keys = metric_keys - audit_keys
    if extra_keys:
        raise ValueError(
            f"goal_metrics contains {len(extra_keys)} goals absent from goal_audit"
        )

    audit_work = goal_audit.copy()
    audit_work["stratum"] = classify_goal_stratum(audit_work)
    audit_work["_is_ready"] = audit_work["quality_status"].astype(str).eq("ready")

    metrics_subset = goal_metrics[[*_GOAL_KEYS, *cols]].copy()
    metrics_subset["_in_metrics"] = True

    merged = audit_work.merge(metrics_subset, on=_GOAL_KEYS, how="left", validate="one_to_one")
    in_metrics = merged["_in_metrics"].eq(True).to_numpy(dtype=bool)
    all_finite = in_metrics.copy()
    for col in cols:
        arr = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=np.float64)
        all_finite &= np.isfinite(arr)
    merged["_metric_usable"] = all_finite
    return merged


def build_stratum_coverage(
    goal_audit: pd.DataFrame,
    goal_metrics: pd.DataFrame,
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    """Summarize total, ready, metric-usable, and excluded goals by stratum."""
    merged = _prepare_goal_audit_and_metrics(goal_audit, goal_metrics, metric_cols)
    if merged.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    seasons = sorted(merged["season"].astype(str).unique().tolist())
    for season in seasons:
        s_df = merged.loc[merged["season"].astype(str) == season]
        strata_present = [s for s in STRATA_ORDER if (s_df["stratum"] == s).any()]
        other_strata = sorted(set(s_df["stratum"].unique()) - set(STRATA_ORDER))
        for stratum in [*strata_present, *other_strata, ALL_SITUATIONS_STRATUM]:
            is_unstratified = stratum == ALL_SITUATIONS_STRATUM
            sub = s_df if is_unstratified else s_df.loc[s_df["stratum"] == stratum]
            all_count = int(len(sub))
            ready_count = int(sub["_is_ready"].sum())
            usable_count = int(sub["_metric_usable"].sum())
            status_str = sub["quality_status"].astype(str)
            review_count = int((status_str == "review").sum())
            unavail_count = int((status_str == "unavailable").sum())
            excluded_count = all_count - usable_count
            usable_sub = sub.loc[sub["_metric_usable"]]
            rows.append(
                {
                    "season": season,
                    "stratum": stratum,
                    "is_unstratified": is_unstratified,
                    "all_goals_count": all_count,
                    "ready_goals_count": ready_count,
                    "review_goals_count": review_count,
                    "unavailable_goals_count": unavail_count,
                    "metric_usable_count": usable_count,
                    "excluded_goals_count": excluded_count,
                    "coverage_fraction": float(usable_count / all_count) if all_count > 0 else 0.0,
                    "n_games": int(usable_sub["game_id"].nunique()),
                    "all_games_count": int(sub["game_id"].nunique()),
                    "population_label": POPULATION_LABEL,
                }
            )
    return pd.DataFrame(rows)


def aggregate_teams(
    goal_audit: pd.DataFrame,
    goal_metrics: pd.DataFrame,
    metric_cols: Sequence[str],
    *,
    min_goals: int = 5,
    n_boot: int = 500,
    seed: int = 2026,
) -> pd.DataFrame:
    """Aggregate goal-conditioned metrics by ``(season, team_id, role, stratum)``.

    Every goal contributes one observation to ``shooting_team_id`` under
    ``role = "goals_for"`` and one observation to the opposing team under
    ``role = "goals_against"``.
    """
    cols = list(metric_cols)
    merged = _prepare_goal_audit_and_metrics(goal_audit, goal_metrics, cols)
    if merged.empty:
        return pd.DataFrame()

    shoot_id = merged["shooting_team_id"]
    home_id = merged["home_team_id"]
    away_id = merged["away_team_id"]
    valid_team = shoot_id.notna() & ((shoot_id == home_id) | (shoot_id == away_id))
    if not valid_team.all():
        raise ValueError(
            "goal_audit contains goals where shooting_team_id does not match home or away team"
        )

    gf_frame = merged.copy()
    gf_frame["team_id"] = shoot_id.astype(np.int64)
    gf_frame["role"] = "goals_for"

    ga_frame = merged.copy()
    ga_frame["team_id"] = np.where(shoot_id == home_id, away_id, home_id).astype(np.int64)
    ga_frame["role"] = "goals_against"

    long_df = pd.concat([gf_frame, ga_frame], ignore_index=True)
    long_df["season"] = long_df["season"].astype(str)

    unstrat_df = long_df.copy()
    unstrat_df["stratum"] = ALL_SITUATIONS_STRATUM
    unstrat_df["is_unstratified"] = True
    long_df["is_unstratified"] = False
    combined = pd.concat([long_df, unstrat_df], ignore_index=True)

    rows: list[dict[str, Any]] = []
    group_cols = ["season", "team_id", "role", "stratum", "is_unstratified"]
    for (season, team_id, role, stratum, is_unstratified), grp in combined.groupby(
        group_cols, sort=True
    ):
        all_count = int(len(grp))
        ready_count = int(grp["_is_ready"].sum())
        usable_grp = grp.loc[grp["_metric_usable"]]
        usable_count = int(len(usable_grp))
        excluded_count = all_count - usable_count

        row: dict[str, Any] = {
            "season": str(season),
            "team_id": int(team_id),
            "role": str(role),
            "stratum": str(stratum),
            "is_unstratified": bool(is_unstratified),
            "all_goals_count": all_count,
            "ready_goals_count": ready_count,
            "metric_usable_count": usable_count,
            "excluded_goals_count": excluded_count,
            "coverage_fraction": float(usable_count / all_count) if all_count > 0 else 0.0,
            "n_games": int(usable_grp["game_id"].nunique()),
            "meets_min_support": bool(usable_count >= min_goals),
            "population_label": POPULATION_LABEL,
        }

        for m in cols:
            if usable_grp.empty:
                ci = {
                    "mean": float("nan"),
                    "median": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                }
            else:
                ci = cluster_bootstrap_ci(
                    usable_grp, m, cluster_col="game_id", n_boot=n_boot, seed=seed
                )
            row[f"{m}_mean"] = ci["mean"]
            row[f"{m}_median"] = ci["median"]
            row[f"{m}_ci_low"] = ci["ci_low"]
            row[f"{m}_ci_high"] = ci["ci_high"]

        rows.append(row)

    out = pd.DataFrame(rows)
    stratum_rank = {s: i for i, s in enumerate([*STRATA_ORDER, ALL_SITUATIONS_STRATUM])}
    out["_s_rank"] = out["stratum"].map(lambda s: stratum_rank.get(s, 99))
    out = (
        out.sort_values(["season", "_s_rank", "role", "team_id"])
        .drop(columns=["_s_rank"])
        .reset_index(drop=True)
    )
    return out


def aggregate_players(
    goal_audit: pd.DataFrame,
    player_goal_metrics: pd.DataFrame,
    rosters: pd.DataFrame,
    metric_cols: Sequence[str],
    *,
    min_goals: int = 3,
    n_boot: int = 500,
    seed: int = 2026,
) -> pd.DataFrame:
    """Aggregate player buildup metrics by ``(season, player_id, team_id, role, stratum)``.

    Joins ``player_name``, ``position_code``, and ``team_id`` from ``rosters`` by
    ``(game_id, player_id)`` so traded players' team tenures remain strictly separate.
    """
    _check_unique_keys(goal_audit, _GOAL_KEYS, "goal_audit")
    _check_unique_keys(player_goal_metrics, _PLAYER_GOAL_KEYS, "player_goal_metrics")
    _check_unique_keys(rosters, _ROSTER_KEYS, "rosters")

    cols = list(metric_cols)
    _check_columns(player_goal_metrics, cols, "player_goal_metrics")
    _check_columns(rosters, ["game_id", "player_id", "team_id", "position_code", "player_name"], "rosters")
    _check_columns(goal_audit, ["season", "game_id", "event_id", "situation", "empty_net", "period_type"], "goal_audit")

    if player_goal_metrics.empty:
        return pd.DataFrame()

    p_work = player_goal_metrics.copy()
    if "is_scoring_team" in p_work.columns:
        is_atk = p_work["is_scoring_team"].astype("boolean")
        if is_atk.isna().any():
            raise ValueError("player_goal_metrics contains missing is_scoring_team values")
        p_work["role"] = np.where(is_atk.to_numpy(dtype=bool), "attacking_buildup", "defending_buildup")
    elif "role" in p_work.columns:
        valid_roles = {"attacking_buildup", "defending_buildup"}
        bad_roles = set(p_work["role"].astype(str).unique()) - valid_roles
        if bad_roles:
            raise ValueError(f"Unexpected player roles: {sorted(bad_roles)}")
    else:
        raise ValueError("player_goal_metrics must contain 'is_scoring_team' or 'role'")

    # Drop any pre-existing roster fields so rosters is authoritative for team tenures.
    drop_existing = [c for c in ("team_id", "player_name", "position_code") if c in p_work.columns]
    if drop_existing:
        p_work = p_work.drop(columns=drop_existing)

    roster_cols = rosters[["game_id", "player_id", "team_id", "position_code", "player_name"]].copy()
    p_work = p_work.merge(roster_cols, on=_ROSTER_KEYS, how="left", validate="many_to_one")
    if p_work["team_id"].isna().any():
        missing_n = int(p_work["team_id"].isna().sum())
        raise ValueError(f"{missing_n} player_goal_metrics rows missing (game_id, player_id) in rosters")

    audit_meta = goal_audit[["season", "game_id", "event_id"]].copy()
    audit_meta["stratum"] = classify_goal_stratum(goal_audit)
    if "observed_buildup_seconds" in goal_audit.columns and "observed_buildup_seconds" not in p_work.columns:
        audit_meta["observed_buildup_seconds"] = pd.to_numeric(
            goal_audit["observed_buildup_seconds"], errors="coerce"
        )

    p_work = p_work.merge(audit_meta, on=_GOAL_KEYS, how="left", validate="many_to_one")
    if p_work["season"].isna().any():
        missing_g = int(p_work["season"].isna().sum())
        raise ValueError(f"{missing_g} player_goal_metrics rows missing (game_id, event_id) in goal_audit")

    if "observed_buildup_seconds" not in p_work.columns:
        p_work["observed_buildup_seconds"] = 0.0
    else:
        p_work["observed_buildup_seconds"] = (
            pd.to_numeric(p_work["observed_buildup_seconds"], errors="coerce").fillna(0.0)
        )

    p_work["season"] = p_work["season"].astype(str)
    p_work["team_id"] = p_work["team_id"].astype(np.int64)
    p_work["player_id"] = p_work["player_id"].astype(np.int64)
    if "is_goalie" not in p_work.columns:
        p_work["is_goalie"] = p_work["position_code"].astype(str).eq("G")
    else:
        p_work["is_goalie"] = p_work["is_goalie"].astype("boolean").fillna(False).astype(bool)

    unstrat = p_work.copy()
    unstrat["stratum"] = ALL_SITUATIONS_STRATUM
    unstrat["is_unstratified"] = True
    p_work["is_unstratified"] = False
    combined = pd.concat([p_work, unstrat], ignore_index=True)

    rows: list[dict[str, Any]] = []
    group_cols = ["season", "player_id", "team_id", "role", "stratum", "is_unstratified"]
    for (season, player_id, team_id, role, stratum, is_unstratified), grp in combined.groupby(
        group_cols, sort=True
    ):
        n_goals = int(len(grp))
        n_games = int(grp["game_id"].nunique())
        total_obs_s = float(grp["observed_buildup_seconds"].sum())
        player_name = str(grp["player_name"].dropna().iloc[0]) if grp["player_name"].notna().any() else ""
        position_code = str(grp["position_code"].dropna().iloc[0]) if grp["position_code"].notna().any() else ""
        is_goalie = bool(grp["is_goalie"].any())

        row: dict[str, Any] = {
            "season": str(season),
            "player_id": int(player_id),
            "player_name": player_name,
            "position_code": position_code,
            "is_goalie": is_goalie,
            "team_id": int(team_id),
            "role": str(role),
            "stratum": str(stratum),
            "is_unstratified": bool(is_unstratified),
            "n_goals": n_goals,
            "n_games": n_games,
            "total_observed_seconds": total_obs_s,
            "meets_min_support": bool(n_goals >= min_goals),
            "population_label": POPULATION_LABEL,
        }

        for m in cols:
            vals = pd.to_numeric(grp[m], errors="coerce").to_numpy(dtype=np.float64)
            finite_vals = vals[np.isfinite(vals)]
            ci = cluster_bootstrap_ci(grp, m, cluster_col="game_id", n_boot=n_boot, seed=seed)
            row[f"{m}_mean"] = ci["mean"]
            row[f"{m}_total"] = float(np.sum(finite_vals)) if finite_vals.size > 0 else float("nan")
            row[f"{m}_median"] = ci["median"]
            row[f"{m}_ci_low"] = ci["ci_low"]
            row[f"{m}_ci_high"] = ci["ci_high"]

        rows.append(row)

    out = pd.DataFrame(rows)
    stratum_rank = {s: i for i, s in enumerate([*STRATA_ORDER, ALL_SITUATIONS_STRATUM])}
    out["_s_rank"] = out["stratum"].map(lambda s: stratum_rank.get(s, 99))
    out = (
        out.sort_values(["season", "_s_rank", "role", "n_goals", "player_id", "team_id"], ascending=[True, True, True, False, True, True])
        .drop(columns=["_s_rank"])
        .reset_index(drop=True)
    )
    return out
