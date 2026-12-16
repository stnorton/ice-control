"""Executive 0-100 NHL percentile relative strength ratings for 5v5 teams and skaters.

Combines full-season 2024-25 5v5 outputs (team/player tracking summaries,
all-play PBP + shift context, OOF ML opportunity summaries, and play-context
reweighted comparisons) into a transparent, zero-sign-flip 0-100 percentile
rating layer where:

- ``100.0`` = best in the NHL (or position group),
- ``50.0`` = NHL median,
- ``0.0`` = worst,
- **Higher is ALWAYS better** across every pillar and composite score.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_STRATUM = "5v5_goalies"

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


def _finite_float_array(s: pd.Series) -> np.ndarray:
    """Convert a pandas Series to a float64 numpy array."""
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)


def zscore_series(
    s: pd.Series,
    *,
    invert: bool = False,
    fit_mask: pd.Series | None = None,
) -> pd.Series:
    """Standardize finite values to z-scores ``(x - mean) / std``.

    Returns ``0.0`` for finite values when ``std == 0`` (or fewer than 2 finite
    reference points with zero variance), preserves ``NaN`` entries, and negates
    standardized values when ``invert=True``. When ``fit_mask`` is provided,
    ``mean`` and ``std`` are estimated strictly on finite rows where
    ``fit_mask`` is True and then applied to all finite rows.
    """
    arr = _finite_float_array(s)
    finite = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if not np.any(finite):
        return pd.Series(out, index=s.index, dtype=np.float64)

    if fit_mask is not None:
        mask_arr = fit_mask.reindex(s.index).fillna(False).to_numpy(dtype=bool)
        ref_mask = finite & mask_arr
    else:
        ref_mask = finite

    if not np.any(ref_mask):
        return pd.Series(out, index=s.index, dtype=np.float64)

    ref_vals = arr[ref_mask]
    mean = float(np.mean(ref_vals))
    std = float(np.std(ref_vals, ddof=0))
    if not np.isfinite(std) or std <= 0.0:
        out[finite] = 0.0
    else:
        z = (arr[finite] - mean) / std
        if invert:
            z = -z
        # Avoid -0.0 artifacts on zero entries.
        z = np.where(z == 0.0, 0.0, z)
        out[finite] = z
    return pd.Series(out, index=s.index, dtype=np.float64)


def _renormalized_blend(
    df: pd.DataFrame,
    weights: dict[str, tuple[float, bool]],
    *,
    standardize: bool,
    fit_mask: pd.Series | None = None,
) -> pd.Series:
    """Compute a renormalized weighted average over finite columns."""
    n = len(df)
    if n == 0:
        return pd.Series(dtype=np.float64, index=df.index)

    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)

    for col, (weight, invert) in weights.items():
        if weight < 0.0:
            raise ValueError(f"Weight for {col!r} must be non-negative, got {weight}")
        if weight == 0.0 or col not in df.columns:
            continue
        series = df[col]
        if standardize:
            term = zscore_series(series, invert=invert, fit_mask=fit_mask)
        else:
            arr = _finite_float_array(series)
            if invert:
                arr = np.where(np.isfinite(arr), -arr, np.nan)
            term = pd.Series(arr, index=df.index, dtype=np.float64)

        vals = term.to_numpy(dtype=np.float64)
        finite = np.isfinite(vals)
        num[finite] += float(weight) * vals[finite]
        den[finite] += float(weight)

    out = np.full(n, np.nan, dtype=np.float64)
    valid = den > 0.0
    out[valid] = num[valid] / den[valid]
    return pd.Series(out, index=df.index, dtype=np.float64)


def weighted_z_blend(
    df: pd.DataFrame,
    weights: dict[str, tuple[float, bool]],
    *,
    fit_mask: pd.Series | None = None,
) -> pd.Series:
    """Compute a renormalized weighted blend of z-scored columns over finite terms.

    ``weights`` maps ``column_name -> (weight, invert)``. Missing/non-finite
    entries in a subset of columns are excluded from that row's denominator so
    the remaining finite terms renormalize to sum to 1. Returns ``NaN`` only
    when all weighted terms for a row are missing.
    """
    return _renormalized_blend(df, weights, standardize=True, fit_mask=fit_mask)


def percentile_rank_0_100(
    s: pd.Series,
    *,
    higher_is_better: bool = True,
) -> pd.Series:
    """Map finite values to exact ``0.0-100.0`` percentiles.

    Uses ``100.0 * (rank - 1) / (n - 1)`` with average tie handling for ``n > 1``,
    ``50.0`` when ``n == 1``, and preserves ``NaN`` for missing values.
    """
    arr = _finite_float_array(s)
    finite = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    n = int(np.sum(finite))
    if n == 0:
        return pd.Series(out, index=s.index, dtype=np.float64)
    if n == 1:
        out[finite] = 50.0
        return pd.Series(out, index=s.index, dtype=np.float64)

    finite_series = pd.Series(arr[finite], dtype=np.float64)
    ranks = finite_series.rank(method="average", ascending=higher_is_better).to_numpy(
        dtype=np.float64
    )
    out[finite] = 100.0 * (ranks - 1.0) / float(n - 1)
    return pd.Series(out, index=s.index, dtype=np.float64)


def map_to_empirical_percentile(
    s: pd.Series,
    reference_mask: pd.Series,
    *,
    higher_is_better: bool = True,
) -> pd.Series:
    """Compute 0-100 percentiles on ``reference_mask`` and map others via ``searchsorted``.

    Reference rows receive exact ``percentile_rank_0_100`` values. Non-reference
    finite values are mapped onto the empirical reference distribution using
    ``np.searchsorted`` (clamped to ``[0.0, 100.0]``).
    """
    arr = _finite_float_array(s)
    finite = np.isfinite(arr)
    ref_bool = reference_mask.reindex(s.index).fillna(False).to_numpy(dtype=bool)
    ref_valid = finite & ref_bool
    out = np.full(arr.shape, np.nan, dtype=np.float64)

    n_ref = int(np.sum(ref_valid))
    if n_ref == 0:
        return pd.Series(out, index=s.index, dtype=np.float64)

    ref_series = pd.Series(arr[ref_valid], dtype=np.float64)
    out[ref_valid] = percentile_rank_0_100(
        ref_series, higher_is_better=higher_is_better
    ).to_numpy(dtype=np.float64)

    non_ref_valid = finite & (~ref_bool)
    if not np.any(non_ref_valid):
        return pd.Series(out, index=s.index, dtype=np.float64)

    if n_ref == 1:
        out[non_ref_valid] = 50.0
        return pd.Series(out, index=s.index, dtype=np.float64)

    # Orient values so larger always corresponds to higher percentile in sorted order.
    ref_oriented = arr[ref_valid] if higher_is_better else -arr[ref_valid]
    ref_sorted = np.sort(ref_oriented)
    non_ref_oriented = arr[non_ref_valid] if higher_is_better else -arr[non_ref_valid]

    left = np.searchsorted(ref_sorted, non_ref_oriented, side="left")
    right = np.searchsorted(ref_sorted, non_ref_oriented, side="right")

    pos = np.empty(non_ref_oriented.shape, dtype=np.float64)
    tied = left < right
    pos[tied] = 0.5 * (left[tied] + right[tied] - 1.0)
    below = (~tied) & (left == 0)
    above = (~tied) & (left == n_ref)
    between = (~tied) & (~below) & (~above)
    pos[below] = 0.0
    pos[above] = float(n_ref - 1)
    pos[between] = left[between].astype(np.float64) - 0.5

    out[non_ref_valid] = np.clip(100.0 * pos / float(n_ref - 1), 0.0, 100.0)
    return pd.Series(out, index=s.index, dtype=np.float64)


def _filter_5v5_stratum(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to ``5v5_goalies`` when a ``stratum`` column is present."""
    if "stratum" in df.columns:
        return df[df["stratum"] == TARGET_STRATUM].copy()
    return df.copy()


def _ordinal(value: float | int) -> str:
    """Format a rounded percentile as an English ordinal (e.g. ``97th``)."""
    n = int(round(float(value)))
    if 10 <= (n % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _gte(val: Any, threshold: float) -> bool:
    """Safe finite ``>=`` comparison that treats ``NaN``/``None`` as False."""
    return val is not None and pd.notna(val) and float(val) >= threshold


def _lt(val: Any, threshold: float) -> bool:
    """Safe finite ``<`` comparison that treats ``NaN``/``None`` as False."""
    return val is not None and pd.notna(val) and float(val) < threshold


def _lte(val: Any, threshold: float) -> bool:
    """Safe finite ``<=`` comparison that treats ``NaN``/``None`` as False."""
    return val is not None and pd.notna(val) and float(val) <= threshold


def assign_team_style_badge(row: pd.Series | dict[str, Any]) -> str:
    """Assign a deterministic 2-3 word plain-English team archetype badge."""
    off = row.get("offense_pct")
    dfn = row.get("defense_pct")
    gt = row.get("goaltending_pct")
    sk = row.get("overall_skater_pct")

    if _gte(off, 75.0) and _gte(dfn, 75.0) and _lt(gt, 50.0):
        return "Volume Machine"
    if _gte(off, 65.0) and _gte(dfn, 65.0) and _gte(gt, 50.0):
        return "Complete Two-Way"
    if _gte(off, 65.0) and _gte(dfn, 65.0):
        return "Skater-Driven"
    if _gte(dfn, 65.0) and _gte(gt, 70.0):
        return "Tight Defense + Goalie"
    if _gte(dfn, 65.0) and _lt(off, 50.0):
        return "Defense-First"
    if _gte(off, 65.0) and _lt(dfn, 40.0):
        return "Run-and-Gun"
    if _gte(gt, 75.0) and _lt(dfn, 45.0):
        return "Goalie-Carried"
    if _lte(dfn, 25.0) and _lt(off, 50.0):
        return "Leaky Coverage"
    if _lte(sk, 25.0):
        return "Outplayed Both Ways"
    return "Balanced"


def _build_team_blurb(row: pd.Series) -> str:
    """Build a deterministic 1-2 sentence plain-English scouting blurb for a team."""
    abbrev = str(row["team_abbrev"])
    off_ord = _ordinal(row["offense_pct"]) if pd.notna(row["offense_pct"]) else "N/A"
    def_ord = _ordinal(row["defense_pct"]) if pd.notna(row["defense_pct"]) else "N/A"
    gt_pct = row["goaltending_pct"]
    gt_ord = _ordinal(gt_pct) if pd.notna(gt_pct) else "N/A"
    fin_pct = row["finishing_pct"]
    fin_ord = _ordinal(fin_pct) if pd.notna(fin_pct) else "N/A"
    gsax = float(row["gsax"]) if pd.notna(row["gsax"]) else 0.0
    gf_vs_xgf = float(row["gf_vs_xgf"]) if pd.notna(row["gf_vs_xgf"]) else 0.0
    ga60 = float(row["ga_per_60"]) if pd.notna(row["ga_per_60"]) else 0.0
    gf60 = float(row["gf_per_60"]) if pd.notna(row["gf_per_60"]) else 0.0

    lead = (
        f"{abbrev} ranks {off_ord} pct in 5v5 offensive creation and "
        f"{def_ord} pct in defensive suppression"
    )
    if pd.notna(gt_pct) and float(gt_pct) < 45.0:
        first = (
            f"{lead}, but below-average goaltending ({gsax:+.1f} GSAx, {gt_ord} pct) "
            f"keeps actual GA/60 at {ga60:.2f}."
        )
    elif pd.notna(gt_pct) and float(gt_pct) >= 65.0:
        first = (
            f"{lead}, backed by strong goaltending ({gsax:+.1f} GSAx, {gt_ord} pct) "
            f"holding actual GA/60 to {ga60:.2f}."
        )
    else:
        first = (
            f"{lead}, with near-average goaltending ({gsax:+.1f} GSAx, {gt_ord} pct) "
            f"and actual GA/60 at {ga60:.2f}."
        )

    if pd.notna(fin_pct) and float(fin_pct) <= 25.0:
        second = (
            f" Finishing has run cold ({gf_vs_xgf:+.1f} goals vs xGF, {fin_ord} pct)."
        )
    elif pd.notna(fin_pct) and float(fin_pct) >= 75.0:
        second = (
            f" Hot finishing ({gf_vs_xgf:+.1f} goals vs xGF, {fin_ord} pct) "
            f"lifts actual GF/60 to {gf60:.2f}."
        )
    else:
        second = ""
    return first + second


def _pivot_team_role(
    df: pd.DataFrame,
    cols: list[str],
    role_map: dict[str, str],
) -> pd.DataFrame:
    """Pivot team role rows (``goals_for`` / ``goals_against``) onto 1 row per team."""
    sub = df[df["role"].isin(role_map)].copy()
    sub = sub.drop_duplicates(subset=["team_id", "role"], keep="first")
    pieces: list[pd.DataFrame] = []
    for role_name, suffix in role_map.items():
        r = sub[sub["role"] == role_name].set_index("team_id")
        avail = [c for c in cols if c in r.columns]
        renamed = r[avail].rename(columns={c: f"{c}__{suffix}" for c in avail})
        pieces.append(renamed)
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, axis=1)


def build_team_strength_5v5(
    team_summary: pd.DataFrame,
    team_allplay_5v5: pd.DataFrame,
    team_ml_summary: pd.DataFrame,
    team_weighted_comparison: pd.DataFrame,
    *,
    team_abbrevs: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Build 1-row-per-team 0-100 5v5 relative strength ratings.

    Combines ``5v5_goalies`` team tracking summaries, all-play 5v5 PBP/shift
    context, OOF ML opportunity summaries, and post-stratified exposure-coupled
    buildup control where ``100 = best``, ``50 = median``, and ``0 = worst``.
    """
    abbrevs = dict(DEFAULT_NHL_TEAM_ABBREVS)
    if team_abbrevs:
        abbrevs.update({int(k): str(v) for k, v in team_abbrevs.items()})

    ts = _filter_5v5_stratum(team_summary)
    ta = _filter_5v5_stratum(team_allplay_5v5)
    tml = _filter_5v5_stratum(team_ml_summary)
    tw = _filter_5v5_stratum(team_weighted_comparison)

    role_map = {"goals_for": "for", "goals_against": "against"}
    piv_ta = _pivot_team_role(
        ta,
        ["goals_per_60_5v5", "pbp_xG_per_60_5v5", "pbp_goals_vs_xG"],
        role_map,
    )
    piv_tw = _pivot_team_role(
        tw,
        ["team_abbrev", "exposure_coupled_B_oz_ps_own"],
        role_map,
    )
    piv_tml = _pivot_team_role(tml, ["O_attack_ml_mean"], role_map)
    piv_ts = _pivot_team_role(
        ts,
        ["coverage_fraction", "meets_min_support"],
        role_map,
    )

    merged = piv_ta.join(piv_tw, how="outer").join(piv_tml, how="outer").join(piv_ts, how="outer")
    merged = merged.sort_index()
    out = pd.DataFrame(index=merged.index)
    out["team_id"] = out.index.astype(int)

    # Resolve team_abbrev cleanly from passed/default mapping then weighted table fallback.
    fallback_abbrev = (
        merged.get("team_abbrev__for", pd.Series(index=merged.index, dtype=object))
        .combine_first(
            merged.get("team_abbrev__against", pd.Series(index=merged.index, dtype=object))
        )
    )
    out["team_abbrev"] = [
        abbrevs.get(
            int(tid),
            str(fallback_abbrev.loc[tid])
            if tid in fallback_abbrev.index and pd.notna(fallback_abbrev.loc[tid])
            else str(int(tid)),
        )
        for tid in out["team_id"]
    ]

    def _col(name: str) -> pd.Series:
        if name in merged.columns:
            return pd.to_numeric(merged[name], errors="coerce")
        return pd.Series(np.nan, index=merged.index, dtype=np.float64)

    out["gf_per_60"] = _col("goals_per_60_5v5__for")
    out["ga_per_60"] = _col("goals_per_60_5v5__against")
    out["xgf_per_60"] = _col("pbp_xG_per_60_5v5__for")
    out["xga_per_60"] = _col("pbp_xG_per_60_5v5__against")
    out["gsax"] = _col("pbp_goals_vs_xG__against")
    out["gf_vs_xgf"] = _col("pbp_goals_vs_xG__for")
    out["exp_coupled_for"] = _col("exposure_coupled_B_oz_ps_own__for")
    out["exp_coupled_against"] = _col("exposure_coupled_B_oz_ps_own__against")
    out["o_attack_ml_for"] = _col("O_attack_ml_mean__for")
    out["o_attack_ml_against"] = _col("O_attack_ml_mean__against")
    out["coverage_for"] = _col("coverage_fraction__for")
    out["coverage_against"] = _col("coverage_fraction__against")

    support_for = (
        merged["meets_min_support__for"].fillna(False).astype(bool)
        if "meets_min_support__for" in merged.columns
        else pd.Series(True, index=merged.index, dtype=bool)
    )
    support_against = (
        merged["meets_min_support__against"].fillna(False).astype(bool)
        if "meets_min_support__against" in merged.columns
        else pd.Series(True, index=merged.index, dtype=bool)
    )
    min_cov = np.fmin(
        out["coverage_for"].fillna(1.0).to_numpy(dtype=np.float64),
        out["coverage_against"].fillna(1.0).to_numpy(dtype=np.float64),
    )
    high_conf = support_for.to_numpy() & support_against.to_numpy() & (min_cov >= 0.60)
    med_conf = (support_for.to_numpy() | support_against.to_numpy()) & (min_cov >= 0.40)
    out["confidence_tier"] = np.where(
        high_conf, "High", np.where(med_conf, "Medium", "Low")
    )

    # Pillars (higher = ALWAYS better).
    out["offense_z"] = weighted_z_blend(
        out,
        {"xgf_per_60": (0.5, False), "exp_coupled_for": (0.5, False)},
    )
    out["offense_pct"] = percentile_rank_0_100(out["offense_z"], higher_is_better=True)

    out["defense_z"] = weighted_z_blend(
        out,
        {"xga_per_60": (0.5, True), "exp_coupled_against": (0.5, True)},
    )
    out["defense_pct"] = percentile_rank_0_100(out["defense_z"], higher_is_better=True)

    out["goaltending_z"] = zscore_series(out["gsax"], invert=False)
    out["goaltending_pct"] = percentile_rank_0_100(out["gsax"], higher_is_better=True)

    out["finishing_z"] = zscore_series(out["gf_vs_xgf"], invert=False)
    out["finishing_pct"] = percentile_rank_0_100(out["gf_vs_xgf"], higher_is_better=True)

    out["gt_fin_z"] = _renormalized_blend(
        out,
        {"goaltending_z": (0.5, False), "finishing_z": (0.5, False)},
        standardize=False,
    )
    out["gt_fin_pct"] = percentile_rank_0_100(out["gt_fin_z"], higher_is_better=True)

    out["overall_skater_z"] = _renormalized_blend(
        out,
        {"offense_z": (0.5, False), "defense_z": (0.5, False)},
        standardize=False,
    )
    out["overall_skater_pct"] = percentile_rank_0_100(
        out["overall_skater_z"], higher_is_better=True
    )
    out["overall_skater_rank"] = (
        out["overall_skater_pct"].rank(method="min", ascending=False).astype("Int64")
    )

    out["overall_total_z"] = _renormalized_blend(
        out,
        {
            "offense_z": (0.40, False),
            "defense_z": (0.40, False),
            "goaltending_z": (0.15, False),
            "finishing_z": (0.05, False),
        },
        standardize=False,
    )
    out["overall_total_pct"] = percentile_rank_0_100(
        out["overall_total_z"], higher_is_better=True
    )
    out["overall_total_rank"] = (
        out["overall_total_pct"].rank(method="min", ascending=False).astype("Int64")
    )

    out["style_badge"] = [assign_team_style_badge(row) for _, row in out.iterrows()]
    out["scouting_blurb"] = [_build_team_blurb(row) for _, row in out.iterrows()]

    col_order = [
        "team_id",
        "team_abbrev",
        "overall_total_pct",
        "overall_total_rank",
        "overall_skater_pct",
        "overall_skater_rank",
        "offense_pct",
        "offense_z",
        "defense_pct",
        "defense_z",
        "goaltending_pct",
        "goaltending_z",
        "finishing_pct",
        "finishing_z",
        "gt_fin_pct",
        "gt_fin_z",
        "overall_skater_z",
        "overall_total_z",
        "gf_per_60",
        "ga_per_60",
        "xgf_per_60",
        "xga_per_60",
        "gsax",
        "gf_vs_xgf",
        "exp_coupled_for",
        "exp_coupled_against",
        "o_attack_ml_for",
        "o_attack_ml_against",
        "coverage_for",
        "coverage_against",
        "confidence_tier",
        "style_badge",
        "scouting_blurb",
    ]
    out = out[col_order].reset_index(drop=True).sort_values(
        ["overall_total_pct", "overall_skater_pct", "team_id"],
        ascending=[False, False, True],
    )
    return out.reset_index(drop=True)


def assign_player_role_badge(row: pd.Series | dict[str, Any]) -> str:
    """Assign a deterministic plain-English role badge for a Forward or Defenseman."""
    pos = str(row.get("position_group", "F"))
    ov = row.get("overall_pct")
    fin = row.get("finishing_pct")
    pd_pct = row.get("play_driving_pct")
    dfn = row.get("defense_pct")

    if pos == "D":
        if _gte(ov, 80.0) and _gte(pd_pct, 65.0) and _gte(dfn, 65.0):
            return "Elite Two-Way D"
        if _gte(dfn, 80.0):
            return "Shutdown Defender"
        if _gte(pd_pct, 80.0):
            return "Puck-Moving D"
        if _gte(dfn, 60.0):
            return "Steady Defender"
        return "Depth Defender"

    if _gte(ov, 80.0) and _gte(dfn, 65.0):
        return "Two-Way Star"
    if _gte(fin, 80.0):
        return "Net-Front Finisher"
    if _gte(pd_pct, 80.0):
        return "Play Driver"
    if _gte(dfn, 80.0):
        return "Shutdown Forward"
    if _gte(fin, 65.0) or _gte(pd_pct, 65.0):
        return "Scoring Forward"
    return "Depth Forward"


def _build_player_blurb(row: pd.Series) -> str:
    """Build a deterministic 1-2 sentence plain-English scouting blurb for a skater."""
    name = str(row["player_name"])
    team = str(row["team_abbrev"])
    pos_label = "defensemen" if row["position_group"] == "D" else "forwards"
    toi = float(row["toi_5v5_min"]) if pd.notna(row["toi_5v5_min"]) else 0.0
    tier = str(row["confidence_tier"])
    ov_pct = row["overall_pct"]
    ov_ord = _ordinal(ov_pct) if pd.notna(ov_pct) else "N/A"
    pd_pct = row["play_driving_pct"]
    def_pct = row["defense_pct"]
    fin_pct = row["finishing_pct"]

    first = (
        f"{name} ({team}) ranks {ov_ord} pct overall among {pos_label} "
        f"over {toi:.0f} 5v5 min ({tier} confidence)."
    )
    parts: list[str] = []
    if pd.notna(pd_pct):
        parts.append(f"{_ordinal(pd_pct)} pct in play driving")
    if pd.notna(def_pct):
        parts.append(f"{_ordinal(def_pct)} pct in defensive prevention")
    if pd.notna(fin_pct):
        parts.append(f"{_ordinal(fin_pct)} pct in finishing threat")

    if len(parts) == 3:
        second = f" Rates {parts[0]}, {parts[1]}, and {parts[2]}."
    elif len(parts) == 2:
        second = f" Rates {parts[0]} and {parts[1]}."
    elif len(parts) == 1:
        second = f" Rates {parts[0]}."
    else:
        second = ""

    if not bool(row["is_qualified"]):
        second += " Below full qualification threshold; mapped onto qualified peer distribution."
    return first + second


def _load_individual_xg_5v5(allplay_dir: Path | None) -> pd.DataFrame | None:
    """Load 5v5_goalies individual all-play xG totals from ``shot_attempts_scored.parquet``."""
    if allplay_dir is None:
        return None
    shots_path = Path(allplay_dir) / "shot_attempts_scored.parquet"
    if not shots_path.exists():
        return None
    df = pd.read_parquet(shots_path)
    if df.empty or "stratum" not in df.columns or "xg" not in df.columns:
        return pd.DataFrame(
            columns=["player_id", "team_id", "individual_xG_total_5v5", "individual_shots_5v5"]
        )
    xg = pd.to_numeric(df["xg"], errors="coerce")
    mask = (
        (df["stratum"] == TARGET_STRATUM)
        & np.isfinite(xg)
        & df["shooting_player_id"].notna()
        & df["shooting_team_id"].notna()
    )
    sub = df.loc[mask, ["shooting_player_id", "shooting_team_id"]].copy()
    sub["xg"] = xg.loc[mask].to_numpy(dtype=np.float64)
    if sub.empty:
        return pd.DataFrame(
            columns=["player_id", "team_id", "individual_xG_total_5v5", "individual_shots_5v5"]
        )
    sub["player_id"] = pd.to_numeric(sub["shooting_player_id"], errors="coerce").astype("Int64")
    sub["team_id"] = pd.to_numeric(sub["shooting_team_id"], errors="coerce").astype("Int64")
    sub = sub.dropna(subset=["player_id", "team_id"]).copy()
    sub["player_id"] = sub["player_id"].astype(int)
    sub["team_id"] = sub["team_id"].astype(int)
    return sub.groupby(["player_id", "team_id"], as_index=False).agg(
        individual_xG_total_5v5=("xg", "sum"),
        individual_shots_5v5=("xg", "count"),
    )


def _eb_shrink(
    values: pd.Series,
    counts: pd.Series,
    prior_mean: float,
    k: float = 15.0,
) -> pd.Series:
    """Apply Empirical-Bayes shrinkage ``(n * values + k * prior_mean) / (n + k)``."""
    arr = _finite_float_array(values)
    finite = np.isfinite(arr)
    if not np.any(finite) or not np.isfinite(prior_mean):
        return pd.Series(np.nan, index=values.index, dtype=np.float64)
    n = (
        pd.to_numeric(counts, errors="coerce")
        .reindex(values.index)
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(dtype=np.float64)
    )
    out = np.full(arr.shape, float(prior_mean), dtype=np.float64)
    out[finite] = (n[finite] * arr[finite] + float(k) * float(prior_mean)) / (
        n[finite] + float(k)
    )
    return pd.Series(out, index=values.index, dtype=np.float64)


def _qualified_prior_mean(values: pd.Series, q_mask: pd.Series) -> float:
    """Compute finite mean on ``q_mask`` peers (falling back to all finite rows)."""
    arr = _finite_float_array(values)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("nan")
    q_arr = q_mask.reindex(values.index).fillna(False).to_numpy(dtype=bool)
    q_finite = finite & q_arr
    if np.any(q_finite):
        return float(np.mean(arr[q_finite]))
    return float(np.mean(arr[finite]))


def compute_player_thresholds(
    team_allplay_5v5: pd.DataFrame | None = None,
    *,
    season_fraction: float | None = None,
) -> dict[str, Any]:
    """Compute season-scaled skater qualification and confidence thresholds."""
    max_team_toi: float | None = None
    if season_fraction is not None:
        sf = float(np.clip(float(season_fraction), 0.25, 1.0))
    elif (
        team_allplay_5v5 is not None
        and not team_allplay_5v5.empty
        and "toi_5v5_min" in team_allplay_5v5.columns
    ):
        ta = _filter_5v5_stratum(team_allplay_5v5)
        max_toi_val = pd.to_numeric(ta["toi_5v5_min"], errors="coerce").max()
        if pd.notna(max_toi_val) and np.isfinite(float(max_toi_val)):
            max_team_toi = float(max_toi_val)
            sf = float(np.clip(max_team_toi / 4000.0, 0.25, 1.0))
        else:
            sf = 1.0
    else:
        sf = 1.0

    return {
        "season_fraction": round(sf, 4),
        "max_team_toi_5v5_min": round(max_team_toi, 1) if max_team_toi is not None else None,
        "high_toi_min": max(125, int(round(500.0 * sf / 25.0) * 25)),
        "high_goals_total": max(10, int(round(40.0 * sf))),
        "high_goals_side": max(4, int(round(12.0 * sf))),
        "qual_toi_min": max(75, int(round(300.0 * sf / 25.0) * 25)),
        "qual_goals_total": max(6, int(round(25.0 * sf))),
        "qual_goals_side": max(3, int(round(8.0 * sf))),
        "min_include_toi": max(40, int(round(100.0 * sf / 10.0) * 10)),
    }


def _filter_non_goalies(df: pd.DataFrame) -> pd.DataFrame:
    """Filter out goalies using ``is_goalie`` and ``position_code`` when available."""
    mask = pd.Series(True, index=df.index, dtype=bool)
    if "is_goalie" in df.columns:
        mask &= ~df["is_goalie"].fillna(False).astype(bool)
    if "position_code" in df.columns:
        mask &= df["position_code"].astype(str) != "G"
    return df.loc[mask].copy()


def _index_player_role(
    df: pd.DataFrame,
    role_name: str,
    cols: list[str],
) -> pd.DataFrame:
    """Extract 1-row-per-``(player_id, team_id)`` slice for a given role."""
    sub = df[df["role"] == role_name].copy()
    sub = sub.drop_duplicates(subset=["player_id", "team_id"], keep="first")
    avail = [c for c in cols if c in sub.columns]
    return sub.set_index(["player_id", "team_id"])[avail]


def build_player_strength_5v5(
    player_summary: pd.DataFrame,
    player_allplay_5v5: pd.DataFrame,
    player_ml_summary: pd.DataFrame,
    player_weighted_comparison: pd.DataFrame,
    *,
    team_allplay_5v5: pd.DataFrame | None = None,
    individual_xg_5v5: pd.DataFrame | None = None,
    allplay_dir: Path | None = None,
    season_fraction: float | None = None,
    team_abbrevs: dict[int, str] | None = None,
    min_toi_min: float | None = None,
    qualified_toi_min: float | None = None,
    qualified_goals_min: int | None = None,
    qualified_goals_side_min: int | None = None,
    high_toi_min: float | None = None,
    high_goals_min: int | None = None,
    high_goals_side_min: int | None = None,
    eb_k: float = 15.0,
) -> pd.DataFrame:
    """Build 1-row-per-``(player_id, team_id)`` 0-100 5v5 relative strength ratings.

    Excludes goalies, retains separate rows per team tenure for traded players,
    applies Empirical-Bayes shrinkage (``k = 15``) to goal-conditioned tracking
    metrics, winsorizes component and pillar z-scores to ``[-3.0, +3.0]``,
    fits z-score moments strictly on ``is_qualified`` skaters separately within
    Forwards (``F``) and Defensemen (``D``), and maps all skaters with
    ``toi_5v5_min >= min_include_toi`` onto the 0-100 empirical peer distribution.
    """
    abbrevs = dict(DEFAULT_NHL_TEAM_ABBREVS)
    if team_abbrevs:
        abbrevs.update({int(k): str(v) for k, v in team_abbrevs.items()})

    if team_allplay_5v5 is None and allplay_dir is not None:
        team_ap_path = Path(allplay_dir) / "team_allplay_5v5.parquet"
        if team_ap_path.exists():
            team_allplay_5v5 = pd.read_parquet(team_ap_path)

    if individual_xg_5v5 is None and allplay_dir is not None:
        individual_xg_5v5 = _load_individual_xg_5v5(allplay_dir)

    thresholds = compute_player_thresholds(
        team_allplay_5v5,
        season_fraction=season_fraction,
    )
    if min_toi_min is not None:
        thresholds["min_include_toi"] = int(round(float(min_toi_min)))
    if qualified_toi_min is not None:
        thresholds["qual_toi_min"] = int(round(float(qualified_toi_min)))
    if qualified_goals_min is not None:
        thresholds["qual_goals_total"] = int(qualified_goals_min)
    if qualified_goals_side_min is not None:
        thresholds["qual_goals_side"] = int(qualified_goals_side_min)
    if high_toi_min is not None:
        thresholds["high_toi_min"] = int(round(float(high_toi_min)))
    if high_goals_min is not None:
        thresholds["high_goals_total"] = int(high_goals_min)
    if high_goals_side_min is not None:
        thresholds["high_goals_side"] = int(high_goals_side_min)

    min_include_toi = float(thresholds["min_include_toi"])
    qual_toi = float(thresholds["qual_toi_min"])
    qual_goals_total = int(thresholds["qual_goals_total"])
    qual_goals_side = int(thresholds["qual_goals_side"])
    high_toi = float(thresholds["high_toi_min"])
    high_goals_total = int(thresholds["high_goals_total"])
    high_goals_side = int(thresholds["high_goals_side"])

    ps = _filter_non_goalies(_filter_5v5_stratum(player_summary))
    pa = _filter_non_goalies(_filter_5v5_stratum(player_allplay_5v5))
    pml = _filter_non_goalies(_filter_5v5_stratum(player_ml_summary))
    pw = _filter_non_goalies(_filter_5v5_stratum(player_weighted_comparison))

    att_pa = _index_player_role(
        pa,
        "attacking_buildup",
        ["player_name", "position_code", "toi_5v5_min", "on_ice_xG_per_60", "individual_xG_per_60"],
    )
    def_pa = _index_player_role(
        pa,
        "defending_buildup",
        ["player_name", "position_code", "toi_5v5_min", "on_ice_xG_per_60"],
    )
    att_ps = _index_player_role(
        ps,
        "attacking_buildup",
        ["n_goals", "B_i_shootable_oz_mean", "O_i_heur_mean"],
    )
    def_ps = _index_player_role(
        ps,
        "defending_buildup",
        ["n_goals", "B_i_shootable_oz_mean"],
    )
    att_ml = _index_player_role(
        pml,
        "attacking_buildup",
        [
            "O_i_ml_mean",
            "O_i_ml_share_mean",
            "on_ice_O_attack_ml_mean",
            "O_i_heur_mean",
            "O_i_heur_share_mean",
        ],
    )
    att_pw = _index_player_role(pw, "attacking_buildup", ["team_abbrev", "ess_ipw_c03"])
    def_pw = _index_player_role(
        pw,
        "defending_buildup",
        ["team_abbrev", "ess_ipw_c03", "on_ice_B_attack_ipw_c03"],
    )

    tenure_index = att_pa.index.union(def_pa.index)
    if len(tenure_index) == 0:
        return pd.DataFrame()

    base = pd.DataFrame(index=tenure_index)
    base["player_id"] = [int(pid) for pid, _ in tenure_index]
    base["team_id"] = [int(tid) for _, tid in tenure_index]
    base["player_name"] = (
        att_pa.get("player_name", pd.Series(index=tenure_index, dtype=object))
        .reindex(tenure_index)
        .combine_first(
            def_pa.get("player_name", pd.Series(index=tenure_index, dtype=object)).reindex(
                tenure_index
            )
        )
    )
    base["position_code"] = (
        att_pa.get("position_code", pd.Series(index=tenure_index, dtype=object))
        .reindex(tenure_index)
        .combine_first(
            def_pa.get("position_code", pd.Series(index=tenure_index, dtype=object)).reindex(
                tenure_index
            )
        )
        .astype(str)
    )
    base["position_group"] = np.where(base["position_code"] == "D", "D", "F")
    base["toi_5v5_min"] = pd.to_numeric(
        att_pa.get("toi_5v5_min", pd.Series(index=tenure_index, dtype=np.float64))
        .reindex(tenure_index)
        .combine_first(
            def_pa.get(
                "toi_5v5_min", pd.Series(index=tenure_index, dtype=np.float64)
            ).reindex(tenure_index)
        ),
        errors="coerce",
    )

    # Filter early to qualifying TOI universe (>= min_include_toi).
    base = base[base["toi_5v5_min"].fillna(0.0) >= min_include_toi].copy()
    if base.empty:
        return pd.DataFrame()

    idx = base.index
    pw_abbrev = (
        att_pw.get("team_abbrev", pd.Series(index=idx, dtype=object))
        .reindex(idx)
        .combine_first(def_pw.get("team_abbrev", pd.Series(index=idx, dtype=object)).reindex(idx))
    )
    base["team_abbrev"] = [
        abbrevs.get(
            int(tid),
            str(pw_abbrev.loc[key])
            if key in pw_abbrev.index and pd.notna(pw_abbrev.loc[key])
            else str(int(tid)),
        )
        for key, tid in zip(idx, base["team_id"], strict=False)
    ]

    def _reindexed(frame: pd.DataFrame, col: str, fill_value: float = np.nan) -> pd.Series:
        if col not in frame.columns:
            return pd.Series(fill_value, index=idx, dtype=np.float64)
        s = pd.to_numeric(frame[col].reindex(idx), errors="coerce")
        if np.isfinite(fill_value):
            s = s.fillna(fill_value)
        return s

    base["n_goals_for"] = _reindexed(att_ps, "n_goals", 0.0).astype(int)
    base["n_goals_against"] = _reindexed(def_ps, "n_goals", 0.0).astype(int)
    base["n_goals_total"] = base["n_goals_for"] + base["n_goals_against"]
    base["ess_att"] = _reindexed(att_pw, "ess_ipw_c03")
    base["ess_def"] = _reindexed(def_pw, "ess_ipw_c03")

    base["is_qualified"] = (
        (base["toi_5v5_min"] >= qual_toi)
        & (base["n_goals_total"] >= qual_goals_total)
        & (base["n_goals_for"] >= qual_goals_side)
        & (base["n_goals_against"] >= qual_goals_side)
    )
    is_high = (
        base["is_qualified"]
        & (base["toi_5v5_min"] >= high_toi)
        & (base["n_goals_total"] >= high_goals_total)
        & (base["n_goals_for"] >= high_goals_side)
        & (base["n_goals_against"] >= high_goals_side)
    )
    base["confidence_tier"] = np.where(
        is_high, "High", np.where(base["is_qualified"], "Medium", "Low")
    )

    if individual_xg_5v5 is not None:
        if individual_xg_5v5.empty:
            att_ixg_total = pd.Series(0.0, index=att_pa.index, dtype=np.float64)
        else:
            ixg_idx = (
                individual_xg_5v5.drop_duplicates(subset=["player_id", "team_id"])
                .set_index(["player_id", "team_id"])
            )
            att_ixg_total = pd.to_numeric(
                ixg_idx["individual_xG_total_5v5"].reindex(att_pa.index),
                errors="coerce",
            ).fillna(0.0)
        att_toi = pd.to_numeric(att_pa["toi_5v5_min"], errors="coerce")
        att_pa["individual_xG_per_60"] = np.where(
            att_toi > 0.0,
            att_ixg_total.to_numpy(dtype=np.float64) * 60.0 / att_toi.to_numpy(dtype=np.float64),
            np.nan,
        )
        base["individual_xG_per_60"] = _reindexed(att_pa, "individual_xG_per_60")
    elif "individual_xG_per_60" in att_pa.columns:
        base["individual_xG_per_60"] = _reindexed(att_pa, "individual_xG_per_60")
    else:
        base["individual_xG_per_60"] = np.nan

    # Raw input signals on unified tenure row.
    base["O_i_ml_mean"] = _reindexed(att_ml, "O_i_ml_mean")
    base["O_i_ml_share_mean"] = _reindexed(att_ml, "O_i_ml_share_mean")
    base["O_i_heur_mean"] = _reindexed(att_ml, "O_i_heur_mean").combine_first(
        _reindexed(att_ps, "O_i_heur_mean")
    )
    base["O_i_heur_share_mean"] = _reindexed(att_ml, "O_i_heur_share_mean")
    base["on_ice_xGF_per_60"] = _reindexed(att_pa, "on_ice_xG_per_60")
    base["on_ice_O_attack_ml_mean"] = _reindexed(att_ml, "on_ice_O_attack_ml_mean")
    base["B_i_shootable_oz_att"] = _reindexed(att_ps, "B_i_shootable_oz_mean")
    base["on_ice_xGA_per_60"] = _reindexed(def_pa, "on_ice_xG_per_60")
    base["on_ice_B_attack_ipw_c03_def"] = _reindexed(def_pw, "on_ice_B_attack_ipw_c03")
    base["B_i_shootable_oz_def"] = _reindexed(def_ps, "B_i_shootable_oz_mean")

    # Initialize output columns.
    for col in (
        "finishing_z",
        "finishing_pct",
        "play_driving_z",
        "play_driving_pct",
        "defense_z",
        "defense_pct",
        "overall_z",
        "overall_pct",
    ):
        base[col] = np.nan
    base["position_rank"] = pd.Series(pd.NA, index=idx, dtype="Int64")

    # Score Forwards ("F") and Defensemen ("D") strictly within their own peer group.
    for pos_group in ("F", "D"):
        pos_mask = base["position_group"] == pos_group
        if not np.any(pos_mask):
            continue
        sub = base.loc[pos_mask].copy()
        q_mask = sub["is_qualified"]

        def _shrink_col(col_name: str, count_col: str) -> pd.Series:
            prior = _qualified_prior_mean(sub[col_name], q_mask)
            return _eb_shrink(sub[col_name], sub[count_col], prior, k=eb_k)

        # EB-shrink goal-conditioned tracking metrics before z-scoring (do NOT shrink all-play xG/60 rates).
        o_ml_eb = _shrink_col("O_i_ml_mean", "n_goals_for")
        o_share_eb = _shrink_col("O_i_ml_share_mean", "n_goals_for")
        o_heur_eb = _shrink_col("O_i_heur_mean", "n_goals_for")
        o_heur_share_eb = _shrink_col("O_i_heur_share_mean", "n_goals_for")
        on_ice_o_ml_eb = _shrink_col("on_ice_O_attack_ml_mean", "n_goals_for")
        b_att_eb = _shrink_col("B_i_shootable_oz_att", "n_goals_for")
        ipw_def_eb = _shrink_col("on_ice_B_attack_ipw_c03_def", "n_goals_against")
        b_def_eb = _shrink_col("B_i_shootable_oz_def", "n_goals_against")

        # Finishing Threat: 50% ixG/60 + 30% O_i_ml_eb + 20% O_i_ml_share_eb
        # (falls back to 60% O_i_ml_eb + 40% O_i_ml_share_eb when ixG/60 is unavailable,
        # and to heuristic O_i when ML columns are missing).
        z_ixg = zscore_series(sub["individual_xG_per_60"], fit_mask=q_mask).clip(-3.0, 3.0)
        z_ml_o = zscore_series(o_ml_eb, fit_mask=q_mask).clip(-3.0, 3.0)
        z_heur_o = zscore_series(o_heur_eb, fit_mask=q_mask).clip(-3.0, 3.0)
        z_ml_share = zscore_series(o_share_eb, fit_mask=q_mask).clip(-3.0, 3.0)
        z_heur_share = zscore_series(o_heur_share_eb, fit_mask=q_mask).clip(-3.0, 3.0)

        o_primary_z = z_ml_o.combine_first(z_heur_o)
        o_share_z = z_ml_share.combine_first(z_heur_share)
        if z_ixg.notna().any():
            fin_terms = pd.DataFrame(
                {"ixg_z": z_ixg, "o_primary_z": o_primary_z, "o_share_z": o_share_z},
                index=sub.index,
            )
            fin_weights = {
                "ixg_z": (0.50, False),
                "o_primary_z": (0.30, False),
                "o_share_z": (0.20, False),
            }
        else:
            fin_terms = pd.DataFrame(
                {"o_primary_z": o_primary_z, "o_share_z": o_share_z},
                index=sub.index,
            )
            fin_weights = {"o_primary_z": (0.60, False), "o_share_z": (0.40, False)}
        fin_z = _renormalized_blend(fin_terms, fin_weights, standardize=False).clip(-3.0, 3.0)

        # Play Driving & Space: 40% on_ice_xGF_per_60 + 35% on_ice_O_attack_ml_eb + 25% B_att_eb.
        pd_terms = pd.DataFrame(
            {
                "xgf60_z": zscore_series(sub["on_ice_xGF_per_60"], fit_mask=q_mask).clip(-3.0, 3.0),
                "oice_ml_z": zscore_series(on_ice_o_ml_eb, fit_mask=q_mask).clip(-3.0, 3.0),
                "b_att_z": zscore_series(b_att_eb, fit_mask=q_mask).clip(-3.0, 3.0),
            },
            index=sub.index,
        )
        pd_z = _renormalized_blend(
            pd_terms,
            {"xgf60_z": (0.40, False), "oice_ml_z": (0.35, False), "b_att_z": (0.25, False)},
            standardize=False,
        ).clip(-3.0, 3.0)

        # Defensive Prevention: 50% on_ice_xGA_per_60 (inv) + 25% ipw_def_eb (inv) + 25% B_def_eb.
        def_terms = pd.DataFrame(
            {
                "xga60_z": zscore_series(
                    sub["on_ice_xGA_per_60"], invert=True, fit_mask=q_mask
                ).clip(-3.0, 3.0),
                "ipw_def_z": zscore_series(ipw_def_eb, invert=True, fit_mask=q_mask).clip(
                    -3.0, 3.0
                ),
                "b_def_z": zscore_series(b_def_eb, fit_mask=q_mask).clip(-3.0, 3.0),
            },
            index=sub.index,
        )
        def_z = _renormalized_blend(
            def_terms,
            {"xga60_z": (0.50, False), "ipw_def_z": (0.25, False), "b_def_z": (0.25, False)},
            standardize=False,
        ).clip(-3.0, 3.0)

        pillar_df = pd.DataFrame(
            {"finishing_z": fin_z, "play_driving_z": pd_z, "defense_z": def_z},
            index=sub.index,
        )
        overall_weights = (
            {"finishing_z": (0.35, False), "play_driving_z": (0.40, False), "defense_z": (0.25, False)}
            if pos_group == "F"
            else {
                "finishing_z": (0.10, False),
                "play_driving_z": (0.35, False),
                "defense_z": (0.55, False),
            }
        )
        ov_z = _renormalized_blend(pillar_df, overall_weights, standardize=False)

        base.loc[pos_mask, "finishing_z"] = fin_z
        base.loc[pos_mask, "play_driving_z"] = pd_z
        base.loc[pos_mask, "defense_z"] = def_z
        base.loc[pos_mask, "overall_z"] = ov_z

        base.loc[pos_mask, "finishing_pct"] = map_to_empirical_percentile(
            fin_z, q_mask, higher_is_better=True
        )
        base.loc[pos_mask, "play_driving_pct"] = map_to_empirical_percentile(
            pd_z, q_mask, higher_is_better=True
        )
        base.loc[pos_mask, "defense_pct"] = map_to_empirical_percentile(
            def_z, q_mask, higher_is_better=True
        )
        ov_pct = map_to_empirical_percentile(ov_z, q_mask, higher_is_better=True)
        base.loc[pos_mask, "overall_pct"] = ov_pct

        q_ov = ov_pct[q_mask]
        if q_ov.notna().any():
            ranks = q_ov.rank(method="min", ascending=False).astype("Int64")
            base.loc[ranks.index, "position_rank"] = ranks

    base["role_badge"] = [assign_player_role_badge(row) for _, row in base.iterrows()]
    base["scouting_blurb"] = [_build_player_blurb(row) for _, row in base.iterrows()]

    col_order = [
        "player_id",
        "player_name",
        "position_code",
        "position_group",
        "team_id",
        "team_abbrev",
        "toi_5v5_min",
        "n_goals_for",
        "n_goals_against",
        "n_goals_total",
        "ess_att",
        "ess_def",
        "is_qualified",
        "confidence_tier",
        "overall_pct",
        "position_rank",
        "finishing_pct",
        "play_driving_pct",
        "defense_pct",
        "overall_z",
        "finishing_z",
        "play_driving_z",
        "defense_z",
        "O_i_ml_mean",
        "O_i_ml_share_mean",
        "O_i_heur_mean",
        "individual_xG_per_60",
        "on_ice_xGF_per_60",
        "on_ice_O_attack_ml_mean",
        "B_i_shootable_oz_att",
        "on_ice_xGA_per_60",
        "on_ice_B_attack_ipw_c03_def",
        "B_i_shootable_oz_def",
        "role_badge",
        "scouting_blurb",
    ]
    out = base[col_order].reset_index(drop=True).sort_values(
        ["position_group", "is_qualified", "overall_pct", "toi_5v5_min", "player_id"],
        ascending=[True, False, False, False, True],
    )
    out = out.reset_index(drop=True)
    out.attrs["thresholds"] = thresholds
    return out


__all__ = [
    "DEFAULT_NHL_TEAM_ABBREVS",
    "TARGET_STRATUM",
    "assign_player_role_badge",
    "assign_team_style_badge",
    "build_player_strength_5v5",
    "build_team_strength_5v5",
    "compute_player_thresholds",
    "map_to_empirical_percentile",
    "percentile_rank_0_100",
    "weighted_z_blend",
    "zscore_series",
]
