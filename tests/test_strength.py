"""Unit and artifact tests for the 0-100 5v5 relative strength ratings module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ice_control.aggregation.strength import (
    _eb_shrink,
    _load_individual_xg_5v5,
    build_player_strength_5v5,
    build_team_strength_5v5,
    compute_player_thresholds,
    map_to_empirical_percentile,
    percentile_rank_0_100,
    weighted_z_blend,
    zscore_series,
)


def test_helpers_zscore_blend_and_percentiles() -> None:
    """Verify standardization, zero-variance handling, renormalized blend, and percentiles."""
    s = pd.Series([10.0, 20.0, 30.0, np.nan])
    z = zscore_series(s)
    assert np.isclose(z.iloc[0], -1.224744871391589)
    assert np.isclose(z.iloc[1], 0.0)
    assert np.isclose(z.iloc[2], 1.224744871391589)
    assert np.isnan(z.iloc[3])

    z_inv = zscore_series(s, invert=True)
    assert np.allclose(z_inv.dropna(), -z.dropna())

    const_s = pd.Series([5.0, 5.0, np.nan])
    z_const = zscore_series(const_s)
    assert list(z_const.iloc[:2]) == [0.0, 0.0]
    assert np.isnan(z_const.iloc[2])

    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, np.nan],
            "b": [10.0, np.nan, 30.0, np.nan],
        }
    )
    blended = weighted_z_blend(df, {"a": (0.7, False), "b": (0.3, True)})
    # Row 1 only has `a`, so it renormalizes to z(a)[1] = 0.0; row 3 has all NaNs.
    assert np.isclose(blended.iloc[1], 0.0)
    assert np.isnan(blended.iloc[3])
    # Row 0 has a=-1.2247, b=+1.0 (inverted -1.0 -> +1.0) => 0.7*(-1.2247)+0.3*(+1.0).
    expected_row0 = 0.7 * (-1.224744871391589) + 0.3 * 1.0
    assert np.isclose(blended.iloc[0], expected_row0)

    pct = percentile_rank_0_100(pd.Series([10.0, 20.0, 30.0, np.nan]))
    assert np.allclose(pct.iloc[:3], [0.0, 50.0, 100.0])
    assert np.isnan(pct.iloc[3])

    pct_inv = percentile_rank_0_100(pd.Series([10.0, 20.0, 30.0]), higher_is_better=False)
    assert np.allclose(pct_inv, [100.0, 50.0, 0.0])

    single = percentile_rank_0_100(pd.Series([42.0, np.nan]))
    assert single.iloc[0] == 50.0
    assert np.isnan(single.iloc[1])

    ref_s = pd.Series([10.0, 20.0, 30.0, 5.0, 25.0, 40.0])
    ref_mask = pd.Series([True, True, True, False, False, False])
    mapped = map_to_empirical_percentile(ref_s, ref_mask)
    assert np.allclose(mapped.iloc[:3], [0.0, 50.0, 100.0])
    assert mapped.iloc[3] == 0.0
    assert 50.0 < mapped.iloc[4] < 100.0
    assert mapped.iloc[5] == 100.0


def test_synthetic_team_strength_volume_machine_and_defense_inversion() -> None:
    """Verify team pivoting, defense inversion, Volume Machine badge, and skater vs total split."""
    # Teams:
    # 12 (CAR): elite offense & defense, bad goaltending -> Volume Machine, skater > total pct
    # 26 (LAK): average offense, strong defense, elite goaltending -> total > skater pct
    # 22 (EDM): strong offense, leaky defense, weak goaltending -> Run-and-Gun
    # 16 (CHI): weak offense, weak defense, bad goaltending -> Leaky Coverage
    # 24 (ANA): weak offense, bad defense, elite goaltending -> Goalie-Carried
    teams = [
        (12, "CAR", 3.10, 0.98, 2.15, 0.70, -25.0, -12.0, 2.55, 2.80),
        (26, "LAK", 2.95, 0.94, 2.20, 0.72, +35.0, +10.0, 1.85, 2.60),
        (9, "OTT", 2.55, 0.86, 2.50, 0.85, +2.0, 0.0, 2.45, 2.55),
        (24, "ANA", 2.10, 0.74, 2.85, 0.95, +32.0, +2.0, 2.40, 2.15),
        (22, "EDM", 3.20, 1.00, 2.95, 0.99, -5.0, -8.0, 2.95, 2.75),
        (16, "CHI", 2.00, 0.70, 3.10, 1.04, -8.0, -5.0, 3.15, 1.90),
    ]

    ts_rows, ta_rows, tml_rows, tw_rows = [], [], [], []
    for tid, abbrev, xgf, exp_f, xga, exp_a, gsax, gf_vs_xgf, ga60, gf60 in teams:
        for role, cov in (("goals_for", 0.75), ("goals_against", 0.72)):
            ts_rows.append(
                {
                    "team_id": tid,
                    "role": role,
                    "stratum": "5v5_goalies",
                    "coverage_fraction": cov,
                    "meets_min_support": True,
                }
            )
            tml_rows.append(
                {
                    "team_id": tid,
                    "role": role,
                    "stratum": "5v5_goalies",
                    "O_attack_ml_mean": 0.09 if role == "goals_for" else 0.08,
                }
            )
        ta_rows.append(
            {
                "team_id": tid,
                "role": "goals_for",
                "goals_per_60_5v5": gf60,
                "pbp_xG_per_60_5v5": xgf,
                "pbp_goals_vs_xG": gf_vs_xgf,
            }
        )
        ta_rows.append(
            {
                "team_id": tid,
                "role": "goals_against",
                "goals_per_60_5v5": ga60,
                "pbp_xG_per_60_5v5": xga,
                "pbp_goals_vs_xG": gsax,
            }
        )
        tw_rows.append(
            {
                "team_id": tid,
                "team_abbrev": abbrev,
                "role": "goals_for",
                "stratum": "5v5_goalies",
                "exposure_coupled_B_oz_ps_own": exp_f,
            }
        )
        tw_rows.append(
            {
                "team_id": tid,
                "team_abbrev": abbrev,
                "role": "goals_against",
                "stratum": "5v5_goalies",
                "exposure_coupled_B_oz_ps_own": exp_a,
            }
        )

    out = build_team_strength_5v5(
        pd.DataFrame(ts_rows),
        pd.DataFrame(ta_rows),
        pd.DataFrame(tml_rows),
        pd.DataFrame(tw_rows),
    )

    assert len(out) == 6
    pct_cols = [c for c in out.columns if c.endswith("_pct")]
    for c in pct_cols:
        assert ((out[c] >= 0.0) & (out[c] <= 100.0)).all()

    by_abbrev = out.set_index("team_abbrev")
    # Defense inversion: lowest xGA/60 & exp_coupled_against (CAR) gets 100.0 defense_pct.
    assert by_abbrev.loc["CAR", "defense_pct"] == 100.0
    assert by_abbrev.loc["CHI", "defense_pct"] == 0.0

    # CAR gets Volume Machine and higher overall_skater_pct than overall_total_pct.
    assert by_abbrev.loc["CAR", "style_badge"] == "Volume Machine"
    assert by_abbrev.loc["CAR", "overall_skater_pct"] > by_abbrev.loc["CAR", "overall_total_pct"]
    # LAK gets boosted by goaltending: overall_total_pct > overall_skater_pct.
    assert by_abbrev.loc["LAK", "overall_total_pct"] > by_abbrev.loc["LAK", "overall_skater_pct"]
    assert by_abbrev.loc["EDM", "style_badge"] == "Run-and-Gun"
    assert by_abbrev.loc["ANA", "style_badge"] == "Goalie-Carried"
    assert "CAR ranks" in by_abbrev.loc["CAR", "scouting_blurb"]


def test_synthetic_player_strength_positions_tenures_and_missing_ipw() -> None:
    """Verify F vs D separation, goalie exclusion, traded tenures, tiers, and missing IPW."""
    # Players:
    # 1: Goalie (must be excluded)
    # 101: Star F (team 12) High tier
    # 102: Depth F (team 12) Medium tier
    # 103: Traded F on team 6 (Medium) AND team 13 (Low, <300 TOI & missing IPW!)
    # 104: Qualified F (team 9) with missing ML -> heuristic fallback
    # 201: Elite D (team 22) High tier
    # 202: Shutdown D (team 13) High tier
    # 203: Depth D (team 16) Medium tier
    # 204: Low-TOI callup D (team 16, 150 min) -> Low tier, mapped via searchsorted
    skaters = [
        # (pid, name, pos, is_g, tid, toi, gf_n, ga_n, oml, osh, oheur, xgf60, oice_ml, batt, xga60, ipw_def, bdef)
        (1, "Goalie Guy", "G", True, 12, 2000.0, 0, 80, np.nan, np.nan, np.nan, 2.5, np.nan, 0.0, 2.2, 0.023, 0.0),
        (101, "Star Forward", "C", False, 12, 900.0, 40, 25, 0.020, 0.22, 0.015, 3.4, 0.090, 0.0060, 2.1, 0.022, 0.0065),
        (102, "Depth Forward", "L", False, 12, 350.0, 15, 12, 0.005, 0.08, 0.004, 2.1, 0.070, 0.0040, 2.8, 0.025, 0.0050),
        (103, "Traded Forward", "R", False, 6, 450.0, 20, 15, 0.012, 0.14, 0.009, 2.7, 0.080, 0.0050, 2.5, 0.024, 0.0058),
        (103, "Traded Forward", "R", False, 13, 180.0, 6, 6, 0.014, 0.16, 0.010, 2.9, 0.082, 0.0052, 2.4, np.nan, 0.0060),
        (104, "Fallback Forward", "C", False, 9, 600.0, 22, 20, np.nan, np.nan, 0.011, 2.6, 0.078, 0.0048, 2.4, 0.0235, 0.0059),
        (201, "Elite D", "D", False, 22, 1200.0, 45, 35, 0.010, 0.13, 0.007, 3.1, 0.084, 0.0050, 2.2, 0.0225, 0.0070),
        (202, "Shutdown D", "D", False, 13, 1000.0, 25, 30, 0.004, 0.06, 0.003, 2.4, 0.075, 0.0042, 1.9, 0.0215, 0.0075),
        (203, "Depth D", "D", False, 16, 360.0, 12, 15, 0.002, 0.04, 0.002, 1.9, 0.068, 0.0035, 3.1, 0.0260, 0.0048),
        (204, "Callup D", "D", False, 16, 150.0, 4, 6, 0.001, 0.03, 0.001, 1.5, 0.065, 0.0030, 3.4, 0.0270, 0.0045),
    ]

    ps_rows, pa_rows, pml_rows, pw_rows = [], [], [], []
    for (
        pid, name, pos, is_g, tid, toi, gf_n, ga_n,
        oml, osh, oheur, xgf60, oice_ml, batt, xga60, ipw_def, bdef,
    ) in skaters:
        pa_rows.append(
            {
                "player_id": pid,
                "player_name": name,
                "position_code": pos,
                "is_goalie": is_g,
                "team_id": tid,
                "role": "attacking_buildup",
                "toi_5v5_min": toi,
                "on_ice_xG_per_60": xgf60,
            }
        )
        pa_rows.append(
            {
                "player_id": pid,
                "player_name": name,
                "position_code": pos,
                "is_goalie": is_g,
                "team_id": tid,
                "role": "defending_buildup",
                "toi_5v5_min": toi,
                "on_ice_xG_per_60": xga60,
            }
        )
        ps_rows.append(
            {
                "player_id": pid,
                "player_name": name,
                "position_code": pos,
                "is_goalie": is_g,
                "team_id": tid,
                "role": "attacking_buildup",
                "stratum": "5v5_goalies",
                "n_goals": gf_n,
                "B_i_shootable_oz_mean": batt,
                "O_i_heur_mean": oheur,
            }
        )
        ps_rows.append(
            {
                "player_id": pid,
                "player_name": name,
                "position_code": pos,
                "is_goalie": is_g,
                "team_id": tid,
                "role": "defending_buildup",
                "stratum": "5v5_goalies",
                "n_goals": ga_n,
                "B_i_shootable_oz_mean": bdef,
                "O_i_heur_mean": np.nan,
            }
        )
        if not is_g:
            pml_rows.append(
                {
                    "player_id": pid,
                    "player_name": name,
                    "position_code": pos,
                    "is_goalie": False,
                    "team_id": tid,
                    "role": "attacking_buildup",
                    "stratum": "5v5_goalies",
                    "O_i_ml_mean": oml,
                    "O_i_ml_share_mean": osh,
                    "on_ice_O_attack_ml_mean": oice_ml,
                    "O_i_heur_mean": oheur,
                }
            )
            pw_rows.append(
                {
                    "player_id": pid,
                    "player_name": name,
                    "position_code": pos,
                    "team_id": tid,
                    "role": "attacking_buildup",
                    "stratum": "5v5_goalies",
                    "ess_ipw_c03": float(gf_n) * 0.7,
                    "on_ice_B_attack_ipw_c03": 0.024,
                }
            )
            pw_rows.append(
                {
                    "player_id": pid,
                    "player_name": name,
                    "position_code": pos,
                    "team_id": tid,
                    "role": "defending_buildup",
                    "stratum": "5v5_goalies",
                    "ess_ipw_c03": float(ga_n) * 0.7,
                    "on_ice_B_attack_ipw_c03": ipw_def,
                }
            )

    out = build_player_strength_5v5(
        pd.DataFrame(ps_rows),
        pd.DataFrame(pa_rows),
        pd.DataFrame(pml_rows),
        pd.DataFrame(pw_rows),
    )

    # Goalie excluded; 9 skater-team tenures remain.
    assert 1 not in set(out["player_id"])
    assert len(out) == 9

    # Traded player 103 stays as 2 separate rows (BOS=6 and FLA=13).
    p103 = out[out["player_id"] == 103].set_index("team_id")
    assert set(p103.index) == {6, 13}
    assert p103.loc[6, "confidence_tier"] == "Medium"
    assert p103.loc[13, "confidence_tier"] == "Low"
    assert not bool(p103.loc[13, "is_qualified"])
    # Missing IPW on (103, 13) still yields finite defense_pct and overall_pct via renormalization.
    assert np.isfinite(p103.loc[13, "defense_pct"])
    assert np.isfinite(p103.loc[13, "overall_pct"])

    # Heuristic fallback works for player 104 when ML columns are NaN.
    p104 = out[out["player_id"] == 104].iloc[0]
    assert np.isfinite(p104["finishing_pct"])
    assert p104["confidence_tier"] == "High"

    # Separate F vs D percentiles: both groups have a 100.0 and 0.0 qualified skater.
    q_f = out[(out["position_group"] == "F") & out["is_qualified"]]
    q_d = out[(out["position_group"] == "D") & out["is_qualified"]]
    assert np.isclose(q_f["overall_pct"].max(), 100.0)
    assert np.isclose(q_f["overall_pct"].min(), 0.0)
    assert np.isclose(q_d["overall_pct"].max(), 100.0)
    assert np.isclose(q_d["overall_pct"].min(), 0.0)

    # Callup D (204) is Low confidence and clamped to [0, 100].
    p204 = out[out["player_id"] == 204].iloc[0]
    assert p204["confidence_tier"] == "Low"
    assert 0.0 <= p204["overall_pct"] <= 100.0


def test_full_season_strength_artifacts_sanity() -> None:
    """Verify full-season outputs under outputs/strength/ meet structural invariants."""
    out_dir = Path("outputs/strength")
    team_path = out_dir / "team_strength_5v5.parquet"
    player_path = out_dir / "player_strength_5v5.parquet"
    summary_path = out_dir / "strength_summary.json"
    if not team_path.exists():
        pytest.skip("Full-season strength artifacts not built yet.")

    team_df = pd.read_parquet(team_path)
    assert len(team_df) == 32
    assert team_df["team_id"].nunique() == 32
    assert team_df["team_abbrev"].nunique() == 32
    for col in (
        "offense_pct",
        "defense_pct",
        "goaltending_pct",
        "finishing_pct",
        "gt_fin_pct",
        "overall_skater_pct",
        "overall_total_pct",
    ):
        assert np.isfinite(team_df[col]).all()
        assert ((team_df[col] >= 0.0) & (team_df[col] <= 100.0)).all()
    car = team_df[team_df["team_abbrev"] == "CAR"].iloc[0]
    assert car["style_badge"] == "Volume Machine"

    player_df = pd.read_parquet(player_path)
    assert not (player_df["position_code"] == "G").any()
    assert set(player_df["position_group"].unique()) == {"F", "D"}
    qual = player_df[player_df["is_qualified"]]
    assert len(qual) > 400
    for col in ("overall_pct", "play_driving_pct", "defense_pct"):
        assert np.isfinite(qual[col]).all()
        assert ((qual[col] >= 0.0) & (qual[col] <= 100.0)).all()
    # Finishing can be NaN only if a qualified player had 0 attacking goals; finite entries stay in [0, 100].
    fin_valid = qual["finishing_pct"].dropna()
    assert ((fin_valid >= 0.0) & (fin_valid <= 100.0)).all()
    assert "individual_xG_per_60" in player_df.columns
    for z_col in ("finishing_z", "play_driving_z", "defense_z"):
        z_vals = player_df[z_col].dropna()
        assert ((z_vals >= -3.0) & (z_vals <= 3.0)).all()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_teams"] == 32
    assert len(summary["top_5_teams"]) == 5
    assert len(summary["bottom_5_teams"]) == 5
    assert len(summary["top_5_qualified_forwards"]) == 5
    assert len(summary["top_5_qualified_defensemen"]) == 5
    assert summary["carolina_check"]["team_abbrev"] == "CAR"
    assert summary["thresholds"]["season_fraction"] == 1.0
    assert summary["thresholds"]["high_toi_min"] == 500


def test_eb_shrink_winsorization_side_gating_and_ixg_blending(tmp_path: Path) -> None:
    """Verify EB shrinkage, [-3, +3] winsorization, side goal gating, and ixG/60 blend."""
    # 1. _eb_shrink direct behavior
    shrunk = _eb_shrink(pd.Series([0.10, np.nan]), pd.Series([15.0, 5.0]), prior_mean=0.02, k=15.0)
    assert np.isclose(shrunk.iloc[0], (15.0 * 0.10 + 15.0 * 0.02) / 30.0)
    assert np.isclose(shrunk.iloc[1], 0.02)
    all_nan = _eb_shrink(pd.Series([np.nan, np.nan]), pd.Series([5.0, 10.0]), prior_mean=0.02)
    assert all_nan.isna().all()

    # 2. Season-scaled thresholds
    th_partial = compute_player_thresholds(
        pd.DataFrame({"stratum": ["5v5_goalies"], "toi_5v5_min": [1680.0]})
    )
    assert np.isclose(th_partial["season_fraction"], 0.42)
    assert th_partial["high_toi_min"] == 200
    assert th_partial["qual_toi_min"] == 125
    assert th_partial["min_include_toi"] == 40

    # 3. Synthetic cohort with:
    # - 15 baseline qualified F so an extreme outlier F gets z > 3 before winsorization
    # - 1 one-sided F (30 GF, 4 GA -> fails full-season n_goals_against >= 8!)
    # - 1 small-GF F (5 GF, 15 GA -> shrunk strongly toward peer prior)
    # - 1 zero-shot F with 5v5 TOI -> individual_xG_per_60 == 0.0
    ps_rows, pa_rows, pml_rows, pw_rows = [], [], [], []
    shots_rows = []
    for idx in range(15):
        pid = 500 + idx
        val_o = 0.010 + idx * 0.0005
        val_sh = 0.12 + idx * 0.003
        xgf = 2.4 + idx * 0.03
        xga = 2.4 - idx * 0.02
        ps_rows.extend([
            {"player_id": pid, "player_name": f"Peer {idx}", "position_code": "C", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "stratum": "5v5_goalies", "n_goals": 25, "B_i_shootable_oz_mean": 0.005 + idx * 0.0001, "O_i_heur_mean": val_o},
            {"player_id": pid, "player_name": f"Peer {idx}", "position_code": "C", "is_goalie": False, "team_id": 12, "role": "defending_buildup", "stratum": "5v5_goalies", "n_goals": 25, "B_i_shootable_oz_mean": 0.006, "O_i_heur_mean": np.nan},
        ])
        pa_rows.extend([
            {"player_id": pid, "player_name": f"Peer {idx}", "position_code": "C", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "toi_5v5_min": 600.0, "on_ice_xG_per_60": xgf},
            {"player_id": pid, "player_name": f"Peer {idx}", "position_code": "C", "is_goalie": False, "team_id": 12, "role": "defending_buildup", "toi_5v5_min": 600.0, "on_ice_xG_per_60": xga},
        ])
        pml_rows.append({"player_id": pid, "player_name": f"Peer {idx}", "position_code": "C", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "stratum": "5v5_goalies", "O_i_ml_mean": val_o, "O_i_ml_share_mean": val_sh, "on_ice_O_attack_ml_mean": 0.080, "O_i_heur_mean": val_o, "O_i_heur_share_mean": val_sh})
        pw_rows.extend([
            {"player_id": pid, "player_name": f"Peer {idx}", "position_code": "C", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "stratum": "5v5_goalies", "ess_ipw_c03": 18.0, "on_ice_B_attack_ipw_c03": 0.024},
            {"player_id": pid, "player_name": f"Peer {idx}", "position_code": "C", "is_goalie": False, "team_id": 12, "role": "defending_buildup", "stratum": "5v5_goalies", "ess_ipw_c03": 18.0, "on_ice_B_attack_ipw_c03": 0.023 + idx * 0.0001},
        ])
        shots_rows.append({"stratum": "5v5_goalies", "xg": 5.0 + idx * 0.2, "shooting_player_id": pid, "shooting_team_id": 12})

    # Extreme outlier qualified F (pid 901): huge O_i_ml, O_i_ml_share, and ixG -> triggers [-3, +3] clip
    # One-sided F (pid 902): 30 GF, 4 GA, 550 min -> total 34 >= 25, but GA 4 < 8 -> NOT qualified (Low)
    # Zero-shot low-GF F (pid 903): 5 GF, 15 GA, 350 min, 0 shots in shot_attempts -> ixG/60 == 0.0, shrunk O_i
    specials = [
        (901, "Outlier Star", 600.0, 40, 20, 0.250, 0.90, 9.0, 2.0, 25.0),
        (902, "One Sided", 550.0, 30, 4, 0.020, 0.20, 2.8, 2.5, 6.0),
        (903, "Zero Shot", 350.0, 5, 15, 0.060, 0.50, 2.4, 2.5, None),
    ]
    for pid, name, toi, gf_n, ga_n, oml, osh, xgf, xga, tot_xg in specials:
        ps_rows.extend([
            {"player_id": pid, "player_name": name, "position_code": "L", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "stratum": "5v5_goalies", "n_goals": gf_n, "B_i_shootable_oz_mean": 0.006, "O_i_heur_mean": oml},
            {"player_id": pid, "player_name": name, "position_code": "L", "is_goalie": False, "team_id": 12, "role": "defending_buildup", "stratum": "5v5_goalies", "n_goals": ga_n, "B_i_shootable_oz_mean": 0.006, "O_i_heur_mean": np.nan},
        ])
        pa_rows.extend([
            {"player_id": pid, "player_name": name, "position_code": "L", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "toi_5v5_min": toi, "on_ice_xG_per_60": xgf},
            {"player_id": pid, "player_name": name, "position_code": "L", "is_goalie": False, "team_id": 12, "role": "defending_buildup", "toi_5v5_min": toi, "on_ice_xG_per_60": xga},
        ])
        pml_rows.append({"player_id": pid, "player_name": name, "position_code": "L", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "stratum": "5v5_goalies", "O_i_ml_mean": oml, "O_i_ml_share_mean": osh, "on_ice_O_attack_ml_mean": 0.085, "O_i_heur_mean": oml, "O_i_heur_share_mean": osh})
        pw_rows.extend([
            {"player_id": pid, "player_name": name, "position_code": "L", "is_goalie": False, "team_id": 12, "role": "attacking_buildup", "stratum": "5v5_goalies", "ess_ipw_c03": 15.0, "on_ice_B_attack_ipw_c03": 0.024},
            {"player_id": pid, "player_name": name, "position_code": "L", "is_goalie": False, "team_id": 12, "role": "defending_buildup", "stratum": "5v5_goalies", "ess_ipw_c03": 15.0, "on_ice_B_attack_ipw_c03": 0.0235},
        ])
        if tot_xg is not None:
            shots_rows.append({"stratum": "5v5_goalies", "xg": tot_xg, "shooting_player_id": pid, "shooting_team_id": 12})

    # Write shot_attempts_scored.parquet in tmp_path
    pd.DataFrame(shots_rows).to_parquet(tmp_path / "shot_attempts_scored.parquet", index=False)
    ixg_loaded = _load_individual_xg_5v5(tmp_path)
    assert ixg_loaded is not None
    assert len(ixg_loaded) == 17  # 15 peers + 901 + 902 (903 took 0 shots)

    out = build_player_strength_5v5(
        pd.DataFrame(ps_rows),
        pd.DataFrame(pa_rows),
        pd.DataFrame(pml_rows),
        pd.DataFrame(pw_rows),
        allplay_dir=tmp_path,
    )
    by_id = out.set_index("player_id")
    # Winsorization caps Outlier Star pillar z-scores at <= 3.0
    assert by_id.loc[901, "finishing_z"] <= 3.0
    assert by_id.loc[901, "play_driving_z"] <= 3.0
    assert by_id.loc[901, "defense_z"] <= 3.0
    # One-sided player (30 GF, 4 GA) fails side minimum -> not qualified & Low confidence
    assert not bool(by_id.loc[902, "is_qualified"])
    assert by_id.loc[902, "confidence_tier"] == "Low"
    # Zero-shot player gets individual_xG_per_60 == 0.0 and shrinks below Outlier despite raw O_i_ml=0.060
    assert np.isclose(by_id.loc[903, "individual_xG_per_60"], 0.0)
    assert by_id.loc[903, "finishing_z"] < by_id.loc[901, "finishing_z"]
    # When allplay_dir has no shot_attempts_scored.parquet, individual_xG_per_60 is NaN and 60/40 fallback runs
    empty_dir = tmp_path / "no_shots"
    empty_dir.mkdir()
    out_no_shots = build_player_strength_5v5(
        pd.DataFrame(ps_rows),
        pd.DataFrame(pa_rows),
        pd.DataFrame(pml_rows),
        pd.DataFrame(pw_rows),
        allplay_dir=empty_dir,
    )
    assert out_no_shots["individual_xG_per_60"].isna().all()
    assert np.isfinite(out_no_shots["finishing_z"]).all()
