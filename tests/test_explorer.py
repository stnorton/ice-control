"""Unit and artifact tests for the interactive Goal Explorer (Step 10a)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ice_control.control import build_rink_grid
from ice_control.explorer import (
    POPULATION_LABEL,
    build_explorer_payload,
    build_goal_explorer,
    player_last_name_key,
    render_explorer_html,
)

ROOT = Path(__file__).resolve().parents[1]
EXPLORER_DIR = ROOT / "outputs" / "explorer"

_EMBED_RE = re.compile(
    r'<script id="explorer-data" type="application/json">(.*?)</script>',
    re.DOTALL,
)


def _extract_embedded_payload(html_text: str) -> dict:
    match = _EMBED_RE.search(html_text)
    assert match is not None, "Could not locate embedded explorer-data script block"
    raw_json = match.group(1)
    assert "</script>" not in raw_json.lower()
    data = json.loads(raw_json)
    if data.get("seasons") and data.get("default_season") in data["seasons"]:
        assert "goals" not in data, "Embedded HTML JSON should not duplicate default-season goals"
        hydrated = dict(data)
        hydrated.update(data["seasons"][data["default_season"]])
        return hydrated
    return data


def _write_synthetic_cohort(tmp_path: Path) -> tuple[Path, Path]:
    pilot_dir = tmp_path / "pilot"
    analysis_dir = pilot_dir / "analysis"
    agg_dir = tmp_path / "agg"
    analysis_dir.mkdir(parents=True)
    agg_dir.mkdir(parents=True)

    goal_audit = pd.DataFrame(
        [
            {
                "season": "20242025",
                "game_id": 2024029999,
                "event_id": 101,
                "period": 2,
                "period_type": "REG",
                "time_in_period": "10:00",
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "shot_type": "wrist",
                "scoring_player_id": 1001,
                "shooting_team_id": 9,
                "home_team_id": 9,
                "away_team_id": 14,
                "home_score_pre": 1,
                "away_score_pre": 0,
                "observed_buildup_seconds": 1.0,
                "selection_tags": ["even_strength"],
                "selected_for_review": True,
                "quality_status": "ready",
            },
            {
                "season": "20242025",
                "game_id": 2024029999,
                "event_id": 202,
                "period": 2,
                "period_type": "REG",
                "time_in_period": "12:00",
                "situation": "even_strength",
                "situation_code": "1551",
                "empty_net": False,
                "shot_type": "snap",
                "scoring_player_id": 1002,
                "shooting_team_id": 14,
                "home_team_id": 9,
                "away_team_id": 14,
                "home_score_pre": 1,
                "away_score_pre": 0,
                "observed_buildup_seconds": 1.0,
                "selection_tags": ["even_strength"],
                "selected_for_review": False,
                "quality_status": "ready",
            },
        ]
    )
    goal_audit.to_parquet(analysis_dir / "goal_audit.parquet", index=False)

    rosters = pd.DataFrame(
        [
            {
                "game_id": 2024029999,
                "player_id": 1001,
                "team_id": 9,
                "position_code": "C",
                "sweater_number": 19,
                "player_name": "Test</script>Scorer",
            },
            {
                "game_id": 2024029999,
                "player_id": 1002,
                "team_id": 9,
                "position_code": "L",
                "sweater_number": 7,
                "player_name": "Wing Mate",
            },
            {
                "game_id": 2024029999,
                "player_id": 2001,
                "team_id": 14,
                "position_code": "D",
                "sweater_number": 77,
                "player_name": "Def Guard",
            },
            {
                "game_id": 2024029999,
                "player_id": 2099,
                "team_id": 14,
                "position_code": "G",
                "sweater_number": 88,
                "player_name": "Net Keeper",
            },
        ]
    )
    rosters.to_parquet(analysis_dir / "rosters.parquet", index=False)

    # Include both pre-release (<= 0.0) and post-release (+0.5) frames to verify strict filtering.
    frame_specs = [
        (10, 100, -1.0, 62.0, -5.0, 68.0, 12.0, 74.0, 2.0),
        (15, 105, -0.5, 68.0, -3.0, 70.0, 11.0, 76.0, 1.5),
        (20, 110, 0.0, 74.0, -1.0, 72.0, 10.0, 78.0, 1.0),
        (25, 115, 0.5, 88.5, 0.0, 75.0, 9.0, 79.0, 0.5),
    ]
    rows: list[dict] = []
    for fidx, ts, sec, ax1, ay1, ax2, ay2, dx1, dy1 in frame_specs:
        rows.extend(
            [
                {
                    "game_id": 2024029999,
                    "event_id": 101,
                    "frame_idx": fidx,
                    "time_stamp": ts,
                    "seconds_to_shot": sec,
                    "entity_id": 1,
                    "entity_type": "player",
                    "player_id": 1001,
                    "team_id": 9,
                    "team_abbrev": "OTT",
                    "sweater_number": 19,
                    "position_code": "C",
                    "is_scoring_team": True,
                    "is_goalie": False,
                    "x_att": ax1,
                    "y_att": ay1,
                },
                {
                    "game_id": 2024029999,
                    "event_id": 101,
                    "frame_idx": fidx,
                    "time_stamp": ts,
                    "seconds_to_shot": sec,
                    "entity_id": 2,
                    "entity_type": "player",
                    "player_id": 1002,
                    "team_id": 9,
                    "team_abbrev": "OTT",
                    "sweater_number": 7,
                    "position_code": "L",
                    "is_scoring_team": True,
                    "is_goalie": False,
                    "x_att": ax2,
                    "y_att": ay2,
                },
                {
                    "game_id": 2024029999,
                    "event_id": 101,
                    "frame_idx": fidx,
                    "time_stamp": ts,
                    "seconds_to_shot": sec,
                    "entity_id": 3,
                    "entity_type": "player",
                    "player_id": 2001,
                    "team_id": 14,
                    "team_abbrev": "TBL",
                    "sweater_number": 77,
                    "position_code": "D",
                    "is_scoring_team": False,
                    "is_goalie": False,
                    "x_att": dx1,
                    "y_att": dy1,
                },
                {
                    "game_id": 2024029999,
                    "event_id": 101,
                    "frame_idx": fidx,
                    "time_stamp": ts,
                    "seconds_to_shot": sec,
                    "entity_id": 4,
                    "entity_type": "player",
                    "player_id": 2099,
                    "team_id": 14,
                    "team_abbrev": "TBL",
                    "sweater_number": 88,
                    "position_code": "G",
                    "is_scoring_team": False,
                    "is_goalie": True,
                    "x_att": 87.5,
                    "y_att": 0.0,
                },
                {
                    "game_id": 2024029999,
                    "event_id": 101,
                    "frame_idx": fidx,
                    "time_stamp": ts,
                    "seconds_to_shot": sec,
                    "entity_id": 99,
                    "entity_type": "puck",
                    "player_id": -1,
                    "team_id": pd.NA,
                    "team_abbrev": pd.NA,
                    "sweater_number": pd.NA,
                    "position_code": pd.NA,
                    "is_scoring_team": pd.NA,
                    "is_goalie": pd.NA,
                    "x_att": ax1 + 1.0,
                    "y_att": ay1,
                },
            ]
        )
    pd.DataFrame(rows).to_parquet(analysis_dir / "tracking.parquet", index=False)

    pd.DataFrame(
        [
            {
                "season": "20242025",
                "team_id": 9,
                "role": "goals_for",
                "stratum": "5v5_goalies",
                "is_unstratified": False,
                "all_goals_count": 2,
                "ready_goals_count": 2,
                "metric_usable_count": 2,
                "excluded_goals_count": 0,
                "coverage_fraction": 1.0,
                "n_games": 1,
                "meets_min_support": True,
                "population_label": POPULATION_LABEL,
                "B_attack_shootable_oz_mean": 0.031,
                "B_attack_shootable_oz_ci_low": 0.028,
                "B_attack_shootable_oz_ci_high": 0.034,
                "avg_q_controlled_attack_shootable_oz_mean": 0.052,
                "avg_q_controlled_attack_shootable_oz_ci_low": 0.048,
                "avg_q_controlled_attack_shootable_oz_ci_high": 0.056,
                "B_attack_slot_mean": 0.081,
                "B_attack_slot_ci_low": 0.075,
                "B_attack_slot_ci_high": 0.087,
                "C_attack_shootable_oz_mean": 0.56,
                "C_attack_shootable_oz_ci_low": 0.51,
                "C_attack_shootable_oz_ci_high": 0.61,
                "O_attack_heur_mean": 0.095,
                "O_attack_heur_ci_low": 0.085,
                "O_attack_heur_ci_high": 0.105,
                "F_attack_total_heur_mean": 0.62,
                "F_attack_total_heur_ci_low": 0.58,
                "F_attack_total_heur_ci_high": 0.66,
            }
        ]
    ).to_parquet(agg_dir / "team_summary.parquet", index=False)

    pd.DataFrame(
        [
            {
                "season": "20242025",
                "player_id": 1001,
                "player_name": "Test</script>Scorer",
                "position_code": "C",
                "is_goalie": False,
                "team_id": 9,
                "role": "attacking_buildup",
                "stratum": "5v5_goalies",
                "is_unstratified": False,
                "n_goals": 1,
                "n_games": 1,
                "total_observed_seconds": 1.0,
                "meets_min_support": True,
                "population_label": POPULATION_LABEL,
                "B_i_shootable_oz_mean": 0.015,
                "B_i_shootable_oz_ci_low": 0.012,
                "B_i_shootable_oz_ci_high": 0.018,
                "B_i_slot_mean": 0.042,
                "B_i_slot_ci_low": 0.038,
                "B_i_slot_ci_high": 0.046,
                "C_i_shootable_oz_mean": 0.21,
                "C_i_shootable_oz_ci_low": 0.19,
                "C_i_shootable_oz_ci_high": 0.23,
                "O_i_heur_mean": 0.065,
                "O_i_heur_ci_low": 0.055,
                "O_i_heur_ci_high": 0.075,
                "F_i_heur_mean": 0.48,
                "F_i_heur_ci_low": 0.44,
                "F_i_heur_ci_high": 0.52,
                "q_i_heur_mean": 0.135,
                "q_i_heur_ci_low": 0.125,
                "q_i_heur_ci_high": 0.145,
            }
        ]
    ).to_parquet(agg_dir / "player_summary.parquet", index=False)

    pd.DataFrame(
        [
            {
                "season": "20242025",
                "stratum": "5v5_goalies",
                "is_unstratified": False,
                "all_goals_count": 2,
                "ready_goals_count": 2,
                "review_goals_count": 0,
                "unavailable_goals_count": 0,
                "metric_usable_count": 2,
                "excluded_goals_count": 0,
                "coverage_fraction": 1.0,
                "n_games": 1,
                "all_games_count": 1,
                "population_label": POPULATION_LABEL,
            }
        ]
    ).to_parquet(agg_dir / "stratum_coverage.parquet", index=False)

    return pilot_dir, agg_dir


def test_synthetic_explorer_payload_and_html(tmp_path: Path) -> None:
    pilot_dir, agg_dir = _write_synthetic_cohort(tmp_path)
    payload = build_explorer_payload(
        pilot_dir=pilot_dir,
        aggregation_dir=agg_dir,
        attribution_dir=None,
        allplay_dir=None,
        oof_ml_dir=None,
        weighting_dir=None,
        model_eval_json=None,
        strength_dir=None,
        max_goals=10,
    )

    assert payload["schema_version"] == "explorer-v4"
    assert payload["default_season"] == "2024-25"
    assert payload["season_order"] == ["2024-25"]
    assert payload["seasons"]["2024-25"]["status"] == "ready"
    assert payload["population_label"] == "observed_goal_buildups_only"
    assert payload["allplay"]["available"] is False
    assert payload["oof_ml"]["available"] is False
    assert payload["weighting"]["available"] is False
    assert payload["strength"]["available"] is False
    assert len(payload["goals"]) == 1  # Only selected_for_review == True
    goal = payload["goals"][0]
    assert len(goal["frames"]) == 3  # Post-release +0.5s frame strictly excluded
    assert all(f["seconds_to_shot"] <= 0.0 for f in goal["frames"])

    grid = build_rink_grid(5.0)
    expected_oz_cells = int(grid.in_shootable_oz.sum())
    assert payload["grid"]["n_shootable_oz"] == expected_oz_cells
    assert len(payload["grid"]["q"]) == expected_oz_cells
    assert all(len(f["c_oz"]) == expected_oz_cells for f in goal["frames"])

    html_text = render_explorer_html(payload)
    assert "<canvas" in html_text
    assert "observed_goal_buildups_only" in html_text
    assert '<section id="tab-overview" class="tab-panel active">' in html_text
    assert '<section id="tab-playback" class="tab-panel">' in html_text
    for tab_id in (
        "tab-overview",
        "tab-playback",
        "tab-leaderboards",
        "tab-methodology",
        "tab-stats-guide",
        "tab-intuitive-guide",
    ):
        assert tab_id in html_text

    parsed = _extract_embedded_payload(html_text)
    assert parsed["schema_version"] == "explorer-v4"
    assert parsed["default_season"] == "2024-25"
    assert parsed["population_label"] == "observed_goal_buildups_only"
    assert parsed["goals"][0]["scorer_name"] == "Test</script>Scorer"
    assert len(parsed["grid"]["q"]) == expected_oz_cells


def test_synthetic_explorer_v2_optional_layers(tmp_path: Path) -> None:
    pilot_dir, agg_dir = _write_synthetic_cohort(tmp_path)
    allplay_dir = tmp_path / "allplay"
    oof_dir = tmp_path / "oof"
    weight_dir = tmp_path / "weight"
    allplay_dir.mkdir()
    oof_dir.mkdir()
    weight_dir.mkdir()

    pd.DataFrame(
        [
            {
                "season": "20242025",
                "team_id": 9,
                "role": "goals_for",
                "toi_5v5_min": 4000.0,
                "allplay_goals_5v5": 160,
                "goals_per_60_5v5": 2.4,
                "shots_per_60_5v5": 42.0,
                "pbp_xG_total_5v5": 150.0,
                "pbp_xG_per_60_5v5": 2.25,
                "pbp_goals_vs_xG": 10.0,
                "goal_obs_xG_mean": 0.14,
            }
        ]
    ).to_parquet(allplay_dir / "team_allplay_5v5.parquet", index=False)
    pd.DataFrame(
        [
            {
                "season": "20242025",
                "player_id": 1001,
                "team_id": 9,
                "role": "attacking_buildup",
                "toi_5v5_min": 900.0,
                "on_ice_goals_5v5": 35,
                "on_ice_goals_per_60": 2.33,
                "on_ice_shots_per_60": 45.0,
                "on_ice_xG_per_60": 2.1,
                "on_ice_goals_vs_xG": 3.5,
                "on_ice_goal_obs_xG_mean": 0.15,
            }
        ]
    ).to_parquet(allplay_dir / "player_allplay_5v5.parquet", index=False)
    (allplay_dir / "allplay_summary.json").write_text(
        json.dumps({"n_games": 82, "n_teams": 32}), encoding="utf-8"
    )

    pd.DataFrame(
        [
            {
                "team_id": 9,
                "role": "goals_for",
                "stratum": "5v5_goalies",
                "O_attack_ml_mean": 0.088,
                "O_attack_ml_ci_low": 0.081,
                "O_attack_ml_ci_high": 0.095,
                "F_attack_total_ml_mean": 0.74,
                "F_attack_total_ml_ci_low": 0.70,
                "F_attack_total_ml_ci_high": 0.78,
            }
        ]
    ).to_parquet(oof_dir / "team_ml_summary.parquet", index=False)
    pd.DataFrame(
        [
            {
                "player_id": 1001,
                "team_id": 9,
                "role": "attacking_buildup",
                "stratum": "5v5_goalies",
                "O_i_ml_mean": 0.041,
                "O_i_ml_ci_low": 0.036,
                "O_i_ml_ci_high": 0.046,
                "F_i_ml_mean": 0.31,
                "F_i_ml_ci_low": 0.27,
                "F_i_ml_ci_high": 0.35,
                "O_i_ml_share_mean": 0.42,
                "O_i_ml_share_ci_low": 0.37,
                "O_i_ml_share_ci_high": 0.47,
                "on_ice_O_attack_ml_mean": 0.092,
            }
        ]
    ).to_parquet(oof_dir / "player_ml_summary.parquet", index=False)
    pd.DataFrame(
        [
            {
                "game_id": 2024029999,
                "event_id": 101,
                "frame_idx": 20,
                "player_id": 1001,
                "F_i_ml": 0.55,
                "O_i_ml": 0.077,
                "O_attack_ml": 0.11,
                "F_attack_total_ml": 0.80,
                "P_other_ml": 0.20,
                "O_i_ml_share": 0.70,
            }
        ]
    ).to_parquet(oof_dir / "review_buildup_ml.parquet", index=False)
    (oof_dir / "oof_summary.json").write_text(
        json.dumps({"oof_metrics": {"horizon_s": 2.0, "oof_top1": 0.49, "oof_cond_log_loss": 1.19}}),
        encoding="utf-8",
    )

    pd.DataFrame(
        [
            {
                "team_id": 9,
                "team_abbrev": "OTT",
                "role": "goals_for",
                "stratum": "5v5_goalies",
                "ess_ipw_c03": 70.0,
                "ess_ps_team_own": 82.0,
                "ess_ps_league_std": 80.0,
                "B_attack_shootable_oz_ps_team_own": 0.0305,
                "B_attack_shootable_oz_ps_team_own_ci_low": 0.0275,
                "B_attack_shootable_oz_ps_team_own_ci_high": 0.0335,
                "B_attack_shootable_oz_ipw_c03": 0.0302,
                "B_attack_shootable_oz_ipw_c03_ci_low": 0.0270,
                "B_attack_shootable_oz_ipw_c03_ci_high": 0.0334,
                "B_attack_shootable_oz_ps_league_std": 0.0304,
                "exposure_coupled_B_oz_ps_own": 1.01,
                "ci_inflation_ps_team_own": 1.18,
                "ci_inflation_ipw_c03": 1.20,
            }
        ]
    ).to_parquet(weight_dir / "team_weighted_comparison.parquet", index=False)
    pd.DataFrame(
        [
            {
                "player_id": 1001,
                "team_id": 9,
                "role": "attacking_buildup",
                "stratum": "5v5_goalies",
                "ess_ipw_c03": 25.0,
                "ess_ipw_stratum5": 28.0,
                "meets_ess_support": True,
                "on_ice_B_attack_ipw_c03": 0.024,
                "on_ice_B_attack_ipw_stratum5": 0.0245,
                "on_ice_O_attack_ipw_c03": 0.041,
                "on_ice_O_attack_ipw_stratum5": 0.043,
            }
        ]
    ).to_parquet(weight_dir / "player_weighted_comparison.parquet", index=False)
    (weight_dir / "weighting_investigation.json").write_text(
        json.dumps({"recommendation": {"verdict": "Feasible with caveats", "irreducible_caveat": "Test caveat."}}),
        encoding="utf-8",
    )

    strength_dir = tmp_path / "strength"
    strength_dir.mkdir()
    pd.DataFrame(
        [
            {
                "team_id": 9,
                "team_abbrev": "OTT",
                "overall_total_pct": 88.5,
                "overall_total_rank": 1,
                "overall_skater_pct": 91.0,
                "overall_skater_rank": 1,
                "offense_pct": 90.0,
                "defense_pct": 85.0,
                "goaltending_pct": 62.0,
                "finishing_pct": 55.0,
                "gt_fin_pct": 58.5,
                "gf_per_60": 2.45,
                "ga_per_60": 2.20,
                "xgf_per_60": 2.40,
                "xga_per_60": 2.30,
                "gsax": 4.2,
                "gf_vs_xgf": 1.8,
                "coverage_for": 0.72,
                "coverage_against": 0.70,
                "confidence_tier": "High",
                "style_badge": "Complete Two-Way",
                "scouting_blurb": "OTT synthetic strength blurb.",
            }
        ]
    ).to_parquet(strength_dir / "team_strength_5v5.parquet", index=False)
    pd.DataFrame(
        [
            {
                "player_id": 1001,
                "player_name": "Test</script>Scorer",
                "position_code": "C",
                "position_group": "F",
                "team_id": 9,
                "team_abbrev": "OTT",
                "toi_5v5_min": 900.0,
                "n_goals_for": 35,
                "n_goals_against": 20,
                "n_goals_total": 55,
                "is_qualified": True,
                "confidence_tier": "High",
                "overall_pct": 95.0,
                "position_rank": 1,
                "finishing_pct": 94.0,
                "play_driving_pct": 91.0,
                "defense_pct": 78.0,
                "on_ice_xGF_per_60": 2.1,
                "on_ice_xGA_per_60": 1.9,
                "role_badge": "Two-Way Star",
                "scouting_blurb": "Synthetic forward blurb.",
            },
            {
                "player_id": 2001,
                "player_name": "Def Guard",
                "position_code": "D",
                "position_group": "D",
                "team_id": 14,
                "team_abbrev": "TBL",
                "toi_5v5_min": 420.0,
                "n_goals_for": 10,
                "n_goals_against": 12,
                "n_goals_total": 22,
                "is_qualified": False,
                "confidence_tier": "Low",
                "overall_pct": 72.0,
                "position_rank": pd.NA,
                "finishing_pct": 40.0,
                "play_driving_pct": 68.0,
                "defense_pct": 82.0,
                "on_ice_xGF_per_60": 1.9,
                "on_ice_xGA_per_60": 1.8,
                "role_badge": "Shutdown Defender",
                "scouting_blurb": "Synthetic defenseman blurb.",
            },
        ]
    ).to_parquet(strength_dir / "player_strength_5v5.parquet", index=False)
    (strength_dir / "strength_summary.json").write_text(
        json.dumps({"n_teams": 1, "n_skaters_total": 2, "n_skaters_qualified": 1}),
        encoding="utf-8",
    )

    payload = build_explorer_payload(
        pilot_dir=pilot_dir,
        aggregation_dir=agg_dir,
        attribution_dir=None,
        allplay_dir=allplay_dir,
        oof_ml_dir=oof_dir,
        weighting_dir=weight_dir,
        model_eval_json=None,
        strength_dir=strength_dir,
        max_goals=10,
    )
    assert payload["schema_version"] == "explorer-v4"
    assert payload["allplay"]["available"] is True
    assert payload["oof_ml"]["available"] is True
    assert payload["weighting"]["available"] is True
    assert payload["strength"]["available"] is True
    assert payload["strength"]["n_teams"] == 1
    assert payload["strength"]["n_skaters"] == 2
    assert payload["strength"]["n_qualified_skaters"] == 1
    assert "on_ice_gf_per_60" in payload["strength"]["player_table"]["columns"]
    assert payload["stats"]["team_ml_joined"] == 1
    assert payload["stats"]["player_allplay_joined"] == 1

    rel_frame = payload["goals"][0]["frames"][-1]
    assert rel_frame["O_attack_ml"] == 0.11
    att_1001 = next(a for a in rel_frame["attackers"] if a["player_id"] == 1001)
    assert att_1001["O_i_ml"] == 0.077
    assert att_1001["O_i_ml_share"] == 0.7

    t_cols = payload["aggregation"]["team_table"]["columns"]
    p_cols = payload["aggregation"]["player_table"]["columns"]
    assert "O_attack_ml_mean" in t_cols
    assert "goals_per_60_5v5" in t_cols
    assert "B_attack_shootable_oz_ps_team_own" in t_cols
    assert "O_i_ml_share_mean" in p_cols
    assert "on_ice_goals_per_60" in p_cols
    assert "on_ice_B_attack_ipw_c03" in p_cols

    html_text = render_explorer_html(payload)
    assert "quadrant-canvas" in html_text
    assert "power-matrix-canvas" in html_text
    assert "scouting-card" in html_text
    assert "strength-table" in html_text
    assert '<button class="tab-btn active" data-tab="tab-overview">' in html_text
    parsed = _extract_embedded_payload(html_text)
    assert parsed["schema_version"] == "explorer-v4"
    assert parsed["strength"]["available"] is True
    assert parsed["weighting"]["recommendation"]["verdict"] == "Feasible with caveats"


def test_player_last_name_key_alphabetization() -> None:
    assert player_last_name_key("Connor McDavid") == "mcdavid, connor"
    assert player_last_name_key("First Middle Last") == "last, first middle"
    assert player_last_name_key("Ryan O'Reilly") == "o'reilly, ryan"
    assert player_last_name_key("John Smith Jr.") == "smith, john"
    assert player_last_name_key("John Smith Sr.") == "smith, john"
    assert player_last_name_key("Alex Ovechkin II") == "ovechkin, alex"
    assert player_last_name_key("Gordie Howe III") == "howe, gordie"
    assert player_last_name_key("Cher") == "cher"
    assert player_last_name_key("") == ""

    names = [
        "Connor McDavid",
        "Sebastian Aho",
        "Brady Tkachuk",
        "John Smith Jr.",
        "Calvin de Haan",
    ]
    sorted_names = sorted(names, key=player_last_name_key)
    assert sorted_names == [
        "Sebastian Aho",
        "Calvin de Haan",
        "Connor McDavid",
        "John Smith Jr.",
        "Brady Tkachuk",
    ]


def test_multi_season_v4_payload_and_ui_controls(tmp_path: Path) -> None:
    pilot_dir, agg_dir = _write_synthetic_cohort(tmp_path)
    out_dir = tmp_path / "out_v4"

    manifest = build_goal_explorer(
        pilot_dir=pilot_dir,
        aggregation_dir=agg_dir,
        attribution_dir=None,
        allplay_dir=None,
        oof_ml_dir=None,
        weighting_dir=None,
        model_eval_json=None,
        strength_dir=None,
        out_dir=out_dir,
        max_goals=5,
        season_label="2024-25",
        extra_seasons={
            "2025-26": {
                "label": "2025-26",
                "pilot_dir": pilot_dir,
                "aggregation_dir": agg_dir,
            }
        },
        pending_seasons=[
            {
                "id": "2026-27",
                "label": "2026-27 (Syncing)",
                "message": "2026-27 tracking data is currently being synced and processed.",
            }
        ],
    )

    assert manifest["schema_version"] == "explorer-v4"
    assert manifest["default_season"] == "2024-25"
    assert manifest["season_order"] == ["2024-25", "2025-26", "2026-27"]
    assert manifest["seasons"]["2024-25"]["status"] == "ready"
    assert manifest["seasons"]["2025-26"]["status"] == "ready"
    assert manifest["seasons"]["2026-27"]["status"] == "pending"

    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    for token in (
        'id="season-switcher"',
        'id="season-buttons"',
        'id="season-pending-banner"',
        'id="ov-player-team"',
        'id="ov-scouting-select"',
        'id="overview-team-search"',
        'id="overview-player-search"',
        'id="lb-team-search"',
        'id="lb-player-team"',
        'id="lb-player-search"',
        'placeholder="Search teams..."',
        'placeholder="Search players or teams..."',
        "function playerLastNameKey(name)",
    ):
        assert token in html_text

    parsed = _extract_embedded_payload(html_text)
    assert parsed["schema_version"] == "explorer-v4"
    assert parsed["default_season"] == "2024-25"
    assert parsed["season_order"] == ["2024-25", "2025-26", "2026-27"]
    assert parsed["seasons"]["2024-25"]["status"] == "ready"
    assert len(parsed["seasons"]["2024-25"]["goals"]) == 1
    assert parsed["seasons"]["2025-26"]["status"] == "ready"
    assert len(parsed["seasons"]["2025-26"]["goals"]) == 1
    assert parsed["seasons"]["2026-27"]["status"] == "pending"
    assert parsed["seasons"]["2026-27"]["goals"] == []
    assert "synced" in parsed["seasons"]["2026-27"]["pending_message"].lower()
    # Backward-compatible top-level keys still match default season
    assert parsed["goals"] == parsed["seasons"]["2024-25"]["goals"]
    assert parsed["aggregation"] == parsed["seasons"]["2024-25"]["aggregation"]


def test_backward_compatible_single_season_build_goal_explorer(tmp_path: Path) -> None:
    pilot_dir, agg_dir = _write_synthetic_cohort(tmp_path)
    out_dir = tmp_path / "out_single"
    manifest = build_goal_explorer(
        pilot_dir=pilot_dir,
        aggregation_dir=agg_dir,
        attribution_dir=None,
        allplay_dir=None,
        oof_ml_dir=None,
        weighting_dir=None,
        model_eval_json=None,
        strength_dir=None,
        out_dir=out_dir,
        max_goals=10,
    )
    assert manifest["schema_version"] == "explorer-v4"
    assert manifest["default_season"] == "2024-25"
    assert manifest["season_order"] == ["2024-25"]
    parsed = _extract_embedded_payload((out_dir / "index.html").read_text(encoding="utf-8"))
    assert len(parsed["goals"]) == 1
    assert parsed["seasons"]["2024-25"]["status"] == "ready"


def test_generated_explorer_artifacts_exist_and_valid() -> None:
    html_path = EXPLORER_DIR / "index.html"
    manifest_path = EXPLORER_DIR / "explorer_manifest.json"
    assert html_path.exists(), f"Missing generated HTML: {html_path}"
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"

    size_bytes = html_path.stat().st_size
    assert 10_000 < size_bytes < 10 * 1024 * 1024

    html_text = html_path.read_text(encoding="utf-8")
    for expected_token in (
        "<canvas",
        "power-matrix-canvas",
        "scouting-card",
        "strength-table",
        "quadrant-canvas",
        "tab-overview",
        "tab-playback",
        "tab-leaderboards",
        "tab-methodology",
        "tab-stats-guide",
        "tab-intuitive-guide",
        "observed_goal_buildups_only",
        '<button class="tab-btn active" data-tab="tab-overview">',
        '<section id="tab-overview" class="tab-panel active">',
        '<section id="tab-playback" class="tab-panel">',
    ):
        assert expected_token in html_text

    parsed = _extract_embedded_payload(html_text)
    assert parsed["schema_version"] == "explorer-v4"
    assert parsed["default_season"] in {"2024-25", "2026-27"}
    assert "2024-25" in parsed["seasons"]
    assert "2026-27" in parsed["seasons"]
    assert parsed["seasons"]["2024-25"]["status"] == "ready"
    assert parsed["seasons"]["2026-27"]["status"] in {"ready", "pending"}
    assert parsed["population_label"] == "observed_goal_buildups_only"
    assert len(parsed["goals"]) >= 1
    assert parsed["grid"]["n_shootable_oz"] == 219
    assert len(parsed["grid"]["q"]) == 219
    assert parsed["strength"]["available"] is True
    assert parsed["strength"]["n_teams"] == 32
    assert len(parsed["strength"]["team_table"]["rows"]) == 32
    assert parsed["strength"]["n_qualified_skaters"] >= 1
    assert len(parsed["strength"]["player_table"]["rows"]) >= parsed["strength"]["n_qualified_skaters"]
    assert parsed["aggregation"]["available"] is True
    assert parsed["allplay"]["available"] is True
    assert parsed["oof_ml"]["available"] is True
    assert parsed["weighting"]["available"] is True
    assert parsed["model_eval"]["available"] is True

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "explorer-v4"
    assert manifest["default_season"] == parsed["default_season"]
    assert "2026-27" in manifest["season_order"]
    assert manifest["stats"]["n_review_goals"] == len(parsed["goals"])
    assert manifest["stats"]["n_shootable_oz_cells"] == 219
    assert manifest["stats"]["allplay_available"] is True
    assert manifest["stats"]["oof_ml_available"] is True
    assert manifest["stats"]["weighting_available"] is True
    assert manifest["stats"]["strength_available"] is True
