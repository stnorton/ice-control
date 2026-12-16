"""Tests for 5-fold game-grouped OOF factorized_tree scoring & summaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ice_control.opportunity import HeuristicParams, score_frame_opportunity
from ice_control.opportunity.dataset import build_opportunity_dataset
from ice_control.opportunity.oof import (
    assign_game_folds,
    compute_rank_correlation_diagnostics,
    fit_oof_factorized_tree,
    score_goals_oof_ml,
    score_review_buildup_oof_ml,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer


@pytest.fixture(scope="module")
def xg_scorer() -> HypotheticalXGScorer:
    return HypotheticalXGScorer()


def _build_synthetic_10game_cohort() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a 10-game synthetic cohort with clear finisher (1001) vs low-share teammate (1002)."""
    rng = np.random.default_rng(2026)
    goal_rows: list[dict] = []
    track_rows: list[dict] = []
    sa_rows: list[dict] = []

    for g_idx in range(10):
        game_id = 2024020101 + g_idx
        game_date = f"2024-11-{10 + g_idx:02d}"
        event_id = 500 + g_idx
        scoring_team_id = 10 + (g_idx % 4)
        defending_team_id = 20 + (g_idx % 4)
        t_release = 400.0
        shooter_id = 1001
        n_att_sk = [4, 5, 5][g_idx % 3]

        goal_rows.append(
            {
                "game_id": game_id,
                "event_id": event_id,
                "game_date": game_date,
                "period": 1,
                "period_seconds": int(t_release + 1),
                "shooting_team_id": scoring_team_id,
                "shooting_player_id": shooter_id,
                "quality_status": "ready",
                "selected_for_review": g_idx < 2,
                "observed_buildup_seconds": 4.5,
            }
        )
        sa_rows.append(
            {
                "game_id": game_id,
                "event_id": event_id,
                "sequence": 1,
                "period": 1,
                "period_seconds": int(t_release + 1),
                "event_type": "goal",
                "shooting_team_id": scoring_team_id,
                "event_owner_team_id": scoring_team_id,
                "shooting_player_id": shooter_id,
            }
        )
        if g_idx % 3 == 0:
            sa_rows.append(
                {
                    "game_id": game_id,
                    "event_id": 9000 + g_idx,
                    "sequence": 0,
                    "period": 1,
                    "period_seconds": int(t_release - 3),
                    "event_type": "shot-on-goal",
                    "shooting_team_id": defending_team_id,
                    "event_owner_team_id": defending_team_id,
                    "shooting_player_id": 2001,
                }
            )

        for f_idx in range(51):
            sec_to_shot = round(-4.5 + 0.1 * f_idx, 1)
            t_frame = t_release + sec_to_shot
            post_rel = sec_to_shot > 0.0
            is_late = sec_to_shot >= -2.0
            if is_late:
                puck_x, puck_y = 77.0 + rng.normal(0.0, 0.2), 0.2 + rng.normal(0.0, 0.2)
            else:
                puck_x, puck_y = 35.0 + rng.normal(0.0, 0.4), -15.0 + rng.normal(0.0, 0.4)

            for a_i in range(n_att_sk):
                pid = 1001 + a_i
                if a_i == 0:
                    # High-share finisher in the inner slot with puck.
                    ax, ay = (77.0, 0.0) if is_late else (40.0, -10.0)
                else:
                    # Low-share perimeter teammates near blue line / wide boards.
                    ax = 35.0 + 3.0 * a_i
                    ay = (-1.0 if a_i % 2 == 0 else 1.0) * (20.0 + 3.0 * a_i)
                track_rows.append(
                    {
                        "game_id": game_id,
                        "event_id": event_id,
                        "period": 1,
                        "frame_idx": f_idx,
                        "time_stamp": 1000 + f_idx,
                        "seconds_to_shot": sec_to_shot,
                        "seconds_to_goal": sec_to_shot - 0.5,
                        "frame_period_seconds_est": t_frame,
                        "is_shot_frame": abs(sec_to_shot) < 1e-6,
                        "post_release": post_rel,
                        "post_goal": False,
                        "entity_id": a_i + 1,
                        "entity_type": "player",
                        "player_id": pid,
                        "is_scoring_team": True,
                        "is_goalie": False,
                        "is_scorer": pid == shooter_id,
                        "is_assist1": a_i == 1,
                        "is_assist2": False,
                        "pbp_scorer_id": shooter_id,
                        "scoring_team_id": scoring_team_id,
                        "home_team_id": scoring_team_id,
                        "away_team_id": defending_team_id,
                        "context_home_score": 1,
                        "context_away_score": 1,
                        "shot_type": "wrist",
                        "shot_made": 1,
                        "x_att": float(ax + rng.normal(0.0, 0.15)),
                        "y_att": float(ay + rng.normal(0.0, 0.15)),
                    }
                )

            for d_i in range(5):
                dx = 34.0 if (not is_late and d_i == 0) else (60.0 - 4.0 * d_i)
                dy = -15.0 if (not is_late and d_i == 0) else (14.0 - 6.0 * d_i)
                track_rows.append(
                    {
                        "game_id": game_id,
                        "event_id": event_id,
                        "period": 1,
                        "frame_idx": f_idx,
                        "time_stamp": 1000 + f_idx,
                        "seconds_to_shot": sec_to_shot,
                        "seconds_to_goal": sec_to_shot - 0.5,
                        "frame_period_seconds_est": t_frame,
                        "is_shot_frame": abs(sec_to_shot) < 1e-6,
                        "post_release": post_rel,
                        "post_goal": False,
                        "entity_id": 100 + d_i,
                        "entity_type": "player",
                        "player_id": 2001 + d_i,
                        "is_scoring_team": False,
                        "is_goalie": False,
                        "is_scorer": False,
                        "is_assist1": False,
                        "is_assist2": False,
                        "pbp_scorer_id": shooter_id,
                        "scoring_team_id": scoring_team_id,
                        "home_team_id": scoring_team_id,
                        "away_team_id": defending_team_id,
                        "context_home_score": 1,
                        "context_away_score": 1,
                        "shot_type": "wrist",
                        "shot_made": 1,
                        "x_att": float(dx),
                        "y_att": float(dy),
                    }
                )

            track_rows.append(
                {
                    "game_id": game_id,
                    "event_id": event_id,
                    "period": 1,
                    "frame_idx": f_idx,
                    "time_stamp": 1000 + f_idx,
                    "seconds_to_shot": sec_to_shot,
                    "seconds_to_goal": sec_to_shot - 0.5,
                    "frame_period_seconds_est": t_frame,
                    "is_shot_frame": abs(sec_to_shot) < 1e-6,
                    "post_release": post_rel,
                    "post_goal": False,
                    "entity_id": 299,
                    "entity_type": "player",
                    "player_id": 2999,
                    "is_scoring_team": False,
                    "is_goalie": True,
                    "is_scorer": False,
                    "is_assist1": False,
                    "is_assist2": False,
                    "pbp_scorer_id": shooter_id,
                    "scoring_team_id": scoring_team_id,
                    "home_team_id": scoring_team_id,
                    "away_team_id": defending_team_id,
                    "context_home_score": 1,
                    "context_away_score": 1,
                    "shot_type": "wrist",
                    "shot_made": 1,
                    "x_att": 87.5,
                    "y_att": 0.0,
                }
            )
            track_rows.append(
                {
                    "game_id": game_id,
                    "event_id": event_id,
                    "period": 1,
                    "frame_idx": f_idx,
                    "time_stamp": 1000 + f_idx,
                    "seconds_to_shot": sec_to_shot,
                    "seconds_to_goal": sec_to_shot - 0.5,
                    "frame_period_seconds_est": t_frame,
                    "is_shot_frame": abs(sec_to_shot) < 1e-6,
                    "post_release": post_rel,
                    "post_goal": False,
                    "entity_id": 999,
                    "entity_type": "puck",
                    "player_id": -1,
                    "is_scoring_team": pd.NA,
                    "is_goalie": pd.NA,
                    "is_scorer": pd.NA,
                    "is_assist1": pd.NA,
                    "is_assist2": pd.NA,
                    "pbp_scorer_id": shooter_id,
                    "scoring_team_id": scoring_team_id,
                    "home_team_id": scoring_team_id,
                    "away_team_id": defending_team_id,
                    "context_home_score": 1,
                    "context_away_score": 1,
                    "shot_type": pd.NA,
                    "shot_made": pd.NA,
                    "x_att": float(puck_x),
                    "y_att": float(puck_y),
                }
            )

    return pd.DataFrame(goal_rows), pd.DataFrame(track_rows), pd.DataFrame(sa_rows)


def test_synthetic_5fold_oof_invariants_and_finisher_share(xg_scorer: HypotheticalXGScorer) -> None:
    ga, tr, sa = _build_synthetic_10game_cohort()
    ds = build_opportunity_dataset(ga, tr, sa, horizon_s=2.0, scorer=xg_scorer)

    game_to_fold = assign_game_folds(ds.anchors, n_folds=5)
    assert len(game_to_fold) == 10
    assert set(game_to_fold.values()) == {0, 1, 2, 3, 4}

    fold_models, fitted_map, oof_metrics = fit_oof_factorized_tree(ds, n_folds=5, seed=42)
    assert fitted_map == game_to_fold
    assert len(fold_models) == 5
    assert oof_metrics["n_folds"] == 5
    assert oof_metrics["n_games"] == 10
    assert np.isfinite(oof_metrics["oof_cond_log_loss"])
    assert np.isfinite(oof_metrics["oof_joint_log_loss"])

    goal_ml_df, player_ml_df = score_goals_oof_ml(
        ga, tr, fold_models, fitted_map, n_folds=5, scorer=xg_scorer
    )
    assert len(goal_ml_df) == 10
    assert goal_ml_df["O_attack_ml"].notna().all()
    assert goal_ml_df["O_attack_ml_pre05"].notna().all()

    # Simplex invariants at release and pre05.
    sum_f_rel = player_ml_df.groupby(["game_id", "event_id"])["F_i_ml"].sum().to_numpy()
    p_other_rel = goal_ml_df.sort_values(["game_id", "event_id"])["P_other_ml"].to_numpy()
    assert np.allclose(sum_f_rel + p_other_rel, 1.0, atol=1e-12)

    sum_cond_rel = player_ml_df.groupby(["game_id", "event_id"])["P_cond_shooter_ml"].sum().to_numpy()
    assert np.allclose(sum_cond_rel, 1.0, atol=1e-12)

    sum_f_pre05 = player_ml_df.groupby(["game_id", "event_id"])["F_i_ml_pre05"].sum().to_numpy()
    p_other_pre05 = goal_ml_df.sort_values(["game_id", "event_id"])["P_other_ml_pre05"].to_numpy()
    assert np.allclose(sum_f_pre05 + p_other_pre05, 1.0, atol=1e-12)

    # Exact additivity: sum(O_i_ml) == O_attack_ml and sum(O_i_ml_share) == 1.0 when O_attack_ml > 0.
    sum_o_rel = player_ml_df.groupby(["game_id", "event_id"])["O_i_ml"].sum().to_numpy()
    o_att_rel = goal_ml_df.sort_values(["game_id", "event_id"])["O_attack_ml"].to_numpy()
    assert np.allclose(sum_o_rel, o_att_rel, atol=1e-12)

    pos_mask = o_att_rel > 0.0
    assert np.any(pos_mask)
    sum_shares = player_ml_df.groupby(["game_id", "event_id"])["O_i_ml_share"].sum().to_numpy()
    assert np.allclose(sum_shares[pos_mask], 1.0, atol=1e-12)

    # Verify heuristic parity with score_frame_opportunity on first goal release frame.
    g0, e0 = int(goal_ml_df.iloc[0]["game_id"]), int(goal_ml_df.iloc[0]["event_id"])
    f0_idx = int(goal_ml_df.iloc[0]["frame_idx_release"])
    sample_frame = tr.loc[(tr["game_id"] == g0) & (tr["event_id"] == e0) & (tr["frame_idx"] == f0_idx)].copy()
    sample_frame["vx"] = 0.0
    sample_frame["vy"] = 0.0
    sample_frame["speed"] = 0.0
    heur_res = score_frame_opportunity(sample_frame, xg_scorer, HeuristicParams())
    assert float(goal_ml_df.iloc[0]["O_attack_heur"]) == pytest.approx(heur_res.O_attack, abs=1e-12)

    # Finisher (1001) vs low-share perimeter teammate (1002) separation.
    finisher_share = float(player_ml_df.loc[player_ml_df["player_id"] == 1001, "O_i_ml_share"].mean())
    teammate_share = float(player_ml_df.loc[player_ml_df["player_id"] == 1002, "O_i_ml_share"].mean())
    assert finisher_share > 0.75
    assert teammate_share < 0.15
    assert finisher_share > teammate_share + 0.5

    # Review buildup scoring and rank correlation helper smoke check.
    rev_df = score_review_buildup_oof_ml(
        ga, tr, fold_models, fitted_map, n_folds=5, scorer=xg_scorer
    )
    assert rev_df[["game_id", "event_id"]].drop_duplicates().shape[0] == 2
    assert np.allclose(
        rev_df.groupby(["game_id", "event_id", "frame_idx"])["F_i_ml"].sum().to_numpy()
        + rev_df.groupby(["game_id", "event_id", "frame_idx"])["P_other_ml"].first().to_numpy(),
        1.0,
        atol=1e-12,
    )

    fake_summary = pd.DataFrame(
        {
            "season": ["20242025"] * 5,
            "player_id": [1, 2, 3, 4, 5],
            "team_id": [10] * 5,
            "role": ["attacking_buildup"] * 5,
            "stratum": ["5v5_goalies"] * 5,
            "is_unstratified": [False] * 5,
            "is_goalie": [False] * 5,
            "n_goals": [30] * 5,
            "O_i_ml_mean": [0.10, 0.08, 0.06, 0.04, 0.02],
            "O_i_ml_pre05_mean": [0.09, 0.07, 0.05, 0.03, 0.01],
            "O_i_heur_mean": [0.05, 0.04, 0.03, 0.02, 0.01],
        }
    )
    fake_base = fake_summary[
        ["season", "player_id", "team_id", "role", "stratum", "is_unstratified"]
    ].assign(B_i_shootable_oz_mean=[0.20, 0.16, 0.12, 0.08, 0.04])
    corr = compute_rank_correlation_diagnostics(fake_summary, fake_base, min_goals=25)
    assert corr["n_players"] == 5
    assert corr["pairs"]["O_i_ml_mean__vs__O_i_heur_mean"]["spearman_r"] == pytest.approx(1.0)
    assert corr["pairs"]["O_i_ml_mean__vs__B_i_shootable_oz_mean"]["spearman_r"] == pytest.approx(1.0)


def test_zero_leakage_mutation_invariance(xg_scorer: HypotheticalXGScorer) -> None:
    ga, tr, sa = _build_synthetic_10game_cohort()
    ds = build_opportunity_dataset(ga, tr, sa, horizon_s=2.0, scorer=xg_scorer)
    fold_models, game_to_fold, _ = fit_oof_factorized_tree(ds, n_folds=5, seed=42)

    g_base, p_base = score_goals_oof_ml(
        ga, tr, fold_models, game_to_fold, n_folds=5, scorer=xg_scorer
    )

    tr_mut = tr.copy()
    tr_mut["is_scorer"] = ~tr_mut["is_scorer"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    tr_mut["is_assist1"] = ~tr_mut["is_assist1"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    tr_mut["shot_type"] = "slap"
    tr_mut["shot_made"] = 0
    post_mask = tr_mut["seconds_to_shot"] > 0.0
    tr_mut.loc[post_mask, "x_att"] = -88.0
    tr_mut.loc[post_mask, "y_att"] = 39.0

    g_mut, p_mut = score_goals_oof_ml(
        ga, tr_mut, fold_models, game_to_fold, n_folds=5, scorer=xg_scorer
    )

    for col in ("O_attack_ml", "F_attack_total_ml", "O_attack_ml_pre05", "O_attack_heur"):
        assert np.allclose(g_base[col].to_numpy(), g_mut[col].to_numpy(), atol=1e-12)
    for col in ("O_i_ml", "F_i_ml", "O_i_ml_share", "O_i_ml_pre05", "O_i_heur"):
        assert np.allclose(p_base[col].to_numpy(), p_mut[col].to_numpy(), atol=1e-12)


def test_season_oof_artifacts_reconcile() -> None:
    out_dir = Path("outputs/opportunity_oof_season")
    summary_path = out_dir / "oof_summary.json"
    review_path = out_dir / "review_buildup_ml.parquet"
    goal_path = out_dir / "goal_ml_opportunity.parquet"
    player_path = out_dir / "player_ml_opportunity.parquet"
    team_sum_path = out_dir / "team_ml_summary.parquet"
    player_sum_path = out_dir / "player_ml_summary.parquet"

    for p in (summary_path, review_path, goal_path, player_path, team_sum_path, player_sum_path):
        assert p.exists(), f"Expected artifact missing: {p}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["oof_metrics"]["n_folds"] == 5
    assert summary["oof_metrics"]["n_games"] == 1298
    assert summary["oof_metrics"]["n_goals"] >= 5840
    assert summary["goal_scoring_coverage"]["n_ready_goals"] == 5844
    assert summary["goal_scoring_coverage"]["n_scored_release"] == 5844
    assert summary["goal_scoring_coverage"]["n_review_buildup_goals"] == 23

    goal_df = pd.read_parquet(goal_path)
    player_df = pd.read_parquet(player_path)
    review_df = pd.read_parquet(review_path)

    assert len(goal_df) == 5844
    assert review_df[["game_id", "event_id"]].drop_duplicates().shape[0] == 23

    # Reconcile additivity and simplex invariants on full-season scored parquets.
    sum_f = player_df.groupby(["game_id", "event_id"])["F_i_ml"].sum().to_numpy()
    p_other = goal_df.sort_values(["game_id", "event_id"])["P_other_ml"].to_numpy()
    assert np.allclose(sum_f + p_other, 1.0, atol=1e-9)

    sum_o = player_df.groupby(["game_id", "event_id"])["O_i_ml"].sum().to_numpy()
    o_att = goal_df.sort_values(["game_id", "event_id"])["O_attack_ml"].to_numpy()
    assert np.allclose(sum_o, o_att, atol=1e-9)

    # Reconcile review buildup simplex.
    rev_f = review_df.groupby(["game_id", "event_id", "frame_idx"])["F_i_ml"].sum().to_numpy()
    rev_other = review_df.groupby(["game_id", "event_id", "frame_idx"])["P_other_ml"].first().to_numpy()
    assert np.allclose(rev_f + rev_other, 1.0, atol=1e-9)
