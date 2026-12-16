"""Unit and integration tests for learned opportunity dataset and models F_i^ML."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ice_control.opportunity import HeuristicParams, score_frame_opportunity
from ice_control.opportunity.dataset import (
    CANDIDATE_FEATURE_COLS,
    FORBIDDEN_COLUMNS,
    FRAME_FEATURE_COLS,
    build_opportunity_dataset,
    extract_frame_features,
    split_by_game_chronological,
)
from ice_control.opportunity.model import (
    BaselineOpportunityModel,
    ConditionalLogitModel,
    FactorizedOpportunityModel,
    ShotOccurrenceModel,
    TreeConditionalChoiceModel,
    UnifiedChoiceModel,
    UnifiedTreeChoiceModel,
    conditional_logit_objective_and_grad,
    evaluate_opportunity_predictions,
    unified_logit_objective_and_grad,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer


@pytest.fixture(scope="module")
def xg_scorer() -> HypotheticalXGScorer:
    return HypotheticalXGScorer()


def _build_synthetic_cohort(
    *,
    n_games: int = 12,
    include_opponent_shots: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic multi-game NHL-like cohort with variable team sizes."""
    rng = np.random.default_rng(12345)
    goal_rows: list[dict] = []
    track_rows: list[dict] = []
    sa_rows: list[dict] = []

    for g_idx in range(n_games):
        game_id = 2024020001 + g_idx
        game_date = f"2024-10-{10 + g_idx:02d}"
        event_id = 100 + g_idx
        scoring_team_id = 10 + (g_idx % 4)
        defending_team_id = 20 + (g_idx % 4)
        t_release = 500.0
        n_att_sk = [4, 5, 6][g_idx % 3]
        n_def_sk = 5 if g_idx % 3 != 0 else 5

        # Choose true shooter (player_id 1001) positioned in slot near puck at release.
        shooter_id = 1001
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

        # Optionally add an opponent shot early in the clip (far from t_release) for 3-class coverage.
        if include_opponent_shots and g_idx % 3 == 0:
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

        # Build frames from -4.5s to +0.5s at 0.1s resolution (includes post-release frames).
        n_frames = 51
        for f_idx in range(n_frames):
            sec_to_shot = round(-4.5 + 0.1 * f_idx, 1)
            t_frame = t_release + sec_to_shot
            post_rel = sec_to_shot >= 0.0

            # Early frames (> 2.5s before shot): puck in neutral/defensive area with defender close.
            # Late frames (<= 2.0s before shot): shooter 1001 in slot with puck nearby.
            is_late = sec_to_shot >= -2.0
            if is_late:
                puck_x, puck_y = 75.0 + rng.normal(0.0, 0.3), 0.5 + rng.normal(0.0, 0.3)
            else:
                puck_x, puck_y = 35.0 + rng.normal(0.0, 0.5), -15.0 + rng.normal(0.0, 0.5)

            for a_i in range(n_att_sk):
                pid = 1001 + a_i
                if a_i == 0:
                    ax, ay = (75.0, 0.0) if is_late else (40.0, -10.0)
                else:
                    ax = 45.0 + 5.0 * a_i
                    ay = (-1.0 if a_i % 2 == 0 else 1.0) * (14.0 + 4.0 * a_i)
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
                        "x_att": float(ax + rng.normal(0.0, 0.2)),
                        "y_att": float(ay + rng.normal(0.0, 0.2)),
                    }
                )

            for d_i in range(n_def_sk):
                dx = 34.0 if (not is_late and d_i == 0) else (62.0 - 4.0 * d_i)
                dy = -15.0 if (not is_late and d_i == 0) else (12.0 - 5.0 * d_i)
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

            # Defending goalie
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

            # Puck row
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


def test_strict_anti_leakage_and_heuristic_parity(xg_scorer: HypotheticalXGScorer):
    # 1. Verify forbidden columns never appear in predictor lists.
    assert set(CANDIDATE_FEATURE_COLS).isdisjoint(FORBIDDEN_COLUMNS)
    assert set(FRAME_FEATURE_COLS).isdisjoint(FORBIDDEN_COLUMNS)
    for col in ("is_scorer", "is_assist1", "shot_type", "shot_made", "seconds_to_shot", "seconds_to_goal"):
        assert col in FORBIDDEN_COLUMNS

    ga, tr, sa = _build_synthetic_cohort(n_games=4, include_opponent_shots=False)
    ds1 = build_opportunity_dataset(ga, tr, sa, horizon_s=2.0, scorer=xg_scorer)

    # 2. Mutate retrospective columns AND post-release frame coordinates; verify bitwise-identical features.
    tr_mut = tr.copy()
    tr_mut["is_scorer"] = ~tr_mut["is_scorer"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    tr_mut["is_assist1"] = ~tr_mut["is_assist1"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    tr_mut["shot_type"] = "slap"
    tr_mut["shot_made"] = 0
    post_mask = tr_mut["seconds_to_shot"] >= 0.0
    tr_mut.loc[post_mask, "x_att"] = -99.0
    tr_mut.loc[post_mask, "y_att"] = 33.0

    ds2 = build_opportunity_dataset(ga, tr_mut, sa, horizon_s=2.0, scorer=xg_scorer)

    assert np.array_equal(
        ds1.candidates[list(CANDIDATE_FEATURE_COLS)].to_numpy(),
        ds2.candidates[list(CANDIDATE_FEATURE_COLS)].to_numpy(),
    )
    assert np.array_equal(
        ds1.anchors[list(FRAME_FEATURE_COLS)].to_numpy(),
        ds2.anchors[list(FRAME_FEATURE_COLS)].to_numpy(),
    )

    # 3. Verify extract_frame_features matches score_frame_opportunity exactly on heuristic outputs.
    sample_frame = tr.loc[(tr["game_id"] == 2024020001) & (tr["frame_idx"] == 25)].copy()
    sample_frame["vx"] = 0.0
    sample_frame["vy"] = 0.0
    sample_frame["speed"] = 0.0
    res_heur = score_frame_opportunity(sample_frame, xg_scorer, HeuristicParams())
    summary, cand = extract_frame_features(sample_frame, xg_scorer, HeuristicParams())
    assert np.allclose(cand["F_i_heur"], res_heur.player_table["F_i"], atol=1e-12)
    assert np.allclose(cand["P_cond_heur"], res_heur.player_table["P_cond_shooter"], atol=1e-12)
    assert summary["O_attack_heur"] == pytest.approx(res_heur.O_attack, abs=1e-12)


def test_chronological_game_split_isolation(xg_scorer: HypotheticalXGScorer):
    ga, tr, sa = _build_synthetic_cohort(n_games=10, include_opponent_shots=True)
    ds = build_opportunity_dataset(ga, tr, sa, horizon_s=2.0, scorer=xg_scorer)
    splits = split_by_game_chronological(ds, train_frac=0.6, val_frac=0.2)

    train_games = set(splits["train"].anchors["game_id"].unique())
    val_games = set(splits["val"].anchors["game_id"].unique())
    test_games = set(splits["test"].anchors["game_id"].unique())

    assert train_games.isdisjoint(val_games)
    assert train_games.isdisjoint(test_games)
    assert val_games.isdisjoint(test_games)
    assert train_games | val_games | test_games == set(ds.anchors["game_id"].unique())

    assert splits["train"].anchors["game_date"].max() <= splits["val"].anchors["game_date"].min()
    assert splits["val"].anchors["game_date"].max() <= splits["test"].anchors["game_date"].min()

    # Check candidate rows obey exact same game isolation.
    assert set(splits["test"].candidates["game_id"].unique()) == test_games


def test_gradients_and_softmax_probability_invariants():
    rng = np.random.default_rng(99)
    # Variable team sizes: 4, 5, 6 attackers per frame.
    sizes = [4, 5, 6, 5]
    n_frames = len(sizes)
    d_c = 6
    d_z = 4
    f_idx = np.concatenate([np.full(s, i, dtype=np.int64) for i, s in enumerate(sizes)])
    n_cand = len(f_idx)

    X = rng.normal(size=(n_cand, d_c))
    Z = rng.normal(size=(n_frames, d_z))
    w_f = rng.uniform(0.5, 1.5, size=n_frames)

    # Conditional logit gradient check against finite differences.
    tgt_cond = np.zeros(n_cand, dtype=bool)
    offset = 0
    for i, s in enumerate(sizes):
        tgt_cond[offset + (i % s)] = True
        offset += s

    w0 = rng.normal(scale=0.3, size=d_c)
    loss0, grad_ana = conditional_logit_objective_and_grad(w0, X, f_idx, tgt_cond, w_f, l2_reg=0.05)
    assert np.isfinite(loss0)

    eps = 1e-6
    grad_num = np.zeros_like(w0)
    for j in range(d_c):
        e = np.zeros_like(w0)
        e[j] = eps
        lp, _ = conditional_logit_objective_and_grad(w0 + e, X, f_idx, tgt_cond, w_f, l2_reg=0.05)
        lm, _ = conditional_logit_objective_and_grad(w0 - e, X, f_idx, tgt_cond, w_f, l2_reg=0.05)
        grad_num[j] = (lp - lm) / (2.0 * eps)
    assert np.allclose(grad_ana, grad_num, atol=1e-6, rtol=1e-6)

    # Unified logit gradient check (mix of attack_shot and outside_target frames).
    tgt_out = np.array([False, True, False, True], dtype=bool)
    tgt_cand_u = tgt_cond.copy()
    # Zero out candidate targets on frames where outside option is the target.
    for fid in np.flatnonzero(tgt_out):
        tgt_cand_u[f_idx == fid] = False

    theta0 = rng.normal(scale=0.25, size=d_c + d_z + 1)
    u_loss0, u_grad_ana = unified_logit_objective_and_grad(
        theta0, X, f_idx, tgt_cand_u, Z, tgt_out, w_f, l2_reg=0.05
    )
    assert np.isfinite(u_loss0)
    u_grad_num = np.zeros_like(theta0)
    for j in range(len(theta0)):
        e = np.zeros_like(theta0)
        e[j] = eps
        lp, _ = unified_logit_objective_and_grad(
            theta0 + e, X, f_idx, tgt_cand_u, Z, tgt_out, w_f, l2_reg=0.05
        )
        lm, _ = unified_logit_objective_and_grad(
            theta0 - e, X, f_idx, tgt_cand_u, Z, tgt_out, w_f, l2_reg=0.05
        )
        u_grad_num[j] = (lp - lm) / (2.0 * eps)
    assert np.allclose(u_grad_ana, u_grad_num, atol=1e-6, rtol=1e-6)


def test_end_to_end_synthetic_training_and_anchor_weights(xg_scorer: HypotheticalXGScorer):
    ga, tr, sa = _build_synthetic_cohort(n_games=12, include_opponent_shots=True)
    ds = build_opportunity_dataset(ga, tr, sa, horizon_s=2.0, scorer=xg_scorer)

    # Verify anchor_weight per goal sums to 1.0.
    per_goal_sums = ds.anchors.groupby(["game_id", "event_id"])["anchor_weight"].sum()
    assert np.allclose(per_goal_sums.to_numpy(), 1.0, atol=1e-12)
    # Never includes tau == 0 release or post-release anchors.
    assert (ds.anchors["tau"] > 0.0).all()

    splits = split_by_game_chronological(ds, train_frac=0.6, val_frac=0.2)
    train_ds, val_ds, test_ds = splits["train"], splits["val"], splits["test"]

    models = [
        FactorizedOpportunityModel(
            "factorized_logit",
            ShotOccurrenceModel("logit"),
            ConditionalLogitModel(),
        ).fit(train_ds, val_ds),
        FactorizedOpportunityModel(
            "factorized_tree",
            ShotOccurrenceModel("xgb"),
            TreeConditionalChoiceModel(),
        ).fit(train_ds, val_ds),
        UnifiedChoiceModel("unified_logit").fit(train_ds, val_ds),
        UnifiedTreeChoiceModel("unified_tree").fit(train_ds, val_ds),
    ]
    uniform = BaselineOpportunityModel("uniform").fit(train_ds)
    uni_metrics = evaluate_opportunity_predictions(test_ds, uniform.predict(test_ds))

    for mdl in models:
        preds = mdl.predict(test_ds)
        # Probability simplex invariants across variable team sizes (4v5, 5v5, 6v5).
        sum_f = preds.candidate_probs.groupby("anchor_id")["F_i"].sum().to_numpy()
        p_opp = preds.frame_probs["P_opponent_shot"].to_numpy()
        p_no = preds.frame_probs["P_no_shot"].to_numpy()
        assert np.allclose(sum_f + p_opp + p_no, 1.0, atol=1e-12)
        sum_cond = preds.candidate_probs.groupby("anchor_id")["P_cond_shooter"].sum().to_numpy()
        assert np.allclose(sum_cond, 1.0, atol=1e-12)

        metrics = evaluate_opportunity_predictions(test_ds, preds)
        assert metrics["top1_acc"] >= 0.85
        assert metrics["top1_acc"] > uni_metrics["top1_acc"]
        assert metrics["cond_log_loss"] < uni_metrics["cond_log_loss"]


def test_rare_zero_opponent_shot_fallback(xg_scorer: HypotheticalXGScorer):
    # Verify Stage 1 handles zero opponent_shot rows gracefully and keeps 3-column simplex.
    ga, tr, sa = _build_synthetic_cohort(n_games=6, include_opponent_shots=False)
    ds = build_opportunity_dataset(ga, tr, sa, horizon_s=2.0, scorer=xg_scorer)
    splits = split_by_game_chronological(ds, train_frac=0.6, val_frac=0.2)
    mdl = FactorizedOpportunityModel(
        "factorized_logit",
        ShotOccurrenceModel("logit"),
        ConditionalLogitModel(),
    ).fit(splits["train"], splits["val"])
    preds = mdl.predict(splits["test"])
    assert np.allclose(preds.frame_probs["P_opponent_shot"], 0.0, atol=1e-12)
    sum_f = preds.candidate_probs.groupby("anchor_id")["F_i"].sum().to_numpy()
    assert np.allclose(sum_f + preds.frame_probs["P_no_shot"].to_numpy(), 1.0, atol=1e-12)
