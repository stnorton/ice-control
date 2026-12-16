"""Zero-leakage 5-fold game-grouped Out-of-Fold (OOF) ML opportunity scoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

from ice_control.aggregation import POPULATION_LABEL
from ice_control.control import estimate_velocities
from ice_control.opportunity.dataset import (
    FORBIDDEN_COLUMNS,
    OpportunityDataset,
    extract_frame_features,
)
from ice_control.opportunity.heuristic import HeuristicParams
from ice_control.opportunity.model import (
    FactorizedOpportunityModel,
    OpportunityPredictions,
    ShotOccurrenceModel,
    TreeConditionalChoiceModel,
    evaluate_opportunity_predictions,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer

GOAL_ML_METRIC_COLS: tuple[str, ...] = (
    "O_attack_ml",
    "F_attack_total_ml",
    "O_attack_ml_pre05",
    "F_attack_total_ml_pre05",
    "O_attack_heur",
)

PLAYER_ML_METRIC_COLS: tuple[str, ...] = (
    "O_i_ml",
    "F_i_ml",
    "on_ice_O_attack_ml",
    "O_i_ml_share",
    "O_i_ml_pre05",
    "O_i_heur",
    "O_i_heur_share",
)


def assign_game_folds(anchors: pd.DataFrame, *, n_folds: int = 5) -> dict[int, int]:
    """Deterministically partition unique ``game_id``s into ``n_folds`` disjoint folds."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if anchors.empty:
        raise ValueError("anchors must not be empty")

    unique_games = anchors["game_id"].nunique()
    if unique_games < n_folds:
        raise ValueError(f"Need at least {n_folds} unique games, got {unique_games}")

    gkf = GroupKFold(n_splits=n_folds)
    groups = anchors["game_id"].to_numpy(dtype=np.int64)
    dummy_x = np.zeros((len(anchors), 1), dtype=np.float64)

    game_to_fold: dict[int, int] = {}
    fold_game_sets: list[set[int]] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(dummy_x, groups=groups)):
        tr_games = set(int(g) for g in anchors.iloc[tr_idx]["game_id"].unique())
        te_games = set(int(g) for g in anchors.iloc[te_idx]["game_id"].unique())
        if not tr_games.isdisjoint(te_games):
            raise AssertionError(f"Fold {fold_idx} has game_id overlap between train+val and test")
        fold_game_sets.append(te_games)
        for gid in te_games:
            game_to_fold[gid] = fold_idx

    # Assert pairwise disjointness across all folds.
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            if not fold_game_sets[i].isdisjoint(fold_game_sets[j]):
                raise AssertionError(f"Folds {i} and {j} share game_id values")

    return game_to_fold


def _resolve_goal_fold(
    game_id: int,
    game_to_fold_map: dict[int, int],
    n_folds: int,
) -> int:
    """Resolve a goal's held-out fold id, with deterministic fallback for 0-anchor games."""
    gid = int(game_id)
    if gid in game_to_fold_map:
        return int(game_to_fold_map[gid])
    return int(gid % n_folds)


def fit_oof_factorized_tree(
    dataset: OpportunityDataset,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[dict[int, FactorizedOpportunityModel], dict[int, int], dict[str, Any]]:
    """Train 5-fold game-grouped OOF ``factorized_tree`` models with chronological 80/20 inner split."""
    anchors = dataset.anchors
    game_to_fold_map = assign_game_folds(anchors, n_folds=n_folds)

    game_dates = (
        anchors[["game_id", "game_date"]]
        .drop_duplicates("game_id")
        .sort_values(["game_date", "game_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    fold_models: dict[int, FactorizedOpportunityModel] = {}
    oof_frame_chunks: list[pd.DataFrame] = []
    oof_cand_chunks: list[pd.DataFrame] = []
    per_fold_metrics: list[dict[str, Any]] = []

    for fold_k in range(n_folds):
        test_games = [gid for gid, fk in game_to_fold_map.items() if fk == fold_k]
        tv_mask = ~game_dates["game_id"].isin(test_games)
        tv_games_sorted = game_dates.loc[tv_mask, "game_id"].to_numpy(dtype=np.int64)

        n_tv = len(tv_games_sorted)
        if n_tv < 2:
            inner_train_games = tv_games_sorted
            inner_val_games = np.empty(0, dtype=np.int64)
        else:
            cut = max(1, int(round(0.8 * n_tv)))
            if cut >= n_tv:
                cut = n_tv - 1
            inner_train_games = tv_games_sorted[:cut]
            inner_val_games = tv_games_sorted[cut:]

        test_set = set(int(g) for g in test_games)
        in_tr_set = set(int(g) for g in inner_train_games)
        in_va_set = set(int(g) for g in inner_val_games)
        assert in_tr_set.isdisjoint(test_set)
        assert in_va_set.isdisjoint(test_set)
        assert in_tr_set.isdisjoint(in_va_set)

        inner_train_ds = dataset.subset_by_games(inner_train_games)
        inner_val_ds = (
            dataset.subset_by_games(inner_val_games) if len(inner_val_games) > 0 else None
        )
        test_ds = dataset.subset_by_games(test_games)

        model = FactorizedOpportunityModel(
            "factorized_tree",
            ShotOccurrenceModel("xgb", random_state=seed + fold_k),
            TreeConditionalChoiceModel(random_state=seed + fold_k),
        ).fit(inner_train_ds, inner_val_ds)

        fold_preds = model.predict(test_ds)
        fold_eval = evaluate_opportunity_predictions(test_ds, fold_preds)
        per_fold_metrics.append(
            {
                "fold": int(fold_k),
                "n_train_games": int(len(inner_train_games)),
                "n_val_games": int(len(inner_val_games)),
                "n_test_games": int(len(test_games)),
                "n_test_goals": int(test_ds.anchors[["game_id", "event_id"]].drop_duplicates().shape[0]),
                "n_test_anchors": int(fold_eval["n_anchors"]),
                "cond_log_loss": float(fold_eval["cond_log_loss"]),
                "top1_acc": float(fold_eval["top1_acc"]),
                "mrr": float(fold_eval["mrr"]),
                "full_joint_log_loss": float(fold_eval["full_joint_log_loss"]),
                "shot_occ_ece": float(fold_eval["shot_occ_ece"]),
                "F_i_ece": float(fold_eval["F_i_ece"]),
                "stage1_best_params": model.stage1.best_params,
                "stage2_best_params": model.stage2.best_params,
            }
        )

        fold_models[fold_k] = model
        oof_frame_chunks.append(fold_preds.frame_probs)
        oof_cand_chunks.append(fold_preds.candidate_probs)

    # Realign combined OOF predictions to dataset's exact anchor & candidate row order.
    oof_frame_all = (
        anchors[["anchor_id"]]
        .merge(pd.concat(oof_frame_chunks, ignore_index=True), on="anchor_id", how="left", validate="one_to_one")
    )
    oof_cand_all = (
        dataset.candidates[["anchor_id", "player_id"]]
        .merge(
            pd.concat(oof_cand_chunks, ignore_index=True),
            on=["anchor_id", "player_id"],
            how="left",
            validate="one_to_one",
        )
    )
    oof_preds = OpportunityPredictions(
        model_name="factorized_tree_oof",
        frame_probs=oof_frame_all,
        candidate_probs=oof_cand_all,
    )
    eval_all = evaluate_opportunity_predictions(dataset, oof_preds)

    oof_metrics: dict[str, Any] = {
        "n_folds": int(n_folds),
        "horizon_s": float(dataset.horizon_s),
        "n_games": int(anchors["game_id"].nunique()),
        "n_goals": int(anchors[["game_id", "event_id"]].drop_duplicates().shape[0]),
        "n_anchors": int(eval_all["n_anchors"]),
        "n_attack_shot_anchors": int(eval_all["n_attack_shot_anchors"]),
        "oof_cond_log_loss": float(eval_all["cond_log_loss"]),
        "oof_cond_brier": float(eval_all["cond_brier"]),
        "oof_top1": float(eval_all["top1_acc"]),
        "oof_top2": float(eval_all["top2_acc"]),
        "oof_mrr": float(eval_all["mrr"]),
        "oof_joint_log_loss": float(eval_all["full_joint_log_loss"]),
        "oof_joint_brier": float(eval_all["full_joint_brier"]),
        "oof_shot_occ_log_loss": float(eval_all["shot_occ_log_loss"]),
        "oof_shot_occ_brier": float(eval_all["shot_occ_brier"]),
        "oof_shot_occ_ece": float(eval_all["shot_occ_ece"]),
        "oof_F_i_ece": float(eval_all["F_i_ece"]),
        "oof_three_class_shot_log_loss": eval_all["three_class_shot_log_loss"],
        "oof_mean_O_attack_ML": float(eval_all["mean_O_attack_ML"]),
        "shot_occ_calibration_bins": eval_all["shot_occ_calibration_bins"],
        "F_i_calibration_bins": eval_all["F_i_calibration_bins"],
        "per_fold": per_fold_metrics,
    }
    return fold_models, game_to_fold_map, oof_metrics


def _score_selected_frames_oof(
    vel_frames: pd.DataFrame,
    fold_models: dict[int, FactorizedOpportunityModel],
    game_to_fold_map: dict[int, int],
    *,
    n_folds: int,
    scorer: HypotheticalXGScorer,
    cfg: HeuristicParams,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract causal features via ``extract_frame_features`` and score frames OOF in batches."""
    if vel_frames.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Preserve frame metadata separately, then strip all FORBIDDEN_COLUMNS prior to extraction.
    work = vel_frames.sort_values(["game_id", "event_id", "frame_idx"], kind="mergesort").reset_index(
        drop=True
    )
    sec_vals = (
        pd.to_numeric(work["seconds_to_shot"], errors="coerce").to_numpy(dtype=np.float64)
        if "seconds_to_shot" in work.columns
        else np.zeros(len(work), dtype=np.float64)
    )
    drop_cols = [c for c in work.columns if c in FORBIDDEN_COLUMNS]
    clean = work.drop(columns=drop_cols) if drop_cols else work

    ent_str = clean["entity_type"].astype(str).to_numpy()
    is_puck_arr = ent_str == "puck"
    is_player_arr = ent_str == "player"
    is_sc_arr = clean["is_scoring_team"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    is_gk_arr = clean["is_goalie"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    is_att_sk = is_player_arr & is_sc_arr & (~is_gk_arr)

    # Pre-score hypothetical xG once across all attacking skaters for fast batch execution.
    att_indices = np.flatnonzero(is_att_sk)
    q_all = np.full(len(clean), np.nan, dtype=np.float64)
    q_stat_all = np.full(len(clean), "missing", dtype=object)
    if len(att_indices) > 0:
        batch_xg = scorer.score_points(
            clean.loc[att_indices, "x_att"].to_numpy(dtype=np.float64),
            clean.loc[att_indices, "y_att"].to_numpy(dtype=np.float64),
            policy="neutral_marginalized",
            is_forward_mode="common_forward",
            rink_tolerance=1.0,
        )
        q_all[att_indices] = batch_xg["q"].to_numpy(dtype=np.float64)
        q_stat_all[att_indices] = batch_xg["q_status"].astype(str).to_numpy()

    g_arr = clean["game_id"].to_numpy(dtype=np.int64)
    e_arr = clean["event_id"].to_numpy(dtype=np.int64)
    f_arr = clean["frame_idx"].to_numpy(dtype=np.int64)
    x_arr = clean["x_att"].to_numpy(dtype=np.float64)
    y_arr = clean["y_att"].to_numpy(dtype=np.float64)

    boundaries = np.flatnonzero(
        (g_arr[1:] != g_arr[:-1]) | (e_arr[1:] != e_arr[:-1]) | (f_arr[1:] != f_arr[:-1])
    ) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(clean)]))

    anchor_records: list[dict[str, Any]] = []
    cand_chunks: list[pd.DataFrame] = []
    anchor_id = 0

    for j in range(len(starts)):
        lo, hi = int(starts[j]), int(ends[j])
        n_puck = int(np.sum(is_puck_arr[lo:hi]))
        if n_puck != 1:
            continue
        puck_pos = lo + int(np.flatnonzero(is_puck_arr[lo:hi])[0])
        if not (np.isfinite(x_arr[puck_pos]) and np.isfinite(y_arr[puck_pos])):
            continue

        local_att = np.flatnonzero(is_att_sk[lo:hi])
        if len(local_att) == 0:
            continue

        frame_df = clean.iloc[lo:hi]
        att_abs = lo + local_att
        try:
            frame_summary, cand_df = extract_frame_features(
                frame_df,
                scorer,
                cfg,
                precomputed_q=(q_all[att_abs], q_stat_all[att_abs]),
            )
        except ValueError:
            continue

        gid = int(g_arr[lo])
        eid = int(e_arr[lo])
        fidx = int(f_arr[lo])
        fold_id = _resolve_goal_fold(gid, game_to_fold_map, n_folds)

        cand_df = cand_df.copy()
        cand_df.insert(0, "fold_id", fold_id)
        cand_df.insert(0, "seconds_to_shot", float(sec_vals[lo]))
        cand_df.insert(0, "frame_idx", fidx)
        cand_df.insert(0, "event_id", eid)
        cand_df.insert(0, "game_id", gid)
        cand_df.insert(0, "anchor_id", anchor_id)
        cand_chunks.append(cand_df)

        rec: dict[str, Any] = {
            "anchor_id": anchor_id,
            "game_id": gid,
            "event_id": eid,
            "frame_idx": fidx,
            "seconds_to_shot": float(sec_vals[lo]),
            "fold_id": fold_id,
            "n_attack_skaters": int(len(cand_df)),
        }
        rec.update(frame_summary)
        anchor_records.append(rec)
        anchor_id += 1

    if not anchor_records:
        return pd.DataFrame(), pd.DataFrame()

    anchors_df = pd.DataFrame(anchor_records)
    cands_df = pd.concat(cand_chunks, ignore_index=True)

    # Batch-score per fold using strictly each goal's held-out OOF fold model.
    pred_frame_chunks: list[pd.DataFrame] = []
    pred_cand_chunks: list[pd.DataFrame] = []
    for fold_id, fold_anc in anchors_df.groupby("fold_id", sort=True):
        fk = int(fold_id)
        if fk not in fold_models:
            raise KeyError(f"Missing fold model for fold_id={fk}")
        fold_cand = cands_df.loc[cands_df["fold_id"] == fk].reset_index(drop=True)
        fold_ds = OpportunityDataset(
            anchors=fold_anc.reset_index(drop=True),
            candidates=fold_cand,
            horizon_s=2.0,
            audit_counts={},
        )
        preds = fold_models[fk].predict(fold_ds)
        pred_frame_chunks.append(preds.frame_probs)
        pred_cand_chunks.append(preds.candidate_probs)

    pred_frame_all = pd.concat(pred_frame_chunks, ignore_index=True).rename(
        columns={
            "P_attack_shot": "F_attack_total_ml",
            "P_opponent_shot": "P_opponent_shot_ml",
            "P_no_shot": "P_no_shot_ml",
            "P_other": "P_other_ml",
            "O_attack_ML": "O_attack_ml",
        }
    )
    pred_cand_all = pd.concat(pred_cand_chunks, ignore_index=True).rename(
        columns={
            "P_cond_shooter": "P_cond_shooter_ml",
            "F_i": "F_i_ml",
            "O_i": "O_i_ml",
        }
    )

    frame_out = anchors_df.merge(pred_frame_all, on="anchor_id", how="left", validate="one_to_one")
    cand_out = cands_df.merge(
        pred_cand_all, on=["anchor_id", "player_id"], how="left", validate="one_to_one"
    )
    return frame_out, cand_out


def _select_target_offset_frames(
    vel_tracking: pd.DataFrame,
    target_offset: float,
    *,
    atol: float = 1e-4,
    prefer_shot_frame: bool = False,
) -> pd.DataFrame:
    """Select one canonical pre-release frame per ``(game_id, event_id)`` near ``target_offset``."""
    sec = pd.to_numeric(vel_tracking["seconds_to_shot"], errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(sec) & (np.abs(sec - target_offset) <= atol)
    sub = vel_tracking.loc[mask].copy()
    if sub.empty:
        return sub

    sub["_diff"] = np.abs(
        pd.to_numeric(sub["seconds_to_shot"], errors="coerce").to_numpy(dtype=np.float64)
        - target_offset
    )
    if prefer_shot_frame and "is_shot_frame" in sub.columns:
        sub["_not_shot"] = ~sub["is_shot_frame"].fillna(False).to_numpy(dtype=bool)
        key_df = (
            sub[["game_id", "event_id", "frame_idx", "_not_shot", "_diff"]]
            .drop_duplicates(["game_id", "event_id", "frame_idx"])
            .sort_values(["game_id", "event_id", "_not_shot", "_diff", "frame_idx"], kind="mergesort")
            .drop_duplicates(["game_id", "event_id"])
            [["game_id", "event_id", "frame_idx"]]
        )
    else:
        key_df = (
            sub[["game_id", "event_id", "frame_idx", "_diff"]]
            .drop_duplicates(["game_id", "event_id", "frame_idx"])
            .sort_values(["game_id", "event_id", "_diff", "frame_idx"], kind="mergesort")
            .drop_duplicates(["game_id", "event_id"])
            [["game_id", "event_id", "frame_idx"]]
        )
    return sub.drop(columns=[c for c in ("_diff", "_not_shot") if c in sub.columns]).merge(
        key_df, on=["game_id", "event_id", "frame_idx"], how="inner"
    )


def score_goals_oof_ml(
    goal_audit: pd.DataFrame,
    tracking: pd.DataFrame,
    fold_models: dict[int, FactorizedOpportunityModel],
    game_to_fold_map: dict[int, int],
    *,
    n_folds: int = 5,
    scorer: HypotheticalXGScorer | None = None,
    heuristic_params: HeuristicParams | None = None,
    goal_chunk_size: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every ``ready`` goal OOF at ``t = 0.0 s`` (release) and ``t = -0.5 s`` (``pre05``)."""
    xg_scorer = scorer if scorer is not None else HypotheticalXGScorer()
    cfg = heuristic_params if heuristic_params is not None else HeuristicParams()

    ready_goals = (
        goal_audit.loc[goal_audit["quality_status"].astype(str) == "ready"]
        .drop_duplicates(["game_id", "event_id"])
        .sort_values(["game_id", "event_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    if ready_goals.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Keep only columns needed for causal velocity estimation, frame selection, and features.
    needed_cols = [
        c
        for c in (
            "game_id",
            "event_id",
            "entity_id",
            "frame_idx",
            "time_stamp",
            "seconds_to_shot",
            "is_shot_frame",
            "entity_type",
            "player_id",
            "is_scoring_team",
            "is_goalie",
            "is_home",
            "x_att",
            "y_att",
            "context_home_score",
            "context_away_score",
            "scoring_team_id",
            "home_team_id",
        )
        if c in tracking.columns
    ]
    tr_slim = tracking[needed_cols]

    # Pre-filter strictly pre-release + release (seconds_to_shot <= 0.0) BEFORE velocity estimation.
    sec_all = pd.to_numeric(tr_slim["seconds_to_shot"], errors="coerce").to_numpy(dtype=np.float64)
    pre_mask = np.isfinite(sec_all) & (sec_all <= 0.0 + 1e-9)
    tr_pre = tr_slim.loc[pre_mask]

    rel_frame_chunks: list[pd.DataFrame] = []
    rel_cand_chunks: list[pd.DataFrame] = []
    pre05_frame_chunks: list[pd.DataFrame] = []
    pre05_cand_chunks: list[pd.DataFrame] = []

    step = max(1, int(goal_chunk_size))
    for start in range(0, len(ready_goals), step):
        chunk_keys = ready_goals.iloc[start : start + step][["game_id", "event_id"]]
        pre_chunk = tr_pre.merge(chunk_keys, on=["game_id", "event_id"], how="inner")
        if pre_chunk.empty:
            continue
        vel_chunk = estimate_velocities(pre_chunk)

        rel_frames = _select_target_offset_frames(
            vel_chunk, 0.0, atol=1e-4, prefer_shot_frame=True
        )
        pre05_frames = _select_target_offset_frames(vel_chunk, -0.5, atol=1e-4)

        rf, rc = _score_selected_frames_oof(
            rel_frames,
            fold_models,
            game_to_fold_map,
            n_folds=n_folds,
            scorer=xg_scorer,
            cfg=cfg,
        )
        if not rf.empty:
            rel_frame_chunks.append(rf)
            rel_cand_chunks.append(rc)

        pf, pc = _score_selected_frames_oof(
            pre05_frames,
            fold_models,
            game_to_fold_map,
            n_folds=n_folds,
            scorer=xg_scorer,
            cfg=cfg,
        )
        if not pf.empty:
            pre05_frame_chunks.append(pf)
            pre05_cand_chunks.append(pc)

    if not rel_frame_chunks:
        return pd.DataFrame(), pd.DataFrame()

    rel_frame_out = pd.concat(rel_frame_chunks, ignore_index=True)
    rel_cand_out = pd.concat(rel_cand_chunks, ignore_index=True)
    pre05_frame_out = (
        pd.concat(pre05_frame_chunks, ignore_index=True) if pre05_frame_chunks else pd.DataFrame()
    )
    pre05_cand_out = (
        pd.concat(pre05_cand_chunks, ignore_index=True) if pre05_cand_chunks else pd.DataFrame()
    )

    ready_keys = ready_goals[["game_id", "event_id"]]

    # Build goal-level output aligned to ready_goals.
    rel_goal_cols = rel_frame_out[
        [
            "game_id",
            "event_id",
            "fold_id",
            "frame_idx",
            "n_attack_skaters",
            "possession_state",
            "O_attack_ml",
            "F_attack_total_ml",
            "P_opponent_shot_ml",
            "P_no_shot_ml",
            "P_other_ml",
            "O_attack_heur",
            "F_attack_total_heur",
            "F_other_heur",
        ]
    ].rename(columns={"frame_idx": "frame_idx_release"})

    goal_ml_df = ready_keys.merge(rel_goal_cols, on=["game_id", "event_id"], how="left")
    if not pre05_frame_out.empty:
        pre05_goal_cols = pre05_frame_out[
            [
                "game_id",
                "event_id",
                "frame_idx",
                "possession_state",
                "O_attack_ml",
                "F_attack_total_ml",
                "P_opponent_shot_ml",
                "P_no_shot_ml",
                "P_other_ml",
                "O_attack_heur",
                "F_attack_total_heur",
            ]
        ].rename(
            columns={
                "frame_idx": "frame_idx_pre05",
                "possession_state": "possession_state_pre05",
                "O_attack_ml": "O_attack_ml_pre05",
                "F_attack_total_ml": "F_attack_total_ml_pre05",
                "P_opponent_shot_ml": "P_opponent_shot_ml_pre05",
                "P_no_shot_ml": "P_no_shot_ml_pre05",
                "P_other_ml": "P_other_ml_pre05",
                "O_attack_heur": "O_attack_heur_pre05",
                "F_attack_total_heur": "F_attack_total_heur_pre05",
            }
        )
        goal_ml_df = goal_ml_df.merge(
            pre05_goal_cols, on=["game_id", "event_id"], how="left", validate="one_to_one"
        )
    else:
        for col in (
            "frame_idx_pre05",
            "possession_state_pre05",
            "O_attack_ml_pre05",
            "F_attack_total_ml_pre05",
            "P_opponent_shot_ml_pre05",
            "P_no_shot_ml_pre05",
            "P_other_ml_pre05",
            "O_attack_heur_pre05",
            "F_attack_total_heur_pre05",
        ):
            goal_ml_df[col] = np.nan

    goal_ml_df["population_label"] = POPULATION_LABEL

    # Build player-level output (attacking skaters on ice at release + Finisher vs Playmaker shares).
    rel_team_totals = rel_frame_out[
        ["game_id", "event_id", "O_attack_ml", "O_attack_heur"]
    ].rename(
        columns={
            "O_attack_ml": "on_ice_O_attack_ml",
            "O_attack_heur": "on_ice_O_attack_heur",
        }
    )

    player_ml_df = rel_cand_out[
        [
            "game_id",
            "event_id",
            "player_id",
            "fold_id",
            "frame_idx",
            "q_i",
            "P_cond_shooter_ml",
            "F_i_ml",
            "O_i_ml",
            "F_i_heur",
            "P_cond_heur",
            "O_i_heur",
        ]
    ].merge(rel_team_totals, on=["game_id", "event_id"], how="left", validate="many_to_one")

    on_ice_ml = player_ml_df["on_ice_O_attack_ml"].to_numpy(dtype=np.float64)
    o_i_ml = player_ml_df["O_i_ml"].to_numpy(dtype=np.float64)
    player_ml_df["O_i_ml_share"] = np.where(on_ice_ml > 0.0, o_i_ml / on_ice_ml, np.nan)

    on_ice_heur = player_ml_df["on_ice_O_attack_heur"].to_numpy(dtype=np.float64)
    o_i_heur = player_ml_df["O_i_heur"].to_numpy(dtype=np.float64)
    player_ml_df["O_i_heur_share"] = np.where(on_ice_heur > 0.0, o_i_heur / on_ice_heur, np.nan)

    # Attach t = -0.5 s (pre05) frame team total and player-level pre05 scores.
    if not pre05_frame_out.empty:
        pre05_team_totals = pre05_frame_out[["game_id", "event_id", "O_attack_ml"]].rename(
            columns={"O_attack_ml": "on_ice_O_attack_ml_pre05"}
        )
        player_ml_df = player_ml_df.merge(
            pre05_team_totals, on=["game_id", "event_id"], how="left", validate="many_to_one"
        )
    else:
        player_ml_df["on_ice_O_attack_ml_pre05"] = np.nan

    if not pre05_cand_out.empty:
        pre05_p_cols = pre05_cand_out[
            [
                "game_id",
                "event_id",
                "player_id",
                "q_i",
                "P_cond_shooter_ml",
                "F_i_ml",
                "O_i_ml",
                "F_i_heur",
                "O_i_heur",
            ]
        ].rename(
            columns={
                "q_i": "q_i_pre05",
                "P_cond_shooter_ml": "P_cond_shooter_ml_pre05",
                "F_i_ml": "F_i_ml_pre05",
                "O_i_ml": "O_i_ml_pre05",
                "F_i_heur": "F_i_heur_pre05",
                "O_i_heur": "O_i_heur_pre05",
            }
        )
        player_ml_df = player_ml_df.merge(
            pre05_p_cols,
            on=["game_id", "event_id", "player_id"],
            how="left",
            validate="one_to_one",
        )
    else:
        for col in (
            "q_i_pre05",
            "P_cond_shooter_ml_pre05",
            "F_i_ml_pre05",
            "O_i_ml_pre05",
            "F_i_heur_pre05",
            "O_i_heur_pre05",
        ):
            player_ml_df[col] = np.nan

    on_ice_pre05 = player_ml_df["on_ice_O_attack_ml_pre05"].to_numpy(dtype=np.float64)
    o_i_pre05 = player_ml_df["O_i_ml_pre05"].to_numpy(dtype=np.float64)
    player_ml_df["O_i_ml_pre05_share"] = np.where(
        (on_ice_pre05 > 0.0) & np.isfinite(o_i_pre05),
        o_i_pre05 / on_ice_pre05,
        np.nan,
    )

    player_ml_df["is_scoring_team"] = True
    player_ml_df["is_goalie"] = False
    if "observed_buildup_seconds" in ready_goals.columns:
        obs_map = ready_goals[["game_id", "event_id", "observed_buildup_seconds"]].copy()
        obs_map["observed_buildup_seconds"] = (
            pd.to_numeric(obs_map["observed_buildup_seconds"], errors="coerce").fillna(0.0)
        )
        player_ml_df = player_ml_df.merge(
            obs_map, on=["game_id", "event_id"], how="left", validate="many_to_one"
        )
    else:
        player_ml_df["observed_buildup_seconds"] = 0.0
    player_ml_df["population_label"] = POPULATION_LABEL

    return goal_ml_df, player_ml_df


def score_review_buildup_oof_ml(
    goal_audit: pd.DataFrame,
    tracking: pd.DataFrame,
    fold_models: dict[int, FactorizedOpportunityModel],
    game_to_fold_map: dict[int, int],
    *,
    n_folds: int = 5,
    window_s: float = 5.0,
    sample_step_s: float = 0.5,
    scorer: HypotheticalXGScorer | None = None,
    heuristic_params: HeuristicParams | None = None,
) -> pd.DataFrame:
    """Score the review-selected goals' 5-s buildup frames (0.5 s cadence) strictly OOF."""
    xg_scorer = scorer if scorer is not None else HypotheticalXGScorer()
    cfg = heuristic_params if heuristic_params is not None else HeuristicParams()

    rev_mask = goal_audit["quality_status"].astype(str) == "ready"
    if "selected_for_review" in goal_audit.columns:
        rev_mask &= goal_audit["selected_for_review"].fillna(False).to_numpy(dtype=bool)
    review_goals = (
        goal_audit.loc[rev_mask, ["game_id", "event_id"]]
        .drop_duplicates()
        .sort_values(["game_id", "event_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    if review_goals.empty:
        return pd.DataFrame()

    sec_all = pd.to_numeric(tracking["seconds_to_shot"], errors="coerce").to_numpy(dtype=np.float64)
    pre_mask = np.isfinite(sec_all) & (sec_all <= 0.0 + 1e-9)
    pre_tracking = tracking.loc[pre_mask].merge(review_goals, on=["game_id", "event_id"], how="inner")
    vel_tracking = estimate_velocities(pre_tracking)

    targets = np.sort(-np.arange(0.0, float(window_s) + 1e-9, float(sample_step_s)))
    tol = 0.5 * float(sample_step_s) + 1e-6

    selected_keys: list[dict[str, int]] = []
    unique_frame_meta = (
        vel_tracking[["game_id", "event_id", "frame_idx", "seconds_to_shot"]]
        .drop_duplicates(["game_id", "event_id", "frame_idx"])
        .sort_values(["game_id", "event_id", "seconds_to_shot", "frame_idx"], kind="mergesort")
    )
    for (gid, eid), grp in unique_frame_meta.groupby(["game_id", "event_id"], sort=False):
        times = pd.to_numeric(grp["seconds_to_shot"], errors="coerce").to_numpy(dtype=np.float64)
        fidxs = grp["frame_idx"].to_numpy(dtype=np.int64)
        seen_pos: set[int] = set()
        for t_target in targets:
            diffs = np.abs(times - t_target)
            best_pos = int(np.argmin(diffs))
            if diffs[best_pos] <= tol and best_pos not in seen_pos:
                seen_pos.add(best_pos)
                selected_keys.append(
                    {"game_id": int(gid), "event_id": int(eid), "frame_idx": int(fidxs[best_pos])}
                )

    if not selected_keys:
        return pd.DataFrame()

    sel_frames = vel_tracking.merge(
        pd.DataFrame(selected_keys), on=["game_id", "event_id", "frame_idx"], how="inner"
    )
    frame_out, cand_out = _score_selected_frames_oof(
        sel_frames,
        fold_models,
        game_to_fold_map,
        n_folds=n_folds,
        scorer=xg_scorer,
        cfg=cfg,
    )
    if frame_out.empty or cand_out.empty:
        return pd.DataFrame()

    frame_cols = frame_out[
        [
            "anchor_id",
            "possession_state",
            "O_attack_ml",
            "F_attack_total_ml",
            "P_opponent_shot_ml",
            "P_no_shot_ml",
            "P_other_ml",
            "O_attack_heur",
            "F_attack_total_heur",
            "F_other_heur",
        ]
    ]
    buildup_df = (
        cand_out[
            [
                "game_id",
                "event_id",
                "frame_idx",
                "seconds_to_shot",
                "fold_id",
                "anchor_id",
                "player_id",
                "q_i",
                "P_cond_shooter_ml",
                "F_i_ml",
                "O_i_ml",
                "F_i_heur",
                "P_cond_heur",
                "O_i_heur",
            ]
        ]
        .merge(frame_cols, on="anchor_id", how="left", validate="many_to_one")
        .drop(columns=["anchor_id"])
    )
    o_att = buildup_df["O_attack_ml"].to_numpy(dtype=np.float64)
    o_i = buildup_df["O_i_ml"].to_numpy(dtype=np.float64)
    buildup_df["O_i_ml_share"] = np.where(o_att > 0.0, o_i / o_att, np.nan)
    buildup_df["population_label"] = POPULATION_LABEL
    return buildup_df.sort_values(
        ["game_id", "event_id", "seconds_to_shot", "O_i_ml"],
        ascending=[True, True, True, False],
        kind="mergesort",
    ).reset_index(drop=True)


def compute_rank_correlation_diagnostics(
    player_ml_summary: pd.DataFrame,
    baseline_player_summary: pd.DataFrame | None = None,
    *,
    stratum: str = "5v5_goalies",
    min_goals: int = 25,
) -> dict[str, Any]:
    """Compute Spearman and Pearson correlations across ``O_i_ml``, ``O_i_ml_pre05``, ``O_i_heur``, and ``B_i``."""
    ml_sub = player_ml_summary.loc[
        (player_ml_summary["stratum"] == stratum)
        & (player_ml_summary["role"] == "attacking_buildup")
        & (~player_ml_summary["is_goalie"])
        & (player_ml_summary["n_goals"] >= min_goals)
    ].copy()

    join_keys = ["season", "player_id", "team_id", "role", "stratum", "is_unstratified"]
    if baseline_player_summary is not None and not baseline_player_summary.empty:
        base_cols = [c for c in [*join_keys, "B_i_shootable_oz_mean"] if c in baseline_player_summary.columns]
        if "B_i_shootable_oz_mean" in base_cols:
            ml_sub = ml_sub.merge(
                baseline_player_summary[base_cols].drop_duplicates(join_keys),
                on=join_keys,
                how="left",
                validate="one_to_one",
            )

    metric_candidates = [
        c
        for c in (
            "O_i_ml_mean",
            "O_i_ml_pre05_mean",
            "O_i_heur_mean",
            "B_i_shootable_oz_mean",
        )
        if c in ml_sub.columns
    ]

    pairs: dict[str, Any] = {}
    for i, col_a in enumerate(metric_candidates):
        for col_b in metric_candidates[i + 1 :]:
            a = pd.to_numeric(ml_sub[col_a], errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(ml_sub[col_b], errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(a) & np.isfinite(b)
            n_valid = int(np.sum(valid))
            if n_valid >= 3 and float(np.ptp(a[valid])) > 0.0 and float(np.ptp(b[valid])) > 0.0:
                sp = spearmanr(a[valid], b[valid])
                pe = pearsonr(a[valid], b[valid])
                pairs[f"{col_a}__vs__{col_b}"] = {
                    "n_players": n_valid,
                    "spearman_r": float(sp.statistic),
                    "spearman_p": float(sp.pvalue),
                    "pearson_r": float(pe.statistic),
                    "pearson_p": float(pe.pvalue),
                }
            else:
                pairs[f"{col_a}__vs__{col_b}"] = {
                    "n_players": n_valid,
                    "spearman_r": None,
                    "spearman_p": None,
                    "pearson_r": None,
                    "pearson_p": None,
                }

    return {
        "stratum": stratum,
        "min_goals": int(min_goals),
        "n_players": int(len(ml_sub)),
        "pairs": pairs,
    }
