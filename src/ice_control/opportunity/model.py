"""Learned opportunity models F_i^ML and O_A^ML (Factorized & Unified Conditional Choice)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ice_control.opportunity.dataset import (
    CANDIDATE_FEATURE_COLS,
    FRAME_FEATURE_COLS,
    OUTCOME_CLASSES,
    OpportunityDataset,
)

PROB_EPS = 1e-12


@dataclass
class OpportunityPredictions:
    """Aligned frame-level and candidate-level probability predictions."""

    model_name: str
    frame_probs: pd.DataFrame
    candidate_probs: pd.DataFrame


def _map_anchors_to_indices(
    anchor_ids: np.ndarray,
    ordered_unique_anchors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary anchor IDs to contiguous frame indices ``0..M-1``."""
    if ordered_unique_anchors is None:
        unique_ids, inv = np.unique(anchor_ids, return_inverse=True)
        return inv.astype(np.int64), unique_ids.astype(np.int64)
    pos_map = {int(aid): idx for idx, aid in enumerate(ordered_unique_anchors)}
    inv = np.fromiter((pos_map[int(aid)] for aid in anchor_ids), dtype=np.int64, count=len(anchor_ids))
    return inv, ordered_unique_anchors.astype(np.int64)


def _segment_softmax_and_logsumexp(
    scores: np.ndarray,
    frame_idx: np.ndarray,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable per-frame softmax and log-sum-exp for variable team sizes."""
    if n_frames == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    max_per_frame = np.full(n_frames, -np.inf, dtype=np.float64)
    np.maximum.at(max_per_frame, frame_idx, scores)
    shifted = scores - max_per_frame[frame_idx]
    exp_scores = np.exp(shifted)
    sum_exp = np.zeros(n_frames, dtype=np.float64)
    np.add.at(sum_exp, frame_idx, exp_scores)
    probs = exp_scores / sum_exp[frame_idx]
    lse = max_per_frame + np.log(np.maximum(sum_exp, PROB_EPS))
    return probs, lse


def _fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    scale = np.where(std > 1e-8, std, 1.0)
    return mean.astype(np.float64), scale.astype(np.float64)


def _apply_standardizer(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (X - mean[None, :]) / scale[None, :]


def conditional_logit_objective_and_grad(
    weights: np.ndarray,
    X: np.ndarray,
    frame_idx: np.ndarray,
    target_mask: np.ndarray,
    frame_weights: np.ndarray,
    l2_reg: float,
) -> tuple[float, np.ndarray]:
    """Weighted L2-regularized conditional-logit NLL and exact analytical gradient."""
    n_frames = len(frame_weights)
    total_w = float(np.sum(frame_weights))
    if n_frames == 0 or total_w <= 0.0:
        return 0.0, np.zeros_like(weights)

    scores = X @ weights
    probs, lse = _segment_softmax_and_logsumexp(scores, frame_idx, n_frames)

    target_scores = np.zeros(n_frames, dtype=np.float64)
    np.add.at(target_scores, frame_idx[target_mask], scores[target_mask])
    nll_per_frame = lse - target_scores

    loss = float(np.dot(frame_weights, nll_per_frame) / total_w) + 0.5 * float(l2_reg) * float(
        np.dot(weights, weights)
    )

    residual = frame_weights[frame_idx] * (probs - target_mask.astype(np.float64))
    grad = (X.T @ residual) / total_w + float(l2_reg) * weights
    return loss, grad


def unified_logit_objective_and_grad(
    theta: np.ndarray,
    X_cand: np.ndarray,
    cand_frame_idx: np.ndarray,
    cand_target_mask: np.ndarray,
    Z_frame: np.ndarray,
    outside_target_mask: np.ndarray,
    frame_weights: np.ndarray,
    l2_reg: float,
) -> tuple[float, np.ndarray]:
    """Weighted L2-regularized unified choice NLL with explicit outside option & exact gradient."""
    d_c = X_cand.shape[1]
    d_z = Z_frame.shape[1]
    w_c = theta[:d_c]
    w_z = theta[d_c : d_c + d_z]
    b_0 = float(theta[d_c + d_z])

    n_frames = len(frame_weights)
    total_w = float(np.sum(frame_weights))
    if n_frames == 0 or total_w <= 0.0:
        return 0.0, np.zeros_like(theta)

    u_cand = X_cand @ w_c
    u_out = Z_frame @ w_z + b_0

    # Combine candidate and outside utilities per frame for unified softmax.
    max_per_frame = u_out.copy()
    np.maximum.at(max_per_frame, cand_frame_idx, u_cand)

    exp_cand = np.exp(u_cand - max_per_frame[cand_frame_idx])
    exp_out = np.exp(u_out - max_per_frame)

    sum_exp = exp_out.copy()
    np.add.at(sum_exp, cand_frame_idx, exp_cand)

    f_cand = exp_cand / sum_exp[cand_frame_idx]
    f_out = exp_out / sum_exp
    lse = max_per_frame + np.log(np.maximum(sum_exp, PROB_EPS))

    target_u = np.where(outside_target_mask, u_out, 0.0)
    np.add.at(target_u, cand_frame_idx[cand_target_mask], u_cand[cand_target_mask])
    nll_per_frame = lse - target_u

    loss = float(np.dot(frame_weights, nll_per_frame) / total_w) + 0.5 * float(l2_reg) * (
        float(np.dot(w_c, w_c)) + float(np.dot(w_z, w_z))
    )

    res_cand = frame_weights[cand_frame_idx] * (f_cand - cand_target_mask.astype(np.float64))
    res_out = frame_weights * (f_out - outside_target_mask.astype(np.float64))

    grad_wc = (X_cand.T @ res_cand) / total_w + float(l2_reg) * w_c
    grad_wz = (Z_frame.T @ res_out) / total_w + float(l2_reg) * w_z
    grad_b0 = np.array([float(np.sum(res_out) / total_w)], dtype=np.float64)

    return loss, np.concatenate([grad_wc, grad_wz, grad_b0])


def _fit_temperature_on_margins(
    margins: np.ndarray,
    frame_idx: np.ndarray,
    target_mask: np.ndarray,
    frame_weights: np.ndarray,
    *,
    outside_margins: np.ndarray | None = None,
    outside_target_mask: np.ndarray | None = None,
) -> float:
    """Find positive temperature multiplier minimizing weighted val log loss."""
    n_frames = len(frame_weights)
    total_w = float(np.sum(frame_weights))
    if n_frames == 0 or total_w <= 0.0:
        return 1.0

    def _loss(gamma: float) -> float:
        if outside_margins is None:
            probs, _ = _segment_softmax_and_logsumexp(gamma * margins, frame_idx, n_frames)
            p_tgt = np.zeros(n_frames, dtype=np.float64)
            np.add.at(p_tgt, frame_idx[target_mask], probs[target_mask])
            return float(-np.dot(frame_weights, np.log(np.clip(p_tgt, PROB_EPS, 1.0))) / total_w)
        assert outside_target_mask is not None
        u_c = gamma * margins
        u_0 = gamma * outside_margins
        max_f = np.maximum(u_0, -np.inf)
        np.maximum.at(max_f, frame_idx, u_c)
        e_c = np.exp(u_c - max_f[frame_idx])
        e_0 = np.exp(u_0 - max_f)
        sum_e = e_0.copy()
        np.add.at(sum_e, frame_idx, e_c)
        f_c = e_c / sum_e[frame_idx]
        f_0 = e_0 / sum_e
        p_tgt = np.where(outside_target_mask, f_0, 0.0)
        np.add.at(p_tgt, frame_idx[target_mask], f_c[target_mask])
        return float(-np.dot(frame_weights, np.log(np.clip(p_tgt, PROB_EPS, 1.0))) / total_w)

    res = minimize_scalar(_loss, bounds=(0.1, 5.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


class ShotOccurrenceModel:
    """Stage 1 frame-level shot-occurrence classifier over (attack_shot, opponent_shot, no_shot)."""

    def __init__(self, backend: Literal["logit", "xgb"] = "logit", *, random_state: int = 42) -> None:
        self.backend = backend
        self.random_state = random_state
        self.feature_cols = list(FRAME_FEATURE_COLS)
        self.present_classes: list[str] = []
        self.model: Any = None
        self.best_params: dict[str, Any] = {}

    def fit(
        self,
        train_anchors: pd.DataFrame,
        val_anchors: pd.DataFrame | None = None,
    ) -> ShotOccurrenceModel:
        X_tr = train_anchors[self.feature_cols].to_numpy(dtype=np.float64)
        w_tr = train_anchors["anchor_weight"].to_numpy(dtype=np.float64)
        y_str_tr = train_anchors["outcome_type"].astype(str).to_numpy()

        self.present_classes = [c for c in OUTCOME_CLASSES if np.any(y_str_tr == c)]
        if len(self.present_classes) < 2:
            raise ValueError(f"Need at least 2 outcome classes in train, found {self.present_classes}")

        class_to_idx = {c: i for i, c in enumerate(self.present_classes)}
        y_tr = np.array([class_to_idx[s] for s in y_str_tr], dtype=np.int64)

        has_val = val_anchors is not None and len(val_anchors) > 0
        if has_val:
            X_va = val_anchors[self.feature_cols].to_numpy(dtype=np.float64)
            w_va = val_anchors["anchor_weight"].to_numpy(dtype=np.float64)
            y_str_va = val_anchors["outcome_type"].astype(str).to_numpy()
            val_valid_mask = np.isin(y_str_va, self.present_classes)
        else:
            X_va = np.empty((0, len(self.feature_cols)))
            w_va = np.empty(0)
            y_str_va = np.empty(0, dtype=str)
            val_valid_mask = np.empty(0, dtype=bool)

        if self.backend == "logit":
            best_loss = np.inf
            best_model = None
            best_c = 1.0
            for c_val in (0.05, 0.2, 1.0, 5.0):
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            LogisticRegression(
                                C=c_val,
                                max_iter=2000,
                                random_state=self.random_state,
                            ),
                        ),
                    ]
                )
                pipe.fit(X_tr, y_tr, clf__sample_weight=w_tr)
                if has_val and np.any(val_valid_mask):
                    p_va = pipe.predict_proba(X_va[val_valid_mask])
                    y_va_idx = np.array([class_to_idx[s] for s in y_str_va[val_valid_mask]], dtype=np.int64)
                    loss = float(
                        -np.average(
                            np.log(np.clip(p_va[np.arange(len(y_va_idx)), y_va_idx], PROB_EPS, 1.0)),
                            weights=w_va[val_valid_mask],
                        )
                    )
                else:
                    loss = 0.0
                if loss < best_loss:
                    best_loss = loss
                    best_model = pipe
                    best_c = c_val
                if not has_val:
                    break
            self.model = best_model
            self.best_params = {"C": best_c, "val_log_loss": best_loss}
            return self

        if self.backend == "xgb":
            n_cls = len(self.present_classes)
            best_loss = np.inf
            best_model = None
            best_cfg: dict[str, Any] = {}
            can_early_stop = has_val and np.all(val_valid_mask) and len(np.unique(y_str_va)) == n_cls

            for max_depth in (2, 3):
                for reg_lambda in (2.0, 10.0):
                    clf = xgb.XGBClassifier(
                        n_estimators=400,
                        max_depth=max_depth,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=reg_lambda,
                        min_child_weight=5.0,
                        objective="multi:softprob" if n_cls > 2 else "binary:logistic",
                        num_class=n_cls if n_cls > 2 else None,
                        eval_metric="mlogloss" if n_cls > 2 else "logloss",
                        early_stopping_rounds=25 if can_early_stop else None,
                        device="cpu",
                        nthread=4,
                        random_state=self.random_state,
                    )
                    if can_early_stop:
                        y_va = np.array([class_to_idx[s] for s in y_str_va], dtype=np.int64)
                        clf.fit(
                            X_tr,
                            y_tr,
                            sample_weight=w_tr,
                            eval_set=[(X_va, y_va)],
                            sample_weight_eval_set=[w_va],
                            verbose=False,
                        )
                    else:
                        clf.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)

                    if has_val and np.any(val_valid_mask):
                        p_va = clf.predict_proba(X_va[val_valid_mask])
                        y_va_idx = np.array(
                            [class_to_idx[s] for s in y_str_va[val_valid_mask]], dtype=np.int64
                        )
                        loss = float(
                            -np.average(
                                np.log(
                                    np.clip(p_va[np.arange(len(y_va_idx)), y_va_idx], PROB_EPS, 1.0)
                                ),
                                weights=w_va[val_valid_mask],
                            )
                        )
                    else:
                        loss = 0.0
                    if loss < best_loss:
                        best_loss = loss
                        best_model = clf
                        best_cfg = {
                            "max_depth": max_depth,
                            "reg_lambda": reg_lambda,
                            "best_iteration": int(getattr(clf, "best_iteration", clf.n_estimators)),
                            "val_log_loss": best_loss,
                        }
            self.model = best_model
            self.best_params = best_cfg
            return self

        raise ValueError(f"Unsupported ShotOccurrenceModel backend: {self.backend!r}")

    def predict_proba(self, anchors_df: pd.DataFrame) -> np.ndarray:
        """Return ``(n_frames, 3)`` probabilities ordered as ``OUTCOME_CLASSES``."""
        X = anchors_df[self.feature_cols].to_numpy(dtype=np.float64)
        raw_probs = self.model.predict_proba(X)
        out = np.zeros((len(anchors_df), len(OUTCOME_CLASSES)), dtype=np.float64)
        out_col_idx = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
        for local_idx, cls_name in enumerate(self.present_classes):
            out[:, out_col_idx[cls_name]] = raw_probs[:, local_idx]
        row_sums = np.sum(out, axis=1, keepdims=True)
        out = np.where(row_sums > 0.0, out / np.maximum(row_sums, PROB_EPS), 1.0 / len(OUTCOME_CLASSES))
        return out


class ConditionalLogitModel:
    """Stage 2 shared-parameter conditional logit (Plackett-Luce) over variable attacker sets."""

    def __init__(self, feature_cols: list[str] | tuple[str, ...] = CANDIDATE_FEATURE_COLS) -> None:
        self.feature_cols = list(feature_cols)
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.best_l2_reg: float = 0.01

    def _fit_once(
        self,
        X_std: np.ndarray,
        frame_idx: np.ndarray,
        target_mask: np.ndarray,
        frame_weights: np.ndarray,
        l2_reg: float,
    ) -> np.ndarray:
        w0 = np.zeros(X_std.shape[1], dtype=np.float64)
        res = minimize(
            conditional_logit_objective_and_grad,
            w0,
            args=(X_std, frame_idx, target_mask, frame_weights, float(l2_reg)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        return res.x.astype(np.float64)

    def fit(
        self,
        train_candidates: pd.DataFrame,
        val_candidates: pd.DataFrame | None = None,
        *,
        l2_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0),
    ) -> ConditionalLogitModel:
        tr_pos = train_candidates.loc[train_candidates["outcome_type"] == "attack_shot"].reset_index(drop=True)
        X_tr_raw = tr_pos[self.feature_cols].to_numpy(dtype=np.float64)
        self.mean, self.scale = _fit_standardizer(X_tr_raw)
        X_tr = _apply_standardizer(X_tr_raw, self.mean, self.scale)
        f_idx_tr, u_anc_tr = _map_anchors_to_indices(tr_pos["anchor_id"].to_numpy(dtype=np.int64))
        w_tr = tr_pos.groupby("anchor_id")["anchor_weight"].first().loc[u_anc_tr].to_numpy(dtype=np.float64)
        tgt_tr = tr_pos["is_target_shooter"].to_numpy(dtype=bool)

        va_pos = (
            val_candidates.loc[val_candidates["outcome_type"] == "attack_shot"].reset_index(drop=True)
            if val_candidates is not None
            else pd.DataFrame()
        )
        has_val = len(va_pos) > 0
        if has_val:
            X_va = _apply_standardizer(
                va_pos[self.feature_cols].to_numpy(dtype=np.float64), self.mean, self.scale
            )
            f_idx_va, u_anc_va = _map_anchors_to_indices(va_pos["anchor_id"].to_numpy(dtype=np.int64))
            w_va = va_pos.groupby("anchor_id")["anchor_weight"].first().loc[u_anc_va].to_numpy(dtype=np.float64)
            tgt_va = va_pos["is_target_shooter"].to_numpy(dtype=bool)

        best_loss = np.inf
        best_w = None
        best_reg = l2_grid[0]
        for reg in (l2_grid if has_val else (self.best_l2_reg,)):
            w_cand = self._fit_once(X_tr, f_idx_tr, tgt_tr, w_tr, reg)
            if has_val:
                val_loss, _ = conditional_logit_objective_and_grad(
                    w_cand, X_va, f_idx_va, tgt_va, w_va, 0.0
                )
            else:
                val_loss = 0.0
            if val_loss < best_loss:
                best_loss = val_loss
                best_w = w_cand
                best_reg = float(reg)

        self.weights = best_w
        self.best_l2_reg = best_reg
        return self

    def predict_proba(self, candidates: pd.DataFrame) -> np.ndarray:
        assert self.weights is not None and self.mean is not None and self.scale is not None
        if candidates.empty:
            return np.empty(0, dtype=np.float64)
        X = _apply_standardizer(
            candidates[self.feature_cols].to_numpy(dtype=np.float64), self.mean, self.scale
        )
        f_idx, u_anc = _map_anchors_to_indices(candidates["anchor_id"].to_numpy(dtype=np.int64))
        probs, _ = _segment_softmax_and_logsumexp(X @ self.weights, f_idx, len(u_anc))
        return probs


class TreeConditionalChoiceModel:
    """Stage 2 gradient-boosted conditional shooter choice trained via group softmax objective."""

    def __init__(
        self,
        feature_cols: list[str] | tuple[str, ...] = CANDIDATE_FEATURE_COLS,
        *,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.random_state = random_state
        self.booster: xgb.Booster | None = None
        self.temperature: float = 1.0
        self.best_params: dict[str, Any] = {}

    def fit(
        self,
        train_candidates: pd.DataFrame,
        val_candidates: pd.DataFrame | None = None,
    ) -> TreeConditionalChoiceModel:
        tr_pos = train_candidates.loc[train_candidates["outcome_type"] == "attack_shot"].reset_index(drop=True)
        X_tr = tr_pos[self.feature_cols].to_numpy(dtype=np.float64)
        f_idx_tr, u_anc_tr = _map_anchors_to_indices(tr_pos["anchor_id"].to_numpy(dtype=np.int64))
        w_tr = tr_pos.groupby("anchor_id")["anchor_weight"].first().loc[u_anc_tr].to_numpy(dtype=np.float64)
        w_tr_norm = w_tr * (len(u_anc_tr) / max(float(np.sum(w_tr)), PROB_EPS))
        tgt_tr = tr_pos["is_target_shooter"].to_numpy(dtype=bool)
        y_tr_float = tgt_tr.astype(np.float64)

        dtrain = xgb.DMatrix(X_tr, label=y_tr_float, feature_names=self.feature_cols)

        def train_obj(preds: np.ndarray, _dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
            probs, _ = _segment_softmax_and_logsumexp(preds, f_idx_tr, len(u_anc_tr))
            row_w = w_tr_norm[f_idx_tr]
            grad = row_w * (probs - y_tr_float)
            hess = np.maximum(row_w * probs * (1.0 - probs), 1e-6)
            return grad, hess

        va_pos = (
            val_candidates.loc[val_candidates["outcome_type"] == "attack_shot"].reset_index(drop=True)
            if val_candidates is not None
            else pd.DataFrame()
        )
        has_val = len(va_pos) > 0
        if has_val:
            X_va = va_pos[self.feature_cols].to_numpy(dtype=np.float64)
            f_idx_va, u_anc_va = _map_anchors_to_indices(va_pos["anchor_id"].to_numpy(dtype=np.int64))
            w_va = va_pos.groupby("anchor_id")["anchor_weight"].first().loc[u_anc_va].to_numpy(dtype=np.float64)
            tgt_va = va_pos["is_target_shooter"].to_numpy(dtype=bool)
            dval = xgb.DMatrix(X_va, label=tgt_va.astype(np.float64), feature_names=self.feature_cols)
            total_w_va = max(float(np.sum(w_va)), PROB_EPS)

            def val_metric(preds: np.ndarray, _dval: xgb.DMatrix) -> tuple[str, float]:
                probs, _ = _segment_softmax_and_logsumexp(preds, f_idx_va, len(u_anc_va))
                p_tgt = np.zeros(len(u_anc_va), dtype=np.float64)
                np.add.at(p_tgt, f_idx_va[tgt_va], probs[tgt_va])
                loss = float(-np.dot(w_va, np.log(np.clip(p_tgt, PROB_EPS, 1.0))) / total_w_va)
                return "cond_logloss", loss
        else:
            dval = None
            val_metric = None

        best_loss = np.inf
        best_booster = None
        best_cfg: dict[str, Any] = {}
        for max_depth in (2, 3):
            for reg_lambda in (2.0, 10.0):
                params = {
                    "max_depth": max_depth,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "reg_lambda": reg_lambda,
                    "min_child_weight": 5.0,
                    "device": "cpu",
                    "nthread": 4,
                    "seed": self.random_state,
                    "disable_default_eval_metric": 1,
                }
                if has_val:
                    booster = xgb.train(
                        params,
                        dtrain,
                        num_boost_round=400,
                        obj=train_obj,
                        evals=[(dval, "val")],
                        custom_metric=val_metric,
                        early_stopping_rounds=25,
                        verbose_eval=False,
                    )
                    score = float(booster.best_score)
                else:
                    booster = xgb.train(
                        params,
                        dtrain,
                        num_boost_round=120,
                        obj=train_obj,
                        verbose_eval=False,
                    )
                    score = 0.0
                if score < best_loss:
                    best_loss = score
                    best_booster = booster
                    best_cfg = {
                        "max_depth": max_depth,
                        "reg_lambda": reg_lambda,
                        "best_iteration": int(getattr(booster, "best_iteration", 120)),
                        "val_cond_logloss_pre_temp": best_loss,
                    }

        self.booster = best_booster
        if has_val and self.booster is not None:
            raw_va = self.booster.predict(dval, output_margin=True)
            self.temperature = _fit_temperature_on_margins(raw_va, f_idx_va, tgt_va, w_va)
        else:
            self.temperature = 1.0
        best_cfg["temperature"] = self.temperature
        self.best_params = best_cfg
        return self

    def predict_proba(self, candidates: pd.DataFrame) -> np.ndarray:
        assert self.booster is not None
        if candidates.empty:
            return np.empty(0, dtype=np.float64)
        X = candidates[self.feature_cols].to_numpy(dtype=np.float64)
        dmat = xgb.DMatrix(X, feature_names=self.feature_cols)
        margins = self.booster.predict(dmat, output_margin=True) * self.temperature
        f_idx, u_anc = _map_anchors_to_indices(candidates["anchor_id"].to_numpy(dtype=np.int64))
        probs, _ = _segment_softmax_and_logsumexp(margins, f_idx, len(u_anc))
        return probs


class FactorizedOpportunityModel:
    """Formulation A: Factorized P(outcome | frame) * P(shooter | attack_shot, frame)."""

    def __init__(
        self,
        model_name: str,
        stage1: ShotOccurrenceModel,
        stage2: ConditionalLogitModel | TreeConditionalChoiceModel,
    ) -> None:
        self.model_name = model_name
        self.stage1 = stage1
        self.stage2 = stage2

    def fit(self, train_ds: OpportunityDataset, val_ds: OpportunityDataset | None = None) -> FactorizedOpportunityModel:
        self.stage1.fit(train_ds.anchors, val_ds.anchors if val_ds is not None else None)
        self.stage2.fit(train_ds.candidates, val_ds.candidates if val_ds is not None else None)
        return self

    def predict(self, dataset: OpportunityDataset) -> OpportunityPredictions:
        anchors = dataset.anchors.reset_index(drop=True)
        cands = dataset.candidates.reset_index(drop=True)

        p_s1 = self.stage1.predict_proba(anchors)
        p_att = p_s1[:, 0]
        p_opp = p_s1[:, 1]
        p_no = p_s1[:, 2]
        p_other = p_opp + p_no

        p_cond = self.stage2.predict_proba(cands)
        anc_order = anchors["anchor_id"].to_numpy(dtype=np.int64)
        f_idx, _ = _map_anchors_to_indices(cands["anchor_id"].to_numpy(dtype=np.int64), anc_order)
        f_i = p_att[f_idx] * p_cond
        o_i = f_i * cands["q_i"].to_numpy(dtype=np.float64)

        o_attack = np.zeros(len(anchors), dtype=np.float64)
        np.add.at(o_attack, f_idx, o_i)

        frame_probs = pd.DataFrame(
            {
                "anchor_id": anchors["anchor_id"].to_numpy(dtype=np.int64),
                "P_attack_shot": p_att,
                "P_opponent_shot": p_opp,
                "P_no_shot": p_no,
                "P_other": p_other,
                "O_attack_ML": o_attack,
            }
        )
        candidate_probs = pd.DataFrame(
            {
                "anchor_id": cands["anchor_id"].to_numpy(dtype=np.int64),
                "player_id": cands["player_id"].to_numpy(dtype=np.int64),
                "P_cond_shooter": p_cond,
                "F_i": f_i,
                "O_i": o_i,
            }
        )
        return OpportunityPredictions(self.model_name, frame_probs, candidate_probs)


class UnifiedChoiceModel:
    """Formulation B: Joint conditional-choice logit with explicit outside alternative."""

    def __init__(
        self,
        model_name: str = "unified_logit",
        cand_cols: list[str] | tuple[str, ...] = CANDIDATE_FEATURE_COLS,
        frame_cols: list[str] | tuple[str, ...] = FRAME_FEATURE_COLS,
    ) -> None:
        self.model_name = model_name
        self.cand_cols = list(cand_cols)
        self.frame_cols = list(frame_cols)
        self.cand_mean: np.ndarray | None = None
        self.cand_scale: np.ndarray | None = None
        self.frame_mean: np.ndarray | None = None
        self.frame_scale: np.ndarray | None = None
        self.theta: np.ndarray | None = None
        self.best_l2_reg: float = 0.01

    def fit(
        self,
        train_ds: OpportunityDataset,
        val_ds: OpportunityDataset | None = None,
        *,
        l2_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0),
    ) -> UnifiedChoiceModel:
        tr_anc = train_ds.anchors.reset_index(drop=True)
        tr_cand = train_ds.candidates.reset_index(drop=True)
        anc_ids_tr = tr_anc["anchor_id"].to_numpy(dtype=np.int64)
        f_idx_tr, _ = _map_anchors_to_indices(tr_cand["anchor_id"].to_numpy(dtype=np.int64), anc_ids_tr)

        X_tr_raw = tr_cand[self.cand_cols].to_numpy(dtype=np.float64)
        Z_tr_raw = tr_anc[self.frame_cols].to_numpy(dtype=np.float64)
        self.cand_mean, self.cand_scale = _fit_standardizer(X_tr_raw)
        self.frame_mean, self.frame_scale = _fit_standardizer(Z_tr_raw)

        X_tr = _apply_standardizer(X_tr_raw, self.cand_mean, self.cand_scale)
        Z_tr = _apply_standardizer(Z_tr_raw, self.frame_mean, self.frame_scale)
        tgt_cand_tr = tr_cand["is_target_shooter"].to_numpy(dtype=bool)
        tgt_out_tr = tr_anc["outcome_type"].astype(str).to_numpy() != "attack_shot"
        w_tr = tr_anc["anchor_weight"].to_numpy(dtype=np.float64)

        has_val = val_ds is not None and len(val_ds.anchors) > 0
        if has_val:
            assert val_ds is not None
            va_anc = val_ds.anchors.reset_index(drop=True)
            va_cand = val_ds.candidates.reset_index(drop=True)
            anc_ids_va = va_anc["anchor_id"].to_numpy(dtype=np.int64)
            f_idx_va, _ = _map_anchors_to_indices(
                va_cand["anchor_id"].to_numpy(dtype=np.int64), anc_ids_va
            )
            X_va = _apply_standardizer(
                va_cand[self.cand_cols].to_numpy(dtype=np.float64), self.cand_mean, self.cand_scale
            )
            Z_va = _apply_standardizer(
                va_anc[self.frame_cols].to_numpy(dtype=np.float64), self.frame_mean, self.frame_scale
            )
            tgt_cand_va = va_cand["is_target_shooter"].to_numpy(dtype=bool)
            tgt_out_va = va_anc["outcome_type"].astype(str).to_numpy() != "attack_shot"
            w_va = va_anc["anchor_weight"].to_numpy(dtype=np.float64)

        dim = len(self.cand_cols) + len(self.frame_cols) + 1
        best_loss = np.inf
        best_theta = None
        best_reg = l2_grid[0]

        for reg in (l2_grid if has_val else (self.best_l2_reg,)):
            theta0 = np.zeros(dim, dtype=np.float64)
            res = minimize(
                unified_logit_objective_and_grad,
                theta0,
                args=(X_tr, f_idx_tr, tgt_cand_tr, Z_tr, tgt_out_tr, w_tr, float(reg)),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 500, "ftol": 1e-10},
            )
            theta_cand = res.x.astype(np.float64)
            if has_val:
                val_loss, _ = unified_logit_objective_and_grad(
                    theta_cand, X_va, f_idx_va, tgt_cand_va, Z_va, tgt_out_va, w_va, 0.0
                )
            else:
                val_loss = 0.0
            if val_loss < best_loss:
                best_loss = val_loss
                best_theta = theta_cand
                best_reg = float(reg)

        self.theta = best_theta
        self.best_l2_reg = best_reg
        return self

    def predict(self, dataset: OpportunityDataset) -> OpportunityPredictions:
        assert self.theta is not None
        assert self.cand_mean is not None and self.cand_scale is not None
        assert self.frame_mean is not None and self.frame_scale is not None

        anchors = dataset.anchors.reset_index(drop=True)
        cands = dataset.candidates.reset_index(drop=True)
        anc_ids = anchors["anchor_id"].to_numpy(dtype=np.int64)
        f_idx, _ = _map_anchors_to_indices(cands["anchor_id"].to_numpy(dtype=np.int64), anc_ids)

        d_c = len(self.cand_cols)
        d_z = len(self.frame_cols)
        w_c = self.theta[:d_c]
        w_z = self.theta[d_c : d_c + d_z]
        b_0 = float(self.theta[d_c + d_z])

        X = _apply_standardizer(cands[self.cand_cols].to_numpy(dtype=np.float64), self.cand_mean, self.cand_scale)
        Z = _apply_standardizer(anchors[self.frame_cols].to_numpy(dtype=np.float64), self.frame_mean, self.frame_scale)

        u_cand = X @ w_c
        u_out = Z @ w_z + b_0

        max_f = u_out.copy()
        np.maximum.at(max_f, f_idx, u_cand)
        e_cand = np.exp(u_cand - max_f[f_idx])
        e_out = np.exp(u_out - max_f)
        sum_e = e_out.copy()
        np.add.at(sum_e, f_idx, e_cand)

        f_i = e_cand / sum_e[f_idx]
        p_other = e_out / sum_e
        p_att = 1.0 - p_other
        p_cond, _ = _segment_softmax_and_logsumexp(u_cand, f_idx, len(anchors))
        o_i = f_i * cands["q_i"].to_numpy(dtype=np.float64)

        o_attack = np.zeros(len(anchors), dtype=np.float64)
        np.add.at(o_attack, f_idx, o_i)

        frame_probs = pd.DataFrame(
            {
                "anchor_id": anc_ids,
                "P_attack_shot": p_att,
                "P_opponent_shot": np.zeros(len(anchors), dtype=np.float64),
                "P_no_shot": p_other,
                "P_other": p_other,
                "O_attack_ML": o_attack,
            }
        )
        candidate_probs = pd.DataFrame(
            {
                "anchor_id": cands["anchor_id"].to_numpy(dtype=np.int64),
                "player_id": cands["player_id"].to_numpy(dtype=np.int64),
                "P_cond_shooter": p_cond,
                "F_i": f_i,
                "O_i": o_i,
            }
        )
        return OpportunityPredictions(self.model_name, frame_probs, candidate_probs)


class UnifiedTreeChoiceModel:
    """Formulation B (XGBoost CPU): Unified conditional-choice trees with explicit outside row."""

    def __init__(
        self,
        model_name: str = "unified_tree",
        cand_cols: list[str] | tuple[str, ...] = CANDIDATE_FEATURE_COLS,
        frame_cols: list[str] | tuple[str, ...] = FRAME_FEATURE_COLS,
        *,
        random_state: int = 42,
    ) -> None:
        self.model_name = model_name
        self.cand_cols = list(cand_cols)
        self.frame_cols = list(frame_cols)
        self.feature_names = ["is_outside"] + [f"cand_{c}" for c in self.cand_cols] + [
            f"frame_{c}" for c in self.frame_cols
        ]
        self.random_state = random_state
        self.booster: xgb.Booster | None = None
        self.temperature: float = 1.0
        self.best_params: dict[str, Any] = {}

    def _build_joint_matrix(
        self, dataset: OpportunityDataset
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        anchors = dataset.anchors.reset_index(drop=True)
        cands = dataset.candidates.reset_index(drop=True)
        anc_ids = anchors["anchor_id"].to_numpy(dtype=np.int64)
        f_idx_cand, _ = _map_anchors_to_indices(cands["anchor_id"].to_numpy(dtype=np.int64), anc_ids)

        n_c = len(cands)
        n_f = len(anchors)
        d_c = len(self.cand_cols)
        d_z = len(self.frame_cols)

        X_joint = np.full((n_c + n_f, 1 + d_c + d_z), np.nan, dtype=np.float64)
        X_joint[:n_c, 0] = 0.0
        X_joint[:n_c, 1 : 1 + d_c] = cands[self.cand_cols].to_numpy(dtype=np.float64)
        X_joint[n_c:, 0] = 1.0
        X_joint[n_c:, 1 + d_c :] = anchors[self.frame_cols].to_numpy(dtype=np.float64)

        joint_f_idx = np.concatenate([f_idx_cand, np.arange(n_f, dtype=np.int64)])
        tgt_cand = cands["is_target_shooter"].to_numpy(dtype=bool)
        tgt_out = anchors["outcome_type"].astype(str).to_numpy() != "attack_shot"
        joint_tgt = np.concatenate([tgt_cand, tgt_out])
        w_frame = anchors["anchor_weight"].to_numpy(dtype=np.float64)
        return X_joint, joint_f_idx, joint_tgt, w_frame, f_idx_cand

    def fit(
        self,
        train_ds: OpportunityDataset,
        val_ds: OpportunityDataset | None = None,
    ) -> UnifiedTreeChoiceModel:
        X_tr, jf_tr, jtgt_tr, wf_tr, _ = self._build_joint_matrix(train_ds)
        n_tr = len(wf_tr)
        wf_tr_norm = wf_tr * (n_tr / max(float(np.sum(wf_tr)), PROB_EPS))
        y_tr_float = jtgt_tr.astype(np.float64)
        dtrain = xgb.DMatrix(X_tr, label=y_tr_float, feature_names=self.feature_names)

        def train_obj(preds: np.ndarray, _dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
            probs, _ = _segment_softmax_and_logsumexp(preds, jf_tr, n_tr)
            row_w = wf_tr_norm[jf_tr]
            grad = row_w * (probs - y_tr_float)
            hess = np.maximum(row_w * probs * (1.0 - probs), 1e-6)
            return grad, hess

        has_val = val_ds is not None and len(val_ds.anchors) > 0
        if has_val:
            assert val_ds is not None
            X_va, jf_va, jtgt_va, wf_va, f_idx_cand_va = self._build_joint_matrix(val_ds)
            n_va = len(wf_va)
            n_cand_va = len(f_idx_cand_va)
            dval = xgb.DMatrix(X_va, label=jtgt_va.astype(np.float64), feature_names=self.feature_names)
            total_w_va = max(float(np.sum(wf_va)), PROB_EPS)

            def val_metric(preds: np.ndarray, _dval: xgb.DMatrix) -> tuple[str, float]:
                probs, _ = _segment_softmax_and_logsumexp(preds, jf_va, n_va)
                p_tgt = np.zeros(n_va, dtype=np.float64)
                np.add.at(p_tgt, jf_va[jtgt_va], probs[jtgt_va])
                loss = float(-np.dot(wf_va, np.log(np.clip(p_tgt, PROB_EPS, 1.0))) / total_w_va)
                return "joint_logloss", loss
        else:
            dval = None
            val_metric = None

        best_loss = np.inf
        best_booster = None
        best_cfg: dict[str, Any] = {}
        for max_depth in (2, 3):
            for reg_lambda in (2.0, 10.0):
                params = {
                    "max_depth": max_depth,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "reg_lambda": reg_lambda,
                    "min_child_weight": 5.0,
                    "device": "cpu",
                    "nthread": 4,
                    "seed": self.random_state,
                    "disable_default_eval_metric": 1,
                }
                if has_val:
                    booster = xgb.train(
                        params,
                        dtrain,
                        num_boost_round=400,
                        obj=train_obj,
                        evals=[(dval, "val")],
                        custom_metric=val_metric,
                        early_stopping_rounds=25,
                        verbose_eval=False,
                    )
                    score = float(booster.best_score)
                else:
                    booster = xgb.train(
                        params,
                        dtrain,
                        num_boost_round=120,
                        obj=train_obj,
                        verbose_eval=False,
                    )
                    score = 0.0
                if score < best_loss:
                    best_loss = score
                    best_booster = booster
                    best_cfg = {
                        "max_depth": max_depth,
                        "reg_lambda": reg_lambda,
                        "best_iteration": int(getattr(booster, "best_iteration", 120)),
                        "val_joint_logloss_pre_temp": best_loss,
                    }

        self.booster = best_booster
        if has_val and self.booster is not None:
            raw_va = self.booster.predict(dval, output_margin=True)
            self.temperature = _fit_temperature_on_margins(
                raw_va[:n_cand_va],
                f_idx_cand_va,
                jtgt_va[:n_cand_va],
                wf_va,
                outside_margins=raw_va[n_cand_va:],
                outside_target_mask=jtgt_va[n_cand_va:],
            )
        else:
            self.temperature = 1.0
        best_cfg["temperature"] = self.temperature
        self.best_params = best_cfg
        return self

    def predict(self, dataset: OpportunityDataset) -> OpportunityPredictions:
        assert self.booster is not None
        anchors = dataset.anchors.reset_index(drop=True)
        cands = dataset.candidates.reset_index(drop=True)
        n_c = len(cands)
        n_f = len(anchors)

        X_joint, jf_idx, _, _, f_idx_cand = self._build_joint_matrix(dataset)
        dmat = xgb.DMatrix(X_joint, feature_names=self.feature_names)
        margins = self.booster.predict(dmat, output_margin=True) * self.temperature

        probs_joint, _ = _segment_softmax_and_logsumexp(margins, jf_idx, n_f)
        f_i = probs_joint[:n_c]
        p_other = probs_joint[n_c:]
        p_att = 1.0 - p_other

        p_cond, _ = _segment_softmax_and_logsumexp(margins[:n_c], f_idx_cand, n_f)
        o_i = f_i * cands["q_i"].to_numpy(dtype=np.float64)
        o_attack = np.zeros(n_f, dtype=np.float64)
        np.add.at(o_attack, f_idx_cand, o_i)

        frame_probs = pd.DataFrame(
            {
                "anchor_id": anchors["anchor_id"].to_numpy(dtype=np.int64),
                "P_attack_shot": p_att,
                "P_opponent_shot": np.zeros(n_f, dtype=np.float64),
                "P_no_shot": p_other,
                "P_other": p_other,
                "O_attack_ML": o_attack,
            }
        )
        candidate_probs = pd.DataFrame(
            {
                "anchor_id": cands["anchor_id"].to_numpy(dtype=np.int64),
                "player_id": cands["player_id"].to_numpy(dtype=np.int64),
                "P_cond_shooter": p_cond,
                "F_i": f_i,
                "O_i": o_i,
            }
        )
        return OpportunityPredictions(self.model_name, frame_probs, candidate_probs)


class BaselineOpportunityModel:
    """Reference baselines: heuristic, dist_to_puck_only, q_i_only, and uniform."""

    def __init__(
        self,
        kind: Literal["heuristic", "dist_to_puck_only", "q_i_only", "uniform"],
    ) -> None:
        self.kind = kind
        self.model_name = kind
        self.base_attack_rate: float = 0.25
        self.cond_logit: ConditionalLogitModel | None = None

    def fit(self, train_ds: OpportunityDataset) -> BaselineOpportunityModel:
        anchors = train_ds.anchors
        w = anchors["anchor_weight"].to_numpy(dtype=np.float64)
        is_att = (anchors["outcome_type"].astype(str) == "attack_shot").to_numpy(dtype=np.float64)
        self.base_attack_rate = float(np.average(is_att, weights=w))

        if self.kind == "dist_to_puck_only":
            self.cond_logit = ConditionalLogitModel(feature_cols=["dist_to_puck"])
            self.cond_logit.best_l2_reg = 1e-4
            self.cond_logit.fit(train_ds.candidates, None)
        elif self.kind == "q_i_only":
            self.cond_logit = ConditionalLogitModel(feature_cols=["q_i"])
            self.cond_logit.best_l2_reg = 1e-4
            self.cond_logit.fit(train_ds.candidates, None)
        return self

    def predict(self, dataset: OpportunityDataset) -> OpportunityPredictions:
        anchors = dataset.anchors.reset_index(drop=True)
        cands = dataset.candidates.reset_index(drop=True)
        anc_ids = anchors["anchor_id"].to_numpy(dtype=np.int64)
        f_idx, _ = _map_anchors_to_indices(cands["anchor_id"].to_numpy(dtype=np.int64), anc_ids)
        n_f = len(anchors)

        if self.kind == "heuristic":
            p_cond = cands["P_cond_heur"].to_numpy(dtype=np.float64)
            f_i = cands["F_i_heur"].to_numpy(dtype=np.float64)
            p_att = anchors["F_attack_total_heur"].to_numpy(dtype=np.float64)
            p_other = anchors["F_other_heur"].to_numpy(dtype=np.float64)
        elif self.kind in ("dist_to_puck_only", "q_i_only"):
            assert self.cond_logit is not None
            p_cond = self.cond_logit.predict_proba(cands)
            p_att = np.full(n_f, self.base_attack_rate, dtype=np.float64)
            p_other = 1.0 - p_att
            f_i = p_att[f_idx] * p_cond
        elif self.kind == "uniform":
            n_att_vec = cands["n_attack_skaters"].to_numpy(dtype=np.float64)
            p_cond = 1.0 / np.maximum(n_att_vec, 1.0)
            p_att = np.full(n_f, self.base_attack_rate, dtype=np.float64)
            p_other = 1.0 - p_att
            f_i = p_att[f_idx] * p_cond
        else:
            raise ValueError(f"Unsupported baseline kind: {self.kind!r}")

        o_i = f_i * cands["q_i"].to_numpy(dtype=np.float64)
        o_attack = np.zeros(n_f, dtype=np.float64)
        np.add.at(o_attack, f_idx, o_i)

        frame_probs = pd.DataFrame(
            {
                "anchor_id": anc_ids,
                "P_attack_shot": p_att,
                "P_opponent_shot": np.zeros(n_f, dtype=np.float64),
                "P_no_shot": p_other,
                "P_other": p_other,
                "O_attack_ML": o_attack,
            }
        )
        candidate_probs = pd.DataFrame(
            {
                "anchor_id": cands["anchor_id"].to_numpy(dtype=np.int64),
                "player_id": cands["player_id"].to_numpy(dtype=np.int64),
                "P_cond_shooter": p_cond,
                "F_i": f_i,
                "O_i": o_i,
            }
        )
        return OpportunityPredictions(self.model_name, frame_probs, candidate_probs)


def _expected_tie_metrics(probs: np.ndarray, target_mask: np.ndarray) -> tuple[float, float, float]:
    """Compute exact expected Top-1, Top-2, and MRR under uniform random tie-breaking."""
    t_idx = int(np.flatnonzero(target_mask)[0])
    p_t = float(probs[t_idx])
    n_strictly_greater = int(np.sum(probs > p_t))
    n_tied = int(np.sum(probs == p_t))

    # Ranks occupied by tied group are [n_strictly_greater + 1, ..., n_strictly_greater + n_tied].
    r_start = n_strictly_greater + 1
    r_end = n_strictly_greater + n_tied
    top1 = 1.0 / n_tied if r_start == 1 else 0.0
    n_in_top2 = max(0, min(r_end, 2) - r_start + 1)
    top2 = n_in_top2 / n_tied
    mrr = float(np.mean([1.0 / r for r in range(r_start, r_end + 1)]))
    return top1, top2, mrr


def calibration_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute weighted Expected Calibration Error (ECE) and reliability bins."""
    w = np.asarray(weights, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    total_w = float(np.sum(w))
    if total_w <= 0.0:
        return 0.0, []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float | int]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        w_b = w[mask]
        sum_wb = float(np.sum(w_b))
        if sum_wb <= 0.0:
            continue
        mean_p = float(np.average(p[mask], weights=w_b))
        mean_y = float(np.average(y[mask], weights=w_b))
        ece += (sum_wb / total_w) * abs(mean_p - mean_y)
        bins_out.append(
            {
                "bin_lo": lo,
                "bin_hi": hi,
                "n_rows": int(np.sum(mask)),
                "weight_sum": sum_wb,
                "mean_pred": mean_p,
                "mean_obs": mean_y,
            }
        )
    return float(ece), bins_out


def evaluate_opportunity_predictions(
    dataset: OpportunityDataset,
    predictions: OpportunityPredictions,
    *,
    anchor_subset_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate conditional shooter-choice and full-horizon metrics (weighted by anchor_weight)."""
    anchors = dataset.anchors.reset_index(drop=True)
    f_probs = predictions.frame_probs.reset_index(drop=True)
    cands = dataset.candidates.reset_index(drop=True)
    c_probs = predictions.candidate_probs.reset_index(drop=True)

    if anchor_subset_mask is not None:
        keep_ids = set(anchors.loc[anchor_subset_mask, "anchor_id"].astype(int).tolist())
        anc_mask = anchors["anchor_id"].isin(keep_ids).to_numpy(dtype=bool)
        cand_mask = cands["anchor_id"].isin(keep_ids).to_numpy(dtype=bool)
        anchors = anchors.loc[anc_mask].reset_index(drop=True)
        f_probs = f_probs.loc[anc_mask].reset_index(drop=True)
        cands = cands.loc[cand_mask].reset_index(drop=True)
        c_probs = c_probs.loc[cand_mask].reset_index(drop=True)

    if anchors.empty:
        return {"n_anchors": 0}

    w_f = anchors["anchor_weight"].to_numpy(dtype=np.float64)
    total_wf = max(float(np.sum(w_f)), PROB_EPS)
    outcome_str = anchors["outcome_type"].astype(str).to_numpy()
    is_att_shot = outcome_str == "attack_shot"

    anc_ids = anchors["anchor_id"].to_numpy(dtype=np.int64)
    f_idx, _ = _map_anchors_to_indices(cands["anchor_id"].to_numpy(dtype=np.int64), anc_ids)

    p_att = np.clip(f_probs["P_attack_shot"].to_numpy(dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)
    p_other = np.clip(f_probs["P_other"].to_numpy(dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)
    f_i = c_probs["F_i"].to_numpy(dtype=np.float64)
    p_cond = c_probs["P_cond_shooter"].to_numpy(dtype=np.float64)
    tgt_cand = cands["is_target_shooter"].to_numpy(dtype=bool)

    # Full-horizon joint metrics over (att_skaters..., other).
    p_joint_tgt = np.where(~is_att_shot, p_other, 0.0)
    np.add.at(p_joint_tgt, f_idx[tgt_cand], f_i[tgt_cand])
    full_joint_ll = float(-np.dot(w_f, np.log(np.clip(p_joint_tgt, PROB_EPS, 1.0))) / total_wf)

    brier_cand_sq = np.zeros(len(anchors), dtype=np.float64)
    np.add.at(brier_cand_sq, f_idx, (f_i - tgt_cand.astype(np.float64)) ** 2)
    brier_per_frame = brier_cand_sq + (p_other - (~is_att_shot).astype(np.float64)) ** 2
    full_joint_brier = float(np.dot(w_f, brier_per_frame) / total_wf)

    # Binary shot-occurrence metrics for P(attack_shot).
    y_att = is_att_shot.astype(np.float64)
    shot_occ_ll = float(
        -np.dot(w_f, y_att * np.log(p_att) + (1.0 - y_att) * np.log(1.0 - p_att)) / total_wf
    )
    shot_occ_brier = float(np.dot(w_f, (p_att - y_att) ** 2) / total_wf)
    shot_occ_ece, shot_occ_bins = calibration_table(y_att, p_att, w_f, n_bins=10)
    f_i_ece, f_i_bins = calibration_table(
        tgt_cand.astype(np.float64), f_i, cands["anchor_weight"].to_numpy(dtype=np.float64), n_bins=10
    )

    # 3-class shot-occurrence log loss when stage-1 opponent probability is explicit.
    p3 = np.column_stack(
        [
            f_probs["P_attack_shot"].to_numpy(dtype=np.float64),
            f_probs["P_opponent_shot"].to_numpy(dtype=np.float64),
            f_probs["P_no_shot"].to_numpy(dtype=np.float64),
        ]
    )
    has_3class = np.any(p3[:, 1] > 0.0)
    cls_map = {c: i for i, c in enumerate(OUTCOME_CLASSES)}
    y3_idx = np.array([cls_map[s] for s in outcome_str], dtype=np.int64)
    p3_tgt = p3[np.arange(len(anchors)), y3_idx]
    three_class_ll = (
        float(-np.dot(w_f, np.log(np.clip(p3_tgt, PROB_EPS, 1.0))) / total_wf) if has_3class else None
    )

    # Conditional shooter-choice metrics on attack_shot anchors.
    att_frame_indices = np.flatnonzero(is_att_shot)
    n_att_anchors = int(len(att_frame_indices))
    if n_att_anchors > 0:
        # Group candidate rows belonging to attack_shot anchors.
        cand_in_att = is_att_shot[f_idx]
        c_f_idx = f_idx[cand_in_att]
        c_p_cond = p_cond[cand_in_att]
        c_tgt = tgt_cand[cand_in_att]

        # Order by c_f_idx to slice each frame once in O(N).
        order = np.argsort(c_f_idx, kind="mergesort")
        s_f = c_f_idx[order]
        s_p = c_p_cond[order]
        s_t = c_tgt[order]
        splits = np.flatnonzero(np.diff(s_f)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(s_f)]))
        frame_ids_slice = s_f[starts]

        cond_ll_vec = np.zeros(len(frame_ids_slice), dtype=np.float64)
        cond_brier_vec = np.zeros(len(frame_ids_slice), dtype=np.float64)
        top1_vec = np.zeros(len(frame_ids_slice), dtype=np.float64)
        top2_vec = np.zeros(len(frame_ids_slice), dtype=np.float64)
        mrr_vec = np.zeros(len(frame_ids_slice), dtype=np.float64)
        w_att_vec = w_f[frame_ids_slice]

        for j in range(len(frame_ids_slice)):
            lo, hi = starts[j], ends[j]
            pf = s_p[lo:hi]
            tf = s_t[lo:hi]
            p_t = float(pf[tf][0])
            cond_ll_vec[j] = -np.log(max(p_t, PROB_EPS))
            cond_brier_vec[j] = float(np.sum((pf - tf.astype(np.float64)) ** 2))
            t1, t2, mrr_val = _expected_tie_metrics(pf, tf)
            top1_vec[j] = t1
            top2_vec[j] = t2
            mrr_vec[j] = mrr_val

        total_wa = max(float(np.sum(w_att_vec)), PROB_EPS)
        cond_ll = float(np.dot(w_att_vec, cond_ll_vec) / total_wa)
        cond_brier = float(np.dot(w_att_vec, cond_brier_vec) / total_wa)
        top1_acc = float(np.dot(w_att_vec, top1_vec) / total_wa)
        top2_acc = float(np.dot(w_att_vec, top2_vec) / total_wa)
        mrr = float(np.dot(w_att_vec, mrr_vec) / total_wa)
    else:
        cond_ll = cond_brier = top1_acc = top2_acc = mrr = float("nan")

    return {
        "n_anchors": int(len(anchors)),
        "n_attack_shot_anchors": n_att_anchors,
        "cond_log_loss": cond_ll,
        "cond_brier": cond_brier,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "mrr": mrr,
        "full_joint_log_loss": full_joint_ll,
        "full_joint_brier": full_joint_brier,
        "shot_occ_log_loss": shot_occ_ll,
        "shot_occ_brier": shot_occ_brier,
        "shot_occ_ece": shot_occ_ece,
        "F_i_ece": f_i_ece,
        "three_class_shot_log_loss": three_class_ll,
        "mean_O_attack_ML": float(np.dot(w_f, f_probs["O_attack_ML"].to_numpy(dtype=np.float64)) / total_wf),
        "shot_occ_calibration_bins": shot_occ_bins,
        "F_i_calibration_bins": f_i_bins,
    }


def bootstrap_game_metrics(
    dataset: OpportunityDataset,
    predictions: OpportunityPredictions,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute game-level cluster bootstrap 95% CIs across held-out test games."""
    anchors = dataset.anchors.reset_index(drop=True)
    f_probs = predictions.frame_probs.reset_index(drop=True)
    cands = dataset.candidates.reset_index(drop=True)
    c_probs = predictions.candidate_probs.reset_index(drop=True)

    anc_ids = anchors["anchor_id"].to_numpy(dtype=np.int64)
    f_idx, _ = _map_anchors_to_indices(cands["anchor_id"].to_numpy(dtype=np.int64), anc_ids)
    w_f = anchors["anchor_weight"].to_numpy(dtype=np.float64)
    outcome_str = anchors["outcome_type"].astype(str).to_numpy()
    is_att = outcome_str == "attack_shot"

    p_att = np.clip(f_probs["P_attack_shot"].to_numpy(dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)
    p_other = np.clip(f_probs["P_other"].to_numpy(dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)
    f_i = c_probs["F_i"].to_numpy(dtype=np.float64)
    p_cond = c_probs["P_cond_shooter"].to_numpy(dtype=np.float64)
    tgt_cand = cands["is_target_shooter"].to_numpy(dtype=bool)

    # Precompute per-frame metric contributions once so bootstrap resampling is pure vectorized indexing.
    p_joint_tgt = np.where(~is_att, p_other, 0.0)
    np.add.at(p_joint_tgt, f_idx[tgt_cand], f_i[tgt_cand])
    frame_joint_ll = -np.log(np.clip(p_joint_tgt, PROB_EPS, 1.0))

    brier_cand_sq = np.zeros(len(anchors), dtype=np.float64)
    np.add.at(brier_cand_sq, f_idx, (f_i - tgt_cand.astype(np.float64)) ** 2)
    frame_joint_brier = brier_cand_sq + (p_other - (~is_att).astype(np.float64)) ** 2

    y_att = is_att.astype(np.float64)
    frame_shot_ll = -(y_att * np.log(p_att) + (1.0 - y_att) * np.log(1.0 - p_att))
    frame_shot_brier = (p_att - y_att) ** 2

    frame_cond_ll = np.full(len(anchors), np.nan, dtype=np.float64)
    frame_cond_brier = np.full(len(anchors), np.nan, dtype=np.float64)
    frame_top1 = np.full(len(anchors), np.nan, dtype=np.float64)
    frame_top2 = np.full(len(anchors), np.nan, dtype=np.float64)
    frame_mrr = np.full(len(anchors), np.nan, dtype=np.float64)

    order = np.argsort(f_idx, kind="mergesort")
    s_f = f_idx[order]
    s_p = p_cond[order]
    s_t = tgt_cand[order]
    splits = np.flatnonzero(np.diff(s_f)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(s_f)]))
    for j in range(len(starts)):
        fid = int(s_f[starts[j]])
        if not is_att[fid]:
            continue
        pf = s_p[starts[j] : ends[j]]
        tf = s_t[starts[j] : ends[j]]
        p_t = float(pf[tf][0])
        frame_cond_ll[fid] = -np.log(max(p_t, PROB_EPS))
        frame_cond_brier[fid] = float(np.sum((pf - tf.astype(np.float64)) ** 2))
        t1, t2, mrr_val = _expected_tie_metrics(pf, tf)
        frame_top1[fid] = t1
        frame_top2[fid] = t2
        frame_mrr[fid] = mrr_val

    game_ids = anchors["game_id"].to_numpy(dtype=np.int64)
    unique_games = np.unique(game_ids)
    game_to_pos = {int(g): idx for idx, g in enumerate(unique_games)}
    frame_game_idx = np.array([game_to_pos[int(g)] for g in game_ids], dtype=np.int64)
    n_g = len(unique_games)

    # Pre-aggregate numerator & denominator sums per game for O(n_boot * n_games) speed!
    g_wf = np.bincount(frame_game_idx, weights=w_f, minlength=n_g)
    g_wa = np.bincount(frame_game_idx[is_att], weights=w_f[is_att], minlength=n_g)

    metric_arrays = {
        "full_joint_log_loss": (frame_joint_ll, False),
        "full_joint_brier": (frame_joint_brier, False),
        "shot_occ_log_loss": (frame_shot_ll, False),
        "shot_occ_brier": (frame_shot_brier, False),
        "cond_log_loss": (frame_cond_ll, True),
        "cond_brier": (frame_cond_brier, True),
        "top1_acc": (frame_top1, True),
        "top2_acc": (frame_top2, True),
        "mrr": (frame_mrr, True),
    }

    per_game_sums: dict[str, np.ndarray] = {}
    for m_name, (arr, att_only) in metric_arrays.items():
        if att_only:
            per_game_sums[m_name] = np.bincount(
                frame_game_idx[is_att], weights=w_f[is_att] * arr[is_att], minlength=n_g
            )
        else:
            per_game_sums[m_name] = np.bincount(frame_game_idx, weights=w_f * arr, minlength=n_g)

    rng = np.random.default_rng(seed)
    boot_draws = rng.integers(0, n_g, size=(n_boot, n_g))
    wf_boot = np.sum(g_wf[boot_draws], axis=1)
    wa_boot = np.sum(g_wa[boot_draws], axis=1)

    ci_out: dict[str, dict[str, float]] = {}
    for m_name, (_, att_only) in metric_arrays.items():
        num = np.sum(per_game_sums[m_name][boot_draws], axis=1)
        den = wa_boot if att_only else wf_boot
        valid = den > 0.0
        vals = num[valid] / den[valid]
        point = float(np.sum(per_game_sums[m_name]) / max(float(np.sum(g_wa if att_only else g_wf)), PROB_EPS))
        ci_out[m_name] = {
            "point": point,
            "ci_low": float(np.percentile(vals, 2.5)) if len(vals) > 0 else float("nan"),
            "ci_high": float(np.percentile(vals, 97.5)) if len(vals) > 0 else float("nan"),
        }
    return ci_out


def save_model_artifact(model: Any, out_path: str | Path) -> Path:
    """Persist a fitted opportunity model to disk using pickle."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(model, f)
    return path


def load_model_artifact(path: str | Path) -> Any:
    """Load a persisted opportunity model artifact."""
    with Path(path).open("rb") as f:
        return pickle.load(f)
