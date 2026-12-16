"""Train and evaluate learned opportunity models F_i^ML and O_A^ML on NHL cohorts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.opportunity.dataset import (  # noqa: E402
    CANDIDATE_FEATURE_COLS,
    FRAME_FEATURE_COLS,
    OpportunityDataset,
    build_opportunity_dataset,
    load_cohort_tables,
    split_by_game_chronological,
)
from ice_control.opportunity.model import (  # noqa: E402
    BaselineOpportunityModel,
    ConditionalLogitModel,
    FactorizedOpportunityModel,
    ShotOccurrenceModel,
    TreeConditionalChoiceModel,
    UnifiedChoiceModel,
    UnifiedTreeChoiceModel,
    bootstrap_game_metrics,
    evaluate_opportunity_predictions,
    save_model_artifact,
)
from ice_control.xg.hypothetical import HypotheticalXGScorer  # noqa: E402


def _split_summary(ds: OpportunityDataset) -> dict[str, Any]:
    anc = ds.anchors
    return {
        "n_games": int(anc["game_id"].nunique()),
        "n_goals": int(anc[["game_id", "event_id"]].drop_duplicates().shape[0]),
        "n_anchors": int(len(anc)),
        "n_candidates": int(len(ds.candidates)),
        "outcome_counts": {str(k): int(v) for k, v in anc["outcome_type"].value_counts().items()},
        "anchor_weight_sum": float(anc["anchor_weight"].sum()),
        "date_min": str(anc["game_date"].min()) if not anc.empty else "",
        "date_max": str(anc["game_date"].max()) if not anc.empty else "",
    }


def _fit_all_models(
    train_ds: OpportunityDataset,
    val_ds: OpportunityDataset,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    models: dict[str, Any] = {
        "factorized_logit": FactorizedOpportunityModel(
            "factorized_logit",
            ShotOccurrenceModel("logit", random_state=seed),
            ConditionalLogitModel(),
        ).fit(train_ds, val_ds),
        "factorized_tree": FactorizedOpportunityModel(
            "factorized_tree",
            ShotOccurrenceModel("xgb", random_state=seed),
            TreeConditionalChoiceModel(random_state=seed),
        ).fit(train_ds, val_ds),
        "unified_logit": UnifiedChoiceModel("unified_logit").fit(train_ds, val_ds),
        "unified_tree": UnifiedTreeChoiceModel("unified_tree", random_state=seed).fit(
            train_ds, val_ds
        ),
        "heuristic": BaselineOpportunityModel("heuristic").fit(train_ds),
        "dist_to_puck_only": BaselineOpportunityModel("dist_to_puck_only").fit(train_ds),
        "q_i_only": BaselineOpportunityModel("q_i_only").fit(train_ds),
        "uniform": BaselineOpportunityModel("uniform").fit(train_ds),
    }
    return models


def _run_team_cv(
    train_val_ds: OpportunityDataset,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """5-fold GroupKFold generalization check grouped by attacking scoring_team_id."""
    anchors = train_val_ds.anchors
    unique_teams = anchors["scoring_team_id"].nunique()
    k = min(n_splits, int(unique_teams))
    if k < 2:
        return {"n_folds": 0, "note": "Insufficient distinct teams for GroupKFold"}

    gkf = GroupKFold(n_splits=k)
    groups = anchors["scoring_team_id"].to_numpy(dtype=np.int64)
    dummy_x = np.zeros((len(anchors), 1))

    fold_metrics: dict[str, list[dict[str, Any]]] = {
        "factorized_logit": [],
        "factorized_tree": [],
        "unified_logit": [],
        "heuristic": [],
    }

    for tr_idx, te_idx in gkf.split(dummy_x, groups=groups):
        tr_anc_ids = set(anchors.iloc[tr_idx]["anchor_id"].astype(int).tolist())
        te_anc_ids = set(anchors.iloc[te_idx]["anchor_id"].astype(int).tolist())

        tr_sub = OpportunityDataset(
            anchors=anchors.loc[anchors["anchor_id"].isin(tr_anc_ids)].reset_index(drop=True),
            candidates=train_val_ds.candidates.loc[
                train_val_ds.candidates["anchor_id"].isin(tr_anc_ids)
            ].reset_index(drop=True),
            horizon_s=train_val_ds.horizon_s,
            audit_counts={},
        )
        te_sub = OpportunityDataset(
            anchors=anchors.loc[anchors["anchor_id"].isin(te_anc_ids)].reset_index(drop=True),
            candidates=train_val_ds.candidates.loc[
                train_val_ds.candidates["anchor_id"].isin(te_anc_ids)
            ].reset_index(drop=True),
            horizon_s=train_val_ds.horizon_s,
            audit_counts={},
        )

        # Split tr_sub chronologically (80/20 by game) for internal regularization tuning.
        inner_games = (
            tr_sub.anchors[["game_id", "game_date"]]
            .drop_duplicates("game_id")
            .sort_values(["game_date", "game_id"])
        )["game_id"].to_numpy(dtype=np.int64)
        cut = max(1, int(round(0.8 * len(inner_games))))
        in_tr = tr_sub.subset_by_games(inner_games[:cut])
        in_va = tr_sub.subset_by_games(inner_games[cut:]) if cut < len(inner_games) else None

        cv_models = {
            "factorized_logit": FactorizedOpportunityModel(
                "factorized_logit",
                ShotOccurrenceModel("logit", random_state=seed),
                ConditionalLogitModel(),
            ).fit(in_tr, in_va),
            "factorized_tree": FactorizedOpportunityModel(
                "factorized_tree",
                ShotOccurrenceModel("xgb", random_state=seed),
                TreeConditionalChoiceModel(random_state=seed),
            ).fit(in_tr, in_va),
            "unified_logit": UnifiedChoiceModel("unified_logit").fit(in_tr, in_va),
            "heuristic": BaselineOpportunityModel("heuristic").fit(in_tr),
        }
        for name, mdl in cv_models.items():
            fold_metrics[name].append(evaluate_opportunity_predictions(te_sub, mdl.predict(te_sub)))

    summary: dict[str, Any] = {"n_folds": k, "models": {}}
    keys = ("cond_log_loss", "cond_brier", "top1_acc", "top2_acc", "mrr", "full_joint_log_loss", "full_joint_brier")
    for name, rows in fold_metrics.items():
        summary["models"][name] = {
            m: {
                "mean": float(np.mean([r[m] for r in rows])),
                "std": float(np.std([r[m] for r in rows])),
            }
            for m in keys
        }
    return summary


def _extract_model_interpretability(models: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cond_logit: ConditionalLogitModel = models["factorized_logit"].stage2
    if cond_logit.weights is not None:
        coef_pairs = sorted(
            zip(CANDIDATE_FEATURE_COLS, cond_logit.weights.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        out["factorized_logit_stage2_top_coefs"] = [
            {"feature": f, "standardized_coef": float(v)} for f, v in coef_pairs[:15]
        ]

    s1_logit: ShotOccurrenceModel = models["factorized_logit"].stage1
    if s1_logit.model is not None and hasattr(s1_logit.model.named_steps["clf"], "coef_"):
        clf = s1_logit.model.named_steps["clf"]
        if "attack_shot" in s1_logit.present_classes:
            idx = s1_logit.present_classes.index("attack_shot")
            if clf.coef_.shape[0] > idx:
                s1_pairs = sorted(
                    zip(FRAME_FEATURE_COLS, clf.coef_[idx].tolist()),
                    key=lambda x: abs(x[1]),
                    reverse=True,
                )
                out["factorized_logit_stage1_attack_top_coefs"] = [
                    {"feature": f, "standardized_coef": float(v)} for f, v in s1_pairs[:10]
                ]

    tree_s2: TreeConditionalChoiceModel = models["factorized_tree"].stage2
    if tree_s2.booster is not None:
        gain = tree_s2.booster.get_score(importance_type="gain")
        top_gain = sorted(gain.items(), key=lambda x: x[1], reverse=True)[:15]
        out["factorized_tree_stage2_top_gain"] = [
            {"feature": f, "gain": float(v)} for f, v in top_gain
        ]
    return out


def _plot_diagnostics(
    test_ds: OpportunityDataset,
    preds_map: dict[str, Any],
    tau_eval: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), layout="constrained")

    # Panel 1: Shot-occurrence calibration P(attack_shot in H).
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Perfect")
    for name, label, color in (
        ("factorized_logit", "Factorized Logit", "#1d4ed8"),
        ("factorized_tree", "Factorized Tree", "#0f766e"),
        ("unified_logit", "Unified Logit", "#9333ea"),
        ("heuristic", "Heuristic F^heur", "#dc2626"),
    ):
        ev = evaluate_opportunity_predictions(test_ds, preds_map[name])
        bins = ev["shot_occ_calibration_bins"]
        if bins:
            xs = [b["mean_pred"] for b in bins]
            ys = [b["mean_obs"] for b in bins]
            ax.plot(xs, ys, marker="o", linewidth=1.6, label=f"{label} (ECE={ev['shot_occ_ece']:.3f})", color=color)
    ax.set_title("Shot-Occurrence Calibration P(attack_shot)")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 2: F_i calibration across candidate attackers.
    ax = axes[1]
    ax.plot([0, 0.8], [0, 0.8], "k--", linewidth=1.0, alpha=0.6, label="Perfect")
    for name, label, color in (
        ("factorized_logit", "Factorized Logit", "#1d4ed8"),
        ("factorized_tree", "Factorized Tree", "#0f766e"),
        ("unified_logit", "Unified Logit", "#9333ea"),
        ("heuristic", "Heuristic F^heur", "#dc2626"),
    ):
        ev = evaluate_opportunity_predictions(test_ds, preds_map[name])
        bins = ev["F_i_calibration_bins"]
        if bins:
            xs = [b["mean_pred"] for b in bins]
            ys = [b["mean_obs"] for b in bins]
            ax.plot(xs, ys, marker="s", linewidth=1.6, label=f"{label} (ECE={ev['F_i_ece']:.3f})", color=color)
    ax.set_title("Candidate Probability Calibration F_i")
    ax.set_xlabel("Predicted F_i")
    ax.set_ylabel("Observed Shooter Frequency")
    ax.set_xlim(0.0, 0.7)
    ax.set_ylim(0.0, 0.7)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 3: Clip-truncation diagnostic (Cond Log Loss across tau buckets).
    ax = axes[2]
    buckets = list(tau_eval.keys())
    x_pos = np.arange(len(buckets))
    width = 0.2
    for offset, (name, label, color) in enumerate(
        (
            ("factorized_logit", "Fact. Logit", "#1d4ed8"),
            ("factorized_tree", "Fact. Tree", "#0f766e"),
            ("unified_logit", "Unif. Logit", "#9333ea"),
            ("heuristic", "Heuristic", "#dc2626"),
        )
    ):
        vals = [tau_eval[b][name]["cond_log_loss"] for b in buckets]
        ax.bar(x_pos + (offset - 1.5) * width, vals, width=width, label=label, color=color, alpha=0.88)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(buckets)
    ax.set_title("Clip-Truncation Diagnostic: Cond. Log Loss by tau")
    ax.set_ylabel("Conditional Shooter Log Loss (lower=better)")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Held-Out Test Diagnostics (H = {test_ds.horizon_s:.1f}s, Goal-Buildup Conditional)",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate F_i^ML opportunity models.")
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        default=Path("data/nhl/bench-100g-20242025"),
        help="Path to cohort directory containing analysis/*.parquet",
    )
    parser.add_argument(
        "--horizons",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 3.0],
        help="Prediction horizons in seconds to evaluate",
    )
    parser.add_argument(
        "--primary-horizon",
        type=float,
        default=2.0,
        help="Primary horizon for detailed diagnostics, predictions, and saved artifacts",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/opportunity_model"),
        help="Output directory for artifacts, metrics JSON, and test predictions",
    )
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples across test games")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out_dir = args.out_dir
    art_dir = out_dir / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ga, tr, sa = load_cohort_tables(args.cohort_dir)
    scorer = HypotheticalXGScorer()

    horizons_sorted = sorted(set(float(h) for h in args.horizons))
    if float(args.primary_horizon) not in horizons_sorted:
        horizons_sorted.append(float(args.primary_horizon))
        horizons_sorted.sort()

    summary: dict[str, Any] = {
        "cohort_dir": str(args.cohort_dir),
        "primary_horizon_s": float(args.primary_horizon),
        "horizons_evaluated": horizons_sorted,
        "conditional_framing_note": (
            "All probabilities are conditioned on observed pre-goal buildup clips from NHL tracking "
            "(goal-buildup sample conditioning); Stage 1 shot-occurrence rates reflect this cohort "
            "and require all-play non-goal exposure calibration for deployment across arbitrary play."
        ),
        "horizon_results": {},
    }

    for h_val in horizons_sorted:
        t_h0 = time.perf_counter()
        ds = build_opportunity_dataset(ga, tr, sa, horizon_s=h_val, scorer=scorer)
        splits = split_by_game_chronological(ds, train_frac=0.6, val_frac=0.2)
        train_ds, val_ds, test_ds = splits["train"], splits["val"], splits["test"]

        models = _fit_all_models(train_ds, val_ds, seed=args.seed)
        preds_map = {name: mdl.predict(test_ds) for name, mdl in models.items()}

        eval_map: dict[str, Any] = {}
        ci_map: dict[str, Any] = {}
        for name, preds in preds_map.items():
            eval_map[name] = evaluate_opportunity_predictions(test_ds, preds)
            ci_map[name] = bootstrap_game_metrics(
                test_ds, preds, n_boot=args.n_boot, seed=args.seed
            )

        h_key = f"H_{h_val:.1f}"
        summary["horizon_results"][h_key] = {
            "elapsed_s": float(time.perf_counter() - t_h0),
            "audit_counts": ds.audit_counts,
            "splits": {k: _split_summary(v) for k, v in splits.items()},
            "test_metrics": eval_map,
            "test_bootstrap_95ci": ci_map,
        }

        if abs(h_val - float(args.primary_horizon)) < 1e-9:
            # Save primary models.
            for m_name in ("factorized_logit", "factorized_tree", "unified_logit", "unified_tree"):
                save_model_artifact(models[m_name], art_dir / f"{m_name}.pkl")

            # Possession-state breakdown on test anchors.
            poss_breakdown: dict[str, Any] = {}
            poss_series = test_ds.anchors["possession_state"].astype(str).to_numpy()
            for p_state in ("attack_possessed", "loose_or_contested", "defend_possessed"):
                mask = poss_series == p_state
                if np.any(mask):
                    poss_breakdown[p_state] = {
                        name: evaluate_opportunity_predictions(
                            test_ds, preds, anchor_subset_mask=mask
                        )
                        for name, preds in preds_map.items()
                    }

            # Clip-truncation diagnostic by tau buckets.
            tau_vals = test_ds.anchors["tau"].to_numpy(dtype=np.float64)
            tau_masks = {
                "tau<=2s": tau_vals <= 2.0 + 1e-9,
                "2s<tau<=5s": (tau_vals > 2.0 + 1e-9) & (tau_vals <= 5.0 + 1e-9),
                "tau>5s": tau_vals > 5.0 + 1e-9,
            }
            tau_breakdown: dict[str, Any] = {}
            for b_name, mask in tau_masks.items():
                if np.any(mask):
                    tau_breakdown[b_name] = {
                        name: evaluate_opportunity_predictions(
                            test_ds, preds, anchor_subset_mask=mask
                        )
                        for name, preds in preds_map.items()
                    }

            # 5-fold GroupKFold by scoring_team_id on train+val.
            tv_games = set(train_ds.anchors["game_id"].unique()) | set(val_ds.anchors["game_id"].unique())
            train_val_ds = ds.subset_by_games(tv_games)
            team_cv = _run_team_cv(train_val_ds, n_splits=5, seed=args.seed)

            summary["primary_diagnostics"] = {
                "possession_breakdown": poss_breakdown,
                "tau_bucket_diagnostic": tau_breakdown,
                "team_grouped_cv_train_val": team_cv,
                "interpretability": _extract_model_interpretability(models),
                "model_hyperparams": {
                    "factorized_logit_s1": models["factorized_logit"].stage1.best_params,
                    "factorized_logit_s2_l2": models["factorized_logit"].stage2.best_l2_reg,
                    "factorized_tree_s1": models["factorized_tree"].stage1.best_params,
                    "factorized_tree_s2": models["factorized_tree"].stage2.best_params,
                    "unified_logit_l2": models["unified_logit"].best_l2_reg,
                    "unified_tree": models["unified_tree"].best_params,
                },
            }

            # Export held-out test predictions parquet.
            test_pred_df = test_ds.candidates[
                [
                    "anchor_id",
                    "game_id",
                    "event_id",
                    "frame_idx",
                    "player_id",
                    "anchor_weight",
                    "outcome_type",
                    "is_target_shooter",
                    "x_att",
                    "y_att",
                    "q_i",
                    "dist_to_puck",
                    "F_i_heur",
                    "P_cond_heur",
                    "O_i_heur",
                ]
            ].merge(
                test_ds.anchors[["anchor_id", "tau", "possession_state", "O_attack_heur"]],
                on="anchor_id",
                how="left",
            )
            for name, preds in preds_map.items():
                cp = preds.candidate_probs[["anchor_id", "player_id", "P_cond_shooter", "F_i", "O_i"]].rename(
                    columns={
                        "P_cond_shooter": f"P_cond_{name}",
                        "F_i": f"F_i_{name}",
                        "O_i": f"O_i_{name}",
                    }
                )
                fp = preds.frame_probs[["anchor_id", "P_attack_shot", "P_other", "O_attack_ML"]].rename(
                    columns={
                        "P_attack_shot": f"P_attack_{name}",
                        "P_other": f"P_other_{name}",
                        "O_attack_ML": f"O_attack_{name}",
                    }
                )
                test_pred_df = test_pred_df.merge(cp, on=["anchor_id", "player_id"], how="left")
                test_pred_df = test_pred_df.merge(fp, on="anchor_id", how="left")

            test_pred_df.to_parquet(out_dir / "test_predictions.parquet", index=False)
            _plot_diagnostics(
                test_ds,
                preds_map,
                tau_breakdown,
                out_dir / "calibration_and_tau_diagnostics.png",
            )

    summary["total_elapsed_s"] = float(time.perf_counter() - t0)
    (out_dir / "model_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed in {summary['total_elapsed_s']:.2f}s. Saved results to {out_dir}")


if __name__ == "__main__":
    main()
