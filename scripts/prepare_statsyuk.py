"""Verify the pinned trusted source, export CPU model, and reproduce predictions.

Run from a project environment. Only six reviewed function definitions from the
notebook are used; the notebook entry point and training code are never run.
"""

import argparse
import ast
import importlib.metadata
import json
import pickle
import platform
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ice_control.xg import StatsyukScorer  # noqa: E402
from ice_control.xg.features import REQUIRED_COLUMNS, prepare_shots  # noqa: E402
from ice_control.xg.model import sha256  # noqa: E402

FUNCTIONS = {
    "time_to_seconds",
    "clean_and_calculate_coords",
    "add_prior_event_features",
    "point_in_polygon",
    "compute_binned_score_diff",
    "build_feature_matrix",
}
HOLDOUT = [20222023, 20232024, 20242025]


def reference_functions(notebook: Path) -> dict:
    """Construct an independent namespace using the reviewed original functions."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    nodes = []
    for cell in cells:
        if cell["cell_type"] == "code":
            nodes.extend(
                n
                for n in ast.parse("".join(cell["source"])).body
                if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS
            )
    if {n.name for n in nodes} != FUNCTIONS or len(nodes) != len(FUNCTIONS):
        raise ValueError("Unexpected upstream function inventory")
    namespace = {"np": np, "pd": pd}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(notebook), "exec"), namespace)
    return namespace


def fetch(source: dict, offline: bool) -> Path:
    target = ROOT / "vendor" / "statsyuk"
    for name, expected in source["files"].items():
        path = target / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(f"Missing pinned input: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            url = (
                "https://raw.githubusercontent.com/tannermanett/Statsyuk-xGoals-Model/"
                f"{source['revision']}/{name}"
            )
            temporary = path.with_name(path.name + ".download")
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as out:
                while data := response.read(1024 * 1024):
                    out.write(data)
            if sha256(temporary) != expected:
                raise ValueError(f"Downloaded source checksum mismatch: {name}")
            temporary.replace(path)
        if sha256(path) != expected:
            raise ValueError(f"Pinned source checksum mismatch: {name}")
    return target


def inventory_and_sample(csv: Path, ref: dict) -> tuple[dict, pd.DataFrame]:
    seasons, events, labels, game_types, retained_seasons = (Counter() for _ in range(5))
    retained_events, retained_labels = Counter(), Counter()
    cleaning = Counter()
    flow = Counter()
    samples = []
    offset = 0
    for number, chunk in enumerate(pd.read_csv(csv, chunksize=100_000, low_memory=False)):
        chunk.index = pd.RangeIndex(offset, offset + len(chunk))
        seasons.update(chunk.season.astype(str))
        events.update(chunk.type_desc_key.fillna("missing"))
        labels.update(chunk.shot_made.fillna("missing").astype(str))
        game_types.update(chunk.gameType.astype(str))
        cleaning["raw_rows"] += len(chunk)
        filtered = chunk.loc[chunk.season.ge(20132014)].copy()
        cleaning["season_eligible_rows"] += len(filtered)
        filtered = filtered.dropna(subset=["shot_made", "situation_code", "time_in_period"])
        cleaning["core_complete_rows"] += len(filtered)
        filtered = ref["clean_and_calculate_coords"](filtered)
        cleaning["geometry_retained_rows"] += len(filtered)
        retained_seasons.update(filtered.season.astype(str))
        retained_events.update(filtered.type_desc_key.fillna("missing"))
        retained_labels.update(filtered.shot_made.astype(str))
        flow_df = ref["add_prior_event_features"](filtered)
        flow["infinite_movement_rows"] += int(np.isinf(flow_df.movement_speed).sum())
        flow["negative_prior_interval_rows"] += int(flow_df.time_since_last_event.lt(0).sum())
        flow["zero_prior_interval_rows"] += int(flow_df.time_since_last_event.eq(0).sum())
        flow["missing_home_score_rows"] += int(filtered.homeScore.isna().sum())
        flow["missing_away_score_rows"] += int(filtered.awayScore.isna().sum())
        sample = filtered.sample(n=min(40, len(filtered)), random_state=42 + number)
        # Keep the ten original notebook preview rows as an external reference.
        preview = filtered.loc[filtered.index.isin(range(1009774, 1009784))]
        samples.extend([sample, preview])
        offset += len(chunk)
    fixed = pd.concat(samples).loc[lambda df: ~df.index.duplicated()].sort_index()
    fixed.index.name = "source_row"
    training = [int(s) for s in retained_seasons if int(s) not in HOLDOUT]
    return {
        "raw_seasons": dict(sorted(seasons.items())),
        "retained_seasons": dict(sorted(retained_seasons.items())),
        "event_types": dict(events),
        "raw_labels": dict(labels),
        "game_types": dict(game_types),
        "retained_event_types": dict(retained_events),
        "retained_labels": dict(retained_labels),
        "cleaning_counts": dict(cleaning),
        "flow_audit": dict(flow),
        "notebook_training_seasons_if_rebuilt": sorted(training),
        "notebook_holdout_seasons": HOLDOUT,
        "artifact_training_provenance": "No saved row/game manifest; notebook membership inferred, not verified",
    }, fixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Require cached, checksum-verified inputs"
    )
    args = parser.parse_args()
    source = json.loads((ROOT / "config/statsyuk_source.json").read_text())
    upstream = fetch(source, args.offline)
    ref = reference_functions(upstream / "pipeline.ipynb")
    print("Verified pinned inputs; loading selected trusted model.", flush=True)
    # Loading is restricted to the user-selected artifact with a pinned checksum.
    with (upstream / "xgb_combined_gpu_random.pkl").open("rb") as stream:
        original = pickle.load(stream)
    estimator = original["xgb"]
    estimator.set_params(device="cpu", tree_method="hist", n_jobs=1)
    booster = estimator.get_booster()
    booster.set_param({"device": "cpu", "nthread": 1})
    names = booster.feature_names
    folder = ROOT / "models/statsyuk"
    folder.mkdir(parents=True, exist_ok=True)
    booster.save_model(folder / "model.ubj")
    contract = {
        "preprocessing_version": "statsyuk-original-v1",
        "input_mode": "observed-shot",
        "required_columns": list(REQUIRED_COLUMNS),
        "feature_names": names,
        "feature_count": len(names),
        "feature_types": booster.feature_types,
        "outcome_required_for_inference": False,
        "coordinate_policy": "Upstream x-sign shot mirror; prior event remains unmirrored",
        "score_policy": "homeScore minus awayScore; NaN scores take upstream up2+ bucket",
        "missing_context_policy": "Original zero defaults retained and flagged",
        "unknown_shot_type_policy": "All four shot-type indicators zero, as in original",
        "geometry_bounds": {"x": [-99, 99], "y": [-42, 42]},
        "nonfinite_policy": "Withhold prediction and retain nonfinite_features status",
        "hypothetical_scoring_supported": False,
    }
    (folder / "feature_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    environment = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost"]:
        environment[name] = importlib.metadata.version(name)
    manifest = {
        "model_id": f"statsyuk-{source['revision'][:12]}-compat-v1",
        "source": source,
        "environment": environment,
        "exported_model_sha256": sha256(folder / "model.ubj"),
        "feature_contract_sha256": sha256(folder / "feature_contract.json"),
        "preprocessing_sha256": sha256(ROOT / "src/ice_control/xg/_upstream.py"),
        "adapter_sha256": sha256(ROOT / "src/ice_control/xg/features.py"),
        "export_method": "Original fitted trees exported for CPU inference; no retraining",
        "tree_count": booster.num_boosted_rounds(),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Exported CPU model; auditing source data and selecting fixed sample.", flush=True)
    inventory, fixed = inventory_and_sample(upstream / "data/xg_table.csv.gz", ref)
    prepared = ref["add_prior_event_features"](ref["clean_and_calculate_coords"](fixed))
    X_reference, _ = ref["build_feature_matrix"](prepared)
    X_reference = X_reference.reindex(columns=names, fill_value=0)
    valid = np.isfinite(X_reference.to_numpy(dtype=float)).all(axis=1)
    expected = original.predict_proba(X_reference.loc[valid])[:, 1]
    scorer = StatsyukScorer(folder)
    adapter = prepare_shots(fixed, names)
    np.testing.assert_allclose(
        adapter.features.to_numpy(), X_reference.loc[valid].to_numpy(dtype=float), rtol=0, atol=0
    )
    actual = scorer.score(fixed).xg.to_numpy()[valid]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    subset = fixed.copy()
    subset["reference_xg"] = np.nan
    subset.loc[subset.index[valid], "reference_xg"] = expected
    fixtures = ROOT / "outputs/statsyuk"
    fixtures.mkdir(parents=True, exist_ok=True)
    subset.to_csv(fixtures / "reference_sample.csv", index=True)
    preview_values = [
        0.004543,
        0.239137,
        0.007598,
        0.010253,
        0.145856,
        0.122814,
        0.013619,
        0.265267,
        0.006683,
        0.003167,
    ]
    preview = subset.reindex(range(1009774, 1009784)).reference_xg.to_numpy()
    np.testing.assert_allclose(preview, preview_values, rtol=0, atol=5.1e-7)
    report = {
        "model_id": scorer.version,
        "sample_rows": len(fixed),
        "scored_rows": int(valid.sum()),
        "feature_max_abs_difference": 0.0,
        "prediction_max_abs_difference": float(np.max(np.abs(actual - expected))),
        "notebook_preview_max_abs_difference": float(np.max(np.abs(preview - preview_values))),
        "notebook_preview_rounded_match": True,
        "cpu_inference_verified": True,
        "sample_sha256": sha256(fixtures / "reference_sample.csv"),
        "source_inventory": inventory,
        "notebook_recorded_holdout_metrics": {
            "log_loss": 0.2087,
            "roc_auc": 0.7994,
            "brier": 0.0576,
        },
        "readme_reported_holdout_metrics": {"log_loss": 0.416, "roc_auc": 0.799, "brier": 0.140},
        "full_holdout_metrics_recomputed": False,
        "notebook_recorded_cleaning_counts": {
            "raw_rows": 1370775,
            "core_complete_rows": 1358485,
            "train_rows": 997229,
            "holdout_rows": 360751,
        },
        "current_source_differs_from_recorded_notebook_data": True,
    }
    (folder / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "source_inventory"}, indent=2))


if __name__ == "__main__":
    main()
