"""CPU-only inference from the stable exported model; no pickle at scoring time."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import prepare_shots


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class StatsyukScorer:
    def __init__(self, model_dir: str | Path):
        folder = Path(model_dir)
        self.contract = json.loads((folder / "feature_contract.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        model_path = folder / "model.ubj"
        if sha256(model_path) != manifest["exported_model_sha256"]:
            raise ValueError("Exported model checksum mismatch")
        if sha256(folder / "feature_contract.json") != manifest["feature_contract_sha256"]:
            raise ValueError("Feature contract checksum mismatch")
        code_folder = Path(__file__).parent
        for file, key in [
            ("_upstream.py", "preprocessing_sha256"),
            ("features.py", "adapter_sha256"),
        ]:
            if sha256(code_folder / file) != manifest[key]:
                raise ValueError(f"Preprocessing checksum mismatch: {file}; regenerate manifest")
        self.model = xgb.Booster(params={"device": "cpu", "nthread": 1})
        self.model.load_model(model_path)
        self.model.set_param({"device": "cpu", "nthread": 1})
        if self.model.feature_names != self.contract["feature_names"]:
            raise ValueError("Model feature names disagree with feature contract")
        self.version = manifest["model_id"]

    def score(self, shots: pd.DataFrame) -> pd.DataFrame:
        prepared = prepare_shots(shots, self.contract["feature_names"])
        result = shots.copy()
        probabilities = np.full(len(shots), np.nan)
        if not prepared.features.empty:
            predictions = self.model.predict(xgb.DMatrix(prepared.features))
            if not np.isfinite(predictions).all() or ((predictions < 0) | (predictions > 1)).any():
                raise ValueError("Model returned invalid probabilities")
            probabilities[prepared.features.index.to_numpy()] = predictions
        result["xg"] = probabilities
        result["xg_status"] = prepared.status.to_numpy()
        result["xg_flags"] = prepared.flags.to_numpy()
        result["xg_model_id"] = self.version
        return result
