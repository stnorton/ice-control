"""Score observed shot rows without training or notebook state."""

import argparse
from pathlib import Path

import pandas as pd

from .model import StatsyukScorer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV or CSV.gz containing observed shots")
    parser.add_argument("output", type=Path, help="Scored CSV; invalid rows retain status")
    parser.add_argument("--model-dir", type=Path, default=Path("models/statsyuk"))
    args = parser.parse_args()
    scored = StatsyukScorer(args.model_dir).score(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"Wrote {len(scored)} rows: {scored.xg_status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
