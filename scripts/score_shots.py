"""Run the observed-shot scorer from a checkout without installing the project."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ice_control.xg.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
