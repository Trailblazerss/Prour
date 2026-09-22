"""Single source of truth for the active Decomposer config.

Prefers `configs/decomposer_calibrated.yaml` (output of `scripts/02b_calibrate_thresholds.sh`)
over the hardcoded `configs/decomposer.yaml`. Used by both
`ig_pipeline.eval.agent_registry` (eval-time routing) and
`ig_pipeline.training.extract_steps` (training-time mode labeling). Sharing the
loader prevents train/eval threshold mismatches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

_CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"


def load_decomposer_config(configs_dir: Path | None = None) -> Dict[str, Any]:
    """Return the active Decomposer config dict, with `_source` field set.

    Order of precedence:
      1. `decomposer_calibrated.yaml` (written by phase 02b)
      2. `decomposer.yaml` (hand-edited defaults)

    The returned dict carries a `_source` entry naming which file was loaded;
    callers should log it so the operator can confirm calibrated vs. default
    thresholds were used.
    """
    cdir = configs_dir or _CONFIGS_DIR
    calibrated = cdir / "decomposer_calibrated.yaml"
    if calibrated.exists():
        cfg = yaml.safe_load(calibrated.read_text())
        cfg["_source"] = "decomposer_calibrated.yaml"
        return cfg
    cfg = yaml.safe_load((cdir / "decomposer.yaml").read_text())
    cfg["_source"] = "decomposer.yaml"
    return cfg
