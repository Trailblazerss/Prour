"""Single source of truth for the fixed Decomposer configuration.

Both evaluation and training-time mode labeling load `configs/decomposer.yaml`
so they use the same routing thresholds.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

_CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"


def load_decomposer_config(configs_dir: Path | None = None) -> Dict[str, Any]:
    """Return the fixed Decomposer config with its source filename."""
    cdir = configs_dir or _CONFIGS_DIR
    config_path = Path(os.environ.get("DECOMPOSER_CONFIG", cdir / "decomposer.yaml"))
    cfg = yaml.safe_load(config_path.read_text())
    cfg["_source"] = config_path.name
    return cfg
