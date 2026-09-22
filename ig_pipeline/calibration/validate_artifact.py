"""Validate calibrated Decomposer thresholds before training or final evaluation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from ig_pipeline.protocols import ACTION_SPACE_PROTOCOL, ROUTER_PROTOCOL


def validate_calibration_config(
    config_path: Path,
    *,
    min_macro_f1: float = 0.40,
    required_source_split: str = "dev",
    required_domain: str = "retail",
    threshold_lower: float = 0.0,
    threshold_upper: float = 1.0,
    min_per_family: int = 5,
    min_scored_fraction: float = 0.90,
    required_action_space_protocol: str = ACTION_SPACE_PROTOCOL,
    required_router_protocol: str = ROUTER_PROTOCOL,
    allow_edge_thresholds: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not config_path.is_file():
        return [f"calibrated config does not exist: {config_path}"]
    try:
        config: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return [f"cannot load calibrated config: {exc}"]

    calibration = config.get("_calibration") or {}
    try:
        macro_f1 = float(calibration["macro_f1"])
    except (KeyError, TypeError, ValueError):
        errors.append("missing numeric _calibration.macro_f1")
    else:
        if macro_f1 < min_macro_f1:
            errors.append(f"macro-F1 {macro_f1:.3f} is below required {min_macro_f1:.3f}")

    if calibration.get("source_split") != required_source_split:
        errors.append(
            f"source_split={calibration.get('source_split')!r}; required {required_source_split!r}"
        )
    if calibration.get("domain") != required_domain:
        errors.append(f"domain={calibration.get('domain')!r}; required {required_domain!r}")
    if calibration.get("action_space_protocol") != required_action_space_protocol:
        errors.append(
            "action_space_protocol="
            f"{calibration.get('action_space_protocol')!r}; required {required_action_space_protocol!r}"
        )
    if calibration.get("router_protocol") != required_router_protocol:
        errors.append(
            "router_protocol="
            f"{calibration.get('router_protocol')!r}; required {required_router_protocol!r}"
        )

    try:
        scored_fraction = float(calibration["scored_fraction"])
    except (KeyError, TypeError, ValueError):
        errors.append("missing numeric _calibration.scored_fraction")
    else:
        if scored_fraction < min_scored_fraction:
            errors.append(
                f"scored fraction {scored_fraction:.3f} is below required {min_scored_fraction:.3f}"
            )
    family_counts = calibration.get("family_counts") or {}
    for family in ("epistemic", "aleatoric", "no_uncertainty"):
        try:
            count = int(family_counts[family])
        except (KeyError, TypeError, ValueError):
            errors.append(f"missing integer _calibration.family_counts.{family}")
            continue
        if count < min_per_family:
            errors.append(f"{family} count {count} is below required {min_per_family}")

    for key in ("tau_eu", "tau_au"):
        try:
            threshold = float(config[key])
        except (KeyError, TypeError, ValueError):
            errors.append(f"missing numeric {key}")
            continue
        if not threshold_lower < threshold < threshold_upper:
            errors.append(
                f"{key}={threshold:.3f} is outside strict interior "
                f"({threshold_lower:.3f}, {threshold_upper:.3f})"
            )
            continue
        bounds = calibration.get(f"{key}_grid_bounds")
        try:
            grid_lower, grid_upper = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError, IndexError):
            errors.append(f"missing numeric _calibration.{key}_grid_bounds")
            continue
        if allow_edge_thresholds:
            continue
        if not grid_lower < threshold < grid_upper:
            errors.append(
                f"{key}={threshold:.3f} is not strictly interior to search grid "
                f"({grid_lower:.3f}, {grid_upper:.3f})"
            )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a paper-quality Decomposer calibration artifact")
    parser.add_argument("--config", type=Path, default=Path("configs/decomposer_calibrated.yaml"))
    parser.add_argument("--min-macro-f1", type=float, default=float(os.environ.get("CALIBRATION_F1_GATE", "0.40")))
    parser.add_argument("--source-split", default="dev")
    parser.add_argument("--domain", default="retail")
    parser.add_argument("--min-per-family", type=int, default=int(os.environ.get("CALIBRATION_MIN_PER_FAMILY", "5")))
    parser.add_argument(
        "--min-scored-fraction",
        type=float,
        default=float(os.environ.get("CALIBRATION_MIN_SCORED_FRACTION", "0.90")),
    )
    parser.add_argument(
        "--allow-edge-thresholds",
        action="store_true",
        default=os.environ.get("CALIBRATION_ALLOW_EDGE", "0") == "1",
        help="Allow calibrated thresholds to sit on the search-grid edge (pilot mode).",
    )
    args = parser.parse_args()

    errors = validate_calibration_config(
        args.config,
        min_macro_f1=args.min_macro_f1,
        required_source_split=args.source_split,
        required_domain=args.domain,
        min_per_family=args.min_per_family,
        min_scored_fraction=args.min_scored_fraction,
        allow_edge_thresholds=args.allow_edge_thresholds,
    )
    if errors:
        print(f"INVALID calibration artifact: {args.config}", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK: calibration artifact is {args.source_split}/{args.domain} and passes metric gates")


if __name__ == "__main__":
    main()
