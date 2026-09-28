"""Check that a completed training log exercised the mode-aware reward signal."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def metric_values(text: str, metric: str) -> list[float]:
    pattern = re.compile(
        re.escape(metric) + r"[^0-9+\-.]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    )
    return [float(match.group(1)) for match in pattern.finditer(text)]


def validate_training_log(path: Path, *, min_valid_ratio: float = 0.01) -> list[str]:
    if not path.is_file():
        return [f"training log does not exist: {path}"]
    text = path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []

    verify_values = metric_values(text, "log_prob_reward/n_selected_verify")
    if not verify_values or max(verify_values) <= 0:
        errors.append("no training step reports log_prob_reward/n_selected_verify > 0")

    valid_ratios = metric_values(text, "log_prob_reward/valid_ratio")
    if not valid_ratios or max(valid_ratios) < min_valid_ratio:
        errors.append(f"no training step reaches log_prob_reward/valid_ratio >= {min_valid_ratio:.3f}")

    reward_values = metric_values(text, "log_prob_reward/valid_mean")
    if not reward_values or not any(abs(value) > 1e-12 for value in reward_values):
        errors.append("no non-zero log_prob_reward/valid_mean recorded")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate mode-aware reward evidence in a DAPO training log")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--min-valid-ratio", type=float, default=0.01)
    args = parser.parse_args()

    errors = validate_training_log(args.log, min_valid_ratio=args.min_valid_ratio)
    if errors:
        print(f"INVALID training log: {args.log}", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK: training log contains verify-mode reward signal and valid ratio >= {args.min_valid_ratio:.3f}")


if __name__ == "__main__":
    main()
