"""Validate the machine-readable training metrics emitted during phase 03."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    if not path.is_file():
        return [], [f"training metrics file does not exist: {path}"]

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(record, dict):
            errors.append(f"line {lineno}: expected a JSON object, got {type(record).__name__}")
            continue
        records.append(record)
    if not records and not errors:
        errors.append(f"training metrics file is empty: {path}")
    return records, errors


def _data_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    data_records: list[dict[str, Any]] = []
    for record in records:
        data = record.get("data")
        if isinstance(data, dict):
            data_records.append(data)
    return data_records


def _metric_values(records: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for record in records:
        value = record.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _has_metric(records: list[dict[str, Any]], key: str) -> bool:
    return any(key in record for record in records)


def validate_training_metrics(path: Path, *, min_valid_ratio: float = 0.01, require_validation: bool = True) -> list[str]:
    records, errors = _load_jsonl(path)
    if errors:
        return errors

    data_records = _data_records(records)
    if not data_records:
        return [f"training metrics file has no structured data records: {path}"]

    required_training_keys = [
        "training/global_step",
        "log_prob_reward/mean",
        "log_prob_reward/valid_mean",
        "log_prob_reward/valid_ratio",
        "log_prob_reward/lp_with_mean",
        "log_prob_reward/lp_without_mean",
        "log_prob_reward/lp_diff_mean",
        "log_prob_reward/clarify/mean",
        "log_prob_reward/clarify/valid_mean",
        "log_prob_reward/clarify/valid_ratio",
        "log_prob_reward/clarify/lp_with_mean",
        "log_prob_reward/clarify/lp_without_mean",
        "log_prob_reward/clarify/lp_diff_mean",
        "log_prob_reward/verify/mean",
        "log_prob_reward/verify/valid_mean",
        "log_prob_reward/verify/valid_ratio",
        "log_prob_reward/verify/lp_with_mean",
        "log_prob_reward/verify/lp_without_mean",
        "log_prob_reward/verify/lp_diff_mean",
    ]
    for key in required_training_keys:
        if not _has_metric(data_records, key):
            return [f"training metrics file never logs required metric key: {key}"]

    training_steps = {
        int(float(value))
        for value in _metric_values(data_records, "training/global_step")
        if value == value
    }
    if len(training_steps) < 2:
        return ["training metrics file does not contain at least two distinct training steps"]

    verify_selected = max(_metric_values(data_records, "log_prob_reward/n_selected_verify"), default=0.0)
    if verify_selected <= 0:
        return ["training metrics file never reports log_prob_reward/n_selected_verify > 0"]

    clarify_selected = max(_metric_values(data_records, "log_prob_reward/n_selected_clarify"), default=0.0)
    if clarify_selected <= 0:
        return ["training metrics file never reports log_prob_reward/n_selected_clarify > 0"]

    valid_ratios = _metric_values(data_records, "log_prob_reward/valid_ratio")
    if not valid_ratios or max(valid_ratios) < min_valid_ratio:
        return [f"training metrics file never reaches log_prob_reward/valid_ratio >= {min_valid_ratio:.3f}"]

    if require_validation:
        validation_prefix_seen = any(
            any(key.startswith("val-core/") or key.startswith("val-aux/") for key in record.keys()) for record in data_records
        )
        if not validation_prefix_seen:
            return ["training metrics file does not contain periodic validation metrics with val-core/ or val-aux/ prefixes"]

    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate machine-readable phase 03 training metrics")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--min-valid-ratio", type=float, default=0.01)
    parser.add_argument("--no-validation-check", action="store_true", help="Do not require val-core/ or val-aux/ metrics")
    args = parser.parse_args()

    errors = validate_training_metrics(
        args.metrics,
        min_valid_ratio=args.min_valid_ratio,
        require_validation=not args.no_validation_check,
    )
    if errors:
        print(f"INVALID training metrics: {args.metrics}", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK: training metrics file is plot-ready: {args.metrics}")


if __name__ == "__main__":
    main()
