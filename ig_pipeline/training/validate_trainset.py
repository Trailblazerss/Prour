"""Validate that training parquet rows were labeled under the approved calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ig_pipeline.protocols import ACTION_SPACE_PROTOCOL, ROUTER_PROTOCOL


def _reward_model_dict(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _target_from_reward_model(value: object) -> str:
    reward_model = _reward_model_dict(value)
    target = reward_model.get("ground_truth_clean") or reward_model.get("ground_truth") or ""
    return str(target).strip()


def _format_row_sample(rows: list[int]) -> str:
    sample = ", ".join(str(row) for row in rows[:5])
    suffix = ", ..." if len(rows) > 5 else ""
    return f"{sample}{suffix}"


def _validate_reward_targets(path: Path, frame: pd.DataFrame) -> list[str]:
    if "reward_model" not in frame.columns:
        return [f"{path}: missing reward_model column"]

    errors: list[str] = []
    missing_target_rows: list[int] = []
    raw_marker_rows: list[int] = []
    for idx, value in enumerate(frame["reward_model"].tolist()):
        target = _target_from_reward_model(value)
        if not target:
            missing_target_rows.append(idx)
            continue
        if "raw ground truth" in target.lower():
            raw_marker_rows.append(idx)

    if missing_target_rows:
        errors.append(
            f"{path}: {len(missing_target_rows)} reward_model rows missing a nonempty "
            f"ground_truth_clean/ground_truth target; first rows: {_format_row_sample(missing_target_rows)}"
        )
    if raw_marker_rows:
        errors.append(
            f"{path}: {len(raw_marker_rows)} reward_model targets contain the raw ground truth marker; "
            f"first rows: {_format_row_sample(raw_marker_rows)}"
        )
    return errors


def validate_trainset(
    train_path: Path,
    val_path: Path,
    calibration_path: Path,
) -> list[str]:
    errors: list[str] = []
    if not calibration_path.is_file():
        return [f"calibration config does not exist: {calibration_path}"]
    config = yaml.safe_load(calibration_path.read_text(encoding="utf-8")) or {}

    frames: dict[str, pd.DataFrame] = {}
    for path in (train_path, val_path):
        if not path.is_file():
            errors.append(f"parquet does not exist: {path}")
            continue
        frame = pd.read_parquet(path)
        frames[str(path)] = frame
        missing_columns: list[str] = []
        for column in (
            "mode",
            "decomposer_source",
            "tau_eu",
            "tau_au",
            "action_space_protocol",
            "router_protocol",
            "teacher_history_text",
        ):
            if column not in frame.columns:
                missing_columns.append(column)
                errors.append(f"{path}: missing provenance column {column}")
        if missing_columns:
            continue
        errors.extend(_validate_reward_targets(path, frame))
        if set(frame["decomposer_source"].astype(str)) != {"decomposer_calibrated.yaml"}:
            errors.append(f"{path}: not labeled from calibrated decomposer config")
        for column in ("tau_eu", "tau_au"):
            try:
                expected = float(config[column])
            except (KeyError, TypeError, ValueError):
                errors.append(f"{calibration_path}: missing numeric {column}")
                continue
            if not all(abs(float(value) - expected) < 1e-9 for value in frame[column]):
                errors.append(f"{path}: {column} differs from calibrated config")
        expected_protocol = ((config.get("_calibration") or {}).get("action_space_protocol")) or ACTION_SPACE_PROTOCOL
        if set(frame["action_space_protocol"].astype(str)) != {expected_protocol}:
            errors.append(f"{path}: action_space_protocol differs from calibrated config")

        expected_router = ((config.get("_calibration") or {}).get("router_protocol")) or ROUTER_PROTOCOL
        if set(frame["router_protocol"].astype(str)) != {expected_router}:
            errors.append(f"{path}: router_protocol differs from calibrated config")

        teacher_history = frame["teacher_history_text"].astype(str)
        teacher_history_nonempty = teacher_history.str.strip()
        if not teacher_history_nonempty.any():
            errors.append(f"{path}: teacher_history_text is empty; teacher turns were not persisted")
        else:
            if "prompt" in frame.columns:
                rows_with_history = frame[teacher_history_nonempty.astype(bool)]
                prompts = rows_with_history["prompt"].astype(str)
                if not prompts.str.contains(r"\[Teacher-generated historical turns\]", regex=True).all():
                    errors.append(f"{path}: some prompts with teacher_history_text are missing the teacher-history suffix")
                # Existing parquet artifacts may contain historical turns from
                # the original 32B teacher. The current scorer/proposer model
                # is configured separately; both teacher-history tags are
                # valid provenance for a preserved artifact.
                if not prompts.str.contains(r"\[Qwen3-(?:8B|32B) teacher turn \|", regex=True).all():
                    errors.append(f"{path}: some prompts with teacher_history_text are missing the teacher turn marker")

    train = frames.get(str(train_path))
    if train is not None and "mode" in train.columns:
        missing_modes = {"clarify", "verify"} - set(train["mode"].astype(str))
        if missing_modes:
            errors.append(f"{train_path}: missing modes {missing_modes}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate mode-labeled training parquet provenance")
    parser.add_argument("--train", type=Path, default=Path("data/train.parquet"))
    parser.add_argument("--val", type=Path, default=Path("data/val.parquet"))
    parser.add_argument("--calibration", type=Path, default=Path("configs/decomposer_calibrated.yaml"))
    args = parser.parse_args()
    errors = validate_trainset(args.train, args.val, args.calibration)
    if errors:
        print("INVALID trainset:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        raise SystemExit(1)
    print("OK: train/val parquet provenance matches current calibrated thresholds")


if __name__ == "__main__":
    main()
