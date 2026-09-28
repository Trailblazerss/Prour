"""Validate clarify-only training parquet for the strict IG baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _validate_frame(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.is_file():
        return [f"parquet does not exist: {path}"]

    frame = pd.read_parquet(path)
    required = {"prompt", "reward_model", "mode"}
    missing = sorted(required - set(frame.columns))
    for column in missing:
        errors.append(f"{path}: missing required column {column}")
    if missing:
        return errors

    modes = set(frame["mode"].astype(str).str.lower())
    if modes != {"clarify"}:
        errors.append(f"{path}: expected clarify-only rows, saw modes {sorted(modes)}")

    if len(frame) == 0:
        errors.append(f"{path}: empty dataset")

    for idx, item in enumerate(frame["reward_model"].tolist()):
        if not isinstance(item, dict):
            errors.append(f"{path}: reward_model row {idx} is not a dict")
            continue
        if "ground_truth_clean" not in item:
            errors.append(f"{path}: reward_model row {idx} missing ground_truth_clean")
        if str(item.get("mode", "clarify")).lower() != "clarify":
            errors.append(f"{path}: reward_model row {idx} has non-clarify mode")
        if "ground_truth" not in item:
            errors.append(f"{path}: reward_model row {idx} missing ground_truth alias")

    return errors


def validate_strict_ig_trainset(train_path: Path, val_path: Path) -> list[str]:
    errors = []
    errors.extend(_validate_frame(train_path))
    errors.extend(_validate_frame(val_path))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate clarify-only IG train/val parquet")
    parser.add_argument("--train", type=Path, default=Path("data/strict_ig/train.parquet"))
    parser.add_argument("--val", type=Path, default=Path("data/strict_ig/val.parquet"))
    args = parser.parse_args()

    errors = validate_strict_ig_trainset(args.train, args.val)
    if errors:
        print("INVALID strict IG trainset:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK: strict IG train/val parquet validated ({args.train}, {args.val})")


if __name__ == "__main__":
    main()
