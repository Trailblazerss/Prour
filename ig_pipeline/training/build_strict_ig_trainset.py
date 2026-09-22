"""Build a clarify-only train/val parquet for the strict IG baseline.

The current unified trainset contains both clarify and verify rows plus
decomposer provenance. This utility filters to clarify rows only and keeps a
minimal set of provenance fields needed by the original IG trainer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


KEEP_COLUMNS = [
    "prompt",
    "reward_model",
    "mode",
    "teacher_history_text",
    "data_source",
    "task_id",
    "step_idx",
]


def _normalize_reward_model(value: object) -> dict:
    item = dict(value or {})
    if "ground_truth_clean" not in item:
        raise ValueError("reward_model is missing ground_truth_clean")
    item.setdefault("ground_truth", item["ground_truth_clean"])
    item["mode"] = "clarify"
    return item


def _build_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if "mode" not in frame.columns:
        raise ValueError(f"{path} missing mode column")

    mask = frame["mode"].astype(str).str.lower() == "clarify"
    strict = frame.loc[mask].copy().reset_index(drop=True)
    if strict.empty:
        raise ValueError(f"{path} has no clarify rows to keep")

    strict["reward_model"] = [
        _normalize_reward_model(item) for item in strict["reward_model"].tolist()
    ]

    columns = [column for column in KEEP_COLUMNS if column in strict.columns]
    strict = strict[columns].copy()
    strict = strict.sort_values(
        by=[column for column in ("task_id", "step_idx") if column in strict.columns]
    ).reset_index(drop=True)
    return strict


def build_strict_ig_trainset(
    train_path: Path,
    val_path: Path,
    output_train: Path,
    output_val: Path,
) -> None:
    output_train.parent.mkdir(parents=True, exist_ok=True)
    output_val.parent.mkdir(parents=True, exist_ok=True)

    train = _build_frame(train_path)
    val = _build_frame(val_path)

    train.to_parquet(output_train, index=False)
    val.to_parquet(output_val, index=False)

    print(
        "OK: wrote strict IG trainset",
        f"train_rows={len(train)}",
        f"val_rows={len(val)}",
        f"train_path={output_train}",
        f"val_path={output_val}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clarify-only IG train/val parquet")
    parser.add_argument("--train", type=Path, default=Path("data/train.parquet"))
    parser.add_argument("--val", type=Path, default=Path("data/val.parquet"))
    parser.add_argument("--output-train", type=Path, default=Path("data/strict_ig/train.parquet"))
    parser.add_argument("--output-val", type=Path, default=Path("data/strict_ig/val.parquet"))
    args = parser.parse_args()

    build_strict_ig_trainset(args.train, args.val, args.output_train, args.output_val)


if __name__ == "__main__":
    main()
