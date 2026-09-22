"""Rewrite a raw phase-03 checkpoint into a single-GPU resume checkpoint.

The original phase-03 checkpoint is saved with the trainer's FSDP world size
and is therefore not directly resumable when the next training job uses a
different world size. This helper rebuilds a separate checkpoint root that
contains:

- `model_world_size_1_rank_0.pt`
- `optim_world_size_1_rank_0.pt`
- `extra_state_world_size_1_rank_0.pt`
- `fsdp_config.json` with `world_size=1`
- the original `data.pt`

The source checkpoint is left untouched.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from pathlib import Path
from typing import Iterable

import torch

from .export_serving_checkpoint import _merge_state_dicts as _merge_model_state_dicts

_MODEL_SHARD_RE = re.compile(r"^model_world_size_(\d+)_rank_(\d+)\.pt$")
_OPTIM_SHARD_RE = re.compile(r"^optim_world_size_(\d+)_rank_(\d+)\.pt$")
_EXTRA_SHARD_RE = re.compile(r"^extra_state_world_size_(\d+)_rank_(\d+)\.pt$")
_GLOBAL_STEP_RE = re.compile(r"^global_step_(\d+)$")


def _discover_ranked_shards(folder: Path, kind: str) -> tuple[int, list[Path]]:
    if kind == "model":
        pattern = _MODEL_SHARD_RE
    elif kind == "optim":
        pattern = _OPTIM_SHARD_RE
    elif kind == "extra_state":
        pattern = _EXTRA_SHARD_RE
    else:
        raise SystemExit(f"unknown checkpoint shard kind: {kind}")

    shards: list[tuple[int, int, Path]] = []
    for path in folder.glob(f"{kind}_world_size_*_rank_*.pt"):
        match = pattern.match(path.name)
        if not match:
            continue
        shards.append((int(match.group(1)), int(match.group(2)), path))
    if not shards:
        raise SystemExit(f"missing checkpoint shards under: {folder}")

    world_sizes = {ws for ws, _, _ in shards}
    if len(world_sizes) != 1:
        raise SystemExit(f"inconsistent world sizes in checkpoint shards under {folder}: {sorted(world_sizes)}")
    world_size = next(iter(world_sizes))

    shards.sort(key=lambda item: item[1])
    ranks = [rank for _, rank, _ in shards]
    expected_ranks = list(range(world_size))
    if ranks != expected_ranks:
        raise SystemExit(f"checkpoint shard ranks are {ranks}; expected contiguous ranks {expected_ranks}")
    return world_size, [path for _, _, path in shards]


def _merge_optimizer_value(values: Iterable[object]) -> object:
    values = list(values)
    first = values[0]

    if hasattr(first, "to_local") and hasattr(first, "placements"):
        placements = tuple(first.placements or ())
        shard_dims = [p.dim for p in placements if p.__class__.__name__ == "Shard"]
        if len(shard_dims) == 1 and len(placements) == 1:
            pieces = [value.to_local() if hasattr(value, "to_local") else value for value in values]
            return torch.cat(pieces, dim=shard_dims[0]).contiguous()
        if not placements:
            return first.to_local()

    if torch.is_tensor(first):
        if first.ndim == 0:
            return first.clone()
        pieces = [value.to_local() if hasattr(value, "to_local") else value for value in values]
        return torch.cat(pieces, dim=0).contiguous()

    if isinstance(first, dict):
        first_keys = list(first.keys())
        for other in values[1:]:
            if list(other.keys()) != first_keys:
                raise SystemExit("optimizer state dict key mismatch while merging shards")
        return {key: _merge_optimizer_value([value[key] for value in values]) for key in first_keys}

    if isinstance(first, list):
        if any(len(value) != len(first) for value in values[1:]):
            raise SystemExit("optimizer state list length mismatch while merging shards")
        return [_merge_optimizer_value([value[idx] for value in values]) for idx in range(len(first))]

    if isinstance(first, tuple):
        if any(len(value) != len(first) for value in values[1:]):
            raise SystemExit("optimizer state tuple length mismatch while merging shards")
        return tuple(_merge_optimizer_value([value[idx] for value in values]) for idx in range(len(first)))

    for other in values[1:]:
        if other != first:
            raise SystemExit(f"optimizer state mismatch while merging non-tensor value: {first!r} != {other!r}")
    return copy.deepcopy(first)


def _merge_optimizer_state_dicts(shard_dicts: list[dict[str, object]]) -> dict[str, object]:
    if not shard_dicts:
        raise SystemExit("no optimizer shard dicts provided")

    first = shard_dicts[0]
    if "state" not in first or "param_groups" not in first:
        raise SystemExit("unexpected optimizer checkpoint format")

    first_groups = copy.deepcopy(first["param_groups"])
    for idx, shard in enumerate(shard_dicts[1:], start=1):
        if shard.get("param_groups") != first["param_groups"]:
            raise SystemExit(f"optimizer param_groups mismatch in shard {idx}")

    state_keys = list(first["state"].keys())
    for idx, shard in enumerate(shard_dicts[1:], start=1):
        keys = list(shard["state"].keys())
        if keys != state_keys:
            raise SystemExit(f"optimizer state key mismatch in shard {idx}")

    merged_state: dict[object, object] = {}
    for param_id in state_keys:
        per_rank_states = [shard["state"][param_id] for shard in shard_dicts]
        merged_state[param_id] = _merge_optimizer_value(per_rank_states)

    return {"state": merged_state, "param_groups": first_groups}


def _parse_global_step(step_dir: Path) -> int:
    match = _GLOBAL_STEP_RE.match(step_dir.name)
    if not match:
        raise SystemExit(f"expected a global_step_* directory, got: {step_dir}")
    return int(match.group(1))


def _default_output_root(source_step_dir: Path) -> Path:
    source_root = source_step_dir.parent
    return source_root.with_name(f"{source_root.name}_w1")


def export_single_gpu_resume_checkpoint(
    *, checkpoint_dir: Path, output_root: Path | None = None, copy_hf_metadata: bool = True
) -> Path:
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    if checkpoint_dir.name == "actor":
        source_step_dir = checkpoint_dir.parent
    else:
        source_step_dir = checkpoint_dir

    step = _parse_global_step(source_step_dir)
    source_actor_dir = source_step_dir / "actor"
    if not source_actor_dir.is_dir():
        raise SystemExit(f"missing actor checkpoint directory: {source_actor_dir}")

    output_root = (output_root or _default_output_root(source_step_dir)).expanduser().resolve()
    target_step_dir = output_root / source_step_dir.name
    target_actor_dir = target_step_dir / "actor"

    if target_step_dir.exists():
        raise SystemExit(f"refusing to overwrite existing checkpoint directory: {target_step_dir}")

    source_world_size, model_shards = _discover_ranked_shards(source_actor_dir, "model")
    optim_world_size, optim_shards = _discover_ranked_shards(source_actor_dir, "optim")
    extra_world_size, extra_shards = _discover_ranked_shards(source_actor_dir, "extra_state")
    if not (source_world_size == optim_world_size == extra_world_size):
        raise SystemExit(
            "inconsistent world sizes across model/optimizer/extra checkpoint shards: "
            f"model={source_world_size}, optim={optim_world_size}, extra={extra_world_size}"
        )

    target_actor_dir.mkdir(parents=True, exist_ok=False)
    target_step_dir.mkdir(parents=True, exist_ok=True)

    merged_model = _merge_model_state_dicts(
        [torch.load(path, map_location="cpu", weights_only=False) for path in model_shards]
    )
    torch.save(merged_model, target_actor_dir / "model_world_size_1_rank_0.pt")

    merged_optim = _merge_optimizer_state_dicts(
        [torch.load(path, map_location="cpu", weights_only=False) for path in optim_shards]
    )
    torch.save(merged_optim, target_actor_dir / "optim_world_size_1_rank_0.pt")

    shutil.copy2(extra_shards[0], target_actor_dir / "extra_state_world_size_1_rank_0.pt")

    source_fsdp_config = source_actor_dir / "fsdp_config.json"
    fsdp_config = {"FSDP_version": 1, "world_size": 1}
    if source_fsdp_config.is_file():
        try:
            loaded = json.loads(source_fsdp_config.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "FSDP_version" in loaded:
                fsdp_config["FSDP_version"] = loaded["FSDP_version"]
        except Exception:
            pass
    (target_actor_dir / "fsdp_config.json").write_text(json.dumps(fsdp_config, indent=4), encoding="utf-8")

    source_data_path = source_step_dir / "data.pt"
    if source_data_path.is_file():
        shutil.copy2(source_data_path, target_step_dir / "data.pt")

    if copy_hf_metadata:
        source_hf_dir = source_actor_dir / "huggingface"
        if source_hf_dir.is_dir():
            shutil.copytree(
                source_hf_dir,
                target_actor_dir / "huggingface",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__"),
            )

    (output_root / "latest_checkpointed_iteration.txt").write_text(str(step), encoding="utf-8")
    return target_step_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Convert a phase-03 checkpoint to a single-GPU resume artifact")
    p.add_argument("--checkpoint-dir", type=Path, required=True, help="Source checkpoint global_step_* directory")
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Destination checkpoint root; defaults to a sibling <source>_w1 directory",
    )
    p.add_argument(
        "--no-copy-hf-metadata",
        action="store_true",
        help="Skip copying actor/huggingface metadata into the converted checkpoint",
    )
    args = p.parse_args()

    target_step_dir = export_single_gpu_resume_checkpoint(
        checkpoint_dir=args.checkpoint_dir,
        output_root=args.output_root,
        copy_hf_metadata=not args.no_copy_hf_metadata,
    )
    print(f"OK: exported single-GPU resume checkpoint to {target_step_dir}")


if __name__ == "__main__":
    main()
