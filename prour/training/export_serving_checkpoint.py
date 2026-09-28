"""Export a phase-03 actor checkpoint into a vLLM-servable Hugging Face directory.

Phase-03 training writes raw PyTorch DTensor state dicts under:

    outputs/query_generator_config_b/global_step_2010/actor/model_world_size_<N>_rank_<r>.pt

Those files are sufficient for resuming training, but vLLM expects a standard
`from_pretrained` directory containing `config.json`, tokenizer files, and
merged model weights. This helper reconstructs that directory deterministically
from the base QueryGenerator model plus the saved actor shards.
"""

from __future__ import annotations

import argparse
import re
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


_MODEL_SHARD_RE = re.compile(r"^model_world_size_(\d+)_rank_(\d+)\.pt$")


def _discover_model_shards(checkpoint_dir: Path) -> list[Path]:
    actor_dir = checkpoint_dir / "actor"
    shards: list[tuple[int, int, Path]] = []
    for path in actor_dir.glob("model_world_size_*_rank_*.pt"):
        match = _MODEL_SHARD_RE.match(path.name)
        if not match:
            continue
        shards.append((int(match.group(1)), int(match.group(2)), path))
    if not shards:
        raise SystemExit(f"missing actor state dict shards under: {actor_dir}")

    world_sizes = {ws for ws, _, _ in shards}
    if len(world_sizes) != 1:
        raise SystemExit(f"inconsistent world sizes in checkpoint shards: {sorted(world_sizes)}")
    world_size = next(iter(world_sizes))

    shards.sort(key=lambda item: item[1])
    ranks = [rank for _, rank, _ in shards]
    expected_ranks = list(range(world_size))
    if ranks != expected_ranks:
        raise SystemExit(f"checkpoint shard ranks are {ranks}; expected contiguous ranks {expected_ranks}")
    return [path for _, _, path in shards]


def _merge_tensor_shards(values: Iterable[torch.Tensor], *, dim: int) -> torch.Tensor:
    pieces = [value.to_local() if hasattr(value, "to_local") else value for value in values]
    return torch.cat(pieces, dim=dim).contiguous()


def _merge_state_dicts(shard_dicts: list[OrderedDict[str, object]]) -> OrderedDict[str, torch.Tensor]:
    if not shard_dicts:
        raise SystemExit("no shard state dicts provided")

    first_keys = list(shard_dicts[0].keys())
    for idx, shard in enumerate(shard_dicts[1:], start=1):
        keys = list(shard.keys())
        if keys != first_keys:
            raise SystemExit(f"checkpoint shard {idx} key mismatch")

    merged: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in first_keys:
        values = [shard[key] for shard in shard_dicts]
        first = values[0]

        if hasattr(first, "placements") and hasattr(first, "to_local"):
            placements = tuple(getattr(first, "placements") or ())
            shard_dims = [getattr(p, "dim", None) for p in placements if p.__class__.__name__ == "Shard"]
            if len(shard_dims) == 1 and len(placements) == 1:
                merged[key] = _merge_tensor_shards(values, dim=shard_dims[0])
                continue
            if not placements:
                merged[key] = first.to_local()
                continue

        if torch.is_tensor(first):
            merged[key] = first
            continue

        raise SystemExit(f"unsupported checkpoint value type for {key!r}: {type(first)!r}")

    return merged


def export_checkpoint(*, checkpoint_dir: Path, base_model: str, output_dir: Path) -> Path:
    shard_paths = _discover_model_shards(checkpoint_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=False,
        torch_dtype="auto",
        device_map="cpu",
    )
    state_dict = _merge_state_dicts(
        [torch.load(path, map_location="cpu", weights_only=False) for path in shard_paths]
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise SystemExit(
            "checkpoint state dict mismatch while exporting serving directory:\n"
            f"  missing keys: {missing[:10]}\n"
            f"  unexpected keys: {unexpected[:10]}"
        )

    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Export a raw phase-03 actor checkpoint for vLLM serving")
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    out = export_checkpoint(
        checkpoint_dir=args.checkpoint_dir.resolve(),
        base_model=args.base_model,
        output_dir=args.output_dir.resolve(),
    )
    print(f"OK: exported serving checkpoint to {out}")


if __name__ == "__main__":
    main()
