"""Checkpoint provenance manifest for idempotent / resumed runs.

The automatic driver may skip training when a checkpoint directory exists. This
module writes and validates a manifest that binds the checkpoint to the exact
inputs and code semantics that produced it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from ig_pipeline.protocols import ACTION_SPACE_PROTOCOL, ROUTER_PROTOCOL
from ig_pipeline.utils.fingerprint import RepoLayout, collect_semantic_files, fingerprint_files, sha256_file


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TrainingManifest:
    created_at_utc: str
    python: str
    executable: str
    action_space_protocol: str
    router_protocol: str
    code_fingerprint: str
    files: Dict[str, str]  # relpath -> sha256

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _repo_root_from_cwd() -> Path:
    # This module lives at <repo>/ig_pipeline/training/checkpoint_manifest.py
    return Path(__file__).resolve().parents[2]

def _canonical_key(path: Path, *, repo_root: Path) -> str:
    """Canonicalize manifest file keys so abs/rel callers compare equal.

    Prefer repo-relative keys when possible; otherwise fall back to the absolute
    resolved path. This avoids false mismatches between scripts that pass
    absolute paths vs relative paths.
    """
    try:
        resolved = path.expanduser().resolve()
    except Exception:
        resolved = path
    try:
        return str(resolved.relative_to(repo_root))
    except Exception:
        return str(resolved)


def _resolve_ig_dir(explicit: Path | None) -> Path:
    """Resolve the reward implementation root consistently with shell scripts.

    Resolution order:
      1) --ig-dir
      2) $IG_DIR
      3) $IG_QUERY_GENERATOR_DIR
      4) sibling repo at <workspace>/query-generator-training (based on repo_root)
    """
    if explicit is not None:
        return explicit
    env = os.environ.get("IG_DIR") or os.environ.get("IG_QUERY_GENERATOR_DIR")
    if env:
        return Path(env)
    repo_root = _repo_root_from_cwd()
    # repo_root = <workspace>/ig_pipeline
    return (repo_root.parent / "query-generator-training").resolve()


def build_manifest(
    *,
    train_parquet: Path,
    val_parquet: Path,
    calibration_config: Path,
    reward_file: Path,
    extra_files: list[Path] | None = None,
) -> TrainingManifest:
    repo_root = _repo_root_from_cwd()
    layout = RepoLayout(repo_root=repo_root)
    semantic_files = collect_semantic_files(layout)
    code_fp = fingerprint_files(semantic_files, root=repo_root)

    tracked: list[Path] = [
        train_parquet,
        val_parquet,
        calibration_config,
        reward_file,
    ] + list(extra_files or [])

    file_hashes: Dict[str, str] = {}
    for p in tracked:
        file_hashes[_canonical_key(p, repo_root=repo_root)] = sha256_file(p)

    return TrainingManifest(
        created_at_utc=_utc_now(),
        python=sys.version.split()[0],
        executable=sys.executable,
        action_space_protocol=ACTION_SPACE_PROTOCOL,
        router_protocol=ROUTER_PROTOCOL,
        code_fingerprint=code_fp,
        files=file_hashes,
    )


def write_manifest(path: Path, manifest: TrainingManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def validate_manifest(path: Path, expected: TrainingManifest) -> list[str]:
    if not path.is_file():
        return [f"missing checkpoint manifest: {path}"]
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"cannot parse checkpoint manifest {path}: {exc}"]

    errors: list[str] = []
    for key in ("action_space_protocol", "router_protocol", "code_fingerprint"):
        if got.get(key) != getattr(expected, key):
            errors.append(f"{key} mismatch: manifest={got.get(key)!r} expected={getattr(expected, key)!r}")

    got_files = got.get("files") or {}
    if not isinstance(got_files, dict):
        return errors + ["manifest.files is not a dict"]

    for fpath, exp_hash in expected.files.items():
        got_hash = got_files.get(fpath)
        if got_hash != exp_hash:
            errors.append(f"file hash mismatch for {fpath}: manifest={got_hash!r} expected={exp_hash!r}")
    return errors


def main() -> None:
    p = argparse.ArgumentParser(description="Write/validate a QueryGenerator checkpoint provenance manifest")
    p.add_argument("--mode", choices=["write", "validate"], required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--train", type=Path, default=Path("data/train.parquet"))
    p.add_argument("--val", type=Path, default=Path("data/val.parquet"))
    p.add_argument("--calibration", type=Path, default=Path("configs/decomposer_calibrated.yaml"))
    p.add_argument("--ig-dir", type=Path, default=None, help="Path to the reward implementation (default from env)")
    args = p.parse_args()

    ig_dir = _resolve_ig_dir(args.ig_dir)
    reward_file = ig_dir / "reward" / "simple_reward.py"
    if not reward_file.is_file():
        raise SystemExit(
            "Missing reward file: "
            f"{reward_file}\n"
            "Set IG_QUERY_GENERATOR_DIR (or IG_DIR) to the reward implementation root, "
            "or ensure the sibling repo exists at ../query-generator-training."
        )

    expected = build_manifest(
        train_parquet=args.train,
        val_parquet=args.val,
        calibration_config=args.calibration,
        reward_file=reward_file,
    )

    if args.mode == "write":
        write_manifest(args.manifest, expected)
        print(f"OK: wrote checkpoint manifest to {args.manifest}")
        return

    errors = validate_manifest(args.manifest, expected)
    if errors:
        print(f"INVALID checkpoint manifest: {args.manifest}", file=sys.stderr)
        for e in errors[:20]:
            print(f"  - {e}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK: checkpoint manifest matches current code+inputs ({args.manifest})")


if __name__ == "__main__":
    main()
