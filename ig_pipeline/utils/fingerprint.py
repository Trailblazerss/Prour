"""Stable file-hash utilities for artifact provenance.

This workspace may not have a git checkout available (no `.git/`). For automatic
and idempotent runs we therefore bind derived artifacts (calibration/trainset/
checkpoints/results) to the *content hashes* of the files that define their
semantics.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fingerprint_files(paths: Sequence[Path], *, root: Path | None = None) -> str:
    """Hash a set of files into a single stable fingerprint.

    The fingerprint is sensitive to both path identity and content. Paths are
    sorted by their string form (relative to `root` when provided) to keep it
    deterministic.
    """
    items: list[tuple[str, Path]] = []
    for p in paths:
        key = str(p.relative_to(root)) if root is not None else str(p)
        items.append((key, p))
    items.sort(key=lambda kv: kv[0])

    h = hashlib.sha256()
    for key, p in items:
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class RepoLayout:
    """Paths for one `ig_pipeline/` checkout."""

    repo_root: Path

    @property
    def package_root(self) -> Path:
        return self.repo_root / "ig_pipeline"

    @property
    def scripts_root(self) -> Path:
        return self.repo_root / "scripts"

    @property
    def configs_root(self) -> Path:
        return self.repo_root / "configs"


def collect_semantic_files(layout: RepoLayout) -> list[Path]:
    """Files that define run semantics (routing, prompts, configs, scripts)."""
    roots = [
        layout.package_root,  # all python code under the package
        layout.configs_root,
        layout.scripts_root,
    ]
    out: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.name.startswith("."):
                continue
            # Exclude caches and test data; include prompts/configs/scripts.
            if "__pycache__" in p.parts:
                continue
            if p.suffix in {".py", ".sh", ".yaml", ".yml", ".txt"}:
                out.append(p)
    return out
