"""Simple disk-backed JSON cache keyed by content hash."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional


def stable_hash(key: Any) -> str:
    """Deterministic SHA-256 of a JSON-serializable key."""
    blob = json.dumps(key, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    """Tiny file-per-entry JSON cache with atomic concurrent writes."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key_hash: str) -> Path:
        # Shard by first 2 hex chars to avoid one giant directory.
        sub = self.root / key_hash[:2]
        sub.mkdir(parents=True, exist_ok=True)
        return sub / f"{key_hash}.json"

    def get(self, key: Any) -> Optional[Any]:
        p = self._path(stable_hash(key))
        if not p.exists():
            return None
        try:
            with p.open("r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: Any, value: Any) -> None:
        p = self._path(stable_hash(key))
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=p.parent,
                prefix=f"{p.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                json.dump(value, f, ensure_ascii=False)
                tmp_path = Path(f.name)
            tmp_path.replace(p)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
