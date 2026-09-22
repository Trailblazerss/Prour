"""Eval provenance manifests for idempotent runs."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from ig_pipeline.protocols import ACTION_SPACE_PROTOCOL, ROUTER_PROTOCOL
from ig_pipeline.utils.fingerprint import RepoLayout, collect_semantic_files, fingerprint_files, sha256_file


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _repo_root_from_cwd() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class EvalProvenance:
    created_at_utc: str
    python: str
    executable: str
    method: str
    env: str
    seed: int
    num_tasks: int
    num_trials: int
    task_split: str
    action_space_protocol: str
    router_protocol: str
    code_fingerprint: str
    config_hashes: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_eval_provenance(
    *,
    method: str,
    env: str,
    seed: int,
    num_tasks: int,
    num_trials: int,
    task_split: str,
) -> EvalProvenance:
    repo_root = _repo_root_from_cwd()
    layout = RepoLayout(repo_root=repo_root)
    code_fp = fingerprint_files(collect_semantic_files(layout), root=repo_root)

    configs = repo_root / "configs"
    config_hashes = {}
    for name in ("models.yaml", "verifier.yaml", "decomposer_calibrated.yaml", "decomposer.yaml"):
        p = configs / name
        if p.is_file():
            config_hashes[name] = sha256_file(p)

    return EvalProvenance(
        created_at_utc=_utc_now(),
        python=sys.version.split()[0],
        executable=sys.executable,
        method=method,
        env=env,
        seed=int(seed),
        num_tasks=int(num_tasks),
        num_trials=int(num_trials),
        task_split=task_split,
        action_space_protocol=ACTION_SPACE_PROTOCOL,
        router_protocol=ROUTER_PROTOCOL,
        code_fingerprint=code_fp,
        config_hashes=config_hashes,
    )


def write_provenance(results_dir: Path, prov: EvalProvenance) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "provenance.json"
    out.write_text(json.dumps(prov.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return out


def validate_provenance(results_dir: Path) -> list[str]:
    path = results_dir / "provenance.json"
    if not path.is_file():
        return [f"missing provenance file: {path}"]
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"cannot parse provenance file: {path}: {exc}"]

    errors: list[str] = []
    if got.get("action_space_protocol") != ACTION_SPACE_PROTOCOL:
        errors.append("action_space_protocol mismatch")
    if got.get("router_protocol") != ROUTER_PROTOCOL:
        errors.append("router_protocol mismatch")

    # Strong guard: code fingerprint must match.
    repo_root = _repo_root_from_cwd()
    layout = RepoLayout(repo_root=repo_root)
    expected_fp = fingerprint_files(collect_semantic_files(layout), root=repo_root)
    if got.get("code_fingerprint") != expected_fp:
        errors.append("code_fingerprint mismatch (results likely from a different code state)")

    # Config hashes should match when present.
    expected_hashes: Dict[str, str] = {}
    configs = repo_root / "configs"
    for name in ("models.yaml", "verifier.yaml", "decomposer_calibrated.yaml", "decomposer.yaml"):
        p = configs / name
        if p.is_file():
            expected_hashes[name] = sha256_file(p)
    got_hashes = got.get("config_hashes") or {}
    if isinstance(got_hashes, dict):
        for name, exp in expected_hashes.items():
            if got_hashes.get(name) != exp:
                errors.append(f"config hash mismatch: {name}")
    else:
        errors.append("provenance.config_hashes is not a dict")
    return errors
