"""Strict validation for tau-bench evaluation artifacts.

tau-bench serializes episode exceptions as ordinary zero-reward rows. Those
rows must never be interpreted as valid experimental outcomes.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ig_pipeline.eval.provenance import validate_provenance


def _as_row(result: Any) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return result
    if hasattr(result, "model_dump"):
        return result.model_dump()
    raise TypeError(f"Unsupported result row type: {type(result)!r}")


def _episode_key(row: Mapping[str, Any]) -> tuple[int, int] | None:
    if row.get("task_id") is None:
        return None
    try:
        return int(row["task_id"]), int(row.get("trial", 0))
    except (TypeError, ValueError):
        return None


def _failure_reason(row: Mapping[str, Any]) -> str | None:
    info = row.get("info") or {}
    if isinstance(info, Mapping):
        if info.get("error"):
            return f"info.error={info['error']}"
        if info.get("traceback"):
            return "info.traceback is present"
        if info.get("reward_info") is None:
            return "missing terminal reward_info"
    if not row.get("traj"):
        return "empty trajectory"
    return None


def _is_timeout_row(row: Mapping[str, Any]) -> bool:
    info = row.get("info") or {}
    if not isinstance(info, Mapping):
        return False
    if info.get("timed_out") is True:
        return True
    reward_info = info.get("reward_info") or {}
    if not isinstance(reward_info, Mapping):
        return False
    meta = reward_info.get("info") or {}
    return isinstance(meta, Mapping) and meta.get("termination_reason") == "task_timeout"


def _is_nonterminal_row(row: Mapping[str, Any]) -> bool:
    info = row.get("info") or {}
    if not isinstance(info, Mapping):
        return False
    reward_info = info.get("reward_info") or {}
    if not isinstance(reward_info, Mapping):
        return False
    meta = reward_info.get("info") or {}
    return (
        isinstance(meta, Mapping)
        and meta.get("termination_reason") == "max_num_steps_exhausted_or_nonterminal_return"
    )


def load_deduped_results(results_dir: Path) -> list[Mapping[str, Any]]:
    """Load newest row for each ``(task_id, trial)`` in one result directory."""
    seen: set[tuple[int, int]] = set()
    rows: list[Mapping[str, Any]] = []
    json_paths = [
        path
        for path in results_dir.rglob("*.json")
        if path.name != "provenance.json"
    ]
    for path in sorted(json_paths, key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for raw in payload:
            if not isinstance(raw, Mapping):
                continue
            key = _episode_key(raw)
            if key is None or key in seen:
                continue
            seen.add(key)
            rows.append(raw)
    return rows


def validate_rows(
    rows: Iterable[Any],
    *,
    expected: int | None = None,
    expected_task_ids: Iterable[int] | None = None,
    expected_trials: Iterable[int] | None = None,
    reject_timeouts: bool = False,
    reject_nonterminal: bool = False,
) -> list[str]:
    """Return validation errors for evaluation rows; an empty list means valid."""
    normalized = [_as_row(row) for row in rows]
    errors: list[str] = []
    seen: set[tuple[int, int]] = set()
    for row in normalized:
        key = _episode_key(row)
        if key is None:
            errors.append("result row missing a valid (task_id, trial) key")
            continue
        reason = _failure_reason(row)
        if reason is not None:
            errors.append(f"episode task_id={key[0]} trial={key[1]} failed: {reason}")
        elif reject_timeouts and _is_timeout_row(row):
            errors.append(f"episode task_id={key[0]} trial={key[1]} ended in task_timeout")
        elif reject_nonterminal and _is_nonterminal_row(row):
            errors.append(
                f"episode task_id={key[0]} trial={key[1]} ended in max_num_steps_exhausted_or_nonterminal_return"
            )
        seen.add(key)
    if expected is not None and len(seen) != expected:
        errors.append(f"coverage has {len(seen)} unique (task_id, trial) pairs; expected {expected}")
    if expected_task_ids is not None and expected_trials is not None:
        expected_pairs = set(product(expected_task_ids, expected_trials))
        missing = sorted(expected_pairs - seen)
        unexpected = sorted(seen - expected_pairs)
        if missing:
            errors.append(f"coverage is missing expected pairs: {missing[:10]}")
        if unexpected:
            errors.append(f"coverage contains unexpected pairs: {unexpected[:10]}")
    return errors


def validate_result_dir(
    results_dir: Path,
    *,
    expected: int,
    expected_task_ids: Iterable[int] | None = None,
    expected_trials: Iterable[int] | None = None,
    reject_timeouts: bool = False,
    reject_nonterminal: bool = False,
    allow_provenance_mismatch: bool = False,
) -> list[str]:
    if not results_dir.is_dir():
        return [f"result directory does not exist: {results_dir}"]
    if not allow_provenance_mismatch:
        prov_errors = validate_provenance(results_dir)
        if prov_errors:
            return prov_errors
    return validate_rows(
        load_deduped_results(results_dir),
        expected=expected,
        expected_task_ids=expected_task_ids,
        expected_trials=expected_trials,
        reject_timeouts=reject_timeouts,
        reject_nonterminal=reject_nonterminal,
    )


def require_rows_valid(
    rows: Sequence[Any],
    *,
    expected: int,
    label: str,
    expected_task_ids: Iterable[int] | None = None,
    expected_trials: Iterable[int] | None = None,
    reject_timeouts: bool = False,
    reject_nonterminal: bool = False,
) -> None:
    errors = validate_rows(
        rows,
        expected=expected,
        expected_task_ids=expected_task_ids,
        expected_trials=expected_trials,
        reject_timeouts=reject_timeouts,
        reject_nonterminal=reject_nonterminal,
    )
    if not errors:
        return
    details = "\n".join(f"  - {error}" for error in errors[:10])
    raise RuntimeError(f"{label} produced invalid evaluation output:\n{details}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate one tau-bench evaluation result directory")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=int)
    parser.add_argument("--start-index", type=int)
    parser.add_argument("--num-tasks", type=int)
    parser.add_argument("--num-trials", type=int)
    parser.add_argument("--reject-timeouts", action="store_true")
    parser.add_argument("--reject-nonterminal", action="store_true")
    parser.add_argument(
        "--allow-provenance-mismatch",
        action="store_true",
        help="Ignore code/config fingerprint mismatches and validate rows only.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    coverage_args = (args.start_index, args.num_tasks, args.num_trials)
    if any(value is not None for value in coverage_args) and not all(value is not None for value in coverage_args):
        parser.error("--start-index, --num-tasks, and --num-trials must be provided together")
    expected_task_ids = (
        range(args.start_index, args.start_index + args.num_tasks)
        if args.start_index is not None
        else None
    )
    expected_trials = range(args.num_trials) if args.num_trials is not None else None
    errors = validate_result_dir(
        args.results_dir,
        expected=args.expected,
        expected_task_ids=expected_task_ids,
        expected_trials=expected_trials,
        reject_timeouts=args.reject_timeouts,
        reject_nonterminal=args.reject_nonterminal,
        allow_provenance_mismatch=args.allow_provenance_mismatch,
    )
    if errors:
        if not args.quiet:
            print(f"INVALID: {args.results_dir}", file=sys.stderr)
            for error in errors[:10]:
                print(f"  - {error}", file=sys.stderr)
        raise SystemExit(1)
    if not args.quiet:
        print(f"OK: {args.results_dir} ({args.expected}/{args.expected}, 0 errors)")


if __name__ == "__main__":
    main()
