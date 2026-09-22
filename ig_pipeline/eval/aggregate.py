"""Aggregate per-method, per-seed results into a Table-1-style comparison.

Critical correctness note (fixes a bug an earlier version had):
`pass^k` (Yao et al. 2024) is defined with `num_trials` as the number of
*independent re-runs of the same task*. Multiple **seeds** are not extra trials —
they are independent samples of the random rollout policy. Treating their union
as `num_trials = n_seeds * n_trials_per_seed` over-counts and inflates `pass^k`.

Correct aggregation:
1. Read every per-seed directory's JSON files separately.
2. Group results by `(method, env, seed)`.
3. Compute `pass^k` *within each seed* using only that seed's `num_trials`.
4. Macro-average across seeds; report mean and std.

Directory convention (see `run_eval.py`): `{method}_{env}_seed{seed}/`.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SEED_RE = re.compile(r"_seed(\d+)$")


def _parse_dir_name(name: str) -> Optional[Tuple[str, str, int]]:
    """Parse `{method}_{env}_seed{seed}` → (method, env, seed). None if it doesn't match."""
    m = _SEED_RE.search(name)
    if not m:
        return None
    seed = int(m.group(1))
    rest = name[: m.start()]
    for env in ("retail", "airline"):
        marker = f"_{env}"
        if rest.endswith(marker):
            method = rest[: -len(marker)]
            return method, env, seed
    return None


def _load_results(method_env_seed_dir: Path) -> List[Dict[str, Any]]:
    """Concatenate JSON lists found in `method_env_seed_dir`, deduping by (task_id, trial).

    τ-bench's `run()` writes a fresh `<strategy>-<model>-<temp>_..._<timestamp>.json`
    file on every invocation, so re-running an eval into the same directory leaves
    multiple JSON files behind. Naively concatenating them would over-count for
    `pass^k` and skew step averages. We dedupe by `(task_id, trial)`, preferring
    entries from the *newest* file (lexicographically last timestamp).
    """
    seen: set[tuple[int, int]] = set()
    results: List[Dict[str, Any]] = []
    # Newest filename first (timestamps embed mmddHHMMSS).
    for f in sorted(method_env_seed_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"WARN: failed to parse {f}: {exc}")
            continue
        if not isinstance(data, list):
            continue
        for r in data:
            try:
                key = (int(r.get("task_id", -1)), int(r.get("trial", 0)))
            except (TypeError, ValueError):
                continue
            if key in seen:
                continue
            seen.add(key)
            results.append(r)
    return results


def _is_success(reward: float) -> bool:
    return (1 - 1e-6) <= reward <= (1 + 1e-6)


def _pass_k_single_seed(results: List[Dict[str, Any]], k: int) -> Optional[float]:
    """pass^k over a single seed's results.

    Each task should appear exactly `num_trials` times within one seed. We return
    None if the data is empty or num_trials < k (cannot estimate).
    """
    if not results:
        return None
    num_trials = len({r.get("trial", 0) for r in results})
    if num_trials < k:
        return None
    successes_per_task: Dict[int, int] = defaultdict(int)
    seen_per_task: Dict[int, int] = defaultdict(int)
    for r in results:
        tid = int(r.get("task_id", -1))
        seen_per_task[tid] += 1
        if _is_success(float(r.get("reward", 0.0))):
            successes_per_task[tid] += 1
    # Sanity: drop tasks with fewer than `num_trials` (partial / dropped runs).
    eligible = [tid for tid, n in seen_per_task.items() if n == num_trials]
    if not eligible:
        return None
    total = 0.0
    denom = comb(num_trials, k)
    for tid in eligible:
        c = successes_per_task.get(tid, 0)
        total += comb(c, k) / denom
    return total / len(eligible)


def _avg_agent_turns(results: List[Dict[str, Any]]) -> float:
    """Average number of assistant-role messages per episode (proxy for step count)."""
    if not results:
        return 0.0
    counts = [sum(1 for m in (r.get("traj") or []) if m.get("role") == "assistant") for r in results]
    return sum(counts) / len(counts) if counts else 0.0


def _fmt_mean_std(xs: List[float]) -> str:
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0] * 100:.1f}"
    mean = statistics.mean(xs)
    std = statistics.stdev(xs)
    return f"{mean * 100:.1f}±{std * 100:.1f}"


def aggregate(
    results_root: Path,
    out_md: Path,
    *,
    allowed_methods: set[str] | None = None,
    allowed_seeds: set[int] | None = None,
    method_order: Sequence[str] | None = None,
) -> None:
    # 1. Index every {method, env, seed} directory.
    by_mes: Dict[Tuple[str, str, int], Path] = {}
    for d in sorted(results_root.iterdir()):
        if not d.is_dir():
            continue
        parsed = _parse_dir_name(d.name)
        if parsed is None:
            continue
        method, _env, seed = parsed
        if allowed_methods is not None and method not in allowed_methods:
            continue
        if allowed_seeds is not None and seed not in allowed_seeds:
            continue
        by_mes[parsed] = d

    # 2. Compute pass^k per (method, env, seed). Collect into per-(method, env) seed-lists.
    pass1_by_me: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    pass4_by_me: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    avg_turns_by_me: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    for (method, env, _seed), d in by_mes.items():
        rows = _load_results(d)
        p1 = _pass_k_single_seed(rows, 1)
        p4 = _pass_k_single_seed(rows, 4)
        if p1 is not None:
            pass1_by_me[(method, env)].append(p1)
        if p4 is not None:
            pass4_by_me[(method, env)].append(p4)
        avg_turns_by_me[(method, env)].append(_avg_agent_turns(rows))

    # 3. Render Markdown.
    observed_methods = {m for (m, _) in pass1_by_me.keys()} | {m for (m, _) in pass4_by_me.keys()}
    if method_order is None:
        methods = sorted(observed_methods)
    else:
        ordered = []
        for method in method_order:
            if method in observed_methods and method not in ordered:
                ordered.append(method)
        methods = ordered + sorted(observed_methods - set(ordered))
    envs = ("retail", "airline")

    header = (
        "| Method | "
        + " | ".join(f"{e} pass^1" for e in envs)
        + " | "
        + " | ".join(f"{e} pass^4" for e in envs)
        + " | retail turns | airline turns |"
    )
    sep = "|" + "---|" * (1 + 2 * len(envs) + 2)
    lines = [
        "> **Pilot panel only.** The `ig` row shares the full-method trained checkpoint; "
        "this table is not a faithful prior-work comparison or a paper main-results table.",
        "",
        header,
        sep,
    ]
    for method in methods:
        cells: List[str] = [method]
        for env in envs:
            cells.append(_fmt_mean_std(pass1_by_me.get((method, env), [])))
        for env in envs:
            cells.append(_fmt_mean_std(pass4_by_me.get((method, env), [])))
        for env in envs:
            turns = avg_turns_by_me.get((method, env), [])
            cells.append(f"{statistics.mean(turns):.1f}" if turns else "—")
        lines.append("| " + " | ".join(cells) + " |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote table → {out_md}")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="ig_pipeline/results")
    p.add_argument("--out", default="ig_pipeline/results/table1.md")
    p.add_argument("--methods", nargs="+", help="Include only these method directories")
    p.add_argument("--seeds", nargs="+", type=int, help="Include only these seed directories")
    args = p.parse_args()
    aggregate(
        Path(args.results_dir),
        Path(args.out),
        allowed_methods=set(args.methods) if args.methods else None,
        allowed_seeds=set(args.seeds) if args.seeds else None,
        method_order=args.methods,
    )


if __name__ == "__main__":
    main()
