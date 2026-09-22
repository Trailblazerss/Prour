"""Aggregate Section 4.1-style cost metrics from τ-bench evaluation results.

The saved trajectories already encode special clarification and verification
turns via ``message["branch"]``:

* ``branch == "clarify"`` marks a QueryGenerator question and its paired user reply.
* ``branch == "verify"`` marks a Verifier response note.

For reporting, we count assistant turns only:

* ``base_steps``: assistant turns without clarify/verify branches
* ``clarify_invocations``: assistant turns tagged ``clarify``
* ``verify_invocations``: assistant turns tagged ``verify``
* ``total_steps``: sum of the three counts above

Per-seed means are computed per episode, then macro-averaged across seeds. The
JSON output keeps both the pooled overall summary and the per-environment detail
so the result can be reused for plots or ad hoc analysis.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from ig_pipeline.eval.aggregate import _load_results, _parse_dir_name

_ENV_ORDER = ("retail", "airline")
_METRIC_KEYS = ("base_steps", "clarify_invocations", "verify_invocations", "total_steps")


def _episode_cost_counts(row: Mapping[str, Any]) -> dict[str, float]:
    traj = row.get("traj") or []
    base_steps = 0.0
    clarify_invocations = 0.0
    verify_invocations = 0.0

    for message in traj:
        if not isinstance(message, Mapping):
            continue
        if message.get("role") != "assistant":
            continue
        branch = str(message.get("branch") or "").lower()
        if branch == "clarify":
            clarify_invocations += 1.0
        elif branch == "verify":
            verify_invocations += 1.0
        else:
            base_steps += 1.0

    total_steps = base_steps + clarify_invocations + verify_invocations
    return {
        "base_steps": base_steps,
        "clarify_invocations": clarify_invocations,
        "verify_invocations": verify_invocations,
        "total_steps": total_steps,
    }


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    totals = {key: 0.0 for key in _METRIC_KEYS}
    for row in rows:
        counts = _episode_cost_counts(row)
        for key in _METRIC_KEYS:
            totals[key] += float(counts[key])
    n_episodes = len(rows)
    mean = {key: totals[key] / n_episodes for key in _METRIC_KEYS}
    return {
        "n_episodes": n_episodes,
        "mean": mean,
    }


def _aggregate_seed_summaries(seed_summaries: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
    if not seed_summaries:
        return None
    n_seeds = len(seed_summaries)
    mean: dict[str, float] = {}
    std: dict[str, float | None] = {}
    for key in _METRIC_KEYS:
        values = [float(summary["mean"][key]) for summary in seed_summaries.values()]
        mean[key] = statistics.mean(values)
        std[key] = statistics.stdev(values) if len(values) > 1 else None
    total_episodes = sum(int(summary["n_episodes"]) for summary in seed_summaries.values())
    return {
        "n_seeds": n_seeds,
        "n_episodes": total_episodes,
        "seed_values": {str(seed): summary for seed, summary in sorted(seed_summaries.items())},
        "mean": mean,
        "std": std,
    }


def _format_value(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.1f}"
    return f"{mean:.1f}±{std:.1f}"


def _render_markdown(
    summary_by_method: dict[str, dict[str, Any] | None],
    method_order: Sequence[str] | None,
) -> str:
    observed_methods = set(summary_by_method)
    if method_order is None:
        methods = sorted(observed_methods)
    else:
        ordered: list[str] = []
        for method in method_order:
            if method in observed_methods and method not in ordered:
                ordered.append(method)
        methods = ordered + sorted(observed_methods - set(ordered))

    lines = [
        "> **Section 4.1 cost panel.** `base` counts normal assistant turns, "
        "`clarify` counts assistant turns tagged `branch=\"clarify\"`, "
        "`verify` counts assistant turns tagged `branch=\"verify\"`, and "
        "`total = base + clarify + verify`. Values are mean±std across seeds "
        "after pooling retail and airline rows within each seed. The JSON file "
        "contains the per-environment breakdown.",
        "",
        "| Method | base steps | clarify invocations | verify invocations | total steps |",
        "| --- | --- | --- | --- | --- |",
    ]
    for method in methods:
        summary = summary_by_method.get(method)
        if not summary:
            cells = [method, "—", "—", "—", "—"]
        else:
            mean = summary["mean"]
            std = summary["std"]
            cells = [method]
            for key in _METRIC_KEYS:
                cells.append(_format_value(mean.get(key), std.get(key)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def aggregate_cost_metrics(
    results_root: Path,
    out_md: Path,
    out_json: Path,
    *,
    allowed_methods: set[str] | None = None,
    allowed_seeds: set[int] | None = None,
    method_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate per-method cost metrics and persist markdown + JSON summaries."""
    by_method_seed_rows: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    by_method_env_seed_rows: dict[tuple[str, str, int], list[Mapping[str, Any]]] = defaultdict(list)

    for d in sorted(results_root.iterdir()) if results_root.exists() else []:
        if not d.is_dir():
            continue
        parsed = _parse_dir_name(d.name)
        if parsed is None:
            continue
        method, env, seed = parsed
        if allowed_methods is not None and method not in allowed_methods:
            continue
        if allowed_seeds is not None and seed not in allowed_seeds:
            continue
        rows = _load_results(d)
        if not rows:
            continue
        by_method_seed_rows[(method, seed)].extend(rows)
        by_method_env_seed_rows[(method, env, seed)].extend(rows)

    summary_by_method: dict[str, dict[str, Any] | None] = {}
    env_breakdown: dict[str, dict[str, Any]] = {}

    observed_methods = {method for method, _seed in by_method_seed_rows}
    if allowed_methods is not None:
        observed_methods |= {method for method in allowed_methods}

    for method in sorted(observed_methods):
        overall_seed_summaries: dict[int, dict[str, Any]] = {}
        for (row_method, seed), rows in by_method_seed_rows.items():
            if row_method != method:
                continue
            summary = _summarize_rows(rows)
            if summary is not None:
                overall_seed_summaries[seed] = summary
        summary_by_method[method] = _aggregate_seed_summaries(overall_seed_summaries)

        env_map: dict[str, Any] = {}
        for env in _ENV_ORDER:
            env_seed_summaries: dict[int, dict[str, Any]] = {}
            for (row_method, row_env, seed), rows in by_method_env_seed_rows.items():
                if row_method != method or row_env != env:
                    continue
                summary = _summarize_rows(rows)
                if summary is not None:
                    env_seed_summaries[seed] = summary
            aggregated = _aggregate_seed_summaries(env_seed_summaries)
            if aggregated is not None:
                env_map[env] = aggregated
        if env_map:
            env_breakdown[method] = env_map

    payload = {
        "schema": "ig_pipeline.eval.aggregate_cost_metrics.v1",
        "results_root": str(results_root),
        "definitions": {
            "base_steps": "assistant turns without branch=clarify/verify",
            "clarify_invocations": "assistant turns with branch=clarify",
            "verify_invocations": "assistant turns with branch=verify",
            "total_steps": "base_steps + clarify_invocations + verify_invocations",
            "aggregation": "per-seed episode means, then mean/std across seeds",
        },
        "methods": summary_by_method,
        "by_method_and_env": env_breakdown,
    }

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(summary_by_method, method_order), encoding="utf-8")
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote cost metrics → {out_md}")
    print(out_md.read_text(encoding="utf-8"), end="")
    print(f"Wrote machine-readable metrics → {out_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Section 4.1 cost metrics from τ-bench results")
    parser.add_argument("--results-dir", default="ig_pipeline/results")
    parser.add_argument("--out-md", default="ig_pipeline/results/cost_metrics.md")
    parser.add_argument("--out-json", default="ig_pipeline/results/cost_metrics.json")
    parser.add_argument("--methods", nargs="+", help="Include only these method directories")
    parser.add_argument("--seeds", nargs="+", type=int, help="Include only these seed directories")
    args = parser.parse_args()
    aggregate_cost_metrics(
        Path(args.results_dir),
        Path(args.out_md),
        Path(args.out_json),
        allowed_methods=set(args.methods) if args.methods else None,
        allowed_seeds=set(args.seeds) if args.seeds else None,
        method_order=args.methods,
    )


if __name__ == "__main__":
    main()
