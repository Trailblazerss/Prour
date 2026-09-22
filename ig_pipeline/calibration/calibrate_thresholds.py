"""Calibrate the Decomposer's (tau_eu, tau_au) thresholds on a dev set.

Pipeline:
1. Load a stratified sample of labeled decisions (Phase-1 LLM annotations).
2. For each decision, run the Decomposer over Qwen3-8B's action distribution
   to get (AU, EU). Cache the results so subsequent calibration runs are cheap.
3. Grid-search over candidate (tau_eu, tau_au) pairs; pick the pair that
   maximizes macro-F1 across the three expected modes (verify / clarify / act).
4. Write the calibrated thresholds to `configs/decomposer_calibrated.yaml`.
   The eval-time agent_registry prefers this file over `configs/decomposer.yaml`
   when present.

Routing rule (must match `ig_pipeline.modules.decomposer.Decomposer._route`):
    mode = CLARIFY if au > tau_au
    mode = VERIFY  if eu > tau_eu   (only checked when au <= tau_au)
    mode = ACT     otherwise

This is intentionally AU-first: clarify on user-side ambiguity, then verify on
world-side uncertainty, then act when both are below threshold.

The Decomposer's BALD scoring is policy-invariant in form, but its absolute
(AU, EU) magnitudes depend on the action distribution it scores. Calibrating
against Qwen3-8B (the eval-time agent) ensures the thresholds correspond to
Qwen3-8B's uncertainty regime, not gpt-4o's (even though the labeled
histories come from gpt-4o trajectories).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from ig_pipeline.calibration.dev_loader import DevDecision, load_dev_decisions
from ig_pipeline.modules.decomposer import _gate_verify_on_response_states
from ig_pipeline.protocols import ACTION_SPACE_PROTOCOL, ROUTER_PROTOCOL
from ig_pipeline.types import Mode
from ig_pipeline.utils.cache import DiskCache

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# (AU, EU) scoring on the dev set
# ---------------------------------------------------------------------------
@dataclass
class ScoredDecision:
    decision_id: str
    expected_mode: Mode
    au: float
    eu: float
    family: str
    respond_is_top: bool


def calibration_coverage_errors(
    decisions: Sequence[DevDecision],
    scored: Sequence[ScoredDecision],
    *,
    min_per_family: int,
    min_scored_fraction: float,
) -> List[str]:
    """Reject incomplete calibration samples before fitting thresholds."""
    required = tuple(("epistemic", "aleatoric", "no_uncertainty"))
    loaded_counts = Counter(decision.family for decision in decisions)
    scored_counts = Counter(decision.family for decision in scored)
    errors: List[str] = []
    for family in required:
        if loaded_counts[family] < min_per_family:
            errors.append(
                f"loaded {loaded_counts[family]} {family} decisions; require at least {min_per_family}"
            )
        if scored_counts[family] < min_per_family:
            errors.append(
                f"scored {scored_counts[family]} {family} decisions; require at least {min_per_family}"
            )
    fraction = len(scored) / len(decisions) if decisions else 0.0
    if fraction < min_scored_fraction:
        errors.append(
            f"scored {len(scored)}/{len(decisions)} decisions ({fraction:.3f}); "
            f"require at least {min_scored_fraction:.3f}"
        )
    return errors


def score_dev_decisions(
    decisions: Sequence[DevDecision],
    decomposer: Any,
    *,
    progress_every: int = 25,
) -> List[ScoredDecision]:
    """Run the Decomposer on each decision; the Decomposer's own DiskCache
    deduplicates by hashed history+config so repeated calibrations are cheap."""
    out: List[ScoredDecision] = []
    for i, dec in enumerate(decisions):
        try:
            result = decomposer.decompose(dec.history_text)
        except Exception as exc:
            logger.warning("decompose failed on %s: %s", dec.decision_id, exc)
            continue
        out.append(
            ScoredDecision(
                decision_id=dec.decision_id,
                expected_mode=dec.expected_mode,
                au=float(result.au),
                eu=float(result.eu),
                family=dec.family,
                respond_is_top=(
                    _gate_verify_on_response_states(Mode.VERIFY, list(result.tool_probs_per_goal)) == Mode.ACT
                ),
            )
        )
        if progress_every and (i + 1) % progress_every == 0:
            print(f"   scored {i + 1}/{len(decisions)} decisions")
    return out


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------
def _route(au: float, eu: float, tau_eu: float, tau_au: float) -> Mode:
    """Replica of Decomposer._route — kept here to keep the grid loop self-contained."""
    if au > tau_au:
        return Mode.CLARIFY
    if eu > tau_eu:
        return Mode.VERIFY
    return Mode.ACT


def _macro_f1(scored: Sequence[ScoredDecision], tau_eu: float, tau_au: float) -> Tuple[float, Dict[str, Any]]:
    """Macro-F1 across {ACT, CLARIFY, VERIFY}.

    Returns (macro_f1, per_class_stats).
    """
    tp = Counter()
    fp = Counter()
    fn = Counter()
    confusion: Dict[Tuple[Mode, Mode], int] = defaultdict(int)
    for d in scored:
        pred = _route(d.au, d.eu, tau_eu, tau_au)
        if pred == Mode.VERIFY and d.respond_is_top:
            pred = Mode.ACT
        confusion[(d.expected_mode, pred)] += 1
        if pred == d.expected_mode:
            tp[d.expected_mode] += 1
        else:
            fp[pred] += 1
            fn[d.expected_mode] += 1

    f1_per_class: Dict[str, float] = {}
    for cls in (Mode.ACT, Mode.CLARIFY, Mode.VERIFY):
        prec_denom = tp[cls] + fp[cls]
        rec_denom = tp[cls] + fn[cls]
        precision = tp[cls] / prec_denom if prec_denom > 0 else 0.0
        recall = tp[cls] / rec_denom if rec_denom > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_per_class[cls.value] = f1
    macro = sum(f1_per_class.values()) / 3.0
    stats = {
        "per_class_f1": f1_per_class,
        "confusion": {f"{e.value}->{p.value}": c for (e, p), c in confusion.items()},
        "n_scored": len(scored),
    }
    return macro, stats


def grid_search(
    scored: Sequence[ScoredDecision],
    tau_eu_grid: Sequence[float],
    tau_au_grid: Sequence[float],
) -> Tuple[float, float, Dict[str, Any]]:
    """Sweep (tau_eu, tau_au); return (best_tau_eu, best_tau_au, metrics)."""
    best = (-1.0, 0.5, 0.3, None)  # (f1, tau_eu, tau_au, stats)
    history: List[Dict[str, Any]] = []
    for tau_eu in tau_eu_grid:
        for tau_au in tau_au_grid:
            f1, stats = _macro_f1(scored, float(tau_eu), float(tau_au))
            history.append({"tau_eu": float(tau_eu), "tau_au": float(tau_au), "macro_f1": f1})
            if f1 > best[0]:
                best = (f1, float(tau_eu), float(tau_au), stats)
    _, best_eu, best_au, best_stats = best
    return best_eu, best_au, {
        "best_macro_f1": best[0],
        "best_stats": best_stats,
        "grid_history": history,
    }


# ---------------------------------------------------------------------------
# Config IO
# ---------------------------------------------------------------------------
def write_calibrated_config(
    out_path: Path,
    *,
    tau_eu: float,
    tau_au: float,
    metrics: Dict[str, Any],
    base_config: Dict[str, Any],
    provenance: Dict[str, Any] | None = None,
) -> None:
    """Write the calibrated thresholds + provenance metadata."""
    payload = dict(base_config)
    payload["tau_eu"] = float(tau_eu)
    payload["tau_au"] = float(tau_au)
    payload["_calibration"] = {
        "macro_f1": metrics.get("best_macro_f1"),
        "per_class_f1": metrics.get("best_stats", {}).get("per_class_f1"),
        "confusion": metrics.get("best_stats", {}).get("confusion"),
        "n_scored": metrics.get("best_stats", {}).get("n_scored"),
        "scored_fraction": metrics.get("scored_fraction"),
        "family_counts": metrics.get("family_counts"),
        "tau_eu_grid_bounds": metrics.get("tau_eu_grid_bounds"),
        "tau_au_grid_bounds": metrics.get("tau_au_grid_bounds"),
        **(provenance or {}),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    print(f"Wrote calibrated config → {out_path}")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def _build_decomposer(seed: int | None = None):
    """Build a Decomposer using the same wiring as agent_registry."""
    from ig_pipeline.llm_client import ChatClient, LogProbScorer
    from ig_pipeline.modules.decomposer import Decomposer
    from ig_pipeline.modules.goal_proposer import GoalProposer
    from ig_pipeline.modules.tool_catalog import ToolCatalog

    # We deliberately read the *base* config (not the calibrated one), since the
    # purpose of this script is to *write* the calibrated config. If a previous
    # calibration exists it will simply be overwritten.
    models_yaml = Path(__file__).resolve().parent.parent.parent / "configs" / "models.yaml"
    models = yaml.safe_load(models_yaml.read_text())
    base_cfg_yaml = Path(__file__).resolve().parent.parent.parent / "configs" / "decomposer.yaml"
    base_cfg = yaml.safe_load(base_cfg_yaml.read_text())

    proposer = GoalProposer(
        ChatClient(
            model=models["goal_proposer"]["model"],
            base_url=models["goal_proposer"]["base_url"],
            api_key=models["goal_proposer"].get("api_key", "EMPTY"),
            temperature=models["goal_proposer"].get("temperature", 1.0),
        ),
        temperature=models["goal_proposer"].get("temperature", 1.0),
        seed=seed,
    )
    scorer = LogProbScorer(
        model=models["decomposer_scorer"]["model"],
        base_url=models["decomposer_scorer"]["base_url"],
        api_key=models["decomposer_scorer"].get("api_key", "EMPTY"),
    )

    # We need a τ-bench env just to get the tool catalog; pick the calibration domain.
    from tau_bench.envs import get_env

    domain = os.environ.get("CALIBRATION_DOMAIN", "retail")
    # Use the retail dev split here instead of test:
    # - the tool catalog is identical across splits for calibration purposes
    # - some local τ-bench checkouts have an empty retail test split
    # - Env() has an off-by-one random index bug when task_index is omitted
    env = get_env(
        domain,
        user_strategy="llm",
        user_model="Qwen/Qwen3-8B",
        user_provider="openai",
        task_split="dev",
        task_index=0,
    )
    catalog = ToolCatalog(env, read_only_whitelist=None)

    cache_dir = Path(base_cfg.get("cache_dir", "ig_pipeline/cache/decomposer"))
    decomposer = Decomposer(
        proposer=proposer,
        scorer=scorer,
        catalog=catalog,
        K=base_cfg.get("K", 5),
        tau_eu=base_cfg.get("tau_eu", 0.5),  # placeholder; we're calibrating these
        tau_au=base_cfg.get("tau_au", 0.3),
        cache=DiskCache(cache_dir),
    )
    return decomposer, base_cfg, domain


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate Decomposer routing thresholds on labeled development decisions")
    p.add_argument(
        "--annotations",
        default="ig_pipeline/data/dev_calibration.jsonl",
        help="Path to labeled calibration JSONL (default: disjoint retail dev-set artifact)",
    )
    p.add_argument("--n-per-family", type=int, default=100,
                   help="Number of decisions to sample per family (epistemic, aleatoric, no_uncertainty)")
    p.add_argument("--domain", default="retail", choices=["retail", "airline"],
                   help="Restrict calibration to one domain. Default: retail.")
    p.add_argument("--source-split", default="unspecified", choices=["dev", "phase1-overlap", "unspecified"],
                   help="Provenance recorded in the calibrated config; use dev for paper-quality calibration.")
    p.add_argument("--output", default="configs/decomposer_calibrated.yaml",
                   help="Where to write the calibrated config (preferred by agent_registry over decomposer.yaml).")
    p.add_argument("--metrics-output", default="ig_pipeline/data/calibration_metrics.json",
                   help="Detailed metrics dump (full grid history, confusion matrices).")
    p.add_argument("--tau-eu-grid", default="0.00001,0.00002,0.00005,0.0001,0.0002,0.0005,0.001,0.002,0.005,0.01,0.02,0.03,0.05,0.07,0.10,0.15,0.20,0.30,0.40,0.50,0.60,0.70,0.80",
                   help="Comma-separated tau_eu candidates")
    p.add_argument("--tau-au-grid", default="0.001,0.002,0.003,0.004,0.005,0.0075,0.010,0.015,0.020,0.030,0.050,0.070,0.100,0.120,0.150,0.180,0.200,0.250,0.300,0.400,0.500,0.600,0.700,0.800",
                   help="Comma-separated tau_au candidates")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-per-family", type=int, default=5,
                   help="Minimum successfully scored examples required for each routing family.")
    p.add_argument("--min-scored-fraction", type=float, default=0.90,
                   help="Minimum fraction of loaded examples that must score successfully.")
    p.add_argument(
        "--balance-samples",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Downsample each family to the same count before grid search.",
    )
    p.add_argument(
        "--strict-labels",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("CALIBRATION_STRICT_LABELS", "0").strip().lower() in {"1", "true", "yes", "on"},
        help="Filter to a stricter label subset before threshold fitting.",
    )
    args = p.parse_args()

    annotations_path = Path(args.annotations)
    if not annotations_path.is_absolute():
        annotations_path = (Path.cwd() / annotations_path).resolve()

    domain_filter = [args.domain]
    print(f"Loading dev decisions from {annotations_path}")
    print(f"  n_per_family={args.n_per_family}, domain_filter={domain_filter}, seed={args.seed}")
    decisions = load_dev_decisions(
        annotations_path,
        n_per_family=args.n_per_family,
        domain_filter=domain_filter,
        required_task_split="dev" if args.source_split == "dev" else None,
        balance=args.balance_samples,
        strict_labels=args.strict_labels,
        seed=args.seed,
    )
    if not decisions:
        raise SystemExit(
            f"No dev decisions loaded — check that {annotations_path} exists "
            f"and contains entries with non-empty `context_before`."
        )
    print(f"Loaded {len(decisions)} decisions; family breakdown: "
          f"{Counter(d.family for d in decisions)}")
    if args.balance_samples:
        print("Balanced sampling is enabled for calibration.")
    else:
        print("Balanced sampling is disabled for calibration.")
    if args.strict_labels:
        print("Strict label filtering is enabled for calibration.")
    else:
        print("Strict label filtering is disabled for calibration.")

    # Build Decomposer.
    print("Building Decomposer (requires :18000 to be up)...")
    os.environ["CALIBRATION_DOMAIN"] = args.domain
    decomposer, base_cfg, domain = _build_decomposer(seed=args.seed)
    print(f"  catalog domain: {domain}, K={decomposer.K}, "
          f"current thresholds: tau_eu={decomposer.tau_eu}, tau_au={decomposer.tau_au}")

    # Score.
    print(f"Scoring {len(decisions)} decisions (using Decomposer disk cache)...")
    scored = score_dev_decisions(decisions, decomposer)
    if not scored:
        raise SystemExit("No decisions could be scored; check vLLM server :18000.")
    coverage_errors = calibration_coverage_errors(
        decisions,
        scored,
        min_per_family=args.min_per_family,
        min_scored_fraction=args.min_scored_fraction,
    )
    if coverage_errors:
        raise SystemExit("Calibration sample failed coverage gates:\n  - " + "\n  - ".join(coverage_errors))
    print(f"Scored {len(scored)} decisions successfully.")

    # AU/EU descriptive stats per family
    by_fam: Dict[str, List[ScoredDecision]] = defaultdict(list)
    for s in scored:
        by_fam[s.family].append(s)
    print("\nDescriptive stats per family:")
    for fam, items in by_fam.items():
        mean_au = sum(s.au for s in items) / len(items) if items else 0.0
        mean_eu = sum(s.eu for s in items) / len(items) if items else 0.0
        print(f"  {fam:18s}  n={len(items):3d}  mean AU={mean_au:.3f}  mean EU={mean_eu:.3f}")

    # Grid search.
    tau_eu_grid = [float(x) for x in args.tau_eu_grid.split(",")]
    tau_au_grid = [float(x) for x in args.tau_au_grid.split(",")]
    print(f"\nGrid search: |tau_eu|={len(tau_eu_grid)} × |tau_au|={len(tau_au_grid)} "
          f"= {len(tau_eu_grid) * len(tau_au_grid)} pairs")
    best_eu, best_au, metrics = grid_search(scored, tau_eu_grid, tau_au_grid)
    metrics["scored_fraction"] = len(scored) / len(decisions)
    metrics["family_counts"] = dict(Counter(item.family for item in scored))
    metrics["tau_eu_grid_bounds"] = [min(tau_eu_grid), max(tau_eu_grid)]
    metrics["tau_au_grid_bounds"] = [min(tau_au_grid), max(tau_au_grid)]
    metrics["action_space_protocol"] = ACTION_SPACE_PROTOCOL
    metrics["router_protocol"] = ROUTER_PROTOCOL
    print(f"\nBest thresholds: tau_eu={best_eu:.3f}, tau_au={best_au:.3f}")
    print(f"  macro-F1 = {metrics['best_macro_f1']:.3f}")
    print(f"  per-class F1 = {metrics['best_stats']['per_class_f1']}")
    print(f"  confusion = {metrics['best_stats']['confusion']}")

    if not (0.0 < best_eu < 1.0) or not (0.0 < best_au < 1.0):
        print("\nWARNING: calibrated threshold landed at a grid endpoint. Consider expanding the grid.")
    if best_eu <= tau_eu_grid[0] + 1e-9 or best_eu >= tau_eu_grid[-1] - 1e-9:
        print(f"  tau_eu={best_eu:.3f} at edge of grid {tau_eu_grid[0]}..{tau_eu_grid[-1]}")
    if best_au <= tau_au_grid[0] + 1e-9 or best_au >= tau_au_grid[-1] - 1e-9:
        print(f"  tau_au={best_au:.3f} at edge of grid {tau_au_grid[0]}..{tau_au_grid[-1]}")

    # Write outputs.
    write_calibrated_config(
        Path(args.output),
        tau_eu=best_eu,
        tau_au=best_au,
        metrics=metrics,
        base_config=base_cfg,
        provenance={
            "source_split": args.source_split,
            "domain": args.domain,
            "data_source": str(annotations_path),
            "action_space_protocol": ACTION_SPACE_PROTOCOL,
            "router_protocol": ROUTER_PROTOCOL,
        },
    )
    metrics_dump = {
        "best_tau_eu": best_eu,
        "best_tau_au": best_au,
        "n_decisions": len(scored),
        "metrics": metrics,
        "family_breakdown": {
            fam: {
                "n": len(items),
                "mean_au": sum(s.au for s in items) / len(items) if items else 0.0,
                "mean_eu": sum(s.eu for s in items) / len(items) if items else 0.0,
            }
            for fam, items in by_fam.items()
        },
        "calibration_data_source": str(annotations_path),
        "source_split": args.source_split,
        "calibration_domain": args.domain,
    }
    metrics_out = Path(args.metrics_output)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics_dump, indent=2, default=str))
    print(f"\nMetrics dump → {metrics_out}")
    print(f"Calibrated config → {args.output}")


if __name__ == "__main__":
    main()
