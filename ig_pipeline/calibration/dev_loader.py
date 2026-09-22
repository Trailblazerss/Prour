"""Load a labeled dev set of decision points for threshold calibration.

The Phase-1 LLM-annotation dataset at
`tau-bench/analysis/phase1_llm_nano_all/llm_annotations.jsonl` provides ~26K
decision-level labels across {epistemic, aleatoric, mixed, no_uncertainty,
unclear} uncertainty families. Each record already includes a rendered
`context_before` string (the dialogue history at that decision point) and the
LLM's `uncertainty_family` label.

The newer disjoint calibration path emits only the three unambiguous families
{epistemic, aleatoric, no_uncertainty}; `mixed` / `unclear` remain accepted
here for legacy annotation files and are dropped from calibration.

We sample a stratified subset for threshold calibration:
  - epistemic     → expected mode = verify
  - aleatoric     → expected mode = clarify
  - no_uncertainty → expected mode = act
  - mixed / unclear → dropped from F1 computation (ambiguous)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from ig_pipeline.types import Mode

# Mapping from Phase-1 family labels to the mode the Decomposer should route to.
FAMILY_TO_EXPECTED_MODE: dict[str, Mode] = {
    "epistemic": Mode.VERIFY,
    "aleatoric": Mode.CLARIFY,
    "no_uncertainty": Mode.ACT,
}
AMBIGUOUS_FAMILIES = {"mixed", "unclear"}

_FACTUAL_MARKERS = (
    "email",
    "zip code",
    "order id",
    "order number",
    "product id",
    "item id",
    "tracking",
    "account",
    "user id",
    "policy",
    "look up",
    "find ",
    "verify",
)
_PREFERENCE_MARKERS = (
    "would you like",
    "do you prefer",
    "choose",
    "select",
    "pick one",
    "which one",
    "option",
    "options",
    "what color",
    "colors",
    "what size",
    "what option",
    "available options",
    "available colors",
    "shipping speed",
    "return reason",
    "no longer needed",
    "ordered by mistake",
    "cheaper",
    "cheapest",
    "prefer",
    "preference",
    "confirm",
)


@dataclass
class DevDecision:
    """One labeled dev-set example for threshold calibration."""

    decision_id: str
    domain: str  # "retail" or "airline"
    history_text: str
    expected_mode: Mode
    family: str  # raw Phase-1 label, for diagnostics


def _iter_annotations(path: Path) -> Iterable[dict]:
    """Stream a JSONL file line-by-line (file is ~143 MB)."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _contains_any(text: str, markers: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


def _strict_label_filter(family: str, history: str) -> bool:
    """Keep only high-confidence examples when strict calibration is enabled.

    We bias toward keeping obvious no_uncertainty examples and require the
    history to strongly match the epistemic/aleatoric family for the other two.
    """
    has_factual = _contains_any(history, _FACTUAL_MARKERS)
    has_preference = _contains_any(history, _PREFERENCE_MARKERS)

    if family == "no_uncertainty":
        return True
    if family == "epistemic":
        return has_factual
    if family == "aleatoric":
        return has_preference
    return False


def load_dev_decisions(
    annotations_path: Path,
    *,
    n_per_family: int = 100,
    families: Optional[List[str]] = None,
    domain_filter: Optional[List[str]] = None,
    required_task_split: Optional[str] = None,
    balance: bool = False,
    strict_labels: bool = False,
    seed: int = 0,
) -> List[DevDecision]:
    """Return a stratified sample of labeled decisions for calibration.

    The schema accepts either the Phase-1 LLM annotation file (gpt-4o
    trajectories, may overlap with the retail test split — V3 P1.2 leak) OR
    the disjoint dev-set file written by
    `ig_pipeline.calibration.build_calibration_set` (Qwen3-8B trajectories on
    τ-bench `dev` split). Both use the same `{context_before, llm_annotation}`
    shape.

    Args:
        annotations_path: Path to JSONL annotations.
        n_per_family: Target count per family (epistemic/aleatoric/no_uncertainty).
            Smaller families (e.g., no_uncertainty in Phase-1 has ~1.2K records;
            our dev set may have even fewer) return all available rows when
            n_per_family exceeds availability.
        families: Subset of family labels to include. Default: keep the three
            unambiguous ones.
        domain_filter: Restrict to specific tau-bench domains. None = all.
        required_task_split: When set, accept only records declaring this task
            split. Paper-quality calibration sets this to ``"dev"`` so a
            mislabeled or stale annotation file cannot be admitted by filename.
        balance: When true, downsample every retained family to the same target
            count, capped by the smallest available family. This keeps the
            calibration grid-search from overfitting to the majority family.
        seed: RNG seed for reproducible sampling.

    Returns:
        List[DevDecision]. Empty list if the annotations file is missing.
    """
    families = families or list(FAMILY_TO_EXPECTED_MODE.keys())
    rng = random.Random(seed)
    if not annotations_path.exists():
        return []

    by_family: dict[str, List[dict]] = {fam: [] for fam in families}
    for rec in _iter_annotations(annotations_path):
        anno = rec.get("llm_annotation") or {}
        fam = anno.get("uncertainty_family")
        if fam not in by_family:
            continue
        if domain_filter is not None and rec.get("domain") not in domain_filter:
            continue
        if required_task_split is not None and rec.get("task_split") != required_task_split:
            continue
        history = rec.get("context_before") or ""
        if not history.strip():
            continue
        if strict_labels and not _strict_label_filter(str(fam), history):
            continue
        by_family[fam].append(rec)

    decisions: List[DevDecision] = []
    target_n = n_per_family
    if balance and by_family:
        target_n = min(n_per_family, *(len(rows) for rows in by_family.values()))
    for fam, rows in by_family.items():
        rng.shuffle(rows)
        for rec in rows[:target_n]:
            decisions.append(
                DevDecision(
                    decision_id=rec.get("decision_id", ""),
                    domain=rec.get("domain", ""),
                    history_text=rec["context_before"],
                    expected_mode=FAMILY_TO_EXPECTED_MODE[fam],
                    family=fam,
                )
            )
    rng.shuffle(decisions)
    return decisions
