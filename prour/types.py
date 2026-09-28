"""Shared dataclasses and enums for Prour."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Mode(str, Enum):
    """Routing decision emitted by the Decomposer for a given history."""

    ACT = "act"
    CLARIFY = "clarify"
    VERIFY = "verify"


@dataclass
class DecomposerOutput:
    """Result of one Decomposer call on a history."""

    au: float
    eu: float
    mode: Mode
    goal_proposals: List[str] = field(default_factory=list)
    action_probs_per_goal: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "au": float(self.au),
            "eu": float(self.eu),
            "mode": self.mode.value,
            "goal_proposals": list(self.goal_proposals),
            "action_probs_per_goal": [dict(d) for d in self.action_probs_per_goal],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DecomposerOutput":
        return cls(
            au=float(d["au"]),
            eu=float(d["eu"]),
            mode=Mode(d["mode"]),
            goal_proposals=list(d.get("goal_proposals", [])),
            action_probs_per_goal=[
                dict(p)
                for p in d.get("action_probs_per_goal", d.get("tool_probs_per_goal", []))
            ],
        )


@dataclass
class QueryGeneratorOutput:
    """Result of one QueryGenerator call. `question` is None iff the QueryGenerator said NO."""

    raw: str
    question: Optional[str]
    mode_used: Mode


@dataclass
class TurnInstance:
    """One row of the training parquet (per-step instance)."""

    history_text: str
    mode: Mode
    target_y: str          # G* for clarify, str(a*_t) for verify
    task_id: int
    step_idx: int
    raw_goal: str = ""     # original task.instruction (kept for debugging)
    teacher_history_text: str = ""  # optional 32B-generated prior turns kept in context
