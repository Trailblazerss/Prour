"""Independently sample plausible user-goal interpretations from a history."""

from __future__ import annotations

from pathlib import Path
from typing import List

from prour.llm_client import ChatClient
from prour.utils.history import strip_hidden_thinking

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


class GoalProposer:
    def __init__(
        self,
        client: ChatClient,
        prompt_filename: str = "goal_proposer.txt",
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        seed: int | None = None,
    ):
        self.client = client
        self.prompt_filename = prompt_filename
        self._template = _read_prompt(prompt_filename)
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.seed = seed

    def propose(self, history_text: str, K: int = 5) -> List[str]:
        """Make K independent calls, each producing one goal interpretation."""
        prompt = self._template.format(history=history_text)
        messages = [{"role": "user", "content": prompt}]
        goals: List[str] = []
        for sample_idx in range(K):
            call_seed = None if self.seed is None else self.seed + sample_idx
            raw = self.client.chat(
                messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                seed=call_seed,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            goal = strip_hidden_thinking(raw).strip()
            if goal:
                goals.append(goal)
        return goals
