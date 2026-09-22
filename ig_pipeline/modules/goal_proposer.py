"""Goal proposer: generate K diverse candidate user goals given a dialogue history.

Implemented as a single batched prompt to a frozen LLM; parses a numbered list out
of the response. The backbone is configured via `configs/models.yaml`, which now
points this role at the shared Qwen3-8B endpoint.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from ig_pipeline.llm_client import ChatClient

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _parse_numbered_list(text: str, K: int) -> List[str]:
    """Pull numbered items out of `text`. Robust to formatting variations.

    Recognized prefixes: "1.", "1)", "(1)", "1 -", "1:" — at start of a line.
    """
    lines = text.strip().splitlines()
    items: List[str] = []
    pat = re.compile(r"^\s*\(?(\d+)\)?[\.\):\-]\s*(.*\S)\s*$")
    for line in lines:
        m = pat.match(line)
        if m:
            items.append(m.group(2).strip())
    # If we got nothing, fall back to non-empty lines.
    if not items:
        items = [ln.strip() for ln in lines if ln.strip()]
    # Truncate / pad to K.
    items = items[:K]
    while len(items) < K and items:
        items.append(items[-1])
    return items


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
        self._template = _read_prompt(prompt_filename)
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.seed = seed

    def propose(self, history_text: str, K: int = 5) -> List[str]:
        """Single batched LLM call producing K goal interpretations.

        Diversity recovery depends on both `temperature` and `top_p` — passing
        only temperature can collapse to the same goal across samples.
        """
        prompt = self._template.format(K=K, history=history_text)
        messages = [{"role": "user", "content": prompt}]
        raw = self.client.chat(
            messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            seed=self.seed,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return _parse_numbered_list(raw, K)
