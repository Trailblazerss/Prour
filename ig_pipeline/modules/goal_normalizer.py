"""Normalize a raw τ-bench task.instruction → G* per IG App. 6.1 three rules.

Three rules (applied via a single LLM rewrite pass):
1. First-person normalization
2. Structure flattening
3. Noise removal (drop personality, preserve specific values)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ig_pipeline.llm_client import ChatClient
from ig_pipeline.utils.cache import DiskCache
from ig_pipeline.utils.history import strip_hidden_thinking

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
_CACHE_VERSION = 4


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _clean_cached_goal(value: object) -> str | None:
    g_star = strip_hidden_thinking(value)
    if not g_star:
        return None
    if "raw ground truth" in g_star.lower():
        return None
    return g_star


class GoalNormalizer:
    def __init__(
        self,
        client: ChatClient,
        cache: Optional[DiskCache] = None,
        prompt_filename: str = "goal_normalizer.txt",
    ):
        self.client = client
        self.cache = cache
        self._template = _read_prompt(prompt_filename)

    def normalize(self, raw_instruction: str) -> str:
        if self.cache is not None:
            cached = self.cache.get({"instr": raw_instruction, "v": _CACHE_VERSION})
            if cached is not None and isinstance(cached, dict) and "g_star" in cached:
                g_star = _clean_cached_goal(cached["g_star"])
                if g_star:
                    return g_star

            legacy_cached = self.cache.get({"instr": raw_instruction, "v": 1})
            if legacy_cached is not None and isinstance(legacy_cached, dict) and "g_star" in legacy_cached:
                g_star = _clean_cached_goal(legacy_cached["g_star"])
                if g_star:
                    self.cache.set({"instr": raw_instruction, "v": _CACHE_VERSION}, {"g_star": g_star})
                    return g_star
        prompt = self._template.format(instruction=raw_instruction)
        messages = [{"role": "user", "content": prompt}]
        g_star = self.client.chat(
            messages,
            temperature=0.0,
            max_tokens=512,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ).strip()
        g_star = strip_hidden_thinking(g_star) or raw_instruction.strip()
        if self.cache is not None:
            self.cache.set({"instr": raw_instruction, "v": _CACHE_VERSION}, {"g_star": g_star})
        return g_star
