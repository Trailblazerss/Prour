"""QueryGenerator wrapper: chooses prompt by mode, calls the trained checkpoint, parses YES/NO.

Question parsing is delegated to `_extract_question()` from the reward implementation
when available — this guarantees we use the *exact* parsing logic the reward function
will use at training time.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from prour.llm_client import ChatClient
from prour.types import Mode, QueryGeneratorOutput
from prour.utils.history import strip_hidden_thinking
from prour.utils.tau_bench_context_window import truncate_chat_to_fit

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def render_query_generator_prompt(
    history_text: str,
    mode: Mode,
    *,
    clarify_template: Optional[str] = None,
    verify_template: Optional[str] = None,
) -> str:
    """Render the canonical mode-specific prompt used in training and evaluation."""
    if mode == Mode.CLARIFY:
        template = clarify_template or _read_prompt("query_generator_clarify.txt")
    elif mode == Mode.VERIFY:
        template = verify_template or _read_prompt("query_generator_verify.txt")
    else:
        raise ValueError(f"Query Generator has no prompt for mode {mode.value!r}")
    return template.format(history=history_text)


def _extract_question_fallback(response: str) -> Optional[str]:
    """Minimal local fallback if the reward parser is not importable.

    Recognizes:
    - Leading "NO" → returns None
    - YES [QUESTION] <q> [/QUESTION]
    - YES <q?>
    - <question>...</question>
    """
    if not response:
        return None
    text = strip_hidden_thinking(response)
    upper = text.upper()
    if upper.startswith("NO"):
        return None
    m = re.search(r"\[QUESTION\]\s*(.*?)\s*\[/QUESTION\]", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        q = m.group(1).strip()
        if len(q) > 5:
            return q
    m = re.search(r"<question>\s*(.*?)\s*</question>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        q = m.group(1).strip()
        if len(q) > 5:
            return q
    m = re.search(r"YES\s*[:\-]?\s*(.+?\?)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


def _get_extract_question():
    """Prefer the reward parser; fall back to the local minimal parser."""
    try:
        # The external reward module must be on PYTHONPATH.
        from trainer_patch import _extract_question  # type: ignore[import-not-found]
        return _extract_question
    except ImportError:
        return _extract_question_fallback


class QueryGenerator:
    def __init__(
        self,
        client: ChatClient,
        prompt_clarify_filename: str = "query_generator_clarify.txt",
        prompt_verify_filename: str = "query_generator_verify.txt",
    ):
        self.client = client
        self._tmpl_clarify = _read_prompt(prompt_clarify_filename)
        self._tmpl_verify = _read_prompt(prompt_verify_filename)
        self._extract = _get_extract_question()

    def generate(self, history_text: str, mode: Mode) -> QueryGeneratorOutput:
        if mode == Mode.ACT:
            # Caller should not invoke QueryGenerator in ACT mode, but be defensive.
            return QueryGeneratorOutput(raw="NO", question=None, mode_used=mode)

        prompt = render_query_generator_prompt(
            history_text,
            mode,
            clarify_template=self._tmpl_clarify,
            verify_template=self._tmpl_verify,
        )
        messages = [{"role": "user", "content": prompt}]
        # Apply the checkpoint's real context limit here as a final guard. The
        # shared ChatClient also truncates, but the QueryGenerator is served with a
        # shorter window than the Qwen3-8B endpoint and must not inherit the
        # latter's environment-wide budget.
        messages, _ = truncate_chat_to_fit(
            model=self.client.model,
            messages=messages,
            max_context_tokens=int(os.environ.get("PROUR_QUERY_GENERATOR_MAX_CONTEXT_TOKENS", "3160")),
            reserve_completion_tokens=256,
            context_safety_tokens=int(os.environ.get("PROUR_QUERY_GENERATOR_CONTEXT_SAFETY_TOKENS", "128")),
        )
        # Let the QueryGenerator think during evaluation, but keep the downstream
        # question parser operating on the stripped final answer.
        raw = self.client.chat(
            messages,
            temperature=0.0,
            max_tokens=256,
            strip_thinking=False,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        )
        question = self._extract(strip_hidden_thinking(raw))
        return QueryGeneratorOutput(raw=raw, question=question, mode_used=mode)
