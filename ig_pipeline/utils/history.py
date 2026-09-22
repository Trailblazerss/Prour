"""Canonical serialization of a τ-bench dialogue history.

The same serialization is used for:
- prompt construction (Decomposer, QueryGenerator, Verifier)
- cache key hashing
- training-instance `history_text` field

A τ-bench history is a list of OpenAI chat messages (role ∈ {system, user, assistant, tool}).
We render it as a compact transcript with role labels and tool-call signatures so that
small LLMs can read it without exploding the context.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

ROLE_LABELS = {
    "system": "System",
    "user": "User",
    "assistant": "Agent",
    "tool": "Tool",
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_DANGLING_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)


def strip_hidden_thinking(text: Any) -> str:
    """Remove Qwen hidden-reasoning wrappers from visible prompt text."""
    cleaned = str(text or "")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _THINK_DANGLING_RE.sub("", cleaned)
    return cleaned.strip()


def render_message(msg: Dict[str, Any]) -> str:
    role = msg.get("role", "?")
    label = ROLE_LABELS.get(role, role.capitalize())
    content = strip_hidden_thinking(msg.get("content") or "")

    # Tool-call assistant messages
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        # Render each tool call as "<tool_name>(<args>)"
        parts = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "?")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (TypeError, json.JSONDecodeError):
                args = fn.get("arguments")
            parts.append(f"{name}({json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else args})")
        body = "; ".join(parts)
        if content:
            return f"{label} [tool_call]: {content} -> {body}"
        return f"{label} [tool_call]: {body}"

    # Tool-result messages
    if role == "tool":
        name = msg.get("name", "?")
        if not content:
            return ""
        return f"{label}[{name}]: {content}"

    if not content:
        return ""
    return f"{label}: {content}"


def render_history(messages: List[Dict[str, Any]], *, drop_system: bool = True, max_chars: int = 8000) -> str:
    """Render a chat-message list to a compact transcript suitable for LLM prompts.

    The system prompt (which usually contains the τ-bench wiki — verbose) is dropped
    by default; pass `drop_system=False` to keep it.
    """
    pieces: List[str] = []
    for msg in messages:
        if drop_system and msg.get("role") == "system":
            continue
        rendered = render_message(msg)
        if rendered:
            pieces.append(rendered)
    transcript = "\n".join(pieces)
    if len(transcript) > max_chars:
        # Truncate from the front (keep most recent context).
        transcript = "... [truncated earlier history] ...\n" + transcript[-max_chars:]
    return transcript
