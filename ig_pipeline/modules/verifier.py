"""Verifier: answer a verification query by reasoning with read-only tools.

Bounded inner tool-calling loop. Returns a natural-language answer that either cites
a tool output / computed value / policy snippet, or returns exactly "insufficient evidence".

PMI integrity (proposal §1): parameters are frozen — no gradients from the QueryGenerator's
reward flow through the Verifier. Tool outputs are the source of G*-conditional
information, not the model's free generation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from ig_pipeline.llm_client import ChatClient
from ig_pipeline.modules.tool_catalog import ToolCatalog

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
INSUFFICIENT = "insufficient evidence"


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


class Verifier:
    def __init__(
        self,
        client: ChatClient,
        catalog: ToolCatalog,
        system_prompt_filename: str = "verifier_system.txt",
        max_inner_steps: int = 4,
        policy_text: str = "",
        policy_max_chars: int = 6000,
    ):
        """
        Args:
            policy_text: domain policy / wiki text (e.g., `env.wiki`). Threaded into
                the system prompt so the Verifier can satisfy citation rule (c) —
                "A direct quote of a policy snippet". Empty string means no policy
                available; the model can still ground via tool calls and computation.
            policy_max_chars: truncate `policy_text` to this many characters to
                keep the system prompt within context. τ-bench retail/airline wikis
                are ~3–6K chars, so 6000 covers them.
        """
        self.client = client
        self.catalog = catalog
        self._system_template = _read_prompt(system_prompt_filename)
        self.max_inner_steps = max_inner_steps
        self.policy_text = (policy_text or "")[:policy_max_chars]

    def answer(self, question: str, history_text: str) -> str:
        """Return a grounded answer or `"insufficient evidence"`."""
        system_prompt = self._system_template.format(
            policy=self.policy_text or "(no policy provided)",
            history=history_text,
            question=question,
            max_steps=self.max_inner_steps,
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        tools = self.catalog.read_only_tools_info
        called_tool_names: List[str] = []
        called_tool_outputs: List[str] = []

        for _ in range(self.max_inner_steps):
            resp_msg = self.client.chat_with_tools(messages, tools=tools, temperature=0.0)
            messages.append(_trim_assistant_message(resp_msg))

            # Match the one-call assistant message retained in history. Sending
            # results for discarded tool calls would create invalid chat
            # history at the following vLLM request.
            tool_calls = (resp_msg.get("tool_calls") or [])[:1]
            if not tool_calls:
                content = resp_msg.get("content") or ""
                # Final answer turn.
                answer = content.strip()
                if not answer:
                    return INSUFFICIENT
                if answer == INSUFFICIENT:
                    return INSUFFICIENT
                if _is_grounded_answer(
                    answer,
                    history_text=history_text,
                    policy_text=self.policy_text,
                    called_tool_names=called_tool_names,
                    called_tool_outputs=called_tool_outputs,
                ):
                    return answer
                return INSUFFICIENT

            # Execute each tool call (safety: read-only assert inside catalog.invoke).
            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                if name:
                    called_tool_names.append(str(name))
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (TypeError, json.JSONDecodeError):
                    args = {}
                try:
                    tool_output = self.catalog.invoke(name, **args)
                except PermissionError:
                    tool_output = (
                        f"ERROR: tool {name!r} is not in the read-only whitelist; refused."
                    )
                except Exception as exc:  # tool dispatch errors should be visible to the model
                    tool_output = f"ERROR: {exc}"
                called_tool_outputs.append(str(tool_output))
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": name,
                    "content": str(tool_output),
                })

        # Exhausted inner steps without a final non-tool response.
        return INSUFFICIENT


def _trim_assistant_message(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only OpenAI-standard fields the chat API will accept on re-send."""
    out: Dict[str, Any] = {"role": "assistant"}
    if msg.get("content") is not None:
        out["content"] = msg["content"]
    if msg.get("tool_calls"):
        # Keep only one tool_call to match τ-bench's pattern.
        out["tool_calls"] = msg["tool_calls"][:1]
    return out


def _is_grounded_answer(
    answer: str,
    *,
    history_text: str,
    policy_text: str,
    called_tool_names: List[str],
    called_tool_outputs: List[str],
) -> bool:
    """Heuristic groundedness enforcement.

    The Verifier prompt *requests* grounded evidence, but we also harden it here so
    evaluation doesn't silently accept free-form, ungrounded text.

    Accept if either:
      1) The Verifier called at least one tool AND mentions at least one called tool name.
      2) The Verifier includes a direct quote (double-quoted substring) that appears in
         the provided policy or the rendered history transcript.
    """
    text = (answer or "").strip()
    if not text:
        return False

    # Case 1: tool evidence cited AND value-backed (not just a tool name mention).
    if called_tool_names:
        lower = text.lower()
        if any(name and name.lower() in lower for name in called_tool_names):
            if _answer_mentions_any_tool_value(text, called_tool_outputs):
                return True

    # Case 2: direct quote from policy or history.
    import re

    quoted = re.findall(r"\"([^\"]{8,})\"", text)
    if not quoted:
        return False
    policy = policy_text or ""
    hist = history_text or ""
    for q in quoted:
        if q in policy or q in hist:
            return True
    return False


def _answer_mentions_any_tool_value(answer: str, tool_outputs: List[str]) -> bool:
    """Return True if `answer` contains a value that appears in any tool output.

    Accept either:
      - a scalar leaf extracted from JSON tool outputs, or
      - a sufficiently-long raw substring from non-JSON tool output.
    """
    ans = (answer or "").lower()
    for out in tool_outputs:
        s = (out or "").strip()
        if not s:
            continue
        # Try JSON leaf extraction.
        try:
            obj = json.loads(s)
        except Exception:
            obj = None
        if obj is not None:
            for leaf in _json_scalar_leaves(obj):
                if leaf and leaf.lower() in ans:
                    return True
            continue
        # Raw substring fallback:
        # - long outputs: require a sufficiently-long prefix match to reduce accidental matches
        # - short outputs (e.g., "ok", "order"): require exact substring presence
        if len(s) < 12:
            if s.lower() in ans:
                return True
            continue
        snippet = s[:64]
        if snippet.lower() in ans:
            return True
    return False


def _json_scalar_leaves(obj: Any) -> List[str]:
    leaves: List[str] = []
    if obj is None:
        return leaves
    if isinstance(obj, (str, int, float, bool)):
        leaves.append(str(obj))
        return leaves
    if isinstance(obj, list):
        for it in obj:
            leaves.extend(_json_scalar_leaves(it))
        return leaves
    if isinstance(obj, dict):
        for v in obj.values():
            leaves.extend(_json_scalar_leaves(v))
        return leaves
    return leaves
