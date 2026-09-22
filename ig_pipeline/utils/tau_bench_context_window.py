"""Guardrail: prevent tau-bench tool-calling runs from exceeding model context.

Why this exists
---------------
`tau_bench`'s built-in tool-calling agent appends raw tool observations to the
chat history. Some tool responses are long enough that the next `completion()`
call exceeds the served model's maximum context (40,960 for the Qwen3 setup in
this repo), hard-failing Phase 02b/02 eval runs with ContextWindowExceededError.

We cannot rely on the upstream agent to manage context, so we patch the
`completion` call-sites inside tau-bench to truncate oversized histories
deterministically before sending them to vLLM.

Design constraints
------------------
* Deterministic: same inputs -> same truncation.
* Conservative: prefer trimming tool outputs (role="tool") before dropping turns.
* Local-only: lives in ig_pipeline; does not require modifying the pinned
  `~/workspace/tau-bench` checkout.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_TOKENIZER_LOCK = threading.Lock()
_TOKENIZER_CACHE: dict[str, Any] = {}


def _tokenizer_model_id(model: str) -> str:
    """Map a served model identifier/path to a tokenizer model id.

    Most callers pass HF ids like "Qwen/Qwen3-8B". After training, some code
    paths may pass a filesystem checkpoint path; HF tokenizers can usually load
    from that path, but we fall back to a known-good tokenizer if that fails.
    """
    override = os.environ.get("IG_PIPELINE_TOKENIZER_MODEL")
    return override or model


def _get_tokenizer(model: str):
    # Lazy import so pure unit tests and lint don't require transformers import-time work.
    from transformers import AutoTokenizer

    tok_model = _tokenizer_model_id(model)
    cached = _TOKENIZER_CACHE.get(tok_model)
    if cached is not None:
        return cached
    try:
        tok = AutoTokenizer.from_pretrained(tok_model, trust_remote_code=False)
    except Exception:
        # Fall back to the base Qwen3 tokenizer; it's compatible with the served models in this repo.
        tok_model = "Qwen/Qwen3-8B"
        tok = _TOKENIZER_CACHE.get(tok_model)
        if tok is None:
            tok = AutoTokenizer.from_pretrained(tok_model, trust_remote_code=False)
    _TOKENIZER_CACHE[tok_model] = tok
    return tok


def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a shallow-copied, template-friendly message list."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        mm = dict(m)
        # Some implementations set content=None for tool-calling messages.
        if mm.get("content") is None:
            mm["content"] = ""
        out.append(mm)
    return out


def _count_prompt_tokens(model: str, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> int:
    # vLLM's OpenAI-compatible server formats chat prompts via HF `apply_chat_template`.
    # Using the same tokenizer/template gives us a close-to-exact count.
    if not messages:
        return 0
    with _TOKENIZER_LOCK:
        tok = _get_tokenizer(model)
        ids = tok.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
        )
        return len(ids)


def _truncate_text_to_tokens(model: str, text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    with _TOKENIZER_LOCK:
        tok = _get_tokenizer(model)
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        # Keep head+tail so keys/ids at the bottom of JSON blobs are preserved sometimes.
        head = max_tokens // 2
        tail = max_tokens - head
        kept = ids[:head] + ids[-tail:]
        kept_text = tok.decode(kept, skip_special_tokens=True)
    return f"{kept_text}\n...[TRUNCATED tool output to fit context]...\n"


def _rough_message_tokens(messages: List[Dict[str, Any]]) -> int:
    """Conservatively estimate tokens without importing the HF/torch stack."""
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            total += max(1, (len(content) + 1) // 2)
    return total


def _conservative_prompt_tokens(
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    safety_tokens: int,
) -> int:
    """Bound local chat-template undercounting for tool-call prompts."""
    exact = _count_prompt_tokens(model, messages, tools)
    if not tools or safety_tokens <= 0:
        return exact
    return max(exact, _rough_message_tokens(messages) + safety_tokens)


def truncate_chat_to_fit(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_context_tokens: int = 40960,
    reserve_completion_tokens: int = 1024,
    context_safety_tokens: int = 0,
    per_tool_message_cap_tokens: int = 4096,
) -> Tuple[List[Dict[str, Any]], int]:
    """Return (possibly truncated) messages and the resulting prompt token count.

    Strategy:
    1) Cap each tool message content to `per_tool_message_cap_tokens` tokens.
    2) If still too long, iteratively replace the *oldest* tool messages with a
       short placeholder until under budget.
    3) If there are no tool messages left to shrink, drop the oldest non-system
       turns (keeps the system prompt).
    4) If the history is still too long (e.g., a single oversized user/assistant
       message), truncate the oldest remaining non-system message content.
    """
    budget = max(
        1,
        max_context_tokens - reserve_completion_tokens - context_safety_tokens,
    )
    msgs = _normalize_messages(messages)

    # Pass 1: cap each tool output deterministically.
    for m in msgs:
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and m["content"]:
            # Most tool outputs are comfortably below the cap. Avoid importing
            # transformers/torch for those common requests.
            if len(m["content"]) > per_tool_message_cap_tokens * 4:
                m["content"] = _truncate_text_to_tokens(model, m["content"], per_tool_message_cap_tokens)

    rough_tokens = _rough_message_tokens(msgs)
    # Tool schemas are sent outside the message list but are rendered into the
    # same chat-template prompt. The cheap message-only estimate can therefore
    # undercount a tool-calling request by thousands of tokens. Do an exact
    # tokenizer count whenever tools are present before deciding no truncation
    # is needed.
    # The rough estimate is only a fast path when there is ample headroom. It
    # can undercount chat-template overhead and tokenizer-specific boundaries,
    # which is unsafe for the QueryGenerator's 3,160-token endpoint.
    if rough_tokens <= budget and not tools and max_context_tokens >= 8192:
        return msgs, rough_tokens

    n_tokens = _conservative_prompt_tokens(model, msgs, tools, context_safety_tokens)
    if n_tokens <= budget:
        return msgs, n_tokens

    # Pass 2: remove oldest tool payloads first.
    for _ in range(512):
        if n_tokens <= budget:
            return msgs, n_tokens
        idx = next((i for i, m in enumerate(msgs) if m.get("role") == "tool" and m.get("content")), None)
        if idx is None:
            break
        msgs[idx]["content"] = "[omitted tool output to fit context]"
        n_tokens = _conservative_prompt_tokens(model, msgs, tools, context_safety_tokens)

    # Pass 3: drop oldest non-system messages (keep system prompt at index 0 if present).
    for _ in range(512):
        if n_tokens <= budget:
            return msgs, n_tokens
        if len(msgs) <= 2:
            break
        start = 1 if msgs and msgs[0].get("role") == "system" else 0
        del msgs[start]
        n_tokens = _conservative_prompt_tokens(model, msgs, tools, context_safety_tokens)

    # Pass 4: content-level truncation for the remaining oldest non-system message.
    # This covers cases like the user simulator: short message list but one very
    # long content blob (no tool messages to shrink, can't drop more turns).
    if n_tokens <= budget:
        return msgs, n_tokens
    idx = next((i for i, m in enumerate(msgs) if m.get("role") != "system"), None)
    if idx is None:
        return msgs, n_tokens

    # Approximate how many tokens we can afford for this message's content by
    # allocating the remaining budget after accounting for the other messages.
    # We recompute after truncation to ensure we're under budget.
    other = [m for j, m in enumerate(msgs) if j != idx]
    other_tokens = _conservative_prompt_tokens(model, other, tools, context_safety_tokens)
    allow = max(1, budget - other_tokens - 256)  # keep some slack for template overhead
    content = msgs[idx].get("content") or ""
    if isinstance(content, str) and content:
        # The truncation marker itself consumes tokens. Recompute after each
        # pass and tighten the content budget until the rendered prompt fits.
        for _ in range(8):
            msgs[idx]["content"] = _truncate_text_to_tokens(model, content, allow)
            n_tokens = _conservative_prompt_tokens(model, msgs, tools, context_safety_tokens)
            if n_tokens <= budget:
                break
            allow = max(1, allow - (n_tokens - budget) - 32)
            content = msgs[idx]["content"]
    return msgs, n_tokens


def apply_tau_bench_completion_patch() -> None:
    """Monkey-patch tau-bench's internal `completion` call-sites.

    This patches the module-level `completion` symbol imported with:
        from litellm import completion
    inside:
      - tau_bench.agents.tool_calling_agent
      - tau_bench.envs.user
    """
    import tau_bench.agents.tool_calling_agent as tc_agent
    import tau_bench.envs.user as tb_user

    # Preserve the currently installed call site. The user-simulator temperature
    # wrapper may already be present; always wrap that function rather than
    # replacing it with the original LiteLLM function.
    if not hasattr(tc_agent, "_ig_pipeline_context_original_completion"):
        tc_agent._ig_pipeline_context_original_completion = tc_agent.completion  # type: ignore[attr-defined]
    if not hasattr(tb_user, "_ig_pipeline_context_original_completion"):
        tb_user._ig_pipeline_context_original_completion = tb_user.completion  # type: ignore[attr-defined]

    def _is_timeout_error(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        module = type(exc).__module__.lower()
        text = str(exc).lower()
        return "timeout" in name or "timeout" in module or "timed out" in text

    def _wrap(original):  # type: ignore[no-untyped-def]
        def wrapped(*args, **kwargs):  # type: ignore[no-untyped-def]
            # tau-bench always calls completion(messages=..., model=..., tools=...)
            messages = kwargs.get("messages")
            model = kwargs.get("model") or "Qwen/Qwen3-8B"
            tools = kwargs.get("tools")
            max_completion_tokens = os.environ.get(
                "IG_PIPELINE_TAU_BENCH_MAX_COMPLETION_TOKENS"
            )
            if max_completion_tokens is not None:
                kwargs.setdefault("max_tokens", int(max_completion_tokens))
            kwargs.setdefault(
                "timeout",
                float(os.environ.get("IG_PIPELINE_TAU_BENCH_LITELLM_TIMEOUT_SEC", "300")),
            )
            if isinstance(messages, list) and messages:
                try:
                    truncated, _ = truncate_chat_to_fit(
                        model=model,
                        messages=messages,
                        tools=tools,
                        max_context_tokens=int(os.environ.get("IG_PIPELINE_MAX_CONTEXT_TOKENS", "40960")),
                        reserve_completion_tokens=int(os.environ.get("IG_PIPELINE_RESERVE_COMPLETION_TOKENS", "1024")),
                        context_safety_tokens=int(os.environ.get("IG_PIPELINE_CONTEXT_SAFETY_TOKENS", "0")),
                        per_tool_message_cap_tokens=int(os.environ.get("IG_PIPELINE_TOOL_MSG_CAP_TOKENS", "4096")),
                    )
                    kwargs["messages"] = truncated
                except Exception:
                    # If the guard fails, fall back to the original request; the server will surface a useful error.
                    pass
            max_retries = int(os.environ.get("IG_PIPELINE_TAU_BENCH_TIMEOUT_RETRIES", "2"))
            backoff_sec = float(os.environ.get("IG_PIPELINE_TAU_BENCH_TIMEOUT_BACKOFF_SEC", "5"))
            attempt = 0
            while True:
                try:
                    return original(*args, **kwargs)
                except Exception as exc:
                    if attempt >= max_retries or not _is_timeout_error(exc):
                        raise
                    time.sleep(backoff_sec * (attempt + 1))
                    attempt += 1

        wrapped._ig_pipeline_context_wrapper = True  # type: ignore[attr-defined]
        return wrapped

    tc_agent.completion = _wrap(tc_agent._ig_pipeline_context_original_completion)  # type: ignore[attr-defined]
    tb_user.completion = _wrap(tb_user._ig_pipeline_context_original_completion)  # type: ignore[attr-defined]
