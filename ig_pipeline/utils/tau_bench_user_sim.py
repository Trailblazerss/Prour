"""Configure tau-bench's LLM user simulator for reproducible local evaluation."""

from __future__ import annotations

import os
from typing import Any, Callable

from ig_pipeline.utils.history import strip_hidden_thinking


def _thinking_enabled() -> bool:
    value = os.environ.get("IG_PIPELINE_ENABLE_THINKING", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        mm = dict(msg)
        content = mm.get("content")
        if isinstance(content, str):
            mm["content"] = strip_hidden_thinking(content)
        sanitized.append(mm)
    return sanitized


def configure_user_sim_generation(
    *,
    temperature: float,
    seed: int | None,
    enable_thinking: bool | None = None,
) -> None:
    """Patch tau-bench's user-simulator completion call with declared sampling args.

    Upstream tau-bench does not expose user-simulator sampling parameters through
    ``RunConfig``. The pipeline uses this narrow adapter so that its documented
    decoding protocol applies to the simulated user as well as the agent.
    """
    from tau_bench.envs import user as user_module

    # Wrap the current call site so this composes with the context-window and
    # timeout wrapper. Child task processes install those wrappers first.
    original: Callable[..., Any] = user_module.completion

    def configured_completion(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("temperature", temperature)
        if seed is not None:
            kwargs.setdefault("seed", seed)
        max_completion_tokens = os.environ.get(
            "IG_PIPELINE_TAU_BENCH_MAX_COMPLETION_TOKENS"
        )
        if max_completion_tokens is not None:
            kwargs.setdefault("max_tokens", int(max_completion_tokens))
        # τ-bench user turns are meant to be one visible line. A hard newline
        # stop keeps the simulated customer from drifting into long hidden
        # reasoning traces on Qwen3 and makes evaluation latency stable.
        kwargs.setdefault("stop", ["\n"])
        extra_body = dict(kwargs.get("extra_body") or {})
        chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
        if enable_thinking is not None:
            chat_template_kwargs["enable_thinking"] = bool(enable_thinking)
        elif "IG_PIPELINE_ENABLE_THINKING" in os.environ:
            chat_template_kwargs["enable_thinking"] = _thinking_enabled()
        if chat_template_kwargs:
            extra_body["chat_template_kwargs"] = chat_template_kwargs
        # Guardrail: user-sim histories can exceed the served model context due to
        # long agent messages or tool outputs echoed back; truncate deterministically.
        try:
            from ig_pipeline.utils.tau_bench_context_window import truncate_chat_to_fit

            messages = kwargs.get("messages")
            model = kwargs.get("model") or "Qwen/Qwen3-8B"
            if isinstance(messages, list) and messages:
                messages = _sanitize_messages(messages)
                truncated, _ = truncate_chat_to_fit(
                    model=str(model),
                    messages=messages,
                    tools=None,
                    max_context_tokens=int(os.environ.get("IG_PIPELINE_MAX_CONTEXT_TOKENS", "40960")),
                    reserve_completion_tokens=int(os.environ.get("IG_PIPELINE_RESERVE_COMPLETION_TOKENS", "1024")),
                    per_tool_message_cap_tokens=int(os.environ.get("IG_PIPELINE_TOOL_MSG_CAP_TOKENS", "4096")),
                )
                kwargs["messages"] = truncated
        except Exception:
            pass
        if extra_body:
            kwargs["extra_body"] = extra_body
        res = original(*args, **kwargs)
        try:
            message = res.choices[0].message
            if isinstance(message.content, str):
                message.content = strip_hidden_thinking(message.content)
        except Exception:
            pass
        return res

    configured_completion._ig_pipeline_user_sim_wrapper = True  # type: ignore[attr-defined]
    user_module.completion = configured_completion
