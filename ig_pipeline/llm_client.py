"""Thin wrappers around OpenAI-compatible vLLM endpoints.

Three primitives are exposed:
- ChatClient.chat()                -> str       : plain chat completion
- ChatClient.chat_with_tools()     -> dict      : chat completion with tool-calling
- LogProbScorer.score_completion() -> float     : sum-logprob of a continuation given a prompt

Networking is delegated to the `openai` SDK, which speaks to vLLM's OpenAI-compatible HTTP API.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence
from urllib.parse import urlparse, urlunparse

from ig_pipeline.utils.history import strip_hidden_thinking
from ig_pipeline.utils.tau_bench_context_window import (
    _get_tokenizer as _get_local_tokenizer,
)
from ig_pipeline.utils.tau_bench_context_window import (
    truncate_chat_to_fit,
)

try:  # openai is required at runtime; tests can mock the client
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)
_COMPLETION_TOKEN_COUNT_CACHE: Dict[tuple[str, str], int] = {}
_COMPLETION_TOKEN_COUNT_LOCK = threading.Lock()
_DEFAULT_LOGPROB_BATCH_SIZE = int(os.environ.get("IG_PIPELINE_LOGPROB_MAX_BATCH_SIZE", "4"))
_ALLOWED_MESSAGE_KEYS = {"role", "content", "name", "tool_calls", "tool_call_id", "function_call"}


def _default_timeout_sec() -> float:
    """Return the default OpenAI SDK timeout for local vLLM calls.

    We keep this configurable via environment so long-context evaluation can
    tolerate slower responses without hard-coding a single global value.
    """

    return float(
        os.environ.get(
            "IG_PIPELINE_OPENAI_TIMEOUT_SEC",
            os.environ.get("IG_PIPELINE_TAU_BENCH_LITELLM_TIMEOUT_SEC", "600"),
        )
    )


def _thinking_enabled() -> bool:
    value = os.environ.get("IG_PIPELINE_ENABLE_THINKING", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _completion_token_param(base_url: str, model: str) -> str:
    """Pick the completion-length field supported by the target endpoint.

    OpenAI's newer reasoning models use `max_completion_tokens` while the
    local vLLM/Qwen endpoints in this repo still expect `max_tokens`.
    """
    parsed = urlparse(base_url)
    host = (parsed.netloc or "").lower()
    model_name = model.lower()
    if "api.openai.com" in host or model_name.startswith("gpt-"):
        return "max_completion_tokens"
    return "max_tokens"


def _sanitize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sanitized: List[Dict[str, Any]] = []
    for msg in messages:
        mm = {k: v for k, v in msg.items() if k in _ALLOWED_MESSAGE_KEYS}
        content = mm.get("content")
        if isinstance(content, str):
            mm["content"] = strip_hidden_thinking(content)
        sanitized.append(mm)
    return sanitized


def _truncate_messages(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]] | None = None,
    max_tokens: int = 1024,
) -> List[Dict[str, Any]]:
    model_name = model.lower()
    if model_name.startswith("gpt-"):
        # OpenAI-hosted models do not use the local HF tokenizer path. The
        # calibration annotator prompts are short enough that we can send them
        # through unchanged and let the API enforce its own context limits.
        return messages
    max_context_tokens = int(os.environ.get("IG_PIPELINE_MAX_CONTEXT_TOKENS", "40960"))
    # The trained QueryGenerator is served with a shorter context window than the
    # shared Qwen3-8B endpoint. Keep its prompt within the server's real limit.
    if "1.7b" in model_name:
        max_context_tokens = min(
            max_context_tokens,
            int(os.environ.get("IG_PIPELINE_QUERY_GENERATOR_MAX_CONTEXT_TOKENS", "3160")),
        )
    context_safety_tokens = int(os.environ.get("IG_PIPELINE_CONTEXT_SAFETY_TOKENS", "0"))
    # Tool-schema undercount protection is for tool-calling prompts; applying
    # it to plain QueryGenerator prompts would discard most of the dialogue history.
    if not tools:
        context_safety_tokens = 0
    truncated, _ = truncate_chat_to_fit(
        model=model,
        messages=messages,
        tools=tools,
        max_context_tokens=max_context_tokens,
        reserve_completion_tokens=max_tokens,
        context_safety_tokens=context_safety_tokens,
        per_tool_message_cap_tokens=int(os.environ.get("IG_PIPELINE_TOOL_MSG_CAP_TOKENS", "4096")),
    )
    return truncated


def _prepare_extra_body(
    overrides: Dict[str, Any],
    *,
    allow_thinking_override: bool = True,
) -> Dict[str, Any]:
    """Merge caller overrides with the repo-wide thinking default.

    If `IG_PIPELINE_ENABLE_THINKING` is set, propagate its boolean value
    explicitly. This matters for Qwen3: omitting the field enables hidden
    reasoning by default, which is not part of the evaluation decode protocol.
    A caller-supplied `chat_template_kwargs.enable_thinking` still wins.
    """
    extra_body = dict(overrides.get("extra_body") or {})
    chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
    explicit_enable_thinking = chat_template_kwargs.get("enable_thinking")

    if explicit_enable_thinking is None:
        if allow_thinking_override and "IG_PIPELINE_ENABLE_THINKING" in os.environ:
            chat_template_kwargs["enable_thinking"] = _thinking_enabled()
    else:
        chat_template_kwargs["enable_thinking"] = bool(explicit_enable_thinking)

    if chat_template_kwargs:
        extra_body["chat_template_kwargs"] = chat_template_kwargs
    return extra_body


@dataclass
class ChatClient:
    """Wraps an OpenAI-compatible chat endpoint (vLLM)."""

    model: str
    base_url: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float | None = None

    def __post_init__(self) -> None:
        if OpenAI is None:
            raise ImportError("openai package is required for ChatClient")
        if self.timeout is None:
            self.timeout = _default_timeout_sec()
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        strip_thinking: bool = True,
        **overrides: Any,
    ) -> str:
        """Return the assistant content of a non-tool chat call.

        By default we strip hidden reasoning before returning text, which keeps
        the existing caller behavior unchanged. Callers that need the raw model
        output, including <think> blocks, can pass `strip_thinking=False`.
        """
        if messages:
            messages = _sanitize_messages(messages)
            messages = _truncate_messages(
                model=self.model,
                messages=messages,
                max_tokens=int(overrides.get("max_tokens", self.max_tokens)),
            )
        completion_param = _completion_token_param(getattr(self, "base_url", ""), self.model)
        completion_tokens = overrides.get("max_tokens", self.max_tokens)
        params: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": overrides.get("temperature", self.temperature),
            completion_param: completion_tokens,
        }
        if "top_p" in overrides:
            params["top_p"] = overrides["top_p"]
        if "stop" in overrides:
            params["stop"] = overrides["stop"]
        if overrides.get("seed") is not None:
            params["seed"] = overrides["seed"]
        extra_body = _prepare_extra_body(overrides)
        if extra_body:
            params["extra_body"] = extra_body
        res = self._client.chat.completions.create(**params)
        content = res.choices[0].message.content or ""
        return strip_hidden_thinking(content) if strip_thinking else content

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        **overrides: Any,
    ) -> Dict[str, Any]:
        """Return the raw assistant message dict (may contain `tool_calls`)."""
        if messages:
            messages = _sanitize_messages(messages)
            messages = _truncate_messages(
                model=self.model,
                messages=messages,
                tools=tools,
                max_tokens=int(overrides.get("max_tokens", self.max_tokens)),
            )
        completion_param = _completion_token_param(getattr(self, "base_url", ""), self.model)
        completion_tokens = overrides.get("max_tokens", self.max_tokens)
        params: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "temperature": overrides.get("temperature", self.temperature),
            completion_param: completion_tokens,
        }
        if "tool_choice" in overrides:
            params["tool_choice"] = overrides["tool_choice"]
        extra_body = _prepare_extra_body(overrides)
        if extra_body:
            params["extra_body"] = extra_body
        res = self._client.chat.completions.create(**params)
        msg = res.choices[0].message
        dumped = msg.model_dump()
        if isinstance(dumped.get("content"), str):
            dumped["content"] = strip_hidden_thinking(dumped["content"])
        return dumped


@dataclass
class LogProbScorer:
    """Score completions via vLLM's `prompt_logprobs` extension.

    Used by the Decomposer to obtain log P(<tool>{name}</tool> | h_t, g_k) for each tool
    in the catalog, then softmax across tools to get a per-goal action distribution.

    vLLM exposes per-prompt-token logprobs via `extra_body={"prompt_logprobs": 1}` on
    the legacy completions endpoint, with the *combined* prompt passed in `prompt`
    and `max_tokens=0`. Each returned `prompt_logprobs` entry gives the actual token id
    and its logprob — we sum logprobs over the continuation token span to get the
    sequence-level logprob of the completion given the prompt.
    """

    model: str
    base_url: str
    api_key: str = "EMPTY"
    timeout: float | None = None
    # Prompt logprobs materialize a distribution over the full vocabulary for
    # every prompt token. Keep batches small by default so long full-history
    # prompts do not exhaust the vLLM worker mid-eval, but still allow modest
    # batching for the short tool-name completions used by the Decomposer.
    max_batch_size: int = _DEFAULT_LOGPROB_BATCH_SIZE

    def __post_init__(self) -> None:
        if OpenAI is None:
            raise ImportError("openai package is required for LogProbScorer")
        if self.timeout is None:
            self.timeout = _default_timeout_sec()
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)

    def score_completion(self, prompt: str, completion: str) -> float:
        """Return sum-logprob of `completion` tokens conditioned on `prompt`.

        The implementation shares the same logic as `score_completions()` so the
        single-example and batched code paths stay identical.
        """
        return self.score_completions([prompt], [completion])[0]

    def score_completions(self, prompts: Sequence[str], completions: Sequence[str]) -> List[float]:
        """Batch version of `score_completion`.

        This sends one OpenAI/vLLM request for many prompt/completion pairs, then
        extracts the per-choice logprob sum using the same tail-slicing logic as the
        single-example path.
        """
        prompts = list(prompts)
        completions = list(completions)
        if len(prompts) != len(completions):
            raise ValueError(
                f"prompts ({len(prompts)}) and completions ({len(completions)}) length mismatch"
            )
        if not prompts:
            return []

        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")
        if len(prompts) > self.max_batch_size:
            # prompt_logprobs materializes logits for every prompt token.  A
            # large list of long prompts can exhaust the model GPU even when
            # each individual pair fits, so bound the request size here.
            scores: List[float] = []
            for start in range(0, len(prompts), self.max_batch_size):
                end = start + self.max_batch_size
                scores.extend(self.score_completions(prompts[start:end], completions[start:end]))
            return scores

        full_texts = [p + c for p, c in zip(prompts, completions, strict=True)]
        res = self._client.completions.create(
            model=self.model,
            prompt=full_texts,
            max_tokens=0,
            echo=True,
            logprobs=1,
            extra_body={"prompt_logprobs": 1},
        )
        choices = list(getattr(res, "choices", []) or [])
        if len(choices) != len(full_texts):
            raise RuntimeError(
                f"Endpoint returned {len(choices)} choices for {len(full_texts)} prompts"
            )

        # vLLM preserves input order in practice, but sort by index so the caller
        # gets stable results even if the backend returns choices out of order.
        indexed_choices: Dict[int, Any] = {}
        for pos, choice in enumerate(choices):
            choice_index = getattr(choice, "index", pos)
            indexed_choices[int(choice_index)] = choice

        scores: List[float] = []
        for idx, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
            choice = indexed_choices.get(idx)
            if choice is None:
                raise RuntimeError(f"Missing completion choice for index {idx}")
            scores.append(self._score_choice(choice, res, prompt, completion))
        return scores

    def _score_choice(self, choice: Any, res: Any, prompt: str, completion: str) -> float:
        """Extract the logprob sum for one completion choice."""
        # Try vLLM's prompt_logprobs field first (richer); fall back to logprobs.token_logprobs.
        plp = getattr(choice, "prompt_logprobs", None)
        if plp is None and hasattr(res, "prompt_logprobs"):
            plp = res.prompt_logprobs  # some vLLM versions surface it at the top level
        if plp is not None:
            # plp is a list, one entry per token in the full prompt.
            # The first token has no preceding context → None entry.
            # We need to count how many tokens the completion spans.
            n_completion = _approx_completion_token_count(self._client, self.model, prompt, completion)
            tail = plp[-n_completion:]
            total = 0.0
            for entry in tail:
                if entry is None:
                    continue
                # vLLM returns {token_id: {"logprob": float, "rank": int, ...}, ...}
                # The sampled-token logprob is the one whose token_id equals the actual token.
                # In practice there's typically one entry per position; take its logprob.
                if isinstance(entry, dict):
                    # vLLM prompt_logprobs stores the sampled prompt token first.
                    chosen = _prompt_entry_logprob(entry)
                    if chosen is not None:
                        total += float(chosen)
                else:
                    total += float(entry)
            return total

        # Fallback path: classic `logprobs.token_logprobs` (echo mode).
        logprobs_obj = choice.logprobs
        if logprobs_obj is None or not getattr(logprobs_obj, "token_logprobs", None):
            raise RuntimeError(
                "Endpoint returned no prompt_logprobs and no echo-mode token_logprobs; "
                "ensure vLLM is launched with logprobs support."
            )
        n_completion = _approx_completion_token_count(self._client, self.model, prompt, completion)
        tail = logprobs_obj.token_logprobs[-n_completion:]
        total = 0.0
        for lp in tail:
            if lp is None:
                continue
            total += float(lp)
        return total


def _approx_completion_token_count(client: Any, model: str, prompt: str, completion: str) -> int:
    """Estimate token count of `completion` in this model's tokenizer.

    Prefer vLLM's `/tokenize` endpoint so evaluation workers do not import the
    heavyweight local transformers/torch stack just to count a short tool span.
    Fall back to the local tokenizer and then a character heuristic if the
    endpoint is unavailable.
    """
    cache_key = (model, completion)
    with _COMPLETION_TOKEN_COUNT_LOCK:
        cached = _COMPLETION_TOKEN_COUNT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Use the served tokenizer first. The completion token count must be
    # computed as a prompt-length difference because token boundaries can
    # depend on the preceding prompt.
    try:
        base = client.base_url if hasattr(client, "base_url") else None
        if base is None:
            raise RuntimeError("no base_url accessible")
        import httpx  # type: ignore[import-not-found]

        with httpx.Client(timeout=10.0) as h:
            urls = [_tokenize_url(str(base)), str(base).rstrip("/") + "/tokenize"]
            seen: set[str] = set()
            for url in urls:
                if url in seen:
                    continue
                seen.add(url)
                r_full = h.post(url, json={"model": model, "prompt": prompt + completion})
                r_pmt = h.post(url, json={"model": model, "prompt": prompt})
                if r_full.status_code == 200 and r_pmt.status_code == 200:
                    full = r_full.json().get("tokens", r_full.json().get("count", 0))
                    pmt = r_pmt.json().get("tokens", r_pmt.json().get("count", 0))
                    full_len = len(full) if isinstance(full, list) else int(full)
                    pmt_len = len(pmt) if isinstance(pmt, list) else int(pmt)
                    diff = full_len - pmt_len
                    if diff > 0:
                        with _COMPLETION_TOKEN_COUNT_LOCK:
                            _COMPLETION_TOKEN_COUNT_CACHE[cache_key] = diff
                        return diff
    except Exception:
        pass

    try:
        tok = _get_local_tokenizer(model)
        # Completion strings in this code path are short and context-stable
        # (tool names or one-token continuations), so counting them directly is
        # equivalent to the prompt-diff count used above.
        count = len(tok.encode(completion, add_special_tokens=False))
        if count > 0:
            with _COMPLETION_TOKEN_COUNT_LOCK:
                _COMPLETION_TOKEN_COUNT_CACHE[cache_key] = count
            return count
    except Exception:
        pass

    # Heuristic fallback: characters / 3.5 (Qwen tokenizer averages around there for ASCII).
    count = max(1, int(round(len(completion) / 3.5)))
    with _COMPLETION_TOKEN_COUNT_LOCK:
        _COMPLETION_TOKEN_COUNT_CACHE[cache_key] = count
    return count


def _tokenize_url(base_url: str) -> str:
    """Build the vLLM tokenization route from an OpenAI-compatible base URL.

    OpenAI-compatible clients are usually configured with `/v1` suffix
    (e.g., `http://localhost:18000/v1`), but vLLM's tokenize route lives at
    `/tokenize` on the root app.
    """

    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    new_path = f"{path}/tokenize" if path else "/tokenize"
    return urlunparse(parsed._replace(path=new_path, params="", query="", fragment=""))


def _prompt_entry_logprob(entry: Any) -> float | None:
    """Extract the prompt token logprob from one prompt_logprobs entry.

    vLLM puts the sampled prompt token as the first entry for each position.
    That token may not be rank-1, so ranking metadata is not reliable here.
    """

    if isinstance(entry, dict):
        first = next(iter(entry.values()), None)
    elif isinstance(entry, list) and entry:
        first = entry[0]
    else:
        first = entry

    if first is None:
        return None
    if isinstance(first, dict):
        value = first.get("logprob")
        return float(value) if value is not None else None
    try:
        return float(first)
    except (TypeError, ValueError):
        return None
