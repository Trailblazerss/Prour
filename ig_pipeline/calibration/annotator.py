"""LLM-based uncertainty annotator used for calibration labels.

`build_calibration_set.py` renders τ-bench decision prefixes and asks a
separate annotator model to classify the uncertainty family at each point.
The annotator is intentionally configurable so calibration can use a stronger
judge model than the agent under evaluation.

The public contract is small: any callable matching
`annotate(history_text: str) -> str | None` and returning one of the three
unambiguous families can be plugged in. The calibration loader can still read
legacy `mixed` / `unclear` files, but the new annotation path is intentionally
three-way only.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from ig_pipeline.llm_client import ChatClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

# Output labels we accept for the new calibration path.
_VALID_LABELS = {"epistemic", "aleatoric", "no_uncertainty"}


def _read_prompt(name: str = "uncertainty_annotator.txt") -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _parse_label(raw: str) -> Optional[str]:
    """Extract a family label from the annotator's response. Robust to extra
    whitespace, surrounding punctuation, or a one-line explanation prefix."""
    if not raw:
        return None
    # Lower, strip, take the first word-ish token.
    text = raw.strip().lower()
    # Try exact match on the whole stripped string first.
    if text in _VALID_LABELS:
        return text
    # Try the first token after stripping leading punctuation.
    m = re.search(r"\b(epistemic|aleatoric|no_uncertainty)\b", text)
    if m:
        return m.group(1)
    return None


def _default_temperature(client: ChatClient) -> float:
    """Use deterministic decoding for calibration labels."""
    return 0.0


def _default_reasoning_effort() -> str:
    """Reasoning effort for OpenAI-hosted GPT annotators."""
    return os.environ.get("IG_PIPELINE_CALIBRATION_ANNOTATOR_REASONING_EFFORT", "medium").strip() or "medium"


def _use_responses_api(client: ChatClient) -> bool:
    """Prefer Responses API for OpenAI-hosted GPT models."""
    model = str(getattr(client, "model", "")).lower()
    base_url = str(getattr(client, "base_url", "")).lower()
    host = urlparse(base_url).netloc.lower()
    return "api.openai.com" in host and model.startswith("gpt-")


def _response_output_text(response: object) -> str:
    """Extract the text payload from a Responses API result."""
    text = getattr(response, "output_text", None)
    if isinstance(text, str):
        return text
    return ""


class UncertaintyAnnotator:
    def __init__(
        self,
        client: ChatClient,
        prompt_filename: str = "uncertainty_annotator.txt",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ):
        self.client = client
        self._template = _read_prompt(prompt_filename)
        self.max_tokens = max_tokens if max_tokens is not None else getattr(client, "max_tokens", 128)
        self.temperature = temperature

    def annotate(self, history_text: str) -> Optional[str]:
        """Return the inferred uncertainty family or None on parse failure."""
        prompt = self._template.format(history=history_text)
        try:
            if _use_responses_api(self.client):
                raw = _response_output_text(
                    self.client._client.responses.create(  # type: ignore[attr-defined]
                        model=self.client.model,
                        input=prompt,
                        reasoning={"effort": _default_reasoning_effort()},
                        max_output_tokens=self.max_tokens,
                    )
                )
            else:
                temperature = self.temperature if self.temperature is not None else _default_temperature(self.client)
                raw = self.client.chat(
                    [{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=self.max_tokens,
                )
        except Exception as exc:
            logger.warning("annotator call failed: %s", exc)
            return None
        return _parse_label(raw)
