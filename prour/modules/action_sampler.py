"""Sample and validate structured next-action candidates for uncertainty estimation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from prour.llm_client import ChatClient
from prour.modules.tool_catalog import ToolCatalog
from prour.utils.history import strip_hidden_thinking

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
RESPOND_ACTION_NAME = "respond"


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _strict_json_loads(text: str) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number: {value}")

    def reject_duplicate_keys(pairs: List[tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(
        text,
        parse_constant=reject_constant,
        object_pairs_hook=reject_duplicate_keys,
    )


def canonicalize_action(tool: str, arguments: Mapping[str, Any]) -> str:
    """Return the stable JSON representation used for deduplication and scoring."""
    normalized_arguments = json.loads(
        json.dumps(
            dict(arguments),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return json.dumps(
        {"tool": tool, "arguments": normalized_arguments},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def action_tool_name(action: str) -> str:
    """Read a tool name from a canonical action, returning an empty string if invalid."""
    try:
        parsed = json.loads(action)
    except (TypeError, json.JSONDecodeError):
        return ""
    if not isinstance(parsed, dict):
        return ""
    tool = parsed.get("tool")
    return tool if isinstance(tool, str) else ""


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _conforms(value: Any, schema: Mapping[str, Any]) -> bool:
    """Validate the JSON-Schema subset used by the benchmark tool definitions."""
    if "const" in schema and value != schema["const"]:
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if "anyOf" in schema and not any(_conforms(value, branch) for branch in schema["anyOf"]):
        return False
    if "oneOf" in schema and sum(_conforms(value, branch) for branch in schema["oneOf"]) != 1:
        return False
    if "allOf" in schema and not all(_conforms(value, branch) for branch in schema["allOf"]):
        return False

    expected = schema.get("type")
    if isinstance(expected, list):
        if not any(_matches_type(value, kind) for kind in expected):
            return False
    elif isinstance(expected, str) and not _matches_type(value, expected):
        return False

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            return False
        if any(name not in value for name in required):
            return False
        # Tool calls must not contain undeclared arguments, even when the source
        # schema omits ``additionalProperties: false``.
        if any(name not in properties for name in value):
            return False
        return all(_conforms(item, properties[name]) for name, item in value.items())

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return all(_conforms(item, schema["items"]) for item in value)
    return True


class ActionSampler:
    """Independently sample strict, schema-valid actions conditioned on one goal."""

    def __init__(
        self,
        client: ChatClient,
        catalog: ToolCatalog,
        prompt_filename: str = "candidate_action_sampler.txt",
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        seed: Optional[int] = None,
    ):
        self.client = client
        self.catalog = catalog
        self.prompt_filename = prompt_filename
        self._template = _read_prompt(prompt_filename)
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.seed = seed
        self._schemas = self._schema_by_name()

    def tools_with_schemas(self) -> str:
        tools = list(self.catalog.tools_info)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": RESPOND_ACTION_NAME,
                    "description": "Answer the user without calling an environment tool.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            }
        )
        return json.dumps(tools, ensure_ascii=False, sort_keys=True, indent=2)

    def sample(self, history_text: str, goal: str, L: int = 4, *, seed_offset: int = 0) -> List[str]:
        """Make L independent calls and return only valid canonical actions.

        Invalid generations are discarded without replacement, as specified by
        the uncertainty-estimation protocol.
        """
        prompt = self._template.format(
            goal=goal,
            history=history_text,
            tools_with_schemas=self.tools_with_schemas(),
        )
        messages = [{"role": "user", "content": prompt}]
        actions: List[str] = []
        for sample_idx in range(L):
            call_seed = None if self.seed is None else self.seed + seed_offset + sample_idx
            raw = self.client.chat(
                messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                seed=call_seed,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            action = self._parse_and_validate(raw)
            if action is not None:
                actions.append(action)
        return actions

    def _schema_by_name(self) -> Dict[str, Mapping[str, Any]]:
        schemas: Dict[str, Mapping[str, Any]] = {}
        for tool_info in self.catalog.tools_info:
            function = tool_info.get("function") or {}
            name = function.get("name")
            parameters = function.get("parameters") or {"type": "object", "properties": {}}
            if isinstance(name, str) and isinstance(parameters, dict):
                schemas[name] = parameters
        schemas[RESPOND_ACTION_NAME] = {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }
        return schemas

    def _parse_and_validate(self, raw: str) -> Optional[str]:
        text = strip_hidden_thinking(raw).strip()
        try:
            parsed = _strict_json_loads(text)
        except (TypeError, ValueError):
            return None
        if not isinstance(parsed, dict) or set(parsed) != {"tool", "arguments"}:
            return None
        tool = parsed["tool"]
        arguments = parsed["arguments"]
        if not isinstance(tool, str) or not isinstance(arguments, dict):
            return None
        schema = self._schemas.get(tool)
        if schema is None or not _conforms(arguments, schema):
            return None
        return canonicalize_action(tool, arguments)
