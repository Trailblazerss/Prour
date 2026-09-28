"""Wrapper around a τ-bench env's tool catalog.

Exposes:
- `tool_names`: all tools registered with the env
- `read_only_tool_names`: whitelist used by the Verifier (configured per-domain)
- `tools_info`: OpenAI function-call schemas (passthrough of env.tools_info)
- `read_only_tools_info`: filtered subset, ready to pass to ChatClient.chat_with_tools()
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

RESPOND_ACTION_NAME = "respond"


class ToolCatalog:
    def __init__(
        self,
        env: Any,
        read_only_whitelist: Optional[Sequence[str]] = None,
        *,
        include_respond_action: bool = True,
    ):
        """
        Args:
            env: a τ-bench Env (has `tools_info` and `tools_map`).
            read_only_whitelist: tool names that the Verifier may call. If None, all tools allowed
                (NOT recommended for the Verifier — let the caller pass the per-domain whitelist).
        """
        self.env = env
        self._tools_info: List[Dict[str, Any]] = list(getattr(env, "tools_info", []))
        self._include_respond_action = include_respond_action
        if read_only_whitelist is None:
            self._read_only: set[str] = {self._name_of(t) for t in self._tools_info}
        else:
            self._read_only = set(read_only_whitelist)

    @staticmethod
    def _name_of(tool_info: Dict[str, Any]) -> str:
        fn = tool_info.get("function") or {}
        return fn.get("name", "")

    @property
    def tool_names(self) -> List[str]:
        return [self._name_of(t) for t in self._tools_info]

    @property
    def action_names(self) -> List[str]:
        names = list(self.tool_names)
        if self._include_respond_action and RESPOND_ACTION_NAME not in names:
            names.append(RESPOND_ACTION_NAME)
        return names

    @property
    def tools_info(self) -> List[Dict[str, Any]]:
        return list(self._tools_info)

    @property
    def read_only_tool_names(self) -> List[str]:
        # Preserve catalog order, restricted to whitelist members that actually exist in the env.
        return [n for n in self.tool_names if n in self._read_only]

    @property
    def read_only_tools_info(self) -> List[Dict[str, Any]]:
        return [t for t in self._tools_info if self._name_of(t) in self._read_only]

    def is_read_only(self, name: str) -> bool:
        return name in self._read_only

    def invoke(self, name: str, **kwargs: Any) -> str:
        """Invoke a tool by name. Raises if name is not whitelisted as read-only."""
        if not self.is_read_only(name):
            raise PermissionError(f"Tool {name!r} is not in the read-only whitelist; refused.")
        tool_cls = self.env.tools_map.get(name)
        if tool_cls is None:
            raise KeyError(f"Tool {name!r} not registered with the env.")
        return tool_cls.invoke(data=self.env.data, **kwargs)
