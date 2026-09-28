"""Base Qwen3-8B tool-calling agent — equivalent to τ-bench's `tool-calling` strategy.

We provide a thin wrapper that points the ChatClient at our vLLM endpoint and otherwise
delegates to `tau_bench.agents.tool_calling_agent.ToolCallingAgent`.

This exists primarily for agent_registry symmetry (one class per method row in Table 1).
At eval time `tau_bench.run.agent_factory` could equally well construct ToolCallingAgent
directly when `agent_strategy == 'tool-calling'`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tau_bench.agents.base import Agent
from tau_bench.agents.tool_calling_agent import ToolCallingAgent
from tau_bench.envs.base import Env
from tau_bench.types import SolveResult


class BaseQwenAgent(Agent):
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        model: str = "Qwen/Qwen3-8B",
        provider: str = "openai",
        temperature: float = 0.0,
    ):
        self._inner = ToolCallingAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=model,
            provider=provider,
            temperature=temperature,
        )

    def solve(self, env: Env, task_index: Optional[int] = None, max_num_steps: int = 30) -> SolveResult:
        return self._inner.solve(env=env, task_index=task_index, max_num_steps=max_num_steps)
