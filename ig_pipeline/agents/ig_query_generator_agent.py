"""IG query-generator baseline: clarify-only (Decomposer forced to CLARIFY when uncertain).

Reproduces the IG paper's pipeline. The Decomposer is still used to detect *whether*
the agent is uncertain (high EU OR high AU). On uncertain turns, route to CLARIFY
unconditionally (no verify branch). On certain turns, ACT.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tau_bench.agents.base import Agent
from tau_bench.agents.tool_calling_agent import message_to_action
from tau_bench.envs.base import Env
from tau_bench.types import RESPOND_ACTION_NAME, Action, SolveResult

from ig_pipeline.llm_client import ChatClient
from ig_pipeline.modules.query_generator import QueryGenerator
from ig_pipeline.modules.decomposer import Decomposer
from ig_pipeline.types import Mode
from ig_pipeline.utils.history import render_history


class IGQueryGeneratorAgent(Agent):
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        agent_client: ChatClient,
        decomposer: Decomposer,
        query_generator: QueryGenerator,
        max_query_generator_invocations: int = 5,
    ) -> None:
        self.tools_info = tools_info
        self.wiki = wiki
        self.agent_client = agent_client
        self.decomposer = decomposer
        self.query_generator = query_generator
        self.max_query_generator_invocations = max_query_generator_invocations

    def solve(self, env: Env, task_index: Optional[int] = None, max_num_steps: int = 30) -> SolveResult:
        reset = env.reset(task_index=task_index)
        info = reset.info.model_dump()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.wiki},
            {"role": "user", "content": reset.observation},
        ]
        reward = 0.0
        total_cost = 0.0
        query_generator_uses = 0

        action_steps = 0
        while action_steps < max_num_steps:
            h_t = render_history(messages, drop_system=True)
            dec = self.decomposer.decompose(h_t)

            # Clarify-only: any uncertainty → clarify (until budget exhausted).
            should_clarify = (
                dec.mode != Mode.ACT and query_generator_uses < self.max_query_generator_invocations
            )

            if should_clarify:
                query_result = self.query_generator.generate(h_t, Mode.CLARIFY)
                if query_result.question is not None:
                    query_generator_uses += 1
                    user_reply = env.user.step(query_result.question)
                    messages.append({"role": "assistant", "content": query_result.question, "branch": "clarify"})
                    messages.append({"role": "user", "content": user_reply, "branch": "clarify"})
                    if "###STOP###" in (user_reply or ""):
                        info["stopped_during_clarify"] = True
                        break
                    continue

            # ACT.
            raw_msg = self.agent_client.chat_with_tools(
                messages,
                tools=self.tools_info,
                temperature=self.agent_client.temperature,
            )
            action = _safe_message_to_action(raw_msg)
            env_response = env.step(action)
            action_steps += 1

            if action.name != RESPOND_ACTION_NAME and raw_msg.get("tool_calls"):
                raw_msg["tool_calls"] = raw_msg["tool_calls"][:1]
                messages.append(_clean_assistant(raw_msg))
                tc = raw_msg["tool_calls"][0]
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "content": env_response.observation,
                })
            else:
                messages.append(_clean_assistant(raw_msg))
                messages.append({"role": "user", "content": env_response.observation})

            # Use the reward env.step already computed; never call calculate_reward
            # a second time — it replays reference actions and mutates env.data.
            reward = float(getattr(env_response, "reward", 0.0) or 0.0)
            if env_response.done:
                try:
                    step_info = env_response.info.model_dump()
                    terminal_reward_info = step_info.get("reward_info")
                    if terminal_reward_info is not None:
                        # Surface the real terminal reward under the canonical field so
                        # resume/validation do not misclassify successful episodes.
                        info["reward_info"] = terminal_reward_info
                        info["final_reward_info"] = terminal_reward_info
                except Exception:
                    pass
                break

        return SolveResult(reward=reward, info=info, messages=messages, total_cost=total_cost)


def _clean_assistant(msg: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"role": "assistant"}
    if msg.get("content") is not None:
        out["content"] = msg["content"]
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def _safe_message_to_action(message: Dict[str, Any]) -> Action:
    try:
        action = message_to_action(message)
    except Exception:
        action = Action(name=RESPOND_ACTION_NAME, kwargs={"content": ""})
    if action.name == RESPOND_ACTION_NAME and "content" not in action.kwargs:
        action.kwargs["content"] = ""
    return action
