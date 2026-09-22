"""Full pipeline agent: Decomposer → router → {act | clarify | verify}.

Mirrors `tau_bench.agents.tool_calling_agent.ToolCallingAgent.solve()` but interleaves:
  1. Decomposer.decompose(h_t) → mode
  2. if act: call base agent as usual (chat-with-tools → env.step)
     elif clarify: QueryGenerator.generate(h_t, CLARIFY) → env.user.step(q) (out-of-band)
     elif verify : QueryGenerator.generate(h_t, VERIFY)  → Verifier.answer(q, h_t)

`message_to_action()` from tau_bench is reused unchanged.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

from tau_bench.agents.base import Agent
from tau_bench.agents.tool_calling_agent import message_to_action
from tau_bench.envs.base import Env
from tau_bench.types import RESPOND_ACTION_NAME, Action, SolveResult

from ig_pipeline.llm_client import ChatClient
from ig_pipeline.modules.query_generator import QueryGenerator
from ig_pipeline.modules.decomposer import Decomposer
from ig_pipeline.modules.verifier import Verifier
from ig_pipeline.types import Mode
from ig_pipeline.utils.history import render_history


class UncertaintyPipelineAgent(Agent):
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        agent_client: ChatClient,
        decomposer: Decomposer,
        query_generator: QueryGenerator,
        verifier_factory: Callable[[Env], Verifier],
        max_query_generator_invocations: int = 5,
    ) -> None:
        self.tools_info = tools_info
        self.wiki = wiki
        self.agent_client = agent_client
        self.decomposer = decomposer
        self.query_generator = query_generator
        self.verifier_factory = verifier_factory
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
        verifier_cache: Dict[int, Verifier] = {}

        action_steps = 0
        while action_steps < max_num_steps:
            h_t = render_history(messages, drop_system=True)
            dec = self.decomposer.decompose(h_t)

            # Optionally enforce a budget on QueryGenerator invocations per task.
            mode = dec.mode
            if mode != Mode.ACT and query_generator_uses >= self.max_query_generator_invocations:
                mode = Mode.ACT

            if mode == Mode.ACT:
                done, last_reward = self._act_step(env, messages, info)
                action_steps += 1
                reward = last_reward
                if done:
                    break
                continue

            query_result = self.query_generator.generate(h_t, mode)
            if query_result.question is None:
                done, last_reward = self._act_step(env, messages, info)
                action_steps += 1
                reward = last_reward
                if done:
                    break
                continue

            query_generator_uses += 1

            if mode == Mode.CLARIFY:
                # Dispatch directly to the user simulator — out-of-band, not via env.step.
                user_reply = env.user.step(query_result.question)
                messages.append({"role": "assistant", "content": query_result.question, "branch": "clarify"})
                messages.append({"role": "user", "content": user_reply, "branch": "clarify"})
                if "###STOP###" in (user_reply or ""):
                    # Score whatever happened so far.
                    info["stopped_during_clarify"] = True
                    break
            else:  # VERIFY
                verifier = verifier_cache.get(id(env))
                if verifier is None:
                    verifier = self.verifier_factory(env)
                    verifier_cache[id(env)] = verifier
                answer = verifier.answer(query_result.question, h_t)
                # This is internal evidence, not an environment tool call. Keep
                # it out of the user channel without emitting an unpaired
                # OpenAI `tool` message, which vLLM rejects on the next turn.
                messages.append(_verification_note(query_result.question, answer))

        return SolveResult(reward=reward, info=info, messages=messages, total_cost=total_cost)

    # ------------------------------------------------------------------
    def _act_step(self, env: Env, messages: List[Dict[str, Any]], info: Dict[str, Any]) -> tuple[bool, float]:
        """Execute one base-agent action step.

        Returns (done, reward) where `reward` comes directly from `env.step()` — we
        do NOT call `env.calculate_reward()` here because `env.step()` already does
        so when `done=True`, and the reward computation mutates `env.data` while
        replaying reference actions. Calling it twice corrupts state for any
        subsequent operations and double-counts cost.
        """
        raw_msg = self.agent_client.chat_with_tools(
            messages,
            tools=self.tools_info,
            temperature=self.agent_client.temperature,
            max_tokens=int(os.environ.get("IG_PIPELINE_AGENT_MAX_COMPLETION_TOKENS", "1024")),
        )
        action = _safe_message_to_action(raw_msg)
        env_response = env.step(action)

        if action.name != RESPOND_ACTION_NAME and raw_msg.get("tool_calls"):
            # Trim to one tool call to match τ-bench convention.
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

        done = bool(env_response.done)
        reward = float(getattr(env_response, "reward", 0.0) or 0.0)
        if done:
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
        return done, reward


def _clean_assistant(msg: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"role": "assistant"}
    if msg.get("content") is not None:
        out["content"] = msg["content"]
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def _verification_note(question: str, answer: str) -> Dict[str, str]:
    return {
        "role": "assistant",
        "branch": "verify",
        "content": f"[Verifier query]\n{question}\n[Verifier evidence]\n{answer}",
    }


def _safe_message_to_action(message: Dict[str, Any]) -> Action:
    try:
        action = message_to_action(message)
    except Exception:
        action = Action(name=RESPOND_ACTION_NAME, kwargs={"content": ""})
    if action.name == RESPOND_ACTION_NAME and "content" not in action.kwargs:
        action.kwargs["content"] = ""
    return action
