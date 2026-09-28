"""QueryGenerator-off, Verifier-on baseline.

Mandatory ablation from the proposal: isolates the IG-trained QueryGenerator's contribution
from the Verifier's standalone reasoning lift. Same as `UncertaintyPipelineAgent` but
the QueryGenerator is replaced with a stub that always returns NO when the Decomposer
routes to clarify, and a hard-coded "what world fact is needed?" question when the
Decomposer routes to verify.

To keep the verify branch active (otherwise this collapses to the base agent), we use
the Decomposer's marginal action distribution to formulate the verify question
mechanically: "Which tool should I call next, given the dialogue history?"
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from tau_bench.agents.base import Agent
from tau_bench.agents.tool_calling_agent import message_to_action
from tau_bench.envs.base import Env
from tau_bench.types import RESPOND_ACTION_NAME, Action, SolveResult

from prour.llm_client import ChatClient
from prour.modules.action_sampler import action_tool_name
from prour.modules.decomposer import Decomposer
from prour.modules.verifier import Verifier
from prour.types import Mode
from prour.utils.history import render_history


class VerifierOnlyAgent(Agent):
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        agent_client: ChatClient,
        decomposer: Decomposer,
        verifier_factory: Callable[[Env], Verifier],
        max_verifier_invocations: int = 5,
    ) -> None:
        self.tools_info = tools_info
        self.wiki = wiki
        self.agent_client = agent_client
        self.decomposer = decomposer
        self.verifier_factory = verifier_factory
        self.max_verifier_invocations = max_verifier_invocations

    def solve(self, env: Env, task_index: Optional[int] = None, max_num_steps: int = 30) -> SolveResult:
        reset = env.reset(task_index=task_index)
        info = reset.info.model_dump()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.wiki},
            {"role": "user", "content": reset.observation},
        ]
        reward = 0.0
        total_cost = 0.0
        verify_uses = 0
        verifier_cache: Dict[int, Verifier] = {}

        action_steps = 0
        while action_steps < max_num_steps:
            h_t = render_history(messages, drop_system=True)
            dec = self.decomposer.decompose(h_t)

            # Only the verify branch is active; clarify and act both fall through to act.
            if dec.mode == Mode.VERIFY and verify_uses < self.max_verifier_invocations:
                verify_uses += 1
                verifier = verifier_cache.get(id(env))
                if verifier is None:
                    verifier = self.verifier_factory(env)
                    verifier_cache[id(env)] = verifier
                question = self._derive_verify_question(dec.action_probs_per_goal)
                answer = verifier.answer(question, h_t)
                messages.append(_verification_note(question, answer))
                continue

            # Default: one base-agent step.
            done, last_reward = self._act_step(env, messages, info)
            action_steps += 1
            reward = last_reward
            if done:
                break

        return SolveResult(reward=reward, info=info, messages=messages, total_cost=total_cost)

    # ------------------------------------------------------------------
    def _derive_verify_question(self, action_probs_per_goal: List[Dict[str, float]]) -> str:
        """Formulate a fixed verification query when the QueryGenerator is off.

        Uses the top-2 highest-marginal-probability tools as the verify scope so that
        the Verifier focuses on plausible next actions.
        """
        if not action_probs_per_goal:
            return "What is the most relevant fact about the current dialogue state that would determine the next action?"
        # Marginalize canonical structured actions across goals, then aggregate
        # by tool name to keep the baseline's question concise.
        marginal: Dict[str, float] = {}
        for distribution in action_probs_per_goal:
            for action, probability in distribution.items():
                name = action_tool_name(action) or "(unknown)"
                marginal[name] = marginal.get(name, 0.0) + probability
        top = sorted(marginal.items(), key=lambda kv: -kv[1])[:2]
        names = [n for n, _ in top] or ["(unknown)"]
        return (
            f"Given the dialogue so far, which of these tools is most appropriate next: "
            f"{', '.join(names)}? Cite evidence from prior tool outputs or policy."
        )

    def _act_step(self, env: Env, messages: List[Dict[str, Any]], info: Dict[str, Any]) -> tuple[bool, float]:
        """One base-agent step. Returns (done, reward) from env.step (never re-computes)."""
        raw_msg = self.agent_client.chat_with_tools(
            messages,
            tools=self.tools_info,
            temperature=self.agent_client.temperature,
        )
        action = _safe_message_to_action(raw_msg)
        env_response = env.step(action)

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
