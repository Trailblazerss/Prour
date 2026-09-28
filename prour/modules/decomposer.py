"""Goal-conditioned structured-action uncertainty decomposition.

For each of K independently sampled goal interpretations, sample L candidate
actions containing both a tool name and arguments. Valid actions are
canonicalized and deduplicated into one candidate set shared by every goal.
The likelihood of every complete action is then teacher-forced under each goal.

EU is the mean conditional entropy and AU is the mutual information between the
sampled goal interpretation and next action. Routing is AU-first: clarify on
high AU, otherwise verify on high EU, otherwise act.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from prour.llm_client import LogProbScorer
from prour.modules.action_sampler import ActionSampler, action_tool_name
from prour.modules.goal_proposer import GoalProposer
from prour.modules.tool_catalog import ToolCatalog
from prour.protocols import ACTION_SPACE_PROTOCOL, ROUTER_PROTOCOL
from prour.types import DecomposerOutput, Mode
from prour.utils.cache import DiskCache, stable_hash
from prour.utils.tool_span_logprob import bald_au_eu, distribution_over_actions

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
RESPOND_ACTION_NAME = "respond"


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


class Decomposer:
    def __init__(
        self,
        proposer: GoalProposer,
        action_sampler: ActionSampler,
        scorer: LogProbScorer,
        catalog: ToolCatalog,
        *,
        K: int = 5,
        L: int = 4,
        tau_eu: float = 0.5,
        tau_au: float = 0.3,
        cache: Optional[DiskCache] = None,
        scorer_prompt_filename: str = "decomposer_score.txt",
    ):
        self.proposer = proposer
        self.action_sampler = action_sampler
        self.scorer = scorer
        self.catalog = catalog
        self.K = K
        self.L = L
        self.tau_eu = tau_eu
        self.tau_au = tau_au
        self.cache = cache
        self.scorer_prompt_filename = scorer_prompt_filename
        self._scorer_template = _read_prompt(scorer_prompt_filename)

    def decompose(self, history_text: str) -> DecomposerOutput:
        cache_key = self._cache_key(history_text)
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                out = DecomposerOutput.from_dict(cached)
                out.mode = _gate_verify_on_response_states(out.mode, out.action_probs_per_goal)
                return out

        goals = self.proposer.propose(history_text, K=self.K)
        if not goals:
            return self._empty_output(cache_key)

        # Each goal gets L independent samples. Their union is the one shared
        # candidate set over which every goal-conditioned distribution is normalized.
        candidates: List[str] = []
        seen: set[str] = set()
        for goal_idx, goal in enumerate(goals):
            sampled = self.action_sampler.sample(
                history_text,
                goal,
                L=self.L,
                seed_offset=goal_idx * self.L,
            )
            for action in sampled:
                if action not in seen:
                    seen.add(action)
                    candidates.append(action)

        if not candidates:
            return self._empty_output(cache_key, goals=goals)

        per_goal_dists = self._score_actions_for_goals(history_text, goals, candidates)
        au, eu, _ = bald_au_eu(per_goal_dists)
        mode = _gate_verify_on_response_states(self._route(au=au, eu=eu), per_goal_dists)
        out = DecomposerOutput(
            au=au,
            eu=eu,
            mode=mode,
            goal_proposals=goals,
            action_probs_per_goal=per_goal_dists,
        )
        if self.cache is not None:
            self.cache.set(cache_key, out.to_dict())
        return out

    def _empty_output(self, cache_key: dict, goals: Optional[List[str]] = None) -> DecomposerOutput:
        out = DecomposerOutput(
            au=0.0,
            eu=0.0,
            mode=Mode.ACT,
            goal_proposals=goals or [],
            action_probs_per_goal=[],
        )
        if self.cache is not None:
            self.cache.set(cache_key, out.to_dict())
        return out

    def _route(self, au: float, eu: float) -> Mode:
        if au > self.tau_au:
            return Mode.CLARIFY
        if eu > self.tau_eu:
            return Mode.VERIFY
        return Mode.ACT

    def _cache_key(self, history_text: str) -> dict:
        proposer_client = getattr(self.proposer, "client", None)
        sampler_client = getattr(self.action_sampler, "client", None)
        return {
            "h": stable_hash(history_text),
            "K": self.K,
            "L": self.L,
            "tau_eu": self.tau_eu,
            "tau_au": self.tau_au,
            "tool_schemas": stable_hash(self.action_sampler.tools_with_schemas()),
            "proposer_model": getattr(proposer_client, "model", None),
            "proposer_base_url": getattr(proposer_client, "base_url", None),
            "proposer_temperature": getattr(self.proposer, "temperature", None),
            "proposer_top_p": getattr(self.proposer, "top_p", None),
            "proposer_seed": getattr(self.proposer, "seed", None),
            "proposer_prompt": stable_hash(getattr(self.proposer, "_template", "")),
            "sampler_model": getattr(sampler_client, "model", None),
            "sampler_base_url": getattr(sampler_client, "base_url", None),
            "sampler_temperature": self.action_sampler.temperature,
            "sampler_top_p": self.action_sampler.top_p,
            "sampler_seed": self.action_sampler.seed,
            "sampler_prompt": stable_hash(getattr(self.action_sampler, "_template", "")),
            "scorer_model": getattr(self.scorer, "model", None),
            "scorer_base_url": getattr(self.scorer, "base_url", None),
            "scorer_prompt": stable_hash(self._scorer_template),
            "action_space_protocol": ACTION_SPACE_PROTOCOL,
            "router_protocol": ROUTER_PROTOCOL,
            "v": 8,
        }

    def _scoring_prefix(self, history_text: str, goal: str) -> str:
        return self._scorer_template.format(
            goal=goal,
            history=history_text,
            tools_with_schemas=self.action_sampler.tools_with_schemas(),
        )

    def _score_actions_for_goal(
        self,
        history_text: str,
        goal: str,
        candidates: List[str],
    ) -> List[float]:
        prefix = self._scoring_prefix(history_text, goal)
        # Include the same completion terminator for every candidate.
        completions = [f"{action}\n" for action in candidates]
        batch_score = getattr(self.scorer, "score_completions", None)
        if callable(batch_score):
            try:
                scores = list(batch_score([prefix] * len(completions), completions))
                if len(scores) == len(completions):
                    return scores
            except Exception:
                pass
        return [self.scorer.score_completion(prefix, completion) for completion in completions]

    def _score_actions_for_goals(
        self,
        history_text: str,
        goals: List[str],
        candidates: List[str],
    ) -> List[Dict[str, float]]:
        per_goal_dists: List[Dict[str, float]] = []
        for goal in goals:
            scores = self._score_actions_for_goal(history_text, goal, candidates)
            per_goal_dists.append(distribution_over_actions(candidates, scores))
        return per_goal_dists


def _gate_verify_on_response_states(mode: Mode, per_goal_dists: List[Dict[str, float]]) -> Mode:
    """Prevent VERIFY dispatch when the marginalized top action is ``respond``."""
    if mode != Mode.VERIFY or not per_goal_dists:
        return mode

    mean: Dict[str, float] = {}
    for distribution in per_goal_dists:
        for action, probability in distribution.items():
            mean[action] = mean.get(action, 0.0) + float(probability)
    denominator = float(len(per_goal_dists))
    for action in mean:
        mean[action] /= denominator

    if mean:
        top_action = max(mean.items(), key=lambda item: item[1])[0]
        if action_tool_name(top_action) == RESPOND_ACTION_NAME:
            return Mode.ACT
    return mode
