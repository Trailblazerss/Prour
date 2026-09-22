"""BALD MI decomposition for τ-bench tool selection.

For each of K candidate user goals g_k, score every tool t in the catalog by:
    score_kt = sum_logprob( "<tool>{t}</tool>" | prompt(h_t, g_k) )
Softmax across tools → π(·|h_t, g_k). Then BALD:
    EU = mean_k H[π(·|h_t, g_k)]
    H_total = H[mean_k π(·|h_t, g_k)]
    AU = max(0, H_total - EU)
Routing:
    mode = clarify if AU > τ_au else verify if EU > τ_eu else act.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ig_pipeline.llm_client import LogProbScorer
from ig_pipeline.modules.goal_proposer import GoalProposer
from ig_pipeline.modules.tool_catalog import ToolCatalog
from ig_pipeline.types import DecomposerOutput, Mode
from ig_pipeline.utils.cache import DiskCache, stable_hash
from ig_pipeline.utils.tool_span_logprob import bald_au_eu, distribution_over_tools

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
RESPOND_ACTION_NAME = "respond"


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


class Decomposer:
    def __init__(
        self,
        proposer: GoalProposer,
        scorer: LogProbScorer,
        catalog: ToolCatalog,
        *,
        K: int = 5,
        tau_eu: float = 0.5,
        tau_au: float = 0.3,
        cache: Optional[DiskCache] = None,
        scorer_prompt_filename: str = "decomposer_score.txt",
        max_concurrent_scoring: int = 16,
    ):
        self.proposer = proposer
        self.scorer = scorer
        self.catalog = catalog
        self.K = K
        self.tau_eu = tau_eu
        self.tau_au = tau_au
        self.cache = cache
        self._scorer_template = _read_prompt(scorer_prompt_filename)
        self._max_concurrent = max_concurrent_scoring

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def decompose(self, history_text: str) -> DecomposerOutput:
        # 1. Cache lookup
        cache_key = self._cache_key(history_text)
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                out = DecomposerOutput.from_dict(cached)
                # Defensive: older caches may contain VERIFY decisions on response states.
                out.mode = _gate_verify_on_response_states(out.mode, out.tool_probs_per_goal)
                return out

        # 2. Propose K goals
        goals = self.proposer.propose(history_text, K=self.K)
        if not goals:
            # Degenerate: no goals produced. This can happen due to model failures.
            # Fail open to ACT rather than forcing VERIFY with no distribution
            # (which would bypass response-state gating and create protocol drift).
            out = DecomposerOutput(au=0.0, eu=0.0, mode=Mode.ACT, goal_proposals=[], tool_probs_per_goal=[])
            if self.cache is not None:
                self.cache.set(cache_key, out.to_dict())
            return out

        # 3. Per-goal tool distribution
        tool_names = self.catalog.action_names
        per_goal_dists = self._score_tools_for_goals(history_text, goals, tool_names)

        # 4. BALD
        au, eu, _ = bald_au_eu(per_goal_dists)

        # 5. Route — AU-first: clarify on high aleatoric uncertainty, then
        # verify on high epistemic uncertainty.
        mode = self._route(au=au, eu=eu)
        mode = _gate_verify_on_response_states(mode, per_goal_dists)

        out = DecomposerOutput(
            au=au,
            eu=eu,
            mode=mode,
            goal_proposals=goals,
            tool_probs_per_goal=per_goal_dists,
        )

        # 6. Cache write
        if self.cache is not None:
            self.cache.set(cache_key, out.to_dict())
        return out

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _route(self, au: float, eu: float) -> Mode:
        if au > self.tau_au:
            return Mode.CLARIFY
        if eu > self.tau_eu:
            return Mode.VERIFY
        return Mode.ACT

    def _cache_key(self, history_text: str) -> dict:
        # Include hyperparameters in the key so changing K/thresholds doesn't get stale hits.
        proposer_client = getattr(self.proposer, "client", None)
        return {
            "h": stable_hash(history_text),
            "K": self.K,
            "tau_eu": self.tau_eu,
            "tau_au": self.tau_au,
            "tools": list(self.catalog.action_names),
            "proposer_model": getattr(proposer_client, "model", None),
            "proposer_base_url": getattr(proposer_client, "base_url", None),
            "proposer_temperature": getattr(self.proposer, "temperature", None),
            "proposer_top_p": getattr(self.proposer, "top_p", None),
            "proposer_seed": getattr(self.proposer, "seed", None),
            "scorer_model": getattr(self.scorer, "model", None),
            "scorer_base_url": getattr(self.scorer, "base_url", None),
            # Bump when routing semantics change so stale caches can't resurrect old modes.
            "v": 7,
        }

    def _score_tools_for_goal(self, history_text: str, goal: str, tool_names: List[str]) -> List[float]:
        """Sequentially score each tool. (Caller may parallelize across goals.)

        The shared prefix (template up to "{tool_name}") is computed once per goal, then
        each tool's "<name></tool>" suffix is scored individually so that the per-tool
        sum-logprob covers identical contexts and differs only in the tool-name span.
        """
        prefix = self._scorer_template.split("{tool_name}")[0].format(goal=goal, history=history_text)
        completions = [f"{t}</tool>" for t in tool_names]  # closing tag is part of the completion span

        batch_score = getattr(self.scorer, "score_completions", None)
        if callable(batch_score):
            try:
                scores = list(batch_score([prefix] * len(completions), completions))
                if len(scores) == len(completions):
                    return scores
            except Exception:
                # Fall back to the scalar path if batching is unsupported or the
                # backend rejects a batched prompt payload.
                pass

        scores: List[float] = []
        for completion in completions:
            scores.append(self.scorer.score_completion(prefix, completion))
        return scores

    def _score_tools_for_goals(
        self,
        history_text: str,
        goals: List[str],
        tool_names: List[str],
    ) -> List[Dict[str, float]]:
        """Score every tool for every goal.

        When the scorer supports `score_completions()`, we batch the full
        K x N_tools matrix into a single request. This is the main throughput
        win for the extraction path. If batching is unavailable or rejected by
        the backend, we fall back to the per-goal scorer path.
        """
        if not goals:
            return []

        batch_score = getattr(self.scorer, "score_completions", None)
        if callable(batch_score):
            prompts: List[str] = []
            completions: List[str] = []
            completions_per_goal = [f"{t}</tool>" for t in tool_names]
            for goal in goals:
                prefix = self._scorer_template.split("{tool_name}")[0].format(goal=goal, history=history_text)
                prompts.extend([prefix] * len(completions_per_goal))
                completions.extend(completions_per_goal)
            try:
                flat_scores = list(batch_score(prompts, completions))
                expected = len(goals) * len(tool_names)
                if len(flat_scores) == expected:
                    per_goal_dists: List[Dict[str, float]] = []
                    n_tools = len(tool_names)
                    for i in range(len(goals)):
                        start = i * n_tools
                        end = start + n_tools
                        per_goal_dists.append(
                            distribution_over_tools(tool_names, flat_scores[start:end])
                        )
                    return per_goal_dists
            except Exception:
                # Fall back to per-goal scoring below.
                pass

        per_goal_dists: List[Dict[str, float]] = []
        for goal in goals:
            logprobs_per_tool = self._score_tools_for_goal(history_text, goal, tool_names)
            per_goal_dists.append(distribution_over_tools(tool_names, logprobs_per_tool))
        return per_goal_dists


def _gate_verify_on_response_states(mode: Mode, per_goal_dists: List[Dict[str, float]]) -> Mode:
    """Prevent VERIFY dispatch on "response states".

    In the current training protocol, verify-mode supervision is defined only for
    tool-call turns (the target is the next mutating tool call). If the action
    distribution is dominated by `respond`, we treat the state as a response state
    and refuse to route to VERIFY, avoiding a train/eval mismatch where runtime
    would invoke QueryGenerator+Verifier on states that were systematically excluded
    from verify-mode training.

    This is a deterministic gate derived from information already available at
    runtime (the Decomposer's own action distributions), and therefore applies
    consistently in calibration, trainset extraction, and evaluation.
    """
    if mode != Mode.VERIFY:
        return mode
    if not per_goal_dists:
        return mode

    # Compute the goal-marginalized action distribution (mean across goals).
    mean: Dict[str, float] = {}
    for d in per_goal_dists:
        for name, p in d.items():
            mean[name] = mean.get(name, 0.0) + float(p)
    denom = float(len(per_goal_dists))
    for k in list(mean.keys()):
        mean[k] = mean[k] / denom

    if not mean:
        return mode

    top_action, _ = max(mean.items(), key=lambda kv: kv[1])
    if top_action == RESPOND_ACTION_NAME:
        return Mode.ACT
    return mode
