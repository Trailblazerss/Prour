"""Wire the prour agents into tau_bench.run.agent_factory.

tau_bench.run.run() asserts `config.agent_strategy in ["tool-calling","act","react","few-shot"]`
on entry — a literal list, not configurable. We work around this with a side channel:

- Caller sets `config.agent_strategy = "tool-calling"` (which satisfies the assert).
- Caller sets env var IG_REAL_STRATEGY ∈ {"base_qwen","ig","strict_ig","verifier_only","ours"}.
- Our patched `agent_factory` reads IG_REAL_STRATEGY first; if absent, delegates to the original.

Usage:
    from prour.eval.agent_registry import register_prour_agents
    register_prour_agents(env_name="retail")
    os.environ["IG_REAL_STRATEGY"] = "ours"
    tau_bench.run.run(config_with_strategy_tool_calling)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import yaml

CONFIG_ROOT = Path(__file__).resolve().parent.parent.parent / "configs"
ENV_VAR = "IG_REAL_STRATEGY"
KNOWN_STRATEGIES = {"base_qwen", "ig", "strict_ig", "verifier_only", "ours"}
STRICT_IG_ENV = "IG_STRICT_IG"


# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------
def _load_yaml(name: str) -> Dict[str, Any]:
    return yaml.safe_load((CONFIG_ROOT / name).read_text())


def _load_decomposer_config() -> Dict[str, Any]:
    # Delegate to the shared loader so eval and trainset-extraction always
    # read the same thresholds and cannot diverge between phases.
    from prour.utils.decomposer_config import load_decomposer_config

    return load_decomposer_config(CONFIG_ROOT)


def _resolved_base_url(spec: Dict[str, Any]) -> str:
    base_url = spec["base_url"]
    model = str(spec.get("model", ""))
    if model == "Qwen/Qwen3-1.7B":
        return os.environ.get("IG_QUERY_GENERATOR_BASE_URL", base_url)
    if model == "Qwen/Qwen3-32B":
        return os.environ.get("IG_QWEN_32B_BASE_URL", base_url)
    return os.environ.get("IG_QWEN_BASE_URL", base_url)


def _make_chat_client(spec: Dict[str, Any], *, temperature_override: float | None = None):
    from prour.llm_client import ChatClient

    return ChatClient(
        model=spec["model"],
        base_url=_resolved_base_url(spec),
        api_key=spec.get("api_key", "EMPTY"),
        temperature=spec.get("temperature", 0.0) if temperature_override is None else temperature_override,
    )


def _make_scorer(spec: Dict[str, Any]):
    from prour.llm_client import LogProbScorer

    return LogProbScorer(
        model=spec["model"],
        base_url=_resolved_base_url(spec),
        api_key=spec.get("api_key", "EMPTY"),
        max_batch_size=int(os.environ.get("PROUR_DECOMPOSER_SCORE_BATCH_SIZE", "32")),
    )


# ---------------------------------------------------------------------------
# Module factories
# ---------------------------------------------------------------------------
def _make_decomposer(env):
    from prour.modules.action_sampler import ActionSampler
    from prour.modules.decomposer import Decomposer
    from prour.modules.goal_proposer import GoalProposer
    from prour.modules.tool_catalog import ToolCatalog
    from prour.utils.cache import DiskCache

    models = _load_yaml("models.yaml")
    dec_cfg = _load_decomposer_config()
    print(
        f"[prour] Decomposer config source: {dec_cfg.get('_source')}; "
        f"K={dec_cfg.get('K')}, L={dec_cfg.get('L')}, "
        f"tau_eu={dec_cfg.get('tau_eu')}, tau_au={dec_cfg.get('tau_au')}"
    )
    print(
        "[prour] Decomposer models: "
        f"proposer={models['goal_proposer']['model']} @ {_resolved_base_url(models['goal_proposer'])}; "
        f"scorer={models['decomposer_scorer']['model']} @ {_resolved_base_url(models['decomposer_scorer'])}"
    )

    seed_text = os.environ.get("PROUR_SEED")
    proposer_seed = int(seed_text) if seed_text is not None else None
    catalog = ToolCatalog(env, read_only_whitelist=None)
    proposer_client = _make_chat_client(models["goal_proposer"])
    return Decomposer(
        proposer=GoalProposer(
            proposer_client,
            prompt_filename=dec_cfg.get("goal_proposer_prompt", "goal_proposer.txt"),
            max_tokens=int(os.environ.get("PROUR_GOAL_PROPOSER_MAX_COMPLETION_TOKENS", "512")),
            seed=proposer_seed,
        ),
        action_sampler=ActionSampler(
            proposer_client,
            catalog,
            prompt_filename=dec_cfg.get("action_sampler_prompt", "candidate_action_sampler.txt"),
            seed=None if proposer_seed is None else proposer_seed + dec_cfg.get("K", 5),
        ),
        scorer=_make_scorer(models["decomposer_scorer"]),
        catalog=catalog,
        K=dec_cfg.get("K", 5),
        L=dec_cfg.get("L", 4),
        tau_eu=dec_cfg.get("tau_eu", 0.5),
        tau_au=dec_cfg.get("tau_au", 0.3),
        cache=DiskCache(os.environ.get("DECOMPOSER_CACHE", dec_cfg.get("cache_dir", "cache/decomposer"))),
        scorer_prompt_filename=dec_cfg.get("scorer_prompt", "decomposer_score.txt"),
    )


def _make_query_generator():
    from prour.modules.query_generator import QueryGenerator

    models = _load_yaml("models.yaml")
    return QueryGenerator(_make_chat_client(models["query_generator"]))


def _truthy_env(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _make_verifier_factory(env_name: str):
    from prour.modules.tool_catalog import ToolCatalog
    from prour.modules.verifier import Verifier

    models = _load_yaml("models.yaml")
    verifier_cfg = _load_yaml("verifier.yaml")
    whitelist = verifier_cfg["read_only_tools"].get(env_name)
    client = _make_chat_client(models["verifier"])
    max_steps = verifier_cfg.get("max_inner_steps", 4)

    def factory(env):
        # Thread env.wiki (the domain policy doc) into the Verifier so it can
        # satisfy citation rule (c) — "A direct quote of a policy snippet".
        # Without this, policy-grounded verification is unreachable at eval.
        return Verifier(
            client=client,
            catalog=ToolCatalog(env, read_only_whitelist=whitelist),
            max_inner_steps=max_steps,
            policy_text=getattr(env, "wiki", "") or "",
        )

    return factory


# ---------------------------------------------------------------------------
# Patched tau_bench.run.agent_factory
# ---------------------------------------------------------------------------
def register_prour_agents(env_name: str = "retail") -> None:
    """Monkey-patch tau_bench.run.agent_factory so it routes Prour strategies.

    Strategies must be passed via env var IG_REAL_STRATEGY (see module docstring).
    """
    import tau_bench.run as tb_run

    original_factory = tb_run.agent_factory

    def patched_factory(tools_info: List[Dict[str, Any]], wiki, config):
        real_strategy = os.environ.get(ENV_VAR)
        if real_strategy is None or real_strategy not in KNOWN_STRATEGIES:
            return original_factory(tools_info, wiki, config)

        models = _load_yaml("models.yaml")
        agent_temperature = float(getattr(config, "temperature", models["agent"].get("temperature", 0.0)))
        agent_client = _make_chat_client(models["agent"], temperature_override=agent_temperature)

        if real_strategy == "base_qwen":
            from prour.agents.base_qwen_agent import BaseQwenAgent

            return BaseQwenAgent(
                tools_info=tools_info,
                wiki=wiki,
                model=models["agent"]["model"],
                provider="openai",
                # Use the eval-configured agent temperature so we can match the
                # paper's Qwen3-8B baseline without changing the shared model
                # registry defaults used by training paths.
                temperature=float(getattr(config, "temperature", models["agent"].get("temperature", 0.0))),
            )

        if real_strategy == "strict_ig" or (real_strategy == "ig" and _truthy_env(STRICT_IG_ENV)):
            from prour.agents.strict_ig_query_generator_agent import StrictIGQueryGeneratorAgent

            return StrictIGQueryGeneratorAgent(
                tools_info=tools_info,
                wiki=wiki,
                agent_client=agent_client,
                query_generator=_make_query_generator(),
            )

        # For ig / verifier_only / ours: build modules that read env tool catalog.
        from tau_bench.envs import get_env

        # Bootstrap the agent from a lightweight env. We only need tool
        # schemas and wiki text here, so loading the live LLM user simulator
        # is unnecessary and can fail the whole eval before any task starts.
        env = get_env(
            config.env,
            user_strategy="human",
            user_model=config.user_model,
            user_provider=None,
            task_split=config.task_split,
            task_index=0,
        )
        decomposer = _make_decomposer(env)
        verifier_factory = _make_verifier_factory(env_name)

        if real_strategy == "ours":
            from prour.agents.uncertainty_pipeline_agent import (
                UncertaintyPipelineAgent,
            )

            return UncertaintyPipelineAgent(
                tools_info=tools_info,
                wiki=wiki,
                agent_client=agent_client,
                decomposer=decomposer,
                query_generator=_make_query_generator(),
                verifier_factory=verifier_factory,
            )
        if real_strategy == "ig":
            from prour.agents.ig_query_generator_agent import IGQueryGeneratorAgent

            return IGQueryGeneratorAgent(
                tools_info=tools_info,
                wiki=wiki,
                agent_client=agent_client,
                decomposer=decomposer,
                query_generator=_make_query_generator(),
            )
        if real_strategy == "verifier_only":
            from prour.agents.verifier_only_agent import VerifierOnlyAgent

            return VerifierOnlyAgent(
                tools_info=tools_info,
                wiki=wiki,
                agent_client=agent_client,
                decomposer=decomposer,
                verifier_factory=verifier_factory,
            )

        raise ValueError(f"Unknown prour strategy: {real_strategy}")

    tb_run.agent_factory = patched_factory
