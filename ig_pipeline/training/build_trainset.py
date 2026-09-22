"""Generate 500 retail trajectories with Qwen3-8B agent + Qwen3-8B user-sim.

Wraps `tau_bench.run.run()` with a RunConfig pointing at our local vLLM endpoints.
The output is the same JSON checkpoint format τ-bench writes natively
(see [tau-bench/tau_bench/run.py](../../../tau-bench/tau_bench/run.py)).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ig_pipeline.eval.result_validation import require_rows_valid
from ig_pipeline.utils.tau_bench_user_sim import configure_user_sim_generation


def _capped_max_steps(requested_max_steps: int, rollout_max_steps: int) -> int:
    """Clamp tau-bench rollouts to a deterministic upper bound."""
    return min(requested_max_steps, rollout_max_steps)


def _patch_tau_bench_tool_calling_step_cap(rollout_max_steps: int) -> None:
    """Bound trainset rollouts without modifying the pinned tau-bench checkout."""
    from tau_bench.agents.tool_calling_agent import ToolCallingAgent

    original_solve = getattr(
        ToolCallingAgent, "_ig_original_solve", ToolCallingAgent.solve
    )
    ToolCallingAgent._ig_original_solve = original_solve

    current_cap = getattr(ToolCallingAgent, "_ig_rollout_max_steps", None)
    if current_cap == rollout_max_steps:
        return

    def capped_solve(self, env, task_index=None, max_num_steps: int = 30):
        return original_solve(
            self,
            env=env,
            task_index=task_index,
            max_num_steps=_capped_max_steps(max_num_steps, rollout_max_steps),
        )

    ToolCallingAgent.solve = capped_solve
    ToolCallingAgent._ig_rollout_max_steps = rollout_max_steps


def _complete_nonterminal_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a tau-bench row so max-step truncations still validate.

    tau_bench.run() leaves ``info.reward_info`` unset when the agent exhausts
    its step budget without a terminal env step. The eval runner already
    synthesizes a terminal reward payload for this case, so we do the same
    here to keep trainset generation aligned with the rest of the pipeline.
    """
    info = dict(row.get("info") or {})
    if info.get("reward_info") is None:
        info["reward_info"] = {
            "reward": float(row.get("reward", 0.0) or 0.0),
            "info": {
                "synthetic_terminal_reward_info": True,
                "termination_reason": "max_num_steps_exhausted_or_nonterminal_return",
            },
            "actions": [],
        }
        info["nonterminal_return"] = True
    normalized = dict(row)
    normalized["info"] = info
    return normalized


def _build_run_config(
    *,
    env_name: str,
    n_tasks: int,
    agent_model: str,
    user_model: str,
    agent_base_url: str,
    user_base_url: str,
    log_dir: Path,
    seed: int = 0,
) -> Any:
    """Construct a tau_bench RunConfig.

    Imported lazily so this module loads on machines without tau_bench installed
    (e.g. lint-only environments).
    """
    from tau_bench.types import RunConfig

    return RunConfig(
        env=env_name,
        agent_strategy="tool-calling",
        model=agent_model,
        model_provider="openai",
        user_model=user_model,
        user_model_provider="openai",
        user_strategy="llm",
        task_split="train",
        start_index=0,
        end_index=n_tasks,
        num_trials=1,
        max_concurrency=4,
        log_dir=str(log_dir),
        seed=seed,
        shuffle=False,
        temperature=0.0,
        task_ids=[],
        few_shot_displays_path=None,
    )


def build_trainset(
    *,
    env_name: str = "retail",
    n_tasks: int = 500,
    out_dir: str | os.PathLike[str],
    agent_model: str = "Qwen/Qwen3-8B",
    user_model: str = "Qwen/Qwen3-8B",
    agent_base_url: str = "http://127.0.0.1:18000/v1",
    user_base_url: str = "http://127.0.0.1:18000/v1",
    user_temperature: float = 0.0,
    rollout_max_steps: int = 16,
    rollout_max_completion_tokens: int = 512,
    seed: int = 0,
) -> Path:
    """Generate trajectories and write a JSON file under `out_dir`.

    Returns the path to the trajectories.json file.

    Note: this routes vLLM Qwen3-8B through litellm's `openai` provider. You must set
    OPENAI_API_BASE / OPENAI_BASE_URL pointing at the vLLM endpoint before calling, e.g.:
        export OPENAI_BASE_URL=http://127.0.0.1:18000/v1
        export OPENAI_API_KEY=EMPTY
    """
    # Guardrail: tau-bench tool-calling can exceed the served model context due to
    # long tool observations; patch its litellm completion call-sites to truncate.
    from ig_pipeline.utils.tau_bench_context_window import apply_tau_bench_completion_patch

    apply_tau_bench_completion_patch()
    os.environ.setdefault(
        "IG_PIPELINE_TAU_BENCH_MAX_COMPLETION_TOKENS",
        str(rollout_max_completion_tokens),
    )
    _patch_tau_bench_tool_calling_step_cap(rollout_max_steps)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "raw_trajectories"
    log_dir.mkdir(exist_ok=True)

    # vLLM litellm bridging: set env so litellm.completion(custom_llm_provider="openai") hits our vLLM.
    os.environ.setdefault("OPENAI_BASE_URL", agent_base_url)
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    configure_user_sim_generation(temperature=user_temperature, seed=seed)

    from tau_bench.run import run as tau_run

    config = _build_run_config(
        env_name=env_name,
        n_tasks=n_tasks,
        agent_model=agent_model,
        user_model=user_model,
        agent_base_url=agent_base_url,
        user_base_url=user_base_url,
        log_dir=log_dir,
        seed=seed,
    )
    # tau-bench embeds `user_model` in its checkpoint filename and it can include '/',
    # creating implicit subdirectories. Pre-create the parent so it can write checkpoints.
    import os as _os
    _os.makedirs(str(log_dir) + f"/tool-calling-{agent_model.split('/')[-1]}-0.0_range_0-{n_tasks}_user-{user_model.split('/')[0]}", exist_ok=True)
    results = tau_run(config)
    normalized_results = [_complete_nonterminal_row(result.model_dump()) for result in results]
    synthetic_rows = sum(
        1
        for row in normalized_results
        if (row.get("info") or {}).get("nonterminal_return") is True
    )
    if synthetic_rows:
        print(
            f"[trainset] Synthesized terminal reward_info for {synthetic_rows} "
            "nonterminal episodes"
        )
    require_rows_valid(
        normalized_results,
        expected=n_tasks,
        label=f"trainset/{env_name}",
        expected_task_ids=range(n_tasks),
        expected_trials=range(1),
    )

    # Aggregate into a single JSON for convenience (each EnvRunResult dumped).
    out_path = out_dir / f"trajectories_{env_name}_n{n_tasks}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(normalized_results, f, ensure_ascii=False)
    print(f"Wrote {len(normalized_results)} trajectories to {out_path}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate τ-bench trajectories for QueryGenerator training")
    p.add_argument("--env", default="retail", choices=["retail", "airline"])
    p.add_argument("--n-tasks", type=int, default=500)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--agent-model", default="Qwen/Qwen3-8B")
    p.add_argument("--user-model", default="Qwen/Qwen3-8B")
    p.add_argument("--agent-base-url", default="http://127.0.0.1:18000/v1")
    p.add_argument("--user-base-url", default="http://127.0.0.1:18000/v1")
    p.add_argument("--user-temperature", type=float, default=0.0)
    p.add_argument("--rollout-max-steps", type=int, default=16)
    p.add_argument("--rollout-max-completion-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    build_trainset(
        env_name=args.env,
        n_tasks=args.n_tasks,
        out_dir=args.out_dir,
        agent_model=args.agent_model,
        user_model=args.user_model,
        agent_base_url=args.agent_base_url,
        user_base_url=args.user_base_url,
        user_temperature=args.user_temperature,
        rollout_max_steps=args.rollout_max_steps,
        rollout_max_completion_tokens=args.rollout_max_completion_tokens,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
