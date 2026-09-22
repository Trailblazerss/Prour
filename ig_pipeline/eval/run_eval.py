"""Evaluation CLI: run one method on one τ-bench env split.

Usage:
    python -m ig_pipeline.eval.run_eval \
        --method ours --env retail --num-tasks 115 --num-trials 1

Wires our agents into tau_bench via the env-var side channel (see agent_registry.py).
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import multiprocessing
import os
import random
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
from itertools import product
from math import comb
from pathlib import Path
from typing import Any

from ig_pipeline.eval.agent_registry import (
    ENV_VAR,
    KNOWN_STRATEGIES,
    register_ig_pipeline_agents,
)
from ig_pipeline.eval.provenance import (
    EvalProvenance,
    build_eval_provenance,
    validate_provenance,
    write_provenance,
)
from ig_pipeline.eval.result_validation import (
    load_deduped_results,
    require_rows_valid,
    validate_rows,
)
from ig_pipeline.utils.tau_bench_user_sim import configure_user_sim_generation


def _normalize_results(rows: list[object]) -> list[dict]:
    return [row.model_dump() if hasattr(row, "model_dump") else dict(row) for row in rows]


def _should_cache_base_qwen_trials(args: argparse.Namespace) -> bool:
    return (
        args.method == "base_qwen"
        and args.num_trials > 1
        and args.user_temperature == 0.0
    )


def _expand_deterministic_trials(rows: list[dict], *, num_trials: int) -> list[dict]:
    if num_trials <= 1:
        return rows
    expanded: list[dict] = []
    for trial in range(num_trials):
        for row in rows:
            clone = copy.deepcopy(row)
            clone["trial"] = trial
            expanded.append(clone)
    return expanded


def _task_timeout_seconds() -> float:
    return float(os.environ.get("IG_PIPELINE_TAU_BENCH_TASK_TIMEOUT_SEC", "3600"))


def _drop_timeout_rows_on_resume() -> bool:
    value = os.environ.get("IG_PIPELINE_RESUME_DROP_TIMEOUT_ROWS", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _drop_nonterminal_rows_on_resume() -> bool:
    value = os.environ.get("IG_PIPELINE_RESUME_DROP_NONTERMINAL_ROWS", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _is_timeout_row(row: dict[str, Any]) -> bool:
    info = row.get("info") or {}
    if info.get("timed_out") is True:
        return True
    reward_info = info.get("reward_info") or {}
    reward_meta = reward_info.get("info") or {}
    return reward_meta.get("termination_reason") == "task_timeout"


def _is_nonterminal_row(row: dict[str, Any]) -> bool:
    info = row.get("info") or {}
    reward_info = info.get("reward_info") or {}
    reward_meta = reward_info.get("info") or {}
    return reward_meta.get("termination_reason") == "max_num_steps_exhausted_or_nonterminal_return"


def _max_env_action_steps() -> int:
    return int(os.environ.get("IG_PIPELINE_MAX_ENV_ACTION_STEPS", "40"))


def _ckpt_path_for_config(config, *, time_str: str) -> Path:
    return Path(
        f"{config.log_dir}/"
        f"{config.agent_strategy}-{config.model.split('/')[-1]}-{config.temperature}"
        f"_range_{config.start_index}-{config.end_index}"
        f"_user-{config.user_model}-{config.user_strategy}_{time_str}.json"
    )


def _expected_pairs(*, start_index: int, num_tasks: int, num_trials: int) -> list[tuple[int, int]]:
    return list(product(range(start_index, start_index + num_tasks), range(num_trials)))


def _archive_results_dir(results_dir: Path, *, suffix: str) -> Path:
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    archive = results_dir.with_name(f"{results_dir.name}_{suffix}_{timestamp}")
    os.replace(results_dir, archive)
    return archive


def _load_provenance_json(results_dir: Path) -> dict[str, Any] | None:
    path = results_dir / "provenance.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _provenance_is_salvage_compatible(
    *,
    got: dict[str, Any] | None,
    expected: EvalProvenance,
) -> bool:
    if got is None:
        return False
    expected_dict = expected.to_dict()
    stable_keys = (
        "method",
        "env",
        "seed",
        "num_tasks",
        "num_trials",
        "task_split",
        "action_space_protocol",
        "router_protocol",
    )
    for key in stable_keys:
        if got.get(key) != expected_dict.get(key):
            return False
    got_hashes = got.get("config_hashes")
    return isinstance(got_hashes, dict) and got_hashes == expected_dict.get("config_hashes")


def _resume_validation_errors(
    rows: list[dict[str, Any]],
    *,
    expected_pairs: set[tuple[int, int]],
) -> list[str]:
    errors = validate_rows(rows, expected=None)
    seen_pairs: set[tuple[int, int]] = set()
    for row in rows:
        try:
            pair = (int(row["task_id"]), int(row.get("trial", 0)))
        except (KeyError, TypeError, ValueError):
            continue
        seen_pairs.add(pair)
    unexpected = sorted(seen_pairs - expected_pairs)
    if unexpected:
        errors.append(f"coverage contains unexpected pairs: {unexpected[:10]}")
    return errors


def _salvageable_rows(
    rows: list[dict[str, Any]],
    *,
    expected_pairs: set[tuple[int, int]],
    drop_timeout_rows: bool = False,
    drop_nonterminal_rows: bool = False,
) -> list[dict[str, Any]]:
    salvaged: list[dict[str, Any]] = []
    for row in rows:
        try:
            pair = (int(row["task_id"]), int(row.get("trial", 0)))
        except (KeyError, TypeError, ValueError):
            continue
        if pair not in expected_pairs:
            continue
        if validate_rows([row], expected=None):
            continue
        if drop_timeout_rows and _is_timeout_row(row):
            continue
        if drop_nonterminal_rows and _is_nonterminal_row(row):
            continue
        salvaged.append(row)
    return salvaged


def _prepare_results_dir_for_run(
    *,
    log_dir: Path,
    provenance: EvalProvenance,
    start_index: int,
    num_tasks: int,
    num_trials: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    expected_pairs = set(
        _expected_pairs(
            start_index=start_index,
            num_tasks=num_tasks,
            num_trials=num_trials,
        )
    )
    drop_timeout_rows = _drop_timeout_rows_on_resume()
    drop_nonterminal_rows = _drop_nonterminal_rows_on_resume()

    def start_fresh() -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
        log_dir.mkdir(parents=True, exist_ok=True)
        write_provenance(log_dir, provenance)
        return [], sorted(expected_pairs)

    if not log_dir.exists():
        return start_fresh()

    if not (log_dir / "provenance.json").is_file():
        if any(log_dir.iterdir()):
            archived = _archive_results_dir(log_dir, suffix="orphaned")
            print(f"[resume] archived {log_dir} -> {archived} (missing provenance)")
        return start_fresh()

    prov_errors = validate_provenance(log_dir)
    if prov_errors:
        existing_rows = [dict(row) for row in load_deduped_results(log_dir)]
        got_prov = _load_provenance_json(log_dir)
        if _provenance_is_salvage_compatible(got=got_prov, expected=provenance):
            salvaged_rows = _salvageable_rows(
                existing_rows,
                expected_pairs=expected_pairs,
                drop_timeout_rows=drop_timeout_rows,
                # Preserve validator-clean nonterminal rows across code-fingerprint
                # changes; timeout rows are the only rows we intentionally rerun
                # across stale-dir salvage by default.
                drop_nonterminal_rows=False,
            )
            archived = _archive_results_dir(log_dir, suffix="stale")
            print(f"[resume] archived {log_dir} -> {archived} ({prov_errors[0]})")
            log_dir.mkdir(parents=True, exist_ok=True)
            write_provenance(log_dir, provenance)
            if salvaged_rows:
                salvage_path = log_dir / "resume_salvaged.json"
                _atomic_write_json(salvage_path, salvaged_rows)
                seen_pairs = {
                    (int(row["task_id"]), int(row.get("trial", 0)))
                    for row in salvaged_rows
                }
                missing_pairs = sorted(expected_pairs - seen_pairs)
                print(
                    f"[resume] salvaged {len(salvaged_rows)} rows from stale results; "
                    f"{len(missing_pairs)} task/trial pairs remaining"
                )
                return salvaged_rows, missing_pairs
            return [], sorted(expected_pairs)
        archived = _archive_results_dir(log_dir, suffix="stale")
        print(f"[resume] archived {log_dir} -> {archived} ({prov_errors[0]})")
        return start_fresh()

    existing_rows = [dict(row) for row in load_deduped_results(log_dir)]
    if not existing_rows:
        write_provenance(log_dir, provenance)
        return [], sorted(expected_pairs)

    if drop_timeout_rows:
        timeout_rows = [row for row in existing_rows if _is_timeout_row(row)]
        if timeout_rows:
            timeout_pairs = {
                (int(row["task_id"]), int(row.get("trial", 0)))
                for row in timeout_rows
            }
            kept_rows = [row for row in existing_rows if not _is_timeout_row(row)]
            pending_pairs = sorted(
                (expected_pairs - {
                    (int(row["task_id"]), int(row.get("trial", 0)))
                    for row in kept_rows
                }) | timeout_pairs
            )
            print(
                f"[resume] {log_dir}: dropping {len(timeout_rows)} timeout rows; "
                f"{len(pending_pairs)} task/trial pairs remaining"
            )
            existing_rows = kept_rows
            if not existing_rows:
                write_provenance(log_dir, provenance)
                return [], pending_pairs

    if drop_nonterminal_rows:
        nonterminal_rows = [row for row in existing_rows if _is_nonterminal_row(row)]
        if nonterminal_rows:
            nonterminal_pairs = {
                (int(row["task_id"]), int(row.get("trial", 0)))
                for row in nonterminal_rows
            }
            kept_rows = [row for row in existing_rows if not _is_nonterminal_row(row)]
            pending_pairs = sorted(
                (expected_pairs - {
                    (int(row["task_id"]), int(row.get("trial", 0)))
                    for row in kept_rows
                }) | nonterminal_pairs
            )
            print(
                f"[resume] {log_dir}: dropping {len(nonterminal_rows)} nonterminal rows; "
                f"{len(pending_pairs)} task/trial pairs remaining"
            )
            existing_rows = kept_rows
            if not existing_rows:
                write_provenance(log_dir, provenance)
                return [], pending_pairs

    row_errors = _resume_validation_errors(existing_rows, expected_pairs=expected_pairs)
    if row_errors:
        salvaged_rows = _salvageable_rows(
            existing_rows,
            expected_pairs=expected_pairs,
            drop_timeout_rows=drop_timeout_rows,
            # Keep validator-clean nonterminal rows when salvaging from archived
            # dirs so resume can target previously timed-out rows instead of
            # replaying every historical nonterminal fallback after code changes.
            drop_nonterminal_rows=False,
        )
        archived = _archive_results_dir(log_dir, suffix="invalid")
        print(f"[resume] archived {log_dir} -> {archived} ({row_errors[0]})")
        log_dir.mkdir(parents=True, exist_ok=True)
        write_provenance(log_dir, provenance)
        if salvaged_rows:
            salvage_path = log_dir / "resume_salvaged.json"
            _atomic_write_json(salvage_path, salvaged_rows)
            seen_pairs = {
                (int(row["task_id"]), int(row.get("trial", 0)))
                for row in salvaged_rows
            }
            missing_pairs = sorted(expected_pairs - seen_pairs)
            print(
                f"[resume] salvaged {len(salvaged_rows)} valid rows from archived results; "
                f"{len(missing_pairs)} task/trial pairs remaining"
            )
            return salvaged_rows, missing_pairs
        return [], sorted(expected_pairs)

    seen_pairs = {
        (int(row["task_id"]), int(row.get("trial", 0)))
        for row in existing_rows
    }
    missing_pairs = sorted(expected_pairs - seen_pairs)
    print(
        f"[resume] {log_dir}: reusing {len(existing_rows)} rows; "
        f"{len(missing_pairs)} task/trial pairs remaining"
    )
    return existing_rows, missing_pairs


def _failure_row(*, task_id: int, trial: int, error: str, tb: str = "") -> dict[str, Any]:
    return {
        "task_id": task_id,
        "reward": 0.0,
        "info": {"error": error, "traceback": tb} if tb else {"error": error},
        "traj": [],
        "trial": trial,
    }


def _has_terminal_reward_info(info: Any) -> bool:
    return isinstance(info, dict) and info.get("reward_info") is not None


def _complete_nonterminal_episode(
    *,
    task_id: int,
    trial: int,
    reward: float,
    info: Any,
    traj: Any,
) -> dict[str, Any]:
    normalized_info = dict(info) if isinstance(info, dict) else {}
    normalized_info["reward_info"] = {
        "reward": float(reward or 0.0),
        "info": {
            "synthetic_terminal_reward_info": True,
            "termination_reason": "max_num_steps_exhausted_or_nonterminal_return",
        },
        "actions": [],
    }
    normalized_info["nonterminal_return"] = True
    return {
        "task_id": task_id,
        "reward": float(reward or 0.0),
        "info": normalized_info,
        "traj": list(traj or []),
        "trial": trial,
    }


def _complete_timed_out_episode(
    *,
    task_id: int,
    trial: int,
    timeout_sec: float,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "reward": 0.0,
        "info": {
            "reward_info": {
                "reward": 0.0,
                "info": {
                    "synthetic_terminal_reward_info": True,
                    "termination_reason": "task_timeout",
                    "timeout_seconds": float(timeout_sec),
                },
                "actions": [],
            },
            "timed_out": True,
        },
        "traj": [
            {
                "role": "system",
                "content": f"Synthetic terminal row: task exceeded {timeout_sec:.0f}s timeout.",
            }
        ],
        "trial": trial,
    }


def _display_metrics_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    def is_successful(reward: float) -> bool:
        return (1 - 1e-6) <= reward <= (1 + 1e-6)

    num_trials = len({int(r.get("trial", 0)) for r in rows})
    rewards = [float(r.get("reward", 0.0) or 0.0) for r in rows]
    avg_reward = sum(rewards) / len(rewards)
    c_per_task_id: dict[int, int] = {}
    for row in rows:
        task_id = int(row["task_id"])
        c_per_task_id[task_id] = c_per_task_id.get(task_id, 0) + (
            1 if is_successful(float(row.get("reward", 0.0) or 0.0)) else 0
        )
    pass_hat_ks: dict[int, float] = {}
    for k in range(1, num_trials + 1):
        sum_task_pass_hat_k = 0.0
        for c in c_per_task_id.values():
            sum_task_pass_hat_k += comb(c, k) / comb(num_trials, k)
        pass_hat_ks[k] = sum_task_pass_hat_k / len(c_per_task_id)
    print(f"🏆 Average reward: {avg_reward}")
    print("📈 Pass^k")
    for k, pass_hat_k in pass_hat_ks.items():
        print(f"  k={k}: {pass_hat_k}")


def _solve_task_child(
    result_queue,
    *,
    config_payload: dict[str, Any],
    idx: int,
    trial: int,
) -> None:
    try:
        import tau_bench.run as tb_run
        from tau_bench.envs import get_env
        from tau_bench.types import RunConfig

        from ig_pipeline.utils.tau_bench_context_window import (
            apply_tau_bench_completion_patch,
        )

        # Child workers are spawned with a fresh interpreter; they do not inherit
        # the tau-bench completion monkey-patches applied in the parent.
        apply_tau_bench_completion_patch()
        user_temperature = os.environ.get("IG_PIPELINE_USER_TEMPERATURE")
        if user_temperature is not None:
            from ig_pipeline.utils.tau_bench_user_sim import (
                configure_user_sim_generation,
            )

            configure_user_sim_generation(
                temperature=float(user_temperature),
                seed=(
                    int(os.environ["IG_PIPELINE_USER_SEED"])
                    if os.environ.get("IG_PIPELINE_USER_SEED") is not None
                    else None
                ),
                enable_thinking=False,
            )
        register_ig_pipeline_agents(env_name=config_payload["env"])
        config = RunConfig(**config_payload)
        isolated_env = get_env(
            config.env,
            user_strategy=config.user_strategy,
            user_model=config.user_model,
            task_split=config.task_split,
            user_provider=config.user_model_provider,
            task_index=idx,
        )
        agent = tb_run.agent_factory(
            tools_info=isolated_env.tools_info,
            wiki=isolated_env.wiki,
            config=config,
        )
        res = agent.solve(
            env=isolated_env,
            task_index=idx,
            max_num_steps=_max_env_action_steps(),
        )
        if not _has_terminal_reward_info(res.info):
            result_queue.put(
                _complete_nonterminal_episode(
                    task_id=idx,
                    trial=trial,
                    reward=res.reward,
                    info=res.info,
                    traj=res.messages,
                )
            )
            return
        row = {
            "task_id": idx,
            "reward": float(res.reward),
            "info": copy.deepcopy(res.info),
            "traj": _normalize_results(res.messages),
            "trial": trial,
        }
        result_queue.put(row)
    except Exception as exc:
        result_queue.put(
            _failure_row(
                task_id=idx,
                trial=trial,
                error=str(exc),
                tb=traceback.format_exc(),
            )
        )


def _run_task_with_timeout(*, config_payload: dict[str, Any], idx: int, trial: int, timeout_sec: float) -> dict[str, Any]:
    ctx = multiprocessing.get_context(
        os.environ.get("IG_PIPELINE_TASK_START_METHOD", "spawn")
    )
    queue = ctx.Queue()
    proc = ctx.Process(
        target=_solve_task_child,
        kwargs={
            "result_queue": queue,
            "config_payload": config_payload,
            "idx": idx,
            "trial": trial,
        },
    )
    proc.start()
    deadline = None if timeout_sec <= 0 else (time.time() + timeout_sec)
    while True:
        if not queue.empty():
            row = queue.get()
            # Some litellm/http client paths leave non-daemon threads alive in the
            # child after the task result is already available. Do not let parent
            # progress depend on clean child interpreter shutdown.
            proc.join(1)
            if proc.is_alive():
                proc.terminate()
                proc.join(10)
                if proc.is_alive():
                    proc.kill()
                    proc.join(5)
            return row
        if not proc.is_alive():
            break
        if deadline is not None and time.time() >= deadline:
            proc.terminate()
            proc.join(10)
            if proc.is_alive():
                proc.kill()
                proc.join(5)
            return _complete_timed_out_episode(
                task_id=idx,
                trial=trial,
                timeout_sec=timeout_sec,
            )
        time.sleep(0.25)
    if not queue.empty():
        return queue.get()
    return _failure_row(
        task_id=idx,
        trial=trial,
        error=f"task exited without producing a result (exitcode={proc.exitcode})",
    )


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        json.dump(payload, tmp, indent=2)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


@contextmanager
def _exclusive_eval_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.seek(0)
            holder = lock_file.read().strip()
            raise SystemExit(
                f"[fail] another eval is already active for {lock_path.parent} "
                f"(lock file: {lock_path}; holder={holder or 'unknown'})"
            ) from exc

        lock_file.seek(0)
        lock_file.truncate()
        lock_file.write(f"pid={os.getpid()}\nstarted={datetime.now().isoformat()}\n")
        lock_file.flush()
        os.fsync(lock_file.fileno())
        try:
            yield
        finally:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def _bounded_tau_run(
    config,
    *,
    task_timeout_sec: float,
    existing_rows: list[dict[str, Any]] | None = None,
    pending_pairs: list[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    from tau_bench.envs import get_env

    random.seed(config.seed)
    time_str = datetime.now().strftime("%m%d%H%M%S")
    ckpt_path = _ckpt_path_for_config(config, time_str=time_str)
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading bootstrap env for {config.env} (user strategy: human)")
    env = get_env(
        config.env,
        user_strategy="human",
        user_model=config.user_model,
        user_provider=None,
        task_split=config.task_split,
        task_index=0,
    )
    end_index = len(env.tasks) if config.end_index == -1 else min(config.end_index, len(env.tasks))
    results: list[dict[str, Any]] = list(existing_rows or [])
    config_payload = dict(config.model_dump())
    if pending_pairs is not None:
        task_pairs = list(pending_pairs)
        print(f"Running task/trial pairs {task_pairs[:10]}{'...' if len(task_pairs) > 10 else ''} (checkpoint path: {ckpt_path})")
    elif config.task_ids and len(config.task_ids) > 0:
        task_pairs = [(idx, trial) for trial in range(config.num_trials) for idx in config.task_ids]
        print(f"Running tasks {config.task_ids} (checkpoint path: {ckpt_path})")
    else:
        task_pairs = [
            (idx, trial)
            for trial in range(config.num_trials)
            for idx in range(config.start_index, end_index)
        ]
        print(f"Running tasks {config.start_index} to {end_index} (checkpoint path: {ckpt_path})")

    if config.shuffle:
        random.shuffle(task_pairs)
    if results:
        _atomic_write_json(ckpt_path, results)
    with ThreadPoolExecutor(max_workers=config.max_concurrency) as executor:
        future_to_pair = {}
        for idx, trial in task_pairs:
            print(f"Running task {idx} trial {trial}")
            future = executor.submit(
                _run_task_with_timeout,
                config_payload=config_payload,
                idx=idx,
                trial=trial,
                timeout_sec=task_timeout_sec,
            )
            future_to_pair[future] = (idx, trial)
        for future in as_completed(future_to_pair):
            row = future.result()
            print("✅" if float(row.get("reward", 0.0) or 0.0) == 1.0 else "❌", f"task_id={row['task_id']}", row.get("info"))
            print("-----")
            results.append(row)
            _atomic_write_json(ckpt_path, results)

    _display_metrics_rows(results)
    _atomic_write_json(ckpt_path, results)
    print(f"\n📄 Results saved to {ckpt_path}\n")
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=sorted(KNOWN_STRATEGIES))
    p.add_argument("--env", required=True, choices=["retail", "airline"])
    p.add_argument("--num-tasks", type=int, required=True)
    p.add_argument("--num-trials", type=int, default=1)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--agent-temperature",
        type=float,
        default=0.01,
        help="Agent decoding temperature. Default 0.01, matching the baseline protocol.",
    )
    p.add_argument(
        "--user-temperature",
        type=float,
        default=1.0,
        help="User-simulator decoding temperature. Default 1.0, matching the baseline protocol.",
    )
    p.add_argument("--max-concurrency", type=int, default=10)
    p.add_argument("--task-split", default="test", choices=["train", "test", "dev"])
    p.add_argument("--log-dir", default=None, help="Default: results/{method}_{env}_seed{seed}/ (relative to cwd)")
    args = p.parse_args()

    # Wire our agents into tau_bench (monkey-patch agent_factory).
    register_ig_pipeline_agents(env_name=args.env)

    # Side-channel: pass real strategy via env var; tau_bench sees "tool-calling".
    os.environ[ENV_VAR] = args.method
    # The Decomposer goal proposer samples at non-zero temperature. Give it the
    # declared evaluation seed so seed-labelled runs are reproducible and its
    # disk cache cannot collapse distinct seeds into one routing trace.
    os.environ["IG_PIPELINE_SEED"] = str(args.seed)

    # Canonicalize OpenAI env vars so LiteLLM always targets the declared vLLM
    # endpoint, even when the parent shell inherited unrelated values (for
    # example a JupyterHub OPENAI_API_BASE). The scripts set OPENAI_BASE_URL
    # explicitly; keep OPENAI_API_BASE in lockstep with that value.
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:18000/v1")
    os.environ["OPENAI_BASE_URL"] = base_url
    # LiteLLM's OpenAI provider follows OPENAI_API_BASE for base URL overrides.
    os.environ["OPENAI_API_BASE"] = base_url
    # Keep the τ-bench user simulator in visible-response mode during eval.
    # Hidden reasoning on the user side was getting stripped into empty turns,
    # which prevented the dialogue from progressing into meaningful verify states.
    configure_user_sim_generation(
        temperature=args.user_temperature,
        seed=args.seed,
        enable_thinking=False,
    )
    os.environ["IG_PIPELINE_USER_TEMPERATURE"] = str(args.user_temperature)
    os.environ["IG_PIPELINE_USER_SEED"] = str(args.seed)

    # Guardrail: tau-bench tool-calling can exceed the served model context due to
    # long tool observations; patch its litellm completion call-sites to truncate.
    from ig_pipeline.utils.tau_bench_context_window import apply_tau_bench_completion_patch

    apply_tau_bench_completion_patch()

    # Upstream tau-bench (commit pinned in this repo's runbook) builds an env once
    # before running tasks, solely to read tool schemas + wiki. That construction
    # can fail when task_index is left unset. Patch the entrypoint to always pass
    # a valid task_index for that initial env build (does not affect per-task envs).
    import tau_bench.envs as tb_envs
    import tau_bench.run as tb_run
    if not hasattr(tb_run, "_ig_pipeline_original_get_env"):
        tb_run._ig_pipeline_original_get_env = tb_envs.get_env  # type: ignore[attr-defined]

        def _get_env_safe(*a, **kw):  # type: ignore[no-untyped-def]
            if kw.get("task_index") is None:
                kw["task_index"] = 0
            return tb_run._ig_pipeline_original_get_env(*a, **kw)  # type: ignore[attr-defined]

        tb_run.get_env = _get_env_safe  # type: ignore[assignment]

    # Path is interpreted relative to cwd; scripts run from the ig_pipeline/ repo root,
    # so this resolves to <repo>/results/<method>_<env>_seed<seed>/. Aggregator and
    # run_all.sh look in the same place.
    log_dir = args.log_dir or f"results/{args.method}_{args.env}_seed{args.seed}/"
    log_dir_path = Path(log_dir)

    from tau_bench.types import RunConfig

    # Pass strategy as "tool-calling" to satisfy tau_bench's literal-list assert.
    effective_num_trials = 1 if _should_cache_base_qwen_trials(args) else args.num_trials

    config = RunConfig(
        env=args.env,
        agent_strategy="tool-calling",
        model="Qwen/Qwen3-8B",
        model_provider="openai",
        user_model="Qwen/Qwen3-8B",
        user_model_provider="openai",
        user_strategy="llm",
        task_split=args.task_split,
        start_index=args.start_index,
        end_index=args.start_index + args.num_tasks,
        num_trials=effective_num_trials,
        max_concurrency=args.max_concurrency,
        log_dir=log_dir,
        seed=args.seed,
        shuffle=False,
        temperature=args.agent_temperature,
        task_ids=[],
        few_shot_displays_path=None,
    )

    prov = build_eval_provenance(
        method=args.method,
        env=args.env,
        seed=args.seed,
        num_tasks=args.num_tasks,
        num_trials=args.num_trials,
        task_split=args.task_split,
    )
    existing_rows, pending_pairs = _prepare_results_dir_for_run(
        log_dir=log_dir_path,
        provenance=prov,
        start_index=args.start_index,
        num_tasks=args.num_tasks,
        num_trials=args.num_trials,
    )

    # tau-bench builds ckpt_path by interpolating model IDs directly into the
    # filename, which can include '/' (e.g., "Qwen/Qwen3-8B") and therefore
    # implicitly creates subdirectories. Pre-create that parent directory so
    # tau-bench doesn't crash while writing checkpoints.
    ckpt_path = _ckpt_path_for_config(
        config,
        time_str=datetime.now().strftime("%m%d%H%M%S"),
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    task_timeout_sec = _task_timeout_seconds()
    results = _bounded_tau_run(
        config,
        task_timeout_sec=task_timeout_sec,
        existing_rows=existing_rows,
        pending_pairs=pending_pairs,
    )
    payload = _normalize_results(results)
    if _should_cache_base_qwen_trials(args):
        payload = _expand_deterministic_trials(payload, num_trials=args.num_trials)

    with _exclusive_eval_lock(log_dir_path / ".run_eval.lock"):
        # tau-bench writes its own checkpoint file, but its filename embeds
        # `user_model` and can include '/', which ends up creating nested
        # directories. Our pipeline validators/aggregator expect flat `*.json`
        # result files under log_dir, so we also write a canonical results file.
        out_path = log_dir_path / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        _atomic_write_json(out_path, payload)

        require_rows_valid(
            payload,
            expected=args.num_tasks * args.num_trials,
            label=f"{args.method}/{args.env}/seed{args.seed}",
            expected_task_ids=range(args.start_index, args.start_index + args.num_tasks),
            expected_trials=range(args.num_trials),
        )
        write_provenance(log_dir_path, prov)


if __name__ == "__main__":
    main()
