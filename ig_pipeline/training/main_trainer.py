"""Training entry point for query_generator DAPO variants.

The default path applies the mode-conditioned IG reward patch used by the
current uncertainty-aware pipeline. Set
`IG_PIPELINE_TRAINING_VARIANT=strict_ig` to run the strict clarify-only IG
baseline backed by the reference reward patch.
"""

from __future__ import annotations

import os
import socket
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
IG_DIR = os.environ.get(
    "IG_QUERY_GENERATOR_DIR",
    os.path.join(PROJECT_ROOT, "query-generator-training"),
)
VERL_DIR = os.environ.get("VERL_DIR", "/path/to/verl")

# Make IG and verl importable.
sys.path.insert(0, IG_DIR)
sys.path.insert(0, os.path.join(IG_DIR, "reward"))
sys.path.insert(0, VERL_DIR)

import hydra  # noqa: E402
import ray  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

_RAY_ENV_PASSTHROUGH = (
    "VLLM_USE_V1",
    "VLLM_ATTENTION_BACKEND",
    "VLLM_LOGGING_LEVEL",
    "VLLM_DISABLE_COMPILE_CACHE",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "PYTORCH_CUDA_ALLOC_CONF",
)


def _training_variant() -> str:
    return os.environ.get("IG_PIPELINE_TRAINING_VARIANT", "mode_aware").strip().lower()


def _config_path() -> str:
    """Pick a Hydra config dir; prefer verl's DAPO recipe, then the reward implementation."""
    cand1 = os.path.join(VERL_DIR, "recipe/dapo/config")
    cand2 = os.path.join(IG_DIR, "verl_recipe/config")
    if os.path.isdir(cand1):
        return cand1
    if os.path.isdir(cand2):
        return cand2
    raise FileNotFoundError(f"No Hydra config dir found. Tried: {cand1}, {cand2}")


@hydra.main(config_path=_config_path(), config_name="dapo_trainer", version_base=None)
def main(config):
    training_variant = _training_variant()
    banner = "strict clarify-only IG reward" if training_variant in {"strict_ig", "strict", "ig_strict"} else "mode-conditioned IG reward"
    print("\n" + "=" * 70, flush=True)
    print(f"IG-Pipeline QueryGenerator Training ({banner})", flush=True)
    print("=" * 70, flush=True)
    print(f"Host: {socket.gethostname()}", flush=True)
    print(f"PYTHONPATH includes: {IG_DIR}, {VERL_DIR}", flush=True)
    print("=" * 70 + "\n", flush=True)

    # Keep the launch shell's CUDA visibility for Ray actors.
    # Ray can otherwise rewrite CUDA_VISIBLE_DEVICES for workers and move the
    # training pool onto a different physical GPU pair than the launch shell selected.
    # The controller actor is CPU-only, but verl imports still probe CUDA capability
    # during trainer construction and fail if Ray empties CUDA_VISIBLE_DEVICES.
    os.environ.setdefault("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")

    if not ray.is_initialized():
        # On this server, importing verl before ray.init() can wedge the driver
        # inside ray.init() after the connection/startup log lines. Keep the
        # pre-init path limited to stdlib + Ray and pass the env through the
        # launch shell instead of a Ray runtime_env.
        ray_init_kwargs = OmegaConf.to_container(config.ray_kwargs.get("ray_init", {}), resolve=True) or {}
        ray_init_kwargs.pop("runtime_env", None)
        if training_variant in {"strict_ig", "strict", "ig_strict"}:
            ray_init_kwargs.pop("address", None)
            ray_init_kwargs.setdefault("include_dashboard", False)
        else:
            ray_init_kwargs.setdefault("address", "auto")
        print(f"[main_trainer] ray.init kwargs: {ray_init_kwargs}", flush=True)
        ray.init(**ray_init_kwargs)
    print("[main_trainer] ray.init returned", flush=True)

    import sitecustomize as _ig_sitecustomize

    _ig_sitecustomize.apply_deferred_vllm_patches()
    os.environ.pop("IG_DELAY_VLLM_SITECUSTOMIZE", None)
    print("[main_trainer] applied deferred sitecustomize patches", flush=True)

    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    try:
        from verl.utils.device import auto_set_ascend_device_name as _auto_set_device
    except ImportError:
        from verl.utils.device import auto_set_device as _auto_set_device

    config = migrate_legacy_reward_impl(config)
    _auto_set_device(config)

    try:
        # Current Ray on this server can stall before a CPU-only controller actor
        # ever enters its run() method. Run the light-weight controller locally
        # after ray.init(); the trainer still spawns its real distributed workers
        # through Ray inside _run_training_impl().
        _run_training_impl(config)
    finally:
        if ray.is_initialized():
            ray.shutdown()


def _run_training_impl(config):
    from pprint import pprint

    from omegaconf import OmegaConf

    print(
        f"[main_trainer] local task runner starting on host={socket.gethostname()} pid={os.getpid()}",
        flush=True,
    )
    OmegaConf.resolve(config)
    pprint(OmegaConf.to_container(config, resolve=True))
    print("[main_trainer] resolved config", flush=True)

    # Choose the reward patch based on the selected training variant.
    training_variant = _training_variant()
    if training_variant in {"strict_ig", "strict", "ig_strict"}:
        from ig_pipeline.training.trainer_patch_mode import (
            patch_compute_kl_related_metrics_with_modes,
        )

        patch_compute_kl_related_metrics_with_modes()
        print("[main_trainer] applied strict IG trainer patch (clarify-only mode-aware path)", flush=True)
    else:
        # Apply OUR patch (which itself calls IG's patch_compute_kl_related_metrics).
        from ig_pipeline.training.trainer_patch_mode import (
            patch_compute_kl_related_metrics_with_modes,
        )

        patch_compute_kl_related_metrics_with_modes()
        print("[main_trainer] applied mode-aware trainer patch", flush=True)

    # ---- Bootstrap against the current verl worker/trainer APIs. ----
    from verl.single_controller.ray import RayWorkerGroup
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils import hf_processor, hf_tokenizer
    from verl.utils.fs import copy_to_local
    from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker

    print(f"[main_trainer] copy_to_local start: {config.actor_rollout_ref.model.path}", flush=True)
    local_path = copy_to_local(
        config.actor_rollout_ref.model.path,
        use_shm=config.actor_rollout_ref.model.get("use_shm", False),
    )
    print(f"[main_trainer] copy_to_local done: {local_path}", flush=True)
    trust_remote_code = config.data.get("trust_remote_code", False)
    print("[main_trainer] building tokenizer/processor", flush=True)
    tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
    processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
    print("[main_trainer] tokenizer/processor ready", flush=True)

    ray_worker_group_cls = RayWorkerGroup
    role_worker_mapping = {}
    global_pool_id = "global_pool"
    resource_pool_spec = {global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes}
    mapping = {}

    lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
    ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
    actor_role = Role.ActorRolloutRef if need_reference_policy(config) and not ref_in_actor else Role.ActorRollout
    role_worker_mapping[actor_role] = ray.remote(ActorRolloutRefWorker)
    mapping[actor_role] = global_pool_id

    if need_critic(config):
        role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
        mapping[Role.Critic] = global_pool_id

    resource_pool_manager = ResourcePoolManager(
        resource_pool_spec=resource_pool_spec, mapping=mapping,
    )
    print(
        f"[main_trainer] resource pools ready: {resource_pool_spec} mapping={mapping}",
        flush=True,
    )

    from verl_recipe.dapo_ray_trainer import RayDAPOTrainer

    print("[main_trainer] constructing RayDAPOTrainer", flush=True)
    trainer = RayDAPOTrainer(
        config=config,
        tokenizer=tokenizer,
        processor=processor,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=ray_worker_group_cls,
    )
    print("[main_trainer] trainer constructed", flush=True)
    # The DAPO trainer only enters its validation path when val_reward_fn is not None.
    # Validation itself reads rm_scores from the generated batch, so a sentinel is sufficient here.
    trainer.reward_fn = None
    trainer.val_reward_fn = True
    print("[main_trainer] init_workers start", flush=True)
    trainer.init_workers()
    print("[main_trainer] init_workers done", flush=True)
    print("[main_trainer] fit start", flush=True)
    trainer.fit()
    print("[main_trainer] fit done", flush=True)


@ray.remote(num_cpus=1)
class _PatchedTaskRunner:
    """Mode-aware adaptation of the reference log-probability reward task runner."""

    def run(self, config):
        _run_training_impl(config)


if __name__ == "__main__":
    main()
