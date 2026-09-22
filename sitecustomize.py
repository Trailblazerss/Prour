"""Runtime compatibility shims for shared-cluster Python environments.

This repo runs on a long-lived server image where Ray and OpenTelemetry can be
version-skewed relative to each other. Ray 2.55's dashboard telemetry path
imports ``OtelComponentTypeValues`` from the incubating semconv module, but the
installed OpenTelemetry build here lacks that enum entirely. Importing Ray's
dashboard then fails before training can start.

The training/eval shell entrypoints prepend this repo root to ``PYTHONPATH``,
so Python auto-imports this ``sitecustomize`` module on interpreter startup. We
use that hook to install the smallest possible compatibility shim for the
missing enum, without mutating site-packages in place.
"""

from __future__ import annotations

from enum import Enum
import json
import os
import sys
from typing import Final

_IG_DISABLE_VLLM_IMPORT_HOOK = os.environ.get("IG_DISABLE_VLLM_IMPORT_HOOK") == "1"
if not _IG_DISABLE_VLLM_IMPORT_HOOK:
    import importlib.abc
    import importlib.machinery


def _force_compatible_vllm_engine_for_sdpa() -> None:
    """Keep SDPA on the vLLM-compatible v0 engine path."""

    backend = os.environ.get("VLLM_ATTENTION_BACKEND", "").strip().upper()
    use_v1 = os.environ.get("VLLM_USE_V1", "").strip().lower()
    if backend == "TORCH_SDPA" and use_v1 not in {"", "0", "false", "no"}:
        os.environ["VLLM_USE_V1"] = "0"


def _patch_opentelemetry_semconv() -> None:
    try:
        from opentelemetry.semconv._incubating.attributes import (
            otel_attributes as otel_attrs,
        )
    except Exception:
        return

    if hasattr(otel_attrs, "OtelComponentTypeValues"):
        return

    class OtelComponentTypeValues(Enum):
        PROMETHEUS_HTTP_TEXT_METRIC_EXPORTER: Final = (
            "prometheus_http_text_metric_exporter"
        )

    otel_attrs.OtelComponentTypeValues = OtelComponentTypeValues


def _patch_metric_reader_init() -> None:
    try:
        from opentelemetry.sdk.metrics.export import MetricReader
    except Exception:
        return

    original_init = getattr(MetricReader, "_ig_original_init", MetricReader.__init__)
    MetricReader._ig_original_init = original_init

    if getattr(MetricReader.__init__, "_ig_accepts_otel_component_type", False):
        return

    def patched_init(self, *args, **kwargs):
        kwargs.pop("otel_component_type", None)
        return original_init(self, *args, **kwargs)

    patched_init._ig_accepts_otel_component_type = True
    MetricReader.__init__ = patched_init


def _patch_meter_histogram() -> None:
    try:
        from opentelemetry.sdk.metrics import Meter
    except Exception:
        return

    original_create_histogram = getattr(
        Meter, "_ig_original_create_histogram", Meter.create_histogram
    )
    Meter._ig_original_create_histogram = original_create_histogram

    if getattr(Meter.create_histogram, "_ig_accepts_bucket_advisory", False):
        return

    def patched_create_histogram(self, *args, **kwargs):
        kwargs.pop("explicit_bucket_boundaries_advisory", None)
        return original_create_histogram(self, *args, **kwargs)

    patched_create_histogram._ig_accepts_bucket_advisory = True
    Meter.create_histogram = patched_create_histogram


_patch_opentelemetry_semconv()
_patch_metric_reader_init()
_patch_meter_histogram()


def _patch_transformers_tokenizer_compat() -> None:
    """Backfill tokenizer attributes that older vLLM code still expects.

    The current env ships a Transformers build whose Qwen tokenizer class does
    not expose `all_special_tokens_extended`, but vLLM 0.8.5 reads that
    attribute while building its cached tokenizer wrapper. A simple alias to
    `all_special_tokens` is sufficient here because vLLM's cached wrapper only
    needs a stable list of special-token strings.
    """
    try:
        from transformers import PreTrainedTokenizerBase
    except Exception:
        return

    if hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        return

    @property
    def all_special_tokens_extended(self):  # type: ignore[override]
        try:
            return list(self.all_special_tokens)
        except Exception:
            return []

    PreTrainedTokenizerBase.all_special_tokens_extended = all_special_tokens_extended  # type: ignore[attr-defined]


_patch_transformers_tokenizer_compat()


def _patch_vllm_run_headless() -> None:
    try:
        import uvloop
        import vllm.entrypoints.cli.serve as serve
    except Exception:
        return

    if hasattr(serve, "run_headless"):
        return

    def run_headless(args):
        uvloop.run(serve.run_server(args))

    serve.run_headless = run_headless


def _patch_verl_vllm_cli_args() -> None:
    try:
        import vllm.entrypoints.cli.main as cli_main
        from verl.workers.rollout.vllm_rollout import utils as rollout_utils
        from vllm.utils import FlexibleArgumentParser
    except Exception:
        return

    if getattr(
        rollout_utils.build_cli_args_from_config,
        "_ig_filters_unsupported_vllm_flags",
        False,
    ):
        return

    parser = FlexibleArgumentParser(description="vLLM CLI")
    subparsers = parser.add_subparsers(required=False, dest="subparser")
    for cmd_module in cli_main.CMD_MODULES:
        for cmd in cmd_module.cmd_init():
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)

    serve_parser = subparsers.choices.get("serve")
    if serve_parser is None:
        return

    supported_dests = {action.dest for action in serve_parser._actions}
    original = rollout_utils.build_cli_args_from_config

    def patched_build_cli_args_from_config(config: dict[str, object]) -> list[str]:
        filtered_config = {}
        dropped_keys = []
        for key, value in config.items():
            if key in supported_dests:
                if key == "compilation_config":
                    value = "0"
                filtered_config[key] = value
            else:
                dropped_keys.append(key)

        if dropped_keys:
            dropped_keys.sort()
            print(
                "sitecustomize: dropping unsupported vLLM serve args:",
                ", ".join(dropped_keys),
            )

        return original(filtered_config)

    patched_build_cli_args_from_config._ig_filters_unsupported_vllm_flags = True
    rollout_utils.build_cli_args_from_config = patched_build_cli_args_from_config
    try:
        from verl.workers.rollout.vllm_rollout import vllm_async_server
    except Exception:
        return
    vllm_async_server.build_cli_args_from_config = patched_build_cli_args_from_config


def _patch_verl_vllm_rollout_compilation() -> None:
    try:
        from verl.workers.rollout.vllm_rollout import vllm_async_server
    except Exception:
        return

    target = vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs
    if getattr(target, "_ig_forces_safe_compilation_config", False):
        return

    def patched_preprocess_engine_kwargs(self, engine_kwargs: dict) -> None:
        # This vLLM build accepts the conservative compilation disable flag as
        # a scalar (`0`), not the newer JSON object schema. Keep rollout
        # launches on the most compatible path.
        engine_kwargs["compilation_config"] = "0"
        engine_kwargs.pop("cuda_graph_sizes", None)

    patched_preprocess_engine_kwargs._ig_forces_safe_compilation_config = True
    vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs = patched_preprocess_engine_kwargs


def _patch_verl_vllm_server_runtime_env() -> None:
    try:
        import asyncio

        import ray
        from verl.workers.rollout.vllm_rollout import vllm_async_server
    except Exception:
        return

    target = vllm_async_server.vLLMReplica.launch_servers
    if getattr(target, "_ig_propagates_runtime_env", False):
        return

    passthrough_keys = (
        "VLLM_USE_V1",
        "VLLM_ATTENTION_BACKEND",
        "VLLM_LOGGING_LEVEL",
        "VLLM_DISABLE_COMPILE_CACHE",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTHONPATH",
    )

    async def patched_launch_servers(self):
        assert len(self.workers) == self.world_size, (
            f"worker number {len(self.workers)} not equal to world size {self.world_size}"
        )

        self._validate_launch_requirements()

        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (
                        ray.get_runtime_context().get_node_id(),
                        ray.get_runtime_context().get_accelerator_ids()[
                            vllm_async_server.get_resource_name()
                        ][0],
                    )
                )
                for worker in self.workers
            ]
        )
        worker_cuda_visible_devices = [worker_info[1] for worker_info in worker_infos]
        worker_node_ids = [worker_info[0] for worker_info in worker_infos]

        nnodes, gpus_per_replica_node = self.nnodes, self.gpus_per_replica_node
        for node_rank in range(nnodes):
            workers = self.workers[
                node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node
            ]
            node_cuda_visible_devices = ",".join(
                worker_cuda_visible_devices[
                    node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node
                ]
            )
            node_id = worker_node_ids[node_rank * gpus_per_replica_node]
            prefix = self._get_server_name_prefix()
            if self.is_reward_model:
                name = f"{prefix}server_reward_{self.replica_rank}_{node_rank}{self.name_suffix}"
            elif self.is_teacher_model:
                name = f"{prefix}server_teacher_{self.replica_rank}_{node_rank}{self.name_suffix}"
            else:
                name = f"{prefix}server_{self.replica_rank}_{node_rank}{self.name_suffix}"

            env_vars = {
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
                "NCCL_CUMEM_ENABLE": "0",
            }
            for key in passthrough_keys:
                value = os.environ.get(key)
                if value is not None:
                    env_vars[key] = value

            server = self.server_class.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,
                ),
                runtime_env={"env_vars": env_vars},
                name=name,
                max_concurrency=self.max_concurrency,
            ).remote(
                config=self.config,
                model_config=self.model_config,
                rollout_mode=self.rollout_mode,
                workers=workers,
                replica_rank=self.replica_rank,
                node_rank=node_rank,
                gpus_per_node=gpus_per_replica_node,
                nnodes=nnodes,
                cuda_visible_devices=node_cuda_visible_devices,
            )
            self.servers.append(server)

        master_address, master_port, dp_rpc_port = await self.servers[0].get_master_address.remote()
        await asyncio.gather(
            *[
                server.launch_server.remote(
                    master_address=master_address,
                    master_port=master_port,
                    dp_rpc_port=dp_rpc_port,
                )
                for server in self.servers
            ]
        )

        server_address, server_port = await self.servers[0].get_server_address.remote()
        self._server_handle = self.servers[0]
        self._server_address = (
            f"[{server_address}]:{server_port}"
            if vllm_async_server.is_valid_ipv6_address(server_address)
            else f"{server_address}:{server_port}"
        )

    patched_launch_servers._ig_propagates_runtime_env = True
    vllm_async_server.vLLMReplica.launch_servers = patched_launch_servers


def _patch_vllm_async_llm() -> None:
    try:
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.engine.async_llm_engine import AsyncLLMEngine
        from vllm import envs
    except Exception:
        return

    original_from_vllm_config = getattr(
        AsyncLLM,
        "_ig_original_from_vllm_config",
        AsyncLLM.from_vllm_config,
    )
    AsyncLLM._ig_original_from_vllm_config = original_from_vllm_config

    if not getattr(AsyncLLM.from_vllm_config, "_ig_supports_v0_fallback", False):
        class _CompatV0AsyncLLM:
            def __init__(self, engine, model_config):
                self._engine = engine
                self.model_config = model_config

            def __getattr__(self, name):
                return getattr(self._engine, name)

            async def collective_rpc(
                self,
                method,
                timeout=None,
                args=(),
                kwargs=None,
            ):
                return self._engine.engine.collective_rpc(
                    method=method,
                    timeout=timeout,
                    args=args,
                    kwargs=kwargs,
                )

            async def reset_mm_cache(self) -> None:
                return None

            async def wait_for_requests_to_drain(self) -> None:
                return None

            async def get_supported_tasks(self):
                return ()

        @classmethod
        def patched_from_vllm_config(
            cls,
            vllm_config,
            start_engine_loop=True,
            usage_context=None,
            stat_loggers=None,
            disable_log_requests=False,
            disable_log_stats=False,
        ):
            if envs.VLLM_USE_V1:
                return original_from_vllm_config(
                    vllm_config=vllm_config,
                    start_engine_loop=start_engine_loop,
                    usage_context=usage_context,
                    stat_loggers=stat_loggers,
                    disable_log_requests=disable_log_requests,
                    disable_log_stats=disable_log_stats,
                )

            engine = AsyncLLMEngine.from_vllm_config(
                vllm_config=vllm_config,
                start_engine_loop=start_engine_loop,
                usage_context=usage_context,
                stat_loggers=stat_loggers,
                disable_log_requests=disable_log_requests,
                disable_log_stats=disable_log_stats,
            )
            return _CompatV0AsyncLLM(engine=engine, model_config=vllm_config.model_config)

        patched_from_vllm_config._ig_supports_v0_fallback = True
        AsyncLLM.from_vllm_config = patched_from_vllm_config

    if not hasattr(AsyncLLM, "reset_mm_cache"):
        async def reset_mm_cache(self) -> None:
            return None

        AsyncLLM.reset_mm_cache = reset_mm_cache

    if not hasattr(AsyncLLM, "wait_for_requests_to_drain"):
        async def wait_for_requests_to_drain(self) -> None:
            return None

        AsyncLLM.wait_for_requests_to_drain = wait_for_requests_to_drain


def _install_vllm_async_llm_import_hook() -> None:
    """Patch AsyncLLM when its module is imported, not at worker startup."""

    target_module = "vllm.v1.engine.async_llm"
    if getattr(_install_vllm_async_llm_import_hook, "_ig_installed", False):
        return

    class _AsyncLLMPatchLoader(importlib.abc.Loader):
        def __init__(self, wrapped_loader):
            self._wrapped_loader = wrapped_loader

        def create_module(self, spec):
            create_module = getattr(self._wrapped_loader, "create_module", None)
            if create_module is None:
                return None
            return create_module(spec)

        def exec_module(self, module):
            exec_module = getattr(self._wrapped_loader, "exec_module", None)
            if exec_module is None:
                raise ImportError(f"Loader for {target_module} cannot exec module")

            exec_module(module)
            _patch_vllm_async_llm()

    class _AsyncLLMPatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_module:
                return None

            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return None

            spec.loader = _AsyncLLMPatchLoader(spec.loader)
            return spec

    if target_module in sys.modules:
        _patch_vllm_async_llm()
    else:
        sys.meta_path.insert(0, _AsyncLLMPatchFinder())

    _install_vllm_async_llm_import_hook._ig_installed = True


def _patch_vllm_empty_multimodal_inputs() -> None:
    try:
        from vllm.inputs.preprocess import InputPreprocessor
        from vllm.inputs.preprocess import token_inputs
    except Exception:
        return

    original = getattr(
        InputPreprocessor,
        "_ig_original_process_multimodal",
        InputPreprocessor._process_multimodal,
    )
    original_async = getattr(
        InputPreprocessor,
        "_ig_original_process_multimodal_async",
        InputPreprocessor._process_multimodal_async,
    )
    InputPreprocessor._ig_original_process_multimodal = original
    InputPreprocessor._ig_original_process_multimodal_async = original_async

    if getattr(InputPreprocessor._process_multimodal, "_ig_skips_empty_mm", False) and getattr(
        InputPreprocessor._process_multimodal_async,
        "_ig_skips_empty_mm",
        False,
    ):
        return

    def patched_process_multimodal(
        self,
        prompt,
        mm_data,
        mm_processor_kwargs,
        lora_request,
        return_mm_hashes=False,
    ):
        has_real_modal_payload = bool(mm_data) and any(bool(value) for value in mm_data.values())
        if not has_real_modal_payload:
            if isinstance(prompt, list):
                return token_inputs(prompt_token_ids=prompt)
            prompt_token_ids = self._tokenize_prompt(prompt, lora_request=lora_request)
            return token_inputs(prompt=prompt, prompt_token_ids=prompt_token_ids)

        return original(
            self,
            prompt,
            mm_data,
            mm_processor_kwargs,
            lora_request,
            return_mm_hashes=return_mm_hashes,
        )

    patched_process_multimodal._ig_skips_empty_mm = True
    InputPreprocessor._process_multimodal = patched_process_multimodal

    async def patched_process_multimodal_async(
        self,
        prompt,
        mm_data,
        mm_processor_kwargs,
        lora_request,
        return_mm_hashes=False,
    ):
        has_real_modal_payload = bool(mm_data) and any(bool(value) for value in mm_data.values())
        if not has_real_modal_payload:
            if isinstance(prompt, list):
                return token_inputs(prompt_token_ids=prompt)
            prompt_token_ids = self._tokenize_prompt(prompt, lora_request=lora_request)
            return token_inputs(prompt=prompt, prompt_token_ids=prompt_token_ids)

        return await original_async(
            self,
            prompt,
            mm_data,
            mm_processor_kwargs,
            lora_request,
            return_mm_hashes=return_mm_hashes,
        )

    patched_process_multimodal_async._ig_skips_empty_mm = True
    InputPreprocessor._process_multimodal_async = patched_process_multimodal_async


def _patch_vllm_cuda_torch_sdpa_backend() -> None:
    try:
        from vllm.platforms import cuda as vllm_cuda
        from vllm.platforms.interface import _Backend
    except Exception:
        return

    target = vllm_cuda.CudaPlatform.get_attn_backend_cls
    if getattr(target, "_ig_supports_torch_sdpa_cuda", False):
        return

    original = getattr(
        vllm_cuda.CudaPlatform,
        "_ig_original_get_attn_backend_cls",
        target.__func__,
    )
    vllm_cuda.CudaPlatform._ig_original_get_attn_backend_cls = original

    def patched_get_attn_backend_cls(
        cls,
        selected_backend,
        head_size,
        dtype,
        kv_cache_dtype,
        block_size,
        use_v1,
        use_mla,
    ) -> str:
        if selected_backend == _Backend.TORCH_SDPA:
            vllm_cuda.logger.info("Using Torch SDPA backend.")
            return "vllm.attention.backends.torch_sdpa.TorchSDPABackend"

        return original(
            cls,
            selected_backend,
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_v1,
            use_mla,
        )

    patched_get_attn_backend_cls._ig_supports_torch_sdpa_cuda = True
    vllm_cuda.CudaPlatform.get_attn_backend_cls = classmethod(
        patched_get_attn_backend_cls
    )


def _patch_vllm_shared_gpu_memory_profile() -> None:
    try:
        from vllm.v1.worker import gpu_worker
    except Exception:
        return

    target = gpu_worker.Worker.determine_available_memory
    if getattr(target, "_ig_relaxes_shared_gpu_memory_check", False):
        return

    original = getattr(
        gpu_worker.Worker,
        "_ig_original_determine_available_memory",
        target,
    )
    gpu_worker.Worker._ig_original_determine_available_memory = original

    def patched_determine_available_memory(self) -> int:
        # Shared GPUs can free memory between the initial mem_get_info probe and
        # the post-profile probe. Keep the profiled KV-cache estimate and warn
        # instead of failing the engine boot on that benign drift.
        gpu_worker.torch.cuda.empty_cache()
        gpu_worker.torch.cuda.reset_peak_memory_stats()

        _, total_gpu_memory = gpu_worker.torch.cuda.mem_get_info()
        self.model_runner.profile_run()

        free_gpu_memory, _ = gpu_worker.torch.cuda.mem_get_info()
        if self.init_gpu_memory != free_gpu_memory:
            gpu_worker.logger.warning(
                "Shared-GPU memory drift during vLLM profiling: initial free "
                "memory %s, current free memory %s. Continuing with the "
                "profiled KV-cache estimate.",
                self.init_gpu_memory,
                free_gpu_memory,
            )

        peak_memory = gpu_worker.torch.cuda.memory_stats()["allocated_bytes.all.peak"]

        # Check for any memory left around that may have been allocated on the
        # GPU outside of torch. NCCL operations, for example, can use a few GB
        # during a forward pass.
        gpu_worker.torch.cuda.empty_cache()
        torch_allocated_bytes = gpu_worker.torch.cuda.memory_stats()[
            "allocated_bytes.all.current"
        ]
        total_allocated_bytes = (
            gpu_worker.torch.cuda.mem_get_info()[1]
            - gpu_worker.torch.cuda.mem_get_info()[0]
        )
        non_torch_allocations = total_allocated_bytes - torch_allocated_bytes
        if non_torch_allocations > 0:
            peak_memory += non_torch_allocations

        available_kv_cache_memory = (
            total_gpu_memory * self.cache_config.gpu_memory_utilization
            - peak_memory
        )
        return int(available_kv_cache_memory)

    patched_determine_available_memory._ig_relaxes_shared_gpu_memory_check = True
    gpu_worker.Worker.determine_available_memory = patched_determine_available_memory

def apply_deferred_vllm_patches() -> None:
    _patch_vllm_run_headless()
    _patch_verl_vllm_cli_args()
    _patch_verl_vllm_rollout_compilation()
    _patch_verl_vllm_server_runtime_env()
    _patch_vllm_shared_gpu_memory_profile()
    _patch_vllm_async_llm()
    _patch_vllm_empty_multimodal_inputs()
    _patch_vllm_cuda_torch_sdpa_backend()


# Keep the heavy vLLM imports deferred for normal driver startup when the env
# var is set. The rollout server actor patches AsyncLLM lazily via an import
# hook, so generic Ray workers stay light enough to start normally.
_force_compatible_vllm_engine_for_sdpa()
if not _IG_DISABLE_VLLM_IMPORT_HOOK:
    _install_vllm_async_llm_import_hook()

if os.environ.get("IG_DELAY_VLLM_SITECUSTOMIZE") != "1":
    apply_deferred_vllm_patches()
