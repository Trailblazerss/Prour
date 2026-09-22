#!/usr/bin/env bash
# DAPO training of the QueryGenerator with the mode-conditioned IG reward.
#
# GPU layout under the normal phase 03 allocation
#   QWEN_GPU_ID (default 0): multi-role Qwen3-8B vLLM server (port 18000) —
#          provides user-sim and
#          verifier answers during reward computation. Must already be running
#          (scripts/01_serve_models.sh).
#   QUERY_GENERATOR_GPU_ID (default 1): this script — DAPO actor + vLLM rollout for
#          Qwen3-1.7B. Default is one training GPU; if the paper-sized rollout
#          window needs more headroom, rerun with `N_GPUS=2` and reserve a
#          second physical GPU for the QueryGenerator worker.
#
# Before running:
#   1. Ensure :18000 is up: `bash scripts/01_serve_models.sh`
#   2. Stop the QueryGenerator server on :18002 (it's the model being trained):
#         SKIP_QUERY_GENERATOR=1 bash scripts/01_serve_models.sh
#      OR just kill the existing :18002 process. GPU 1 must be free.
#
# Hyperparameters: keep the Config B step budget (2010) and core PPO knobs, and
# keep the paper token lengths. For the final stretch, keep the rollout worker
# on the stable XFormers/V0 path; the FlashAttention/V1 path has been brittle
# on this host after long runs.

set -euo pipefail

# Phase 03 only needs the shared Qwen-8B server plus the trainable QueryGenerator.
# The Qwen-32B teacher stack is not used here, so skip its GPU auto-selection.
export SKIP_QWEN_32B="${SKIP_QWEN_32B:-1}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

# Pin this script to one GPU. Defaults align with the documented phase-03 layout.
QUERY_GENERATOR_GPU_ID="${QUERY_GENERATOR_GPU_ID:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$QUERY_GENERATOR_GPU_ID}"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="${RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO:-0}"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
IG_DIR="${IG_DIR:-${IG_QUERY_GENERATOR_DIR:-${REPO_ROOT}/query-generator-training}}"
# Default to the local sibling checkout if the caller did not export VERL_DIR.
VERL_DIR="${VERL_DIR:-${REPO_ROOT}/verl}"
if [ ! -d "$VERL_DIR" ]; then
    echo "FAIL: VERL_DIR does not exist: $VERL_DIR" >&2
    exit 1
fi
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CALIBRATION_CONFIG="${CALIBRATION_CONFIG:-${PROJECT_ROOT}/configs/decomposer_calibrated.yaml}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
TRAIN_FILE="${TRAIN_FILE:-${REPO_ROOT}/ig_pipeline/data/train.parquet}"
VAL_FILE="${VAL_FILE:-${REPO_ROOT}/ig_pipeline/data/val.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/ig_pipeline/outputs/query_generator_config_b}"
mkdir -p "$OUTPUT_DIR"

# Make IG + verl + ig_pipeline importable for the training process.
export PYTHONPATH="${IG_DIR}:${IG_DIR}/reward:${REPO_ROOT}/ig_pipeline:${VERL_DIR}:${PYTHONPATH:-}"
export VERL_DIR
export IG_QUERY_GENERATOR_DIR="$IG_DIR"
export IG_DELAY_VLLM_SITECUSTOMIZE=1
export OPENAI_API_KEY="EMPTY"
# Keep the shared allocator settings from `scripts/local_env.sh`.
# Keep expandable segments off by default on long single-GPU resumes. Enable
# them only when explicitly debugging allocator behavior.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export VERL_ENABLE_EXPANDABLE_SEGMENTS="${VERL_ENABLE_EXPANDABLE_SEGMENTS:-0}"
# Use XFormers for the training-side rollout worker. This matches the strict
# IG launcher on this host and avoids the CUDA backend validation failure we
# hit with TORCH_SDPA in the vLLM v0 path.
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
# VLLM v1 rejects TORCH_SDPA on this build. Force the compatible v0 engine.
export VLLM_USE_V1=0
QWEN_BASE_URL="${IG_QWEN_BASE_URL:-http://127.0.0.1:18000/v1}"
export OPENAI_BASE_URL="$QWEN_BASE_URL"
export OPENAI_API_BASE="$QWEN_BASE_URL"
# The overlay root on this host is only 5GB, so keep Hugging Face and temp
# caches on the NFS workspace mount. Runtime model copies still go to /dev/shm
# via `use_shm=True`.
TMPDIR="${IG_TMPDIR:-/tmp/igp}"
HF_HOME="${IG_HF_HOME:-/tmp/igp/hf}"
XDG_CACHE_HOME="${IG_XDG_CACHE_HOME:-/tmp/igp/cache}"
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME"
export TMPDIR
RAY_TMPDIR="${IG_RAY_TMPDIR:-${TMPDIR}/ray}"
mkdir -p "$RAY_TMPDIR"
export RAY_TMPDIR
export HF_HOME
export XDG_CACHE_HOME
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
# Reward answer sources (see ig_pipeline/training/trainer_patch_mode.py).
export USER_SIM_BASE_URL="${USER_SIM_BASE_URL:-$QWEN_BASE_URL}"
export VERIFIER_BASE_URL="${VERIFIER_BASE_URL:-$QWEN_BASE_URL}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Domain whose wiki/policy is injected into the training-time Verifier (Gap-2 mitigation).
# Must match the env used to generate the trainset in scripts/02_build_trainset.sh.
export TRAINING_DOMAIN="${TRAINING_DOMAIN:-retail}"

"$PYTHON_BIN" -m ig_pipeline.calibration.validate_artifact \
    --config "${CALIBRATION_CONFIG}" \
    --source-split dev \
    --domain retail

# The trainset validator is CPU-only, but on this shared image it can
# occasionally abort in native code when launched back-to-back with the
# calibration check. Retry once to avoid failing phase 03 on a transient
# environment glitch.
for _attempt in 1 2; do
    if "$PYTHON_BIN" -m ig_pipeline.training.validate_trainset \
        --train "$TRAIN_FILE" \
        --val "$VAL_FILE" \
        --calibration "${CALIBRATION_CONFIG}"; then
        break
    fi
    if [ "$_attempt" -eq 2 ]; then
        exit 1
    fi
    echo "WARN: validate_trainset failed once; retrying..." >&2
    sleep 2
done

# Older phase-02 artifacts only stored reward_model.ground_truth_clean, while
# verl's reward-loop manager expects reward_model.ground_truth. Backfill the
# alias in place so phase 03 can run without regenerating completed phase-02
# outputs.
TRAIN_FILE="$TRAIN_FILE" VAL_FILE="$VAL_FILE" "$PYTHON_BIN" - <<'PY'
import pandas as pd
from pathlib import Path
import os
import re

paths = [Path(os.environ["TRAIN_FILE"]), Path(os.environ["VAL_FILE"])]
updated = []
verify_fallback_line = re.compile(r"(?mi)^\s*Verifier:\s*insufficient evidence\s*$")


def trim_verify_fallback_answers(value):
    if value is None or pd.isna(value):
        return value
    text = str(value)
    trimmed = verify_fallback_line.sub("", text)
    trimmed = re.sub(r"\n{3,}", "\n\n", trimmed).strip()
    return trimmed

for path in paths:
    df = pd.read_parquet(path)
    changed = False
    reward_model = []
    modes = df["mode"].tolist() if "mode" in df.columns else [None] * len(df)
    for item, mode in zip(df["reward_model"].tolist(), modes):
        item = dict(item or {})
        if "ground_truth" not in item and "ground_truth_clean" in item:
            item["ground_truth"] = item["ground_truth_clean"]
            changed = True
        if item.get("mode") != mode and mode is not None:
            item["mode"] = mode
            changed = True
        reward_model.append(item)
    for column in ("prompt", "teacher_history_text"):
        if column in df.columns:
            sanitized = []
            for value in df[column].tolist():
                new_value = trim_verify_fallback_answers(value)
                if new_value != value:
                    changed = True
                sanitized.append(new_value)
            df[column] = sanitized
    if changed:
        df["reward_model"] = reward_model
        df.to_parquet(path, index=False)
        updated.append(str(path))

if updated:
    print("Backfilled reward_model.ground_truth and trimmed verify fallback answers in:")
    for path in updated:
        print(f"  {path}")
else:
    print("OK: reward_model.ground_truth already present and verify fallback answers already trimmed")
PY

# Fail fast if the custom reward callable is missing/miswired.
"$PYTHON_BIN" - <<'PY'
import importlib.util, os, sys
ig_dir = os.environ["IG_QUERY_GENERATOR_DIR"]
path = os.path.join(ig_dir, "reward", "simple_reward.py")
spec = importlib.util.spec_from_file_location("custom_reward_module", path)
if spec is None or spec.loader is None:
    raise SystemExit(f"FAIL: could not load spec for {path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = getattr(mod, "compute_score", None)
if not callable(fn):
    raise SystemExit(f"FAIL: {path} missing callable compute_score")
r = fn("ds", "sol", "gt", {"log_prob_rewards": 0.5})
if abs(float(r) - 0.5) > 1e-6:
    raise SystemExit(f"FAIL: compute_score returned {r!r} (expected 0.5)")
print("OK: custom reward callable compute_score is loadable and returns extra_info['log_prob_rewards']")
PY

# Cleanup Ray; phase 03 runs on a local single-node Ray instance and should not
# inherit a stale cluster from another attempt.
ray stop --force >/dev/null 2>&1 || true
export RAY_USAGE_STATS_ENABLED=0

# Keep the paper token lengths. Use a narrow rollout concurrency window and
# keep the engine hot so we avoid repeated cache teardown / rebuild cycles.
# A slightly lower LR has been more stable on the noisy mode-mixed reward.
LR=7e-7
CLIP_LOW=0.2
CLIP_HIGH=0.30
ENT_COEF=0.01
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-1400}"
MAX_RESP_LEN="${MAX_RESP_LEN:-1760}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-3160}"
# Keep 8 sampled candidates/prompt, but process them serially to reduce the
# chance of the vLLM worker hitting the long-tail CUDA fault again.
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-1}"
ROLLOUT_MAX_BATCHED_TOKENS="${ROLLOUT_MAX_BATCHED_TOKENS:-3160}"
# Keep the rollout worker conservative on single-GPU resumes. 0.20 was enough
# to push the init path into OOM on this host once the actor/ref stack came up;
# 0.12 has been the stable setting for the resumed phase-03 run.
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.12}"
ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE="${ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE:-1}"
ROLLOUT_FREE_CACHE_ENGINE="${ROLLOUT_FREE_CACHE_ENGINE:-false}"
ROLLOUT_ENABLE_SLEEP_MODE="${ROLLOUT_ENABLE_SLEEP_MODE:-false}"
ROLLOUT_ENABLE_PREFIX_CACHING="${ROLLOUT_ENABLE_PREFIX_CACHING:-false}"
ROLLOUT_ENABLE_CHUNKED_PREFILL="${ROLLOUT_ENABLE_CHUNKED_PREFILL:-false}"
# Keep the actor/ref token buffers aligned with the rollout context.
ACTOR_PPO_MAX_TOKENS="${ACTOR_PPO_MAX_TOKENS:-3160}"
REF_LOGPROB_MAX_TOKENS="${REF_LOGPROB_MAX_TOKENS:-3160}"
TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ:-1}"
GEN_PROMPT_BSZ="${GEN_PROMPT_BSZ:-1}"
MINI_BSZ="${MINI_BSZ:-1}"
MICRO_BSZ_PER_GPU="${MICRO_BSZ_PER_GPU:-1}"
N_RESP_PER_PROMPT="${N_RESP_PER_PROMPT:-8}"
ACTOR_DATALOADER_SEED="${ACTOR_DATALOADER_SEED:-42}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.8}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-1.0}"
ROLLOUT_TOP_K="${ROLLOUT_TOP_K:--1}"
ROLLOUT_VAL_N="${ROLLOUT_VAL_N:-1}"
PPO_EPOCHS="${PPO_EPOCHS:-4}"
TOTAL_STEPS="${TOTAL_STEPS:-2010}"
# Save every 100 steps so a crash loses at most one short interval of work.
SAVE_STEPS="${SAVE_STEPS:-100}"
VAL_FREQ="${VAL_FREQ:-500}"  # Set to -1 to disable validation entirely.
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
N_GPUS="${N_GPUS:-1}"  # Default single-GPU QueryGenerator training on CUDA_VISIBLE_DEVICES=$QUERY_GENERATOR_GPU_ID.
# Ray otherwise inherits the full container CPU count and prestarts a large
# worker pool on this host, which stalls phase 03 during worker registration.
# Keep the Ray session large enough for the 2-GPU placement group; this host
# has needed 6 CPUs for the actor/rollout placement bundle.
RAY_INIT_NUM_CPUS="${RAY_INIT_NUM_CPUS:-4}"
export IG_ROLLOUTS_PER_PROMPT="${N_RESP_PER_PROMPT}"
# Keep 8 sampled candidates per prompt and 6 selected rollouts per update.
export IG_SELECTED_ROLLOUTS_PER_PROMPT="${IG_SELECTED_ROLLOUTS_PER_PROMPT:-6}"
export IG_AGENT_LOOP_MAX_BATCH="${IG_AGENT_LOOP_MAX_BATCH:-${ROLLOUT_MAX_NUM_SEQS}}"
export VERL_FILE_LOGGER_PATH="${VERL_FILE_LOGGER_PATH:-${OUTPUT_DIR}/metrics.jsonl}"

if [ "${ROLLOUT_FREE_CACHE_ENGINE}" = "true" ] && [ "${ROLLOUT_ENABLE_SLEEP_MODE}" != "true" ]; then
    echo "ROLLOUT_ENABLE_SLEEP_MODE=true is required when ROLLOUT_FREE_CACHE_ENGINE=true" >&2
    exit 1
fi

if [ "${ROLLOUT_MAX_BATCHED_TOKENS}" -lt "${ROLLOUT_MAX_MODEL_LEN}" ]; then
    echo "WARN: raising ROLLOUT_MAX_BATCHED_TOKENS from ${ROLLOUT_MAX_BATCHED_TOKENS} to ${ROLLOUT_MAX_MODEL_LEN} to satisfy vLLM's min-length check" >&2
    ROLLOUT_MAX_BATCHED_TOKENS="${ROLLOUT_MAX_MODEL_LEN}"
fi

"$PYTHON_BIN" "${REPO_ROOT}/ig_pipeline/ig_pipeline/training/main_trainer.py" \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.prompt_key=prompt \
    data.truncation=left \
    data.max_prompt_length=${MAX_PROMPT_LEN} \
    data.max_response_length=${MAX_RESP_LEN} \
    data.gen_batch_size=${GEN_PROMPT_BSZ} \
    data.train_batch_size=${TRAIN_PROMPT_BSZ} \
    data.shuffle=True \
    data.filter_overlong_prompts=False \
    '+data.apply_chat_template_kwargs.enable_thinking=true' \
    data.return_multi_modal_inputs=False \
    actor_rollout_ref.rollout.n=${N_RESP_PER_PROMPT} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.load_format=auto \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE} \
    actor_rollout_ref.rollout.enable_chunked_prefill=${ROLLOUT_ENABLE_CHUNKED_PREFILL} \
    ++actor_rollout_ref.rollout.enable_prefix_caching=${ROLLOUT_ENABLE_PREFIX_CACHING} \
    actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_BATCHED_TOKENS} \
    actor_rollout_ref.rollout.free_cache_engine=${ROLLOUT_FREE_CACHE_ENGINE} \
    +actor_rollout_ref.rollout.enable_sleep_mode=${ROLLOUT_ENABLE_SLEEP_MODE} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_cascade_attn=True \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config=0 \
    actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE} \
    actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P} \
    actor_rollout_ref.rollout.top_k=${ROLLOUT_TOP_K} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${ROLLOUT_TEMPERATURE} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${ROLLOUT_TOP_P} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${ROLLOUT_TOP_K} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=${ROLLOUT_VAL_N} \
    actor_rollout_ref.rollout.disable_log_stats=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${REF_LOGPROB_MAX_TOKENS} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=True \
    algorithm.kl_ctrl.kl_coef=0.0 \
    algorithm.filter_groups.enable=False \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_LOW} \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_HIGH} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.ppo_epochs=${PPO_EPOCHS} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BSZ} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BSZ_PER_GPU} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_PPO_MAX_TOKENS} \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=60 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.entropy_coeff=${ENT_COEF} \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.data_loader_seed=${ACTOR_DATALOADER_SEED} \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_shm=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${REF_LOGPROB_MAX_TOKENS} \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.ref.use_torch_compile=False \
    custom_reward_function.path="${IG_DIR}/reward/simple_reward.py" \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=dapo \
    reward_model.enable=False \
    reward_model.enable_resource_pool=False \
    trainer.logger='["console", "file"]' \
    trainer.project_name="ig_pipeline_query_generator" \
    trainer.experiment_name="config_b" \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    +ray_kwargs.ray_init.address=local \
    +ray_kwargs.ray_init.num_cpus=${RAY_INIT_NUM_CPUS} \
    +ray_kwargs.ray_init.include_dashboard=False \
    +ray_kwargs.ray_init._temp_dir="${RAY_TMPDIR}" \
    trainer.val_before_train=${VAL_BEFORE_TRAIN} \
    trainer.test_freq=${VAL_FREQ} \
    trainer.save_freq=${SAVE_STEPS} \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.max_critic_ckpt_to_keep=1 \
    trainer.total_epochs=20 \
    trainer.total_training_steps=${TOTAL_STEPS} \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    trainer.resume_mode=auto \
    2>&1 | tee -a "${OUTPUT_DIR}/train.log"

"$PYTHON_BIN" -m ig_pipeline.training.validate_training_log \
    --log "${OUTPUT_DIR}/train.log" \
    --min-valid-ratio "${TRAIN_VALID_RATIO_GATE:-0.01}"

"$PYTHON_BIN" -m ig_pipeline.training.validate_training_metrics \
    --metrics "${VERL_FILE_LOGGER_PATH}" \
    --min-valid-ratio "${TRAIN_VALID_RATIO_GATE:-0.01}"

# Write a provenance manifest binding this checkpoint to code+inputs. The driver
# uses it to avoid silently reusing stale checkpoints after code updates.
"$PYTHON_BIN" -m ig_pipeline.training.checkpoint_manifest \
    --mode write \
    --manifest "${OUTPUT_DIR}/global_step_${TOTAL_STEPS}/ig_pipeline_manifest.json" \
    --train "$TRAIN_FILE" \
    --val "$VAL_FILE" \
    --calibration "${CALIBRATION_CONFIG}"

ray stop --force >/dev/null 2>&1 || true
echo
echo "[done] Checkpoints under ${OUTPUT_DIR}"
echo "Restart the vLLM server on port 18002 with the trained checkpoint:"
echo "  QUERY_GENERATOR_PATH=${OUTPUT_DIR}/global_step_${TOTAL_STEPS} bash scripts/01_serve_models.sh"
echo "The server exposes the stable query_generator alias from configs/models.yaml; no config edit is required."
