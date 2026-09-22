#!/usr/bin/env bash
# Train a strict clarify-only IG query-generator baseline.
#
# This variant uses the reference reward patch and a
# clarify-only train/val parquet filtered from the current data. No decomposer
# is involved. Its rollout budget matches the paper / IG Config B recipe.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IG_DIR="${IG_DIR:-${IG_QUERY_GENERATOR_DIR:-${REPO_ROOT}/query-generator-training}}"
VERL_DIR="${VERL_DIR:?VERL_DIR must point to a verl checkout}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RAY_BIN="${RAY_BIN:-ray}"

export PYTHONPATH="${IG_DIR}:${IG_DIR}/reward:${PROJECT_ROOT}:${VERL_DIR}:${PYTHONPATH:-}"
export VERL_DIR
export IG_QUERY_GENERATOR_DIR="$IG_DIR"
export IG_PIPELINE_TRAINING_VARIANT="strict_ig"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$QUERY_GENERATOR_GPU_ID}"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="${RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO:-0}"
export RAY_DISABLE_DASHBOARD=1
export OPENAI_API_KEY="EMPTY"
QWEN_BASE_URL="${IG_QWEN_BASE_URL:-http://127.0.0.1:${QWEN_PORT}/v1}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-$QWEN_BASE_URL}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-$QWEN_BASE_URL}"
export USER_SIM_BASE_URL="${USER_SIM_BASE_URL:-$QWEN_BASE_URL}"
export VERIFIER_BASE_URL="${VERIFIER_BASE_URL:-$QWEN_BASE_URL}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
RAW_TRAIN_FILE="${RAW_TRAIN_FILE:-${PROJECT_ROOT}/data/train.parquet}"
RAW_VAL_FILE="${RAW_VAL_FILE:-${PROJECT_ROOT}/data/val.parquet}"
STRICT_DATA_DIR="${STRICT_DATA_DIR:-${PROJECT_ROOT}/data/strict_ig}"
TRAIN_FILE="${TRAIN_FILE:-${STRICT_DATA_DIR}/train.parquet}"
VAL_FILE="${VAL_FILE:-${STRICT_DATA_DIR}/val.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/query_generator_strict_ig}"
PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR:-${PROJECT_ROOT}/pipeline_logs}"
STRICT_PIPELINE_LOG="${STRICT_PIPELINE_LOG:-${PIPELINE_LOG_DIR}/strict_ig_train.log}"

mkdir -p "$STRICT_DATA_DIR" "$OUTPUT_DIR" "$PIPELINE_LOG_DIR"
rm -f "$PIPELINE_LOG_DIR"/strict_ig_train*.log

# Keep a single canonical strict-training log under pipeline_logs.
exec > >(tee "$OUTPUT_DIR/train.log" "$STRICT_PIPELINE_LOG") 2>&1

"$PYTHON_BIN" -m ig_pipeline.training.build_strict_ig_trainset \
    --train "$RAW_TRAIN_FILE" \
    --val "$RAW_VAL_FILE" \
    --output-train "$TRAIN_FILE" \
    --output-val "$VAL_FILE"

"$PYTHON_BIN" -m ig_pipeline.training.validate_strict_ig_trainset \
    --train "$TRAIN_FILE" \
    --val "$VAL_FILE"

cleanup() {
    true
}
trap cleanup EXIT INT TERM
export RAY_USAGE_STATS_ENABLED=0

LR=5e-7
CLIP_LOW=0.2
CLIP_HIGH=0.28
ENT_COEF=0.001
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-1400}"
MAX_RESP_LEN="${MAX_RESP_LEN:-1760}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-3160}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-8}"
ROLLOUT_MAX_BATCHED_TOKENS="${ROLLOUT_MAX_BATCHED_TOKENS:-3160}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.18}"
ROLLOUT_FREE_CACHE_ENGINE="${ROLLOUT_FREE_CACHE_ENGINE:-false}"
ROLLOUT_ENABLE_SLEEP_MODE="${ROLLOUT_ENABLE_SLEEP_MODE:-false}"
REF_LOGPROB_MAX_TOKENS="${REF_LOGPROB_MAX_TOKENS:-1760}"
TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ:-16}"
GEN_PROMPT_BSZ="${GEN_PROMPT_BSZ:-1}"
MINI_BSZ="${MINI_BSZ:-2}"
MICRO_BSZ_PER_GPU="${MICRO_BSZ_PER_GPU:-1}"
N_RESP_PER_PROMPT="${N_RESP_PER_PROMPT:-8}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.8}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-1.0}"
ROLLOUT_TOP_K="${ROLLOUT_TOP_K:--1}"
ROLLOUT_VAL_N="${ROLLOUT_VAL_N:-1}"
PPO_EPOCHS="${PPO_EPOCHS:-4}"
TOTAL_STEPS="${TOTAL_STEPS:-2010}"
SAVE_STEPS="${SAVE_STEPS:-670}"
N_GPUS="${N_GPUS:-1}"
export IG_ROLLOUTS_PER_PROMPT="${N_RESP_PER_PROMPT}"
export IG_SELECTED_ROLLOUTS_PER_PROMPT="${IG_SELECTED_ROLLOUTS_PER_PROMPT:-}"
export IG_AGENT_LOOP_MAX_BATCH="${IG_AGENT_LOOP_MAX_BATCH:-${ROLLOUT_MAX_NUM_SEQS}}"

if [ "${ROLLOUT_FREE_CACHE_ENGINE}" = "true" ] && [ "${ROLLOUT_ENABLE_SLEEP_MODE}" != "true" ]; then
    echo "ROLLOUT_ENABLE_SLEEP_MODE=true is required when ROLLOUT_FREE_CACHE_ENGINE=true" >&2
    exit 1
fi

"$PYTHON_BIN" "${PROJECT_ROOT}/ig_pipeline/training/main_trainer.py" \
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
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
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
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=60 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.entropy_coeff=${ENT_COEF} \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.ref.use_torch_compile=False \
    custom_reward_function.path="${IG_DIR}/reward/simple_reward.py" \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=dapo \
    reward_model.enable=False \
    reward_model.enable_resource_pool=False \
    trainer.logger='["console"]' \
    trainer.project_name="strict-ig-training" \
    trainer.experiment_name="strict_ig_query_generator" \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=${SAVE_STEPS} \
    trainer.total_epochs=20 \
    trainer.total_training_steps=${TOTAL_STEPS} \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    trainer.resume_mode=auto

echo
echo "Strict IG training completed."
echo "Output directory: ${OUTPUT_DIR}"
