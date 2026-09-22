#!/usr/bin/env bash
# Generate 500 τ-bench retail trajectories with Qwen3-8B agent + Qwen3-8B user-sim,
# then score/extract step-level QueryGenerator-training instances with the shared
# Qwen3-8B proposer + decomposer scorer into parquet.
#
# Prerequisite: scripts/01_serve_models.sh has started the vLLM servers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/ig_pipeline/data}"
mkdir -p "$DATA_DIR"

export PYTHONPATH="${REPO_ROOT}/tau-bench:${REPO_ROOT}/ig_pipeline:${PYTHONPATH:-}"
export IG_DELAY_VLLM_SITECUSTOMIZE="${IG_DELAY_VLLM_SITECUSTOMIZE:-1}"
export IG_DISABLE_VLLM_IMPORT_HOOK="${IG_DISABLE_VLLM_IMPORT_HOOK:-1}"
export OPENAI_API_KEY="EMPTY"
# Force tau-bench/LiteLLM to use the declared vLLM endpoint.
QWEN_BASE_URL="${IG_QWEN_BASE_URL:-http://127.0.0.1:18000/v1}"
export OPENAI_BASE_URL="$QWEN_BASE_URL"
export OPENAI_API_BASE="$QWEN_BASE_URL"
export NORMALIZER_BASE_URL="${NORMALIZER_BASE_URL:-$QWEN_BASE_URL}"
export PROPOSER_MODEL="${PROPOSER_MODEL:-Qwen/Qwen3-8B}"
export SCORER_MODEL="${SCORER_MODEL:-Qwen/Qwen3-8B}"
export PROPOSER_BASE_URL="${PROPOSER_BASE_URL:-$QWEN_BASE_URL}"
export SCORER_BASE_URL="${SCORER_BASE_URL:-$QWEN_BASE_URL}"
export IG_PIPELINE_ENABLE_TEACHER_HISTORY="${IG_PIPELINE_ENABLE_TEACHER_HISTORY:-1}"
export IG_PIPELINE_TEACHER_HISTORY_MODEL="${IG_PIPELINE_TEACHER_HISTORY_MODEL:-Qwen/Qwen3-8B}"
export IG_PIPELINE_TEACHER_HISTORY_BASE_URL="${IG_PIPELINE_TEACHER_HISTORY_BASE_URL:-$QWEN_BASE_URL}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if ! curl -sf "$QWEN_BASE_URL/models" >/dev/null 2>&1; then
    echo "[step] FAIL: Qwen3-8B endpoint not responding at $QWEN_BASE_URL" >&2
    exit 1
fi

N_TASKS="${N_TASKS:-500}"
ENV="${ENV:-retail}"

"$PYTHON_BIN" -m ig_pipeline.calibration.validate_artifact \
    --config "${REPO_ROOT}/ig_pipeline/configs/decomposer_calibrated.yaml" \
    --source-split dev \
    --domain retail

echo "[step] Generating ${N_TASKS} ${ENV} trajectories …"
"$PYTHON_BIN" -m ig_pipeline.training.build_trainset \
    --env "$ENV" \
    --n-tasks "$N_TASKS" \
    --out-dir "$DATA_DIR" \
    --agent-model "Qwen/Qwen3-8B" \
    --user-model "Qwen/Qwen3-8B" \
    --user-temperature "${USER_SIM_TEMPERATURE:-0.0}" \
    --seed "${TRAINSET_SEED:-0}" \
    --agent-base-url "$QWEN_BASE_URL" \
    --user-base-url "$QWEN_BASE_URL"

TRAJ="${DATA_DIR}/trajectories_${ENV}_n${N_TASKS}.json"

echo
echo "[step] Extracting step-level instances + computing mode_t + 8B teacher history …"
"$PYTHON_BIN" -m ig_pipeline.training.extract_steps \
    --trajectories "$TRAJ" \
    --env "$ENV" \
    --out-train "${DATA_DIR}/train.parquet" \
    --out-val   "${DATA_DIR}/val.parquet" \
    --max-steps-per-trajectory 16 \
    --val-frac 0.2 \
    --seed "${TRAINSET_SEED:-0}"

"$PYTHON_BIN" -m ig_pipeline.training.validate_trainset \
    --train "${DATA_DIR}/train.parquet" \
    --val "${DATA_DIR}/val.parquet" \
    --calibration "${REPO_ROOT}/ig_pipeline/configs/decomposer_calibrated.yaml"

echo
echo "Train + val parquet ready under ${DATA_DIR}"
