#!/usr/bin/env bash
# Aggregate all per-method eval results into a Markdown comparison table.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
REPO_ROOT="${REPO_ROOT:-$WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}/tau-bench:${PROJECT_ROOT}:${PYTHONPATH:-}"
export IG_DELAY_VLLM_SITECUSTOMIZE="${IG_DELAY_VLLM_SITECUSTOMIZE:-1}"
export IG_DISABLE_VLLM_IMPORT_HOOK="${IG_DISABLE_VLLM_IMPORT_HOOK:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR:-${PROJECT_ROOT}/pipeline_logs}"
PIPELINE_PHASE_LOG="${PIPELINE_PHASE_LOG:-${PIPELINE_LOG_DIR}/06_aggregate.log}"

mkdir -p "$PIPELINE_LOG_DIR"

exec > >(tee -a "$PIPELINE_PHASE_LOG") 2>&1

N_TASKS_RETAIL="${N_TASKS_RETAIL:-115}"
N_TASKS_AIRLINE="${N_TASKS_AIRLINE:-50}"
N_TRIALS="${N_TRIALS:-1}"
SEEDS="${SEEDS:-0 1}"
METHODS="${METHODS:-ours ig verifier_only}"
VALIDATION_PROVENANCE_FLAG="--allow-provenance-mismatch"

for METHOD in $METHODS; do
    case "$METHOD" in
        ours|ig|verifier_only) ;;
        *)
            echo "[fail] unsupported method '$METHOD'; this aggregation is restricted to ours, ig, verifier_only" >&2
            exit 2
            ;;
    esac
done
for SEED in $SEEDS; do
    case "$SEED" in
        0|1) ;;
        *)
            echo "[fail] unsupported seed '$SEED'; this aggregation is restricted to seeds 0 and 1" >&2
            exit 2
            ;;
    esac
done

for ENV_SPEC in "retail:${N_TASKS_RETAIL}" "airline:${N_TASKS_AIRLINE}"; do
    ENV_NAME="${ENV_SPEC%%:*}"
    N_TASKS="${ENV_SPEC##*:}"
    EXPECTED=$((N_TASKS * N_TRIALS))
    for METHOD in $METHODS; do
        for SEED in $SEEDS; do
            "$PYTHON_BIN" -m ig_pipeline.eval.result_validation \
                --results-dir "${REPO_ROOT}/ig_pipeline/results/${METHOD}_${ENV_NAME}_seed${SEED}" \
                --expected "$EXPECTED" \
                --start-index 0 --num-tasks "$N_TASKS" --num-trials "$N_TRIALS" \
                ${VALIDATION_PROVENANCE_FLAG:+$VALIDATION_PROVENANCE_FLAG}
        done
    done
done

"$PYTHON_BIN" -m ig_pipeline.eval.aggregate \
    --results-dir "${REPO_ROOT}/ig_pipeline/results" \
    --out         "${REPO_ROOT}/ig_pipeline/results/table1.md" \
    --methods $METHODS \
    --seeds $SEEDS

"$PYTHON_BIN" -m ig_pipeline.eval.aggregate_cost_metrics \
    --results-dir "${REPO_ROOT}/ig_pipeline/results" \
    --out-md      "${REPO_ROOT}/ig_pipeline/results/cost_metrics.md" \
    --out-json    "${REPO_ROOT}/ig_pipeline/results/cost_metrics.json" \
    --methods $METHODS \
    --seeds $SEEDS
