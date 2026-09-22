#!/usr/bin/env bash
# Evaluate the pilot methods on tau-bench retail test tasks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export PYTHONPATH="${WORKSPACE_ROOT}/tau-bench:${PROJECT_ROOT}:${PYTHONPATH:-}"
export IG_DELAY_VLLM_SITECUSTOMIZE="${IG_DELAY_VLLM_SITECUSTOMIZE:-1}"
export IG_DISABLE_VLLM_IMPORT_HOOK="${IG_DISABLE_VLLM_IMPORT_HOOK:-1}"
export OPENAI_API_KEY="EMPTY"
export OPENAI_BASE_URL="${IG_QWEN_BASE_URL:-http://127.0.0.1:18000/v1}"
export OPENAI_API_BASE="$OPENAI_BASE_URL"
# Match the baseline wrapper: enable hidden reasoning for the shared 8B
# agent/user/verifier path, while the query_generator wrapper still enables thinking
# explicitly for the 1.7B endpoint.
export IG_PIPELINE_ENABLE_THINKING="${IG_PIPELINE_ENABLE_THINKING:-1}"
export IG_PIPELINE_TAU_BENCH_MAX_COMPLETION_TOKENS="${IG_PIPELINE_TAU_BENCH_MAX_COMPLETION_TOKENS:-4096}"
export IG_PIPELINE_AGENT_MAX_COMPLETION_TOKENS="${IG_PIPELINE_AGENT_MAX_COMPLETION_TOKENS:-4096}"
export IG_PIPELINE_GOAL_PROPOSER_MAX_COMPLETION_TOKENS="${IG_PIPELINE_GOAL_PROPOSER_MAX_COMPLETION_TOKENS:-1024}"
export IG_PIPELINE_RESERVE_COMPLETION_TOKENS="${IG_PIPELINE_RESERVE_COMPLETION_TOKENS:-4096}"
# The local tokenizer undercounts vLLM's rendered tool schema; reserve explicit
# headroom while using the baseline endpoint's 40960-token maximum context.
export IG_PIPELINE_MAX_CONTEXT_TOKENS="${IG_PIPELINE_EVAL_MAX_CONTEXT_TOKENS:-40960}"
export IG_PIPELINE_CONTEXT_SAFETY_TOKENS="${IG_PIPELINE_CONTEXT_SAFETY_TOKENS:-2048}"
export IG_PIPELINE_QUERY_GENERATOR_MAX_CONTEXT_TOKENS="${IG_PIPELINE_QUERY_GENERATOR_MAX_CONTEXT_TOKENS:-3160}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR:-${PROJECT_ROOT}/pipeline_logs}"
PIPELINE_PHASE_LOG="${PIPELINE_PHASE_LOG:-${PIPELINE_LOG_DIR}/04_eval_retail.log}"

mkdir -p "$PIPELINE_LOG_DIR"

# Keep the phase log append-only so reruns preserve earlier failures and the
# current baseline rerun is visible in the same place as the other eval phases.
exec > >(tee -a "$PIPELINE_PHASE_LOG") 2>&1

N_TASKS="${N_TASKS:-115}"
N_TRIALS="${N_TRIALS:-1}"
SEEDS="${SEEDS:-0 1}"
METHODS="${METHODS:-ours ig verifier_only}"
for METHOD in $METHODS; do
    case "$METHOD" in
        ours|ig|verifier_only) ;;
        *)
            echo "[fail] unsupported method '$METHOD'; this evaluation is restricted to ours, ig, verifier_only" >&2
            exit 2
            ;;
    esac
done
for SEED in $SEEDS; do
    case "$SEED" in
        0|1) ;;
        *)
            echo "[fail] unsupported seed '$SEED'; this evaluation is restricted to seeds 0 and 1" >&2
            exit 2
            ;;
    esac
done
DROP_TIMEOUT_ROWS_ON_RESUME="${IG_PIPELINE_RESUME_DROP_TIMEOUT_ROWS:-1}"
DROP_NONTERMINAL_ROWS_ON_RESUME="${IG_PIPELINE_RESUME_DROP_NONTERMINAL_ROWS:-0}"
VALIDATION_TIMEOUT_FLAG=""
if [[ "$DROP_TIMEOUT_ROWS_ON_RESUME" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
    VALIDATION_TIMEOUT_FLAG="--reject-timeouts"
fi
VALIDATION_NONTERMINAL_FLAG=""
if [[ "$DROP_NONTERMINAL_ROWS_ON_RESUME" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
    VALIDATION_NONTERMINAL_FLAG="--reject-nonterminal"
fi
VALIDATION_PROVENANCE_FLAG="--allow-provenance-mismatch"

for METHOD in $METHODS; do
    for SEED in $SEEDS; do
        METHOD_TIMEOUT_SEC="${IG_PIPELINE_TAU_BENCH_TASK_TIMEOUT_SEC:-}"
        METHOD_MAX_CONCURRENCY="${IG_PIPELINE_MAX_CONCURRENCY:-}"
        METHOD_MAX_ENV_ACTION_STEPS="${IG_PIPELINE_MAX_ENV_ACTION_STEPS:-}"
        METHOD_AGENT_TEMPERATURE="${EVAL_AGENT_TEMPERATURE:-0.01}"
        METHOD_USER_SIM_TEMPERATURE="${EVAL_USER_SIM_TEMPERATURE:-1.0}"
        case "$METHOD" in
            ig)
                METHOD_TIMEOUT_SEC="${METHOD_TIMEOUT_SEC:-0}"
                METHOD_MAX_CONCURRENCY="${METHOD_MAX_CONCURRENCY:-6}"
                METHOD_MAX_ENV_ACTION_STEPS="${METHOD_MAX_ENV_ACTION_STEPS:-65}"
                ;;
            verifier_only)
                METHOD_TIMEOUT_SEC="${METHOD_TIMEOUT_SEC:-0}"
                METHOD_MAX_CONCURRENCY="${METHOD_MAX_CONCURRENCY:-6}"
                METHOD_MAX_ENV_ACTION_STEPS="${METHOD_MAX_ENV_ACTION_STEPS:-65}"
                ;;
            ours)
                METHOD_TIMEOUT_SEC="${METHOD_TIMEOUT_SEC:-0}"
                METHOD_MAX_CONCURRENCY="${METHOD_MAX_CONCURRENCY:-6}"
                METHOD_MAX_ENV_ACTION_STEPS="${METHOD_MAX_ENV_ACTION_STEPS:-75}"
                ;;
        esac
        RESULT_DIR="results/${METHOD}_retail_seed${SEED}"
        EXPECTED=$((N_TASKS * N_TRIALS))
        if "$PYTHON_BIN" -m ig_pipeline.eval.result_validation \
                --results-dir "$RESULT_DIR" --expected "$EXPECTED" \
                --start-index 0 --num-tasks "$N_TASKS" --num-trials "$N_TRIALS" \
                ${VALIDATION_TIMEOUT_FLAG:+$VALIDATION_TIMEOUT_FLAG} \
                ${VALIDATION_NONTERMINAL_FLAG:+$VALIDATION_NONTERMINAL_FLAG} \
                ${VALIDATION_PROVENANCE_FLAG:+$VALIDATION_PROVENANCE_FLAG} \
                --quiet; then
            echo "[skip] retail  method=${METHOD}  seed=${SEED} already complete and valid"
            continue
        fi
        echo "[eval] retail  method=${METHOD}  seed=${SEED}"
        IG_PIPELINE_TAU_BENCH_TASK_TIMEOUT_SEC="$METHOD_TIMEOUT_SEC" \
        IG_PIPELINE_MAX_ENV_ACTION_STEPS="$METHOD_MAX_ENV_ACTION_STEPS" \
        IG_PIPELINE_RESUME_DROP_TIMEOUT_ROWS="$DROP_TIMEOUT_ROWS_ON_RESUME" \
        IG_PIPELINE_RESUME_DROP_NONTERMINAL_ROWS="$DROP_NONTERMINAL_ROWS_ON_RESUME" \
        "$PYTHON_BIN" -m ig_pipeline.eval.run_eval \
            --method "$METHOD" \
            --env retail \
            --num-tasks "$N_TASKS" \
            --num-trials "$N_TRIALS" \
            --seed "$SEED" \
            --agent-temperature "$METHOD_AGENT_TEMPERATURE" \
            --user-temperature "$METHOD_USER_SIM_TEMPERATURE" \
            --max-concurrency "$METHOD_MAX_CONCURRENCY"
    done
done

echo
echo "[done] Pilot retail evals written under ig_pipeline/results/"
