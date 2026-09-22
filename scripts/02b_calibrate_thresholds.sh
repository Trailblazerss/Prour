#!/usr/bin/env bash
# Calibrate Decomposer routing thresholds (tau_eu, tau_au) on labeled retail
# development decisions. Writes configs/decomposer_calibrated.yaml.
#
# Requires:
#   - vLLM Qwen3-8B server up on :18000 (scripts/01_serve_models.sh)
#   - Retail dev tasks in the local tau-bench fork (used to build disjoint labels)
#
# Cost: roughly a few hundred decision points × ~80 prompt_logprobs calls each.
# The current Decomposer runs these sequentially (no batching) — measured
# wall-clock is ~30-50 minutes on a single H100. Subsequent runs hit the
# Decomposer disk cache and complete in seconds.
#
# IMPORTANT: this script calibrates against RETAIL labels only by default.
# Airline is the OOD evaluation domain; using its labels for hyperparameter
# selection would invalidate the OOD comparison in Experiment_design.md.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"

export PYTHONPATH="${REPO_ROOT}/../tau-bench:${REPO_ROOT}:${PYTHONPATH:-}"
export IG_DELAY_VLLM_SITECUSTOMIZE="${IG_DELAY_VLLM_SITECUSTOMIZE:-1}"
export IG_DISABLE_VLLM_IMPORT_HOOK="${IG_DISABLE_VLLM_IMPORT_HOOK:-1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:18000/v1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
QWEN_BASE_URL="${IG_QWEN_BASE_URL:-http://127.0.0.1:18000/v1}"

if ! curl -sf "$QWEN_BASE_URL/models" >/dev/null 2>&1; then
    echo "[02b] FAIL: Qwen3-8B endpoint not responding at $QWEN_BASE_URL" >&2
    exit 1
fi

N_PER_FAMILY="${N_PER_FAMILY:-100}"
MAX_DEV_DECISIONS_PER_TASK="${MAX_DEV_DECISIONS_PER_TASK:-32}"
BALANCE_SAMPLES="${CALIBRATION_BALANCE_SAMPLES:-1}"
STRICT_LABELS="${CALIBRATION_STRICT_LABELS:-0}"
# Default to the GPT-5.5 annotator path for calibration labels. Override
# explicitly to compare against other annotators.
ANNOTATOR_MODEL="${IG_PIPELINE_CALIBRATION_ANNOTATOR_MODEL:-${ANNOTATOR_MODEL:-gpt-5.5}}"
ANNOTATOR_BASE_URL="${IG_PIPELINE_CALIBRATION_ANNOTATOR_BASE_URL:-${ANNOTATOR_BASE_URL:-https://api.openai.com/v1}}"
ANNOTATOR_API_KEY="${IG_PIPELINE_CALIBRATION_ANNOTATOR_API_KEY:-${ANNOTATOR_API_KEY:-${OPENAI_API_KEY}}}"
ANNOTATOR_MAX_TOKENS="${IG_PIPELINE_CALIBRATION_ANNOTATOR_MAX_TOKENS:-1024}"
ANNOTATOR_TEMPERATURE="${IG_PIPELINE_CALIBRATION_ANNOTATOR_TEMPERATURE:-}"
HISTORY_MAX_CHARS="${CALIBRATION_HISTORY_MAX_CHARS:-8000}"
BALANCE_FLAG="--no-balance-samples"
if [ "$BALANCE_SAMPLES" = "1" ]; then
    BALANCE_FLAG="--balance-samples"
fi
BUILD_ANNOTATOR_ARGS=()
if [ -n "$ANNOTATOR_TEMPERATURE" ]; then
    BUILD_ANNOTATOR_ARGS=(--annotator-temperature "$ANNOTATOR_TEMPERATURE")
fi
STRICT_FLAG=()
if [ "$STRICT_LABELS" = "1" ]; then
    STRICT_FLAG=(--strict-labels)
fi

# V3 P1.2 fix: prefer a disjoint dev-set generated from τ-bench's `dev` split
# (no overlap with the retail final-test or train splits) over the Phase-1
# annotations. We auto-build the dev set if missing, falling back to Phase-1
# ONLY when explicitly enabled via ALLOW_PHASE1_FALLBACK=1 (with a loud warning).
DEV_CALIBRATION_FILE="${DEV_CALIBRATION_FILE:-${REPO_ROOT}/ig_pipeline/data/dev_calibration.jsonl}"
PHASE1_ANNOTATIONS="${PHASE1_ANNOTATIONS:-${REPO_ROOT}/../tau-bench/analysis/phase1_llm_nano_all/llm_annotations.jsonl}"
# The local retail development split contains 20 tasks.
N_DEV_TASKS="${N_DEV_TASKS:-20}"
ALLOW_PHASE1_FALLBACK="${ALLOW_PHASE1_FALLBACK:-0}"

# Default to retail-only calibration:
#   - airline is the OOD test domain (Experiment_design.md). Using airline
#     labels to tune thresholds would invalidate the OOD claim.
# Override with `CALIBRATION_DOMAIN=airline` only for diagnostic runs.
export CALIBRATION_DOMAIN="${CALIBRATION_DOMAIN:-retail}"
DOMAIN_FLAG="--domain ${CALIBRATION_DOMAIN}"

# Step 1: ensure the disjoint dev set exists.
if [ -f "$DEV_CALIBRATION_FILE" ]; then
    if ! "$PYTHON_BIN" - "$DEV_CALIBRATION_FILE" <<'PY'
import json
import sys

path = sys.argv[1]
n = 0
with open(path, encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        n += 1
        if row.get("domain") != "retail" or row.get("task_split") != "dev":
            raise SystemExit(1)
raise SystemExit(0 if n else 1)
PY
    then
        echo "[02b] FAIL: Existing dev calibration file lacks retail/dev provenance: $DEV_CALIBRATION_FILE" >&2
        echo "[02b] Regenerate it explicitly before running paper-quality calibration." >&2
        exit 1
    fi
fi
if [ ! -f "$DEV_CALIBRATION_FILE" ]; then
    echo "[02b] Disjoint dev set not found; building it now..."
    echo "[02b]   N_DEV_TASKS=$N_DEV_TASKS  task_split=dev  env=$CALIBRATION_DOMAIN"
"$PYTHON_BIN" -m ig_pipeline.calibration.build_calibration_set \
    --env "$CALIBRATION_DOMAIN" \
    --task-split dev \
    --n-tasks "$N_DEV_TASKS" \
    --max-decisions-per-task "$MAX_DEV_DECISIONS_PER_TASK" \
    --annotator-model "$ANNOTATOR_MODEL" \
    --annotator-base-url "$ANNOTATOR_BASE_URL" \
    --annotator-api-key "$ANNOTATOR_API_KEY" \
    --annotator-max-tokens "$ANNOTATOR_MAX_TOKENS" \
    --history-max-chars "$HISTORY_MAX_CHARS" \
    "${BUILD_ANNOTATOR_ARGS[@]}" \
    --out "$DEV_CALIBRATION_FILE"
    if [ ! -f "$DEV_CALIBRATION_FILE" ]; then
        echo "[02b] FAIL: dev calibration set was not produced." >&2
        exit 1
    fi
fi

ANNOTATIONS="$DEV_CALIBRATION_FILE"
SOURCE_SPLIT="dev"
echo "[02b] Using disjoint dev set: $ANNOTATIONS"

# Step 2 (fallback): if the operator explicitly opted in to Phase-1, use that
# instead (NOT recommended for paper results — retail-test-overlap risk).
if [ "$ALLOW_PHASE1_FALLBACK" = "1" ]; then
    if [ ! -f "$PHASE1_ANNOTATIONS" ]; then
        echo "[02b] ERROR: ALLOW_PHASE1_FALLBACK=1 but $PHASE1_ANNOTATIONS missing." >&2
        exit 1
    fi
    echo "[02b] WARNING: ALLOW_PHASE1_FALLBACK=1 — using Phase-1 annotations." >&2
    echo "[02b]          Phase-1 trajectories may overlap with retail test tasks." >&2
    echo "[02b]          Calibrated thresholds will NOT be paper-quality." >&2
    ANNOTATIONS="$PHASE1_ANNOTATIONS"
    SOURCE_SPLIT="phase1-overlap"
fi

echo "[02b] Calibrating thresholds against $ANNOTATIONS"
echo "[02b] N_PER_FAMILY=$N_PER_FAMILY  DOMAIN_FLAG='${DOMAIN_FLAG:-(all)}'"

"$PYTHON_BIN" -m ig_pipeline.calibration.calibrate_thresholds \
    --annotations "$ANNOTATIONS" \
    --n-per-family "$N_PER_FAMILY" \
    $DOMAIN_FLAG \
    --source-split "$SOURCE_SPLIT" \
    $BALANCE_FLAG \
    --min-per-family "${CALIBRATION_MIN_PER_FAMILY:-5}" \
    --min-scored-fraction "${CALIBRATION_MIN_SCORED_FRACTION:-0.90}" \
    "${STRICT_FLAG[@]}" \
    --output "configs/decomposer_calibrated.yaml" \
    --metrics-output "ig_pipeline/data/calibration_metrics.json"

# Step 3: enforce quality and provenance gates.
if [ "$SOURCE_SPLIT" = "dev" ]; then
    "$PYTHON_BIN" -m ig_pipeline.calibration.validate_artifact \
        --config configs/decomposer_calibrated.yaml \
        --source-split dev \
        --domain retail
else
    echo "[02b] Diagnostic calibration completed; it is not admitted to a paper-quality run." >&2
fi

echo
echo "[02b] Done. Calibrated thresholds will be loaded at eval time."
