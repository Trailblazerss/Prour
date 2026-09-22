#!/usr/bin/env bash
# Boot the vLLM servers required by the pipeline.
#
#   port 18000 (default GPU 0): Qwen3-8B  — multi-role server (base agent + user-sim
#                                  + verifier + goal proposer + decomposer scorer).
#                                  All roles share this endpoint;
#                                  they differ only by prompt.
#   port 18004 (default GPUs 5+7): optional Qwen3-32B legacy endpoint.
#   port 18002 (default GPU 1): QueryGenerator (Qwen3-1.7B pre-training; replaced post-training
#                                  with the DAPO checkpoint). Only needed for eval.
#
# Phase-specific notes:
#   - Trainset generation (scripts/02): :18000 is needed.
#   - DAPO training      (scripts/03): only :18000 needed. The QueryGenerator is the
#       policy being trained; its log P(y|h_t) prior is computed by the actor
#       worker, not an external endpoint. Bring :18002 up only for eval.
#   - Eval              (scripts/04-05): :18000 and :18002 are needed.
#
# Idempotent for base-model startup: if a requested server is already
# responding, we skip its boot. Supplying QUERY_GENERATOR_PATH replaces :18002 so an
# old base endpoint cannot be mistaken for the trained checkpoint.
# Set FORCE_QWEN_RESTART=1 / FORCE_QUERY_GENERATOR_RESTART=1 when an orchestration
# boundary must prove which checkpoint is serving behind a stable alias.
# Recommended: run inside tmux so the servers survive logout.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

QWEN_8B="${QWEN_8B_PATH:-Qwen/Qwen3-8B}"
QWEN_32B="${QWEN_32B_PATH:-Qwen/Qwen3-32B}"
QUERY_GENERATOR="${QUERY_GENERATOR_PATH:-Qwen/Qwen3-1.7B}"
PYTHON_BIN="${PYTHON_BIN:-python}"
QWEN_GPU_ID="${QWEN_GPU_ID:-0}"
QWEN_32B_GPU_ID="${QWEN_32B_GPU_ID:-5}"
QWEN_32B_GPU_IDS="${QWEN_32B_GPU_IDS:-${QWEN_32B_GPU_ID}}"
QUERY_GENERATOR_GPU_ID="${QUERY_GENERATOR_GPU_ID:-1}"
QUERY_GENERATOR_BASE_MODEL="${QUERY_GENERATOR_BASE_MODEL:-Qwen/Qwen3-1.7B}"
SKIP_QWEN_32B="${SKIP_QWEN_32B:-1}"

# V3 P0.2: stable served-model aliases. After training, `QUERY_GENERATOR` becomes a
# filesystem path (e.g., outputs/query_generator_config_b/global_step_2010). vLLM
# would normally serve under that path-name, but `configs/models.yaml` keeps
# requesting `Qwen/Qwen3-1.7B`. Using `--served-model-name` aliases the name
# the server advertises to OpenAI clients, so eval code does not need to track
# whether the running checkpoint is the base or the trained one.
QWEN_8B_SERVED_NAME="${QWEN_8B_SERVED_NAME:-Qwen/Qwen3-8B}"
QWEN_32B_SERVED_NAME="${QWEN_32B_SERVED_NAME:-Qwen/Qwen3-32B}"
QUERY_GENERATOR_SERVED_NAME="${QUERY_GENERATOR_SERVED_NAME:-Qwen/Qwen3-1.7B}"

LOG_DIR="${LOG_DIR:-$(pwd)/vllm_logs}"
mkdir -p "$LOG_DIR"

# Qwen3 tool-calling parser flag (may differ per vLLM release)
TOOL_PARSER="${VLLM_TOOL_PARSER:-hermes}"

# Higher memory budget on the Qwen3-8B GPU because it's hosting the live
# agent/user/verifier/proposer/scorer roles concurrently. The optional legacy
# 32B endpoint keeps a lower memory cap and fewer concurrent sequences.
# Lower on the QueryGenerator GPU so
# that during training (when port 18002 may be replaced with a sharing
# arrangement) we have headroom.
QWEN_8B_MEM_UTIL="${QWEN_8B_MEM_UTIL:-0.75}"
QWEN_32B_MEM_UTIL="${QWEN_32B_MEM_UTIL:-0.85}"
QUERY_GENERATOR_MEM_UTIL="${QUERY_GENERATOR_MEM_UTIL:-0.30}"
# Keep the allocator compatible with vLLM's memory pool.
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
IG_PIPELINE_MAX_CONTEXT_TOKENS="${IG_PIPELINE_MAX_CONTEXT_TOKENS:-8192}"

QWEN_8B_MAX_MODEL_LEN="${QWEN_8B_MAX_MODEL_LEN:-8192}"
QWEN_8B_MAX_NUM_SEQS="${QWEN_8B_MAX_NUM_SEQS:-}"
QWEN_32B_MAX_MODEL_LEN="${QWEN_32B_MAX_MODEL_LEN:-8192}"
QWEN_32B_MAX_NUM_SEQS="${QWEN_32B_MAX_NUM_SEQS:-1}"
QUERY_GENERATOR_MAX_MODEL_LEN="${QUERY_GENERATOR_MAX_MODEL_LEN:-3160}"

start_server() {
    local port="$1"
    local model="$2"
    local cuda_devices="$3"
    local mem_util="$4"
    local served_name="$5"
    local max_model_len="${6:-8192}"
    local max_num_seqs="${7:-}"
    local -a device_list=()
    local tensor_parallel_size=1

    cuda_devices="${cuda_devices// /}"
    IFS=',' read -r -a device_list <<<"$cuda_devices"
    tensor_parallel_size="${#device_list[@]}"

    code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/v1/models" 2>/dev/null || echo 000)"
    if [ "$code" = "200" ]; then
        echo "[ok] vLLM already serving on :${port}"
        return 0
    fi
    echo "[boot] :${port}  model=${model}  served-as=${served_name}  CUDA_VISIBLE_DEVICES=${cuda_devices}  TP=${tensor_parallel_size}"
    local -a cmd=(
        env CUDA_VISIBLE_DEVICES="$cuda_devices" nohup "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server
        --model "$model" \
        --served-model-name "$served_name" \
        --port "$port" \
        --host 0.0.0.0 \
        --tensor-parallel-size "$tensor_parallel_size" \
        --gpu-memory-utilization "$mem_util" \
        --max-model-len "$max_model_len" \
        --enable-auto-tool-choice \
        --tool-call-parser "$TOOL_PARSER"
    )
    if [ "${VLLM_DISABLE_FRONTEND_MULTIPROCESSING:-0}" = "1" ]; then
        cmd+=(--disable-frontend-multiprocessing)
    fi
    if [ "${VLLM_ENFORCE_EAGER:-0}" = "1" ]; then
        cmd+=(--enforce-eager)
    fi
    if [ "${VLLM_ENABLE_PREFIX_CACHING:-0}" = "1" ]; then
        cmd+=(--enable-prefix-caching)
    fi
    # Some GPU pairings on shared hosts fail during vLLM's custom all-reduce
    # initialization. Allow opt-in fallback to the safer non-custom path.
    if [ "$port" = "$QWEN_PORT" ] && [ "${QWEN_8B_DISABLE_CUSTOM_ALL_REDUCE:-0}" = "1" ]; then
        cmd+=(--disable-custom-all-reduce)
    elif [ "$port" = "$QWEN_32B_PORT" ] && [ "${QWEN_32B_DISABLE_CUSTOM_ALL_REDUCE:-0}" = "1" ]; then
        cmd+=(--disable-custom-all-reduce)
    elif [ "$port" = "$QUERY_GENERATOR_PORT" ] && [ "${QUERY_GENERATOR_DISABLE_CUSTOM_ALL_REDUCE:-0}" = "1" ]; then
        cmd+=(--disable-custom-all-reduce)
    fi
    if [ -n "$max_num_seqs" ]; then
        cmd+=(--max-num-seqs "$max_num_seqs")
    fi
    "${cmd[@]}" \
        > "${LOG_DIR}/vllm_${port}.log" 2>&1 &
    echo "    pid=$! → ${LOG_DIR}/vllm_${port}.log"
}

prepare_query_generator_model_dir() {
    local model_path="$1"
    if [ ! -d "$model_path" ]; then
        echo "$model_path"
        return 0
    fi

    if [ -f "$model_path/config.json" ] || [ -f "$model_path/params.json" ]; then
        echo "$model_path"
        return 0
    fi

    local export_dir="$model_path/hf_export"
    if [ -f "$export_dir/config.json" ] || [ -f "$export_dir/params.json" ]; then
        echo "$export_dir"
        return 0
    fi

    local -a actor_shards=( "$model_path"/actor/model_world_size_*_rank_*.pt )
    if [ ! -e "${actor_shards[0]}" ]; then
        echo "$model_path"
        return 0
    fi

    echo "[prep] exporting raw QueryGenerator checkpoint for serving: $model_path -> $export_dir" >&2
    "$PYTHON_BIN" -m ig_pipeline.training.export_serving_checkpoint \
        --checkpoint-dir "$model_path" \
        --base-model "$QUERY_GENERATOR_BASE_MODEL" \
        --output-dir "$export_dir" >&2
    echo "$export_dir"
}

stop_server() {
    local port="$1"
    if pgrep -f "vllm.entrypoints.openai.api_server.*--port $port" >/dev/null; then
        echo "[stop] vLLM on :${port}"
        pkill -f "vllm.entrypoints.openai.api_server.*--port $port" || true
        sleep "${VLLM_STOP_WAIT_SEC:-15}"
    fi
}

verify_served_name() {
    local port="$1"
    local expected_name="$2"
    "$PYTHON_BIN" - "$port" "$expected_name" <<'PY'
import json
import sys
import urllib.request

port, expected = sys.argv[1:3]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as response:
    payload = json.loads(response.read())
served = {item.get("id") for item in payload.get("data", []) if isinstance(item, dict)}
if expected not in served:
    raise SystemExit(f"[fail] :{port} does not advertise expected served name {expected!r}; got {sorted(served)}")
print(f"[verified] :{port} advertises {expected}")
PY
}

if [ "$SKIP_QWEN_32B" != "1" ]; then
    # Guardrail: dedicated GPUs are required for the default serve layout.
    if [ "$QWEN_GPU_ID" = "$QUERY_GENERATOR_GPU_ID" ]; then
        echo "[fail] QWEN_GPU_ID and QUERY_GENERATOR_GPU_ID must differ (got $QWEN_GPU_ID)" >&2
        exit 1
    fi
    if [ "$QWEN_GPU_ID" = "$QWEN_32B_GPU_ID" ]; then
        echo "[fail] QWEN_GPU_ID and QWEN_32B_GPU_ID must differ (got $QWEN_GPU_ID)" >&2
        exit 1
    fi
    for _gpu in ${QWEN_32B_GPU_IDS//,/ }; do
        if [ "$_gpu" = "$QWEN_GPU_ID" ]; then
            echo "[fail] QWEN_32B_GPU_IDS overlaps QWEN_GPU_ID (got $QWEN_32B_GPU_IDS)" >&2
            exit 1
        fi
        if [ "$_gpu" = "$QUERY_GENERATOR_GPU_ID" ]; then
            echo "[fail] QWEN_32B_GPU_IDS overlaps QUERY_GENERATOR_GPU_ID (got $QWEN_32B_GPU_IDS)" >&2
            exit 1
        fi
    done
    if [ "$QWEN_32B_GPU_ID" = "$QUERY_GENERATOR_GPU_ID" ]; then
        echo "[fail] QWEN_32B_GPU_ID and QUERY_GENERATOR_GPU_ID must differ (got $QWEN_32B_GPU_ID)" >&2
        exit 1
    fi
fi

# Qwen GPU: multi-role Qwen3-8B (always on); served name stable across reboots.
if [ "${FORCE_QWEN_RESTART:-0}" = "1" ]; then
    stop_server "$QWEN_PORT"
fi
start_server "$QWEN_PORT" "$QWEN_8B" "$QWEN_GPU_ID" "$QWEN_8B_MEM_UTIL" "$QWEN_8B_SERVED_NAME" "$QWEN_8B_MAX_MODEL_LEN" "$QWEN_8B_MAX_NUM_SEQS"

if [ "$SKIP_QWEN_32B" = "1" ]; then
    stop_server "$QWEN_32B_PORT"
    echo "[skip] :${QWEN_32B_PORT} stopped/not started (SKIP_QWEN_32B=1; GPU ${QWEN_32B_GPU_IDS} reserved for other work)"
else
    # Dedicated 32B endpoint for goal proposer + decomposer scorer.
    if [ "${FORCE_QWEN_32B_RESTART:-0}" = "1" ]; then
        stop_server "$QWEN_32B_PORT"
    fi
    start_server "$QWEN_32B_PORT" "$QWEN_32B" "$QWEN_32B_GPU_IDS" "$QWEN_32B_MEM_UTIL" "$QWEN_32B_SERVED_NAME" "$QWEN_32B_MAX_MODEL_LEN" "$QWEN_32B_MAX_NUM_SEQS"
fi

# QueryGenerator GPU: pre-train serves the base model, post-train serves the
# trained checkpoint (`QUERY_GENERATOR_PATH=...`). Served name stays the same so
# `configs/models.yaml` does not need editing across the train boundary.
if [ "${SKIP_QUERY_GENERATOR:-0}" != "1" ]; then
    if [ -n "${QUERY_GENERATOR_PATH:-}" ] || [ "${FORCE_QUERY_GENERATOR_RESTART:-0}" = "1" ]; then
        stop_server "$QUERY_GENERATOR_PORT"
    fi
    QUERY_GENERATOR="$(prepare_query_generator_model_dir "$QUERY_GENERATOR")"
    start_server "$QUERY_GENERATOR_PORT" "$QUERY_GENERATOR" "$QUERY_GENERATOR_GPU_ID" "$QUERY_GENERATOR_MEM_UTIL" "$QUERY_GENERATOR_SERVED_NAME" "$QUERY_GENERATOR_MAX_MODEL_LEN"
else
    stop_server "$QUERY_GENERATOR_PORT"
    echo "[skip] :${QUERY_GENERATOR_PORT} stopped/not started (SKIP_QUERY_GENERATOR=1; GPU ${QUERY_GENERATOR_GPU_ID} reserved for training)"
fi

echo
echo "Waiting for /v1/models endpoints …"
ports_to_wait=("$QWEN_PORT")
if [ "$SKIP_QWEN_32B" != "1" ]; then
    ports_to_wait+=("$QWEN_32B_PORT")
fi
if [ "${SKIP_QUERY_GENERATOR:-0}" != "1" ]; then
    ports_to_wait+=("$QUERY_GENERATOR_PORT")
fi
for port in "${ports_to_wait[@]}"; do
    ready=0
    for _ in $(seq 1 120); do
        code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/v1/models" 2>/dev/null || echo 000)"
        if [ "$code" = "200" ]; then
            echo "[ready] :${port}"
            ready=1
            break
        fi
        sleep 5
    done
    if [ "$ready" -ne 1 ]; then
        echo "[fail] :${port} did not become ready; see ${LOG_DIR}/vllm_${port}.log" >&2
        tail -n 40 "${LOG_DIR}/vllm_${port}.log" >&2 2>/dev/null || true
        exit 1
    fi
    if [ "$port" = "$QWEN_PORT" ]; then
        verify_served_name "$port" "$QWEN_8B_SERVED_NAME"
    elif [ "$port" = "$QWEN_32B_PORT" ]; then
        verify_served_name "$port" "$QWEN_32B_SERVED_NAME"
    else
        verify_served_name "$port" "$QUERY_GENERATOR_SERVED_NAME"
    fi
done
echo "All required servers up."
