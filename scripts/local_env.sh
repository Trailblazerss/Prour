#!/usr/bin/env bash
# Shared local defaults for pipeline shell entrypoints.
#
# This file is meant to be sourced near the top of scripts/*.sh. It first
# loads scripts/.env.local when present, then fills in any missing defaults.
# Explicit environment variables still win.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_local_env_qwen_port="${QWEN_PORT-}"
_local_env_qwen_32b_port="${QWEN_32B_PORT-}"
_local_env_query_generator_port="${QUERY_GENERATOR_PORT-}"
_local_env_qwen_gpu_id="${QWEN_GPU_ID-}"
_local_env_qwen_32b_gpu_id="${QWEN_32B_GPU_ID-}"
_local_env_qwen_32b_gpu_ids="${QWEN_32B_GPU_IDS-}"
_local_env_query_generator_gpu_id="${QUERY_GENERATOR_GPU_ID-}"
_local_env_auto_select_qwen_gpu="${AUTO_SELECT_QWEN_GPU-}"
_local_env_auto_select_query_generator_gpu="${AUTO_SELECT_QUERY_GENERATOR_GPU-}"
_local_env_qwen_8b_max_model_len="${QWEN_8B_MAX_MODEL_LEN-}"
_local_env_qwen_8b_mem_util="${QWEN_8B_MEM_UTIL-}"
_local_env_verl_dir="${VERL_DIR-}"
_local_env_ig_dir="${IG_DIR-}"
_local_env_query_generator_max_model_len="${QUERY_GENERATOR_MAX_MODEL_LEN-}"
_local_env_qwen_base_url="${IG_QWEN_BASE_URL-}"
_local_env_qwen_32b_base_url="${IG_QWEN_32B_BASE_URL-}"
_local_env_query_generator_base_url="${IG_QUERY_GENERATOR_BASE_URL-}"
_local_env_openai_base_url="${OPENAI_BASE_URL-}"
_local_env_openai_api_base="${OPENAI_API_BASE-}"
_local_env_annotator_model="${IG_PIPELINE_CALIBRATION_ANNOTATOR_MODEL-}"
_local_env_annotator_base_url="${IG_PIPELINE_CALIBRATION_ANNOTATOR_BASE_URL-}"
_local_env_annotator_api_key="${IG_PIPELINE_CALIBRATION_ANNOTATOR_API_KEY-}"
_local_env_annotator_max_tokens="${IG_PIPELINE_CALIBRATION_ANNOTATOR_MAX_TOKENS-}"
_local_env_annotator_temperature="${IG_PIPELINE_CALIBRATION_ANNOTATOR_TEMPERATURE-}"
_local_env_legacy_annotator_model="${ANNOTATOR_MODEL-}"
_local_env_legacy_annotator_base_url="${ANNOTATOR_BASE_URL-}"
_local_env_legacy_annotator_api_key="${ANNOTATOR_API_KEY-}"
_local_env_legacy_annotator_max_tokens="${ANNOTATOR_MAX_TOKENS-}"
_local_env_legacy_annotator_temperature="${ANNOTATOR_TEMPERATURE-}"

if [ -f "$SCRIPT_DIR/.env.local" ]; then
    # shellcheck disable=SC1090
    . "$SCRIPT_DIR/.env.local"
fi

[ -n "${_local_env_qwen_port}" ] && QWEN_PORT="$_local_env_qwen_port"
[ -n "${_local_env_qwen_32b_port}" ] && QWEN_32B_PORT="$_local_env_qwen_32b_port"
[ -n "${_local_env_query_generator_port}" ] && QUERY_GENERATOR_PORT="$_local_env_query_generator_port"
[ -n "${_local_env_qwen_gpu_id}" ] && QWEN_GPU_ID="$_local_env_qwen_gpu_id"
[ -n "${_local_env_qwen_32b_gpu_id}" ] && QWEN_32B_GPU_ID="$_local_env_qwen_32b_gpu_id"
[ -n "${_local_env_qwen_32b_gpu_ids}" ] && QWEN_32B_GPU_IDS="$_local_env_qwen_32b_gpu_ids"
[ -n "${_local_env_query_generator_gpu_id}" ] && QUERY_GENERATOR_GPU_ID="$_local_env_query_generator_gpu_id"
[ -n "${_local_env_auto_select_qwen_gpu}" ] && AUTO_SELECT_QWEN_GPU="$_local_env_auto_select_qwen_gpu"
[ -n "${_local_env_auto_select_query_generator_gpu}" ] && AUTO_SELECT_QUERY_GENERATOR_GPU="$_local_env_auto_select_query_generator_gpu"
[ -n "${_local_env_qwen_8b_max_model_len}" ] && QWEN_8B_MAX_MODEL_LEN="$_local_env_qwen_8b_max_model_len"
[ -n "${_local_env_qwen_8b_mem_util}" ] && QWEN_8B_MEM_UTIL="$_local_env_qwen_8b_mem_util"
[ -n "${_local_env_verl_dir}" ] && VERL_DIR="$_local_env_verl_dir"
[ -n "${_local_env_ig_dir}" ] && IG_DIR="$_local_env_ig_dir"
[ -n "${_local_env_query_generator_max_model_len}" ] && QUERY_GENERATOR_MAX_MODEL_LEN="$_local_env_query_generator_max_model_len"
[ -n "${_local_env_qwen_base_url}" ] && IG_QWEN_BASE_URL="$_local_env_qwen_base_url"
[ -n "${_local_env_qwen_32b_base_url}" ] && IG_QWEN_32B_BASE_URL="$_local_env_qwen_32b_base_url"
[ -n "${_local_env_query_generator_base_url}" ] && IG_QUERY_GENERATOR_BASE_URL="$_local_env_query_generator_base_url"
[ -n "${_local_env_openai_base_url}" ] && OPENAI_BASE_URL="$_local_env_openai_base_url"
[ -n "${_local_env_openai_api_base}" ] && OPENAI_API_BASE="$_local_env_openai_api_base"
[ -n "${_local_env_annotator_model}" ] && IG_PIPELINE_CALIBRATION_ANNOTATOR_MODEL="$_local_env_annotator_model"
[ -n "${_local_env_annotator_base_url}" ] && IG_PIPELINE_CALIBRATION_ANNOTATOR_BASE_URL="$_local_env_annotator_base_url"
[ -n "${_local_env_annotator_api_key}" ] && IG_PIPELINE_CALIBRATION_ANNOTATOR_API_KEY="$_local_env_annotator_api_key"
[ -n "${_local_env_annotator_max_tokens}" ] && IG_PIPELINE_CALIBRATION_ANNOTATOR_MAX_TOKENS="$_local_env_annotator_max_tokens"
[ -n "${_local_env_annotator_temperature}" ] && IG_PIPELINE_CALIBRATION_ANNOTATOR_TEMPERATURE="$_local_env_annotator_temperature"
[ -n "${_local_env_legacy_annotator_model}" ] && ANNOTATOR_MODEL="$_local_env_legacy_annotator_model"
[ -n "${_local_env_legacy_annotator_base_url}" ] && ANNOTATOR_BASE_URL="$_local_env_legacy_annotator_base_url"
[ -n "${_local_env_legacy_annotator_api_key}" ] && ANNOTATOR_API_KEY="$_local_env_legacy_annotator_api_key"
[ -n "${_local_env_legacy_annotator_max_tokens}" ] && ANNOTATOR_MAX_TOKENS="$_local_env_legacy_annotator_max_tokens"
[ -n "${_local_env_legacy_annotator_temperature}" ] && ANNOTATOR_TEMPERATURE="$_local_env_legacy_annotator_temperature"

: "${QWEN_PORT:=18000}"
: "${QWEN_32B_PORT:=18004}"
: "${QUERY_GENERATOR_PORT:=18002}"
: "${SKIP_QWEN_32B:=1}"
export QWEN_PORT QWEN_32B_PORT QUERY_GENERATOR_PORT SKIP_QWEN_32B

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
        PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    else
        PYTHON_BIN="$(command -v python)"
    fi
fi
export PYTHON_BIN

: "${QWEN_GPU_ID:=0}"
: "${QWEN_32B_GPU_ID:=5}"
: "${QUERY_GENERATOR_GPU_ID:=1}"
: "${QWEN_32B_GPU_IDS:=}"
: "${QWEN_8B_MAX_MODEL_LEN:=8192}"
: "${QWEN_32B_MEM_UTIL:=0.85}"
: "${QWEN_32B_MAX_MODEL_LEN:=8192}"
: "${QWEN_32B_MAX_NUM_SEQS:=1}"
: "${QUERY_GENERATOR_MAX_MODEL_LEN:=3160}"
# The container overlay root is only 5GB on this host. Keep temp files and
# model caches on the NFS workspace mount so large vLLM/HF downloads do not
# fill /tmp. Runtime copies still go to /dev/shm when requested by the caller.
: "${TMPDIR:=/tmp/igp}"
: "${HF_HOME:=/tmp/igp/hf}"
: "${XDG_CACHE_HOME:=/tmp/igp/cache}"
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME"
export TMPDIR HF_HOME XDG_CACHE_HOME
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
# vLLM's colocated rollout engine rejects expandable segments when its memory
# pool is active. Keep a standard split-size cap instead.
: "${PYTORCH_CUDA_ALLOC_CONF:=max_split_size_mb:128}"
: "${IG_PIPELINE_MAX_CONTEXT_TOKENS:=8192}"
: "${AUTO_SELECT_QWEN_GPU:=0}"
: "${AUTO_SELECT_QWEN_32B_GPU:=0}"
: "${MIN_QWEN_GPU_FREE_MIB:=60000}"
: "${MIN_QWEN_32B_GPU_FREE_MIB:=75000}"
: "${AUTO_SELECT_QUERY_GENERATOR_GPU:=0}"
: "${MIN_QUERY_GENERATOR_GPU_FREE_MIB:=35000}"

_ig_gpu_free_mib() {
    local gpu_id="$1"
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu_id" 2>/dev/null \
        | awk 'NR==1 {gsub(/[^0-9]/, "", $1); print $1}'
}

_ig_best_secondary_gpu() {
    local primary_gpu="$1"
    local best_gpu=""
    local best_free=-1

    while IFS=',' read -r idx free_mib; do
        idx="$(echo "$idx" | tr -dc '0-9')"
        free_mib="$(echo "$free_mib" | tr -dc '0-9')"
        [ -n "$idx" ] || continue
        [ "$idx" = "$primary_gpu" ] && continue
        [ "$idx" = "$QWEN_GPU_ID" ] && continue
        [ "$idx" = "$QUERY_GENERATOR_GPU_ID" ] && continue
        [ -n "$free_mib" ] || continue
        if [ "$free_mib" -gt "$best_free" ]; then
            best_gpu="$idx"
            best_free="$free_mib"
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || true)

    printf '%s\n' "$best_gpu"
}

if [ "${_IG_QUERY_GENERATOR_GPU_PINNED:-0}" != "1" ] \
    && [ "${AUTO_SELECT_QUERY_GENERATOR_GPU}" = "1" ] \
    && [ "${SKIP_QUERY_GENERATOR:-0}" != "1" ] \
    && command -v nvidia-smi >/dev/null 2>&1; then
    current_free="$(_ig_gpu_free_mib "$QUERY_GENERATOR_GPU_ID")"
    best_gpu="$QUERY_GENERATOR_GPU_ID"
    best_free="${current_free:-0}"
    while IFS=',' read -r idx free_mib; do
        idx="$(echo "$idx" | tr -dc '0-9')"
        free_mib="$(echo "$free_mib" | tr -dc '0-9')"
        [ -n "$idx" ] || continue
        [ "$idx" = "$QWEN_GPU_ID" ] && continue
        [ "$idx" = "$QWEN_32B_GPU_ID" ] && continue
        [ -n "$free_mib" ] || continue
        if [ "$free_mib" -gt "$best_free" ]; then
            best_gpu="$idx"
            best_free="$free_mib"
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || true)

    if [ -z "${current_free:-}" ] || [ "$current_free" -lt "$MIN_QUERY_GENERATOR_GPU_FREE_MIB" ]; then
        if [ "$best_gpu" != "$QUERY_GENERATOR_GPU_ID" ]; then
            echo "[local_env] QUERY_GENERATOR_GPU_ID=$QUERY_GENERATOR_GPU_ID has ${current_free:-unknown} MiB free; using GPU $best_gpu with ${best_free} MiB free" >&2
            QUERY_GENERATOR_GPU_ID="$best_gpu"
        fi
    fi
    export _IG_QUERY_GENERATOR_GPU_PINNED=1
fi

if [ "${_IG_QWEN_32B_GPU_PINNED:-0}" != "1" ] \
    && [ "${SKIP_QWEN_32B:-0}" != "1" ] \
    && [ "${AUTO_SELECT_QWEN_32B_GPU}" = "1" ] \
    && command -v nvidia-smi >/dev/null 2>&1; then
    current_free="$(_ig_gpu_free_mib "$QWEN_32B_GPU_ID")"
    best_gpu="$QWEN_32B_GPU_ID"
    best_free="${current_free:-0}"
    while IFS=',' read -r idx free_mib; do
        idx="$(echo "$idx" | tr -dc '0-9')"
        free_mib="$(echo "$free_mib" | tr -dc '0-9')"
        [ -n "$idx" ] || continue
        [ "$idx" = "$QWEN_GPU_ID" ] && continue
        [ "$idx" = "$QUERY_GENERATOR_GPU_ID" ] && continue
        [ -n "$free_mib" ] || continue
        if [ "$free_mib" -gt "$best_free" ]; then
            best_gpu="$idx"
            best_free="$free_mib"
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || true)

    if [ -z "${current_free:-}" ] || [ "$current_free" -lt "$MIN_QWEN_32B_GPU_FREE_MIB" ]; then
        if [ "$best_gpu" != "$QWEN_32B_GPU_ID" ]; then
            echo "[local_env] QWEN_32B_GPU_ID=$QWEN_32B_GPU_ID has ${current_free:-unknown} MiB free; using GPU $best_gpu with ${best_free} MiB free" >&2
            QWEN_32B_GPU_ID="$best_gpu"
        fi
    fi
    export _IG_QWEN_32B_GPU_PINNED=1
fi

if [ -z "${QWEN_32B_GPU_IDS:-}" ]; then
    if [ "${QWEN_32B_MAX_MODEL_LEN:-0}" -ge 32768 ] 2>/dev/null; then
        secondary_gpu="$(_ig_best_secondary_gpu "$QWEN_32B_GPU_ID")"
        if [ -n "$secondary_gpu" ]; then
            QWEN_32B_GPU_IDS="${QWEN_32B_GPU_ID},${secondary_gpu}"
        fi
    fi
    : "${QWEN_32B_GPU_IDS:=$QWEN_32B_GPU_ID}"
fi

QWEN_32B_GPU_ID="${QWEN_32B_GPU_IDS%%,*}"

if [ "${_IG_QWEN_GPU_PINNED:-0}" != "1" ] \
    && [ "${AUTO_SELECT_QWEN_GPU}" = "1" ] \
    && command -v nvidia-smi >/dev/null 2>&1; then
    current_free="$(_ig_gpu_free_mib "$QWEN_GPU_ID")"
    best_gpu="$QWEN_GPU_ID"
    best_free="${current_free:-0}"
    while IFS=',' read -r idx free_mib; do
        idx="$(echo "$idx" | tr -dc '0-9')"
        free_mib="$(echo "$free_mib" | tr -dc '0-9')"
        [ -n "$idx" ] || continue
        [ "$idx" = "$QWEN_32B_GPU_ID" ] && continue
        [ "$idx" = "$QUERY_GENERATOR_GPU_ID" ] && continue
        if [ -n "${QWEN_32B_GPU_IDS:-}" ]; then
            for busy_gpu in ${QWEN_32B_GPU_IDS//,/ }; do
                [ "$idx" = "$busy_gpu" ] && continue 2
            done
        fi
        [ -n "$free_mib" ] || continue
        if [ "$free_mib" -gt "$best_free" ]; then
            best_gpu="$idx"
            best_free="$free_mib"
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || true)

    if [ -z "${current_free:-}" ] || [ "$current_free" -lt "$MIN_QWEN_GPU_FREE_MIB" ]; then
        if [ "$best_gpu" != "$QWEN_GPU_ID" ]; then
            echo "[local_env] QWEN_GPU_ID=$QWEN_GPU_ID has ${current_free:-unknown} MiB free; using GPU $best_gpu with ${best_free} MiB free" >&2
            QWEN_GPU_ID="$best_gpu"
        fi
    fi
    export _IG_QWEN_GPU_PINNED=1
fi

export QWEN_GPU_ID QWEN_32B_GPU_ID QWEN_32B_GPU_IDS QUERY_GENERATOR_GPU_ID
export QWEN_8B_MAX_MODEL_LEN QWEN_32B_MEM_UTIL QWEN_32B_MAX_MODEL_LEN QWEN_32B_MAX_NUM_SEQS QUERY_GENERATOR_MAX_MODEL_LEN
export PYTORCH_CUDA_ALLOC_CONF
export IG_PIPELINE_MAX_CONTEXT_TOKENS

: "${IG_QWEN_BASE_URL:=http://127.0.0.1:${QWEN_PORT}/v1}"
: "${IG_QWEN_32B_BASE_URL:=http://127.0.0.1:${QWEN_32B_PORT}/v1}"
: "${IG_QUERY_GENERATOR_BASE_URL:=http://127.0.0.1:${QUERY_GENERATOR_PORT}/v1}"
export IG_QWEN_BASE_URL IG_QWEN_32B_BASE_URL IG_QUERY_GENERATOR_BASE_URL

: "${OPENAI_BASE_URL:=$IG_QWEN_BASE_URL}"
: "${OPENAI_API_BASE:=$IG_QWEN_BASE_URL}"
export OPENAI_BASE_URL OPENAI_API_BASE
