#!/usr/bin/env bash
# Master driver: end-to-end pipeline on the H100 server.
#
# Each phase is idempotent (skipped when its expected outputs already exist)
# and ends with an assertion (failure → exit non-zero). Phase 03b auto-runs
# between training (03) and eval (04) to bring up the trained QueryGenerator
# endpoint on port 18002. Goal proposer and decomposer scorer use the shared
# Qwen3-8B endpoint on port 18000; the optional 32B endpoint is not started.
#
# Usage:
#   bash scripts/run_all.sh                       # full pipeline
#   bash scripts/run_all.sh --dry-run             # print what would run, no side effects
#   PHASES="01 02"  bash scripts/run_all.sh       # only specific phases (space-sep)
#   AUTO_03B=0 PHASES="04 05 06" bash scripts/run_all.sh  # reuse an already-started :18002
#
# Logs:
#   pipeline_logs/run_all.log                     # top-level driver log
#   pipeline_logs/{02,03,04,05,06}_*.log          # per-phase stdout/stderr
#
# Exit codes:
#   0  — all requested phases completed and asserted
#   1  — a phase's assertion failed (see log for which one)
#   2  — invalid usage / phase name

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/local_env.sh"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/pipeline_logs"
mkdir -p "$LOG_DIR"
RUN_LOG="$LOG_DIR/run_all.log"

# Python interpreter selection:
# - Prefer explicit override via PYTHON_BIN.
# - Otherwise prefer a PATH python/python3 that satisfies the >=3.10 requirement.
# - Otherwise fall back to a local project venv at .venv/bin/python when present.
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    for cand in python python3 "$REPO_ROOT/.venv/bin/python"; do
        if [ "$cand" = "$REPO_ROOT/.venv/bin/python" ]; then
            [ -x "$cand" ] || continue
        else
            command -v "$cand" >/dev/null 2>&1 || continue
            cand="$(command -v "$cand")"
        fi
        if "$cand" - <<'PY' >/dev/null 2>&1
import sys
vi = sys.version_info
raise SystemExit(0 if (vi.major, vi.minor) >= (3, 10) else 1)
PY
        then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi
[ -n "$PYTHON_BIN" ] || PYTHON_BIN="python"
export PYTHON_BIN
QWEN_GPU_ID="${QWEN_GPU_ID:-0}"
QUERY_GENERATOR_GPU_ID="${QUERY_GENERATOR_GPU_ID:-1}"
export QWEN_GPU_ID
export QUERY_GENERATOR_GPU_ID

# vLLM ports (defaults match the documented two-endpoint layout). These can be
# overridden on shared boxes where :18000/:18002 are occupied (e.g., by JupyterHub).
QWEN_PORT="${QWEN_PORT:-18000}"
QWEN_32B_PORT="${QWEN_32B_PORT:-18004}"
QUERY_GENERATOR_PORT="${QUERY_GENERATOR_PORT:-18002}"
export QWEN_PORT
export QWEN_32B_PORT
export QUERY_GENERATOR_PORT

# Base-URL overrides used by Python code that reads configs/models.yaml.
# Defaults preserve the canonical 18000/18002 behavior; 18004 is legacy-only.
export IG_QWEN_BASE_URL="${IG_QWEN_BASE_URL:-http://127.0.0.1:${QWEN_PORT}/v1}"
export IG_QWEN_32B_BASE_URL="${IG_QWEN_32B_BASE_URL:-http://127.0.0.1:${QWEN_32B_PORT}/v1}"
export IG_QUERY_GENERATOR_BASE_URL="${IG_QUERY_GENERATOR_BASE_URL:-http://127.0.0.1:${QUERY_GENERATOR_PORT}/v1}"

# Force OpenAI-compatible clients (LiteLLM + OpenAI SDK) to hit our local vLLM
# endpoint, even if the parent shell has stale OPENAI_* variables set (common on
# shared/JupyterHub machines).
export OPENAI_BASE_URL="$IG_QWEN_BASE_URL"
export OPENAI_API_BASE="$IG_QWEN_BASE_URL"

ALL_PHASES="01 02b 02 03 04 05 06"
# 02b precedes 02 so that the trainset's mode_t labels are written using the
# *same* thresholds eval will use (avoids the V2-flagged train/eval mismatch).
# 02b builds or uses disjoint retail development labels; it does not depend on phase 02.
PHASES="${PHASES:-$ALL_PHASES}"
DRY_RUN=0
AUTO_03B="${AUTO_03B:-1}"
# Keep the driver defaults aligned with the phase scripts so resume/completeness
# checks validate the same evaluation scope that 04/05/06 will actually run.
# Phases 04/05/06 run the requested panel in execution/render order.
PILOT_METHODS_DEFAULT="ours ig verifier_only"
EVAL_N_TRIALS_DEFAULT="${N_TRIALS:-1}"
EVAL_SEEDS_DEFAULT="${EVAL_SEEDS_DEFAULT:-0 1}"
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help)
            sed -n '2,22p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done

log()  { local m="[$(date '+%Y-%m-%d %H:%M:%S')] $*"; echo "$m" | tee -a "$RUN_LOG"; }
fail() { log "FAIL: $*"; exit 1; }
# Run a command string in a child shell with pipefail enabled AND halt on
# non-zero exit. Without these two combined, `bash -c 'false | tee log'`
# exits 0 (pipefail not inherited) AND the caller could continue past the
# failure (V2 P0). `fail` always exits, so the parent driver halts.
run()  {
    if [ "$DRY_RUN" -eq 1 ]; then log "DRY: $*"; return 0; fi
    log "RUN: $*"
    local _code=0
    bash -o pipefail -c "$*" || _code=$?
    if [ "$_code" -ne 0 ]; then
        # Capture the child's exit code BEFORE `!` inversion (V3 P3 fix).
        fail "command failed (exit $_code): $*"
    fi
}

assert_python_version() {
    # Fail fast: this repo requires Python >= 3.10 and tau-bench uses match/case syntax.
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert python >= 3.10"
        return 0
    fi
    "$PYTHON_BIN" - <<'PY'
import sys
vi = sys.version_info
if (vi.major, vi.minor) < (3, 10):
    sys.stderr.write(
        f"FAIL: Python >= 3.10 required, found {vi.major}.{vi.minor}.{vi.micro} "
        f"({sys.executable}).\n"
        "Activate the documented environment (remote conda env) or run under a Python>=3.10 interpreter.\n"
    )
    raise SystemExit(1)
print(f"OK: python {vi.major}.{vi.minor}.{vi.micro} ({sys.executable})")
PY
    if [ "$?" -ne 0 ]; then
        fail "Python >= 3.10 required (see message above)."
    fi
}

# Convenience: wait until a vLLM endpoint responds, or timeout.
wait_for_endpoint() {
    local port="$1"
    local timeout_sec="${2:-300}"
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: wait_for_endpoint :$port (timeout ${timeout_sec}s)"
        return 0
    fi
    local start=$SECONDS
    while [ $((SECONDS - start)) -lt "$timeout_sec" ]; do
        # Require HTTP 200. 3xx (e.g., JupyterHub proxy redirects) must not be
        # treated as a healthy vLLM endpoint.
        code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/v1/models" 2>/dev/null || echo 000)"
        if [ "$code" = "200" ]; then
            return 0
        fi
        sleep 5
    done
    return 1
}

# Convenience: kill the vLLM process bound to a given port.
kill_vllm_on_port() {
    local port="$1"
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: kill_vllm_on_port :$port"
        return 0
    fi
    if pgrep -f "vllm.entrypoints.openai.api_server.*--port $port" >/dev/null; then
        log "Killing vLLM on :$port"
        pkill -f "vllm.entrypoints.openai.api_server.*--port $port" || true
        # Give it time to release GPU memory
        sleep 15
    fi
}

# Convenience: skip pre-condition curl checks under dry-run.
require_endpoint_or_fail() {
    local port="$1"
    local reason="$2"
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: require :$port up ($reason)"
        return 0
    fi
    code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/v1/models" 2>/dev/null || echo 000)"
    [ "$code" = "200" ] || fail "$reason"
}

# Verify that an eval directory contains exactly `n_tasks * n_trials` unique,
# non-error rows. The Python validator deduplicates retry files using the same
# newest-row policy as aggregation.
#
# Exit 0 → all (method, seed) dirs are complete and error-free.
# Exit 1 → at least one dir is incomplete OR contains error rows.
#
# Callers that want to use this as a *skip predicate* should call
# `eval_complete()` (which never aborts); callers that want a hard
# post-condition should call `assert_eval_complete` (which `fail`s on non-zero).
eval_complete() {
    local results_root="$1"; local env_name="$2"
    local n_tasks="$3"; local n_trials="$4"
    local methods="$5"; local seeds="$6"
    local expected=$((n_tasks * n_trials))
    local invalid=0
    local m s
    for m in $methods; do
        for s in $seeds; do
            "$PYTHON_BIN" -m ig_pipeline.eval.result_validation \
                --results-dir "${results_root}/${m}_${env_name}_seed${s}" \
                --expected "$expected" \
                --start-index 0 --num-tasks "$n_tasks" --num-trials "$n_trials" \
                --allow-provenance-mismatch || invalid=1
        done
    done
    [ "$invalid" -eq 0 ]
}

assert_eval_complete() {
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert eval complete env=$2 tasks=$3 trials=$4"
        return 0
    fi
    eval_complete "$@" || fail "Phase eval incomplete or contains errors for env=$2; see message above"
}

# Convenience: post-condition file/dir check; no-op under dry-run.
assert_path_exists() {
    local kind="$1"   # "file" or "dir"
    local path="$2"
    local reason="$3"
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert $kind exists: $path"
        return 0
    fi
    case "$kind" in
        file) [ -f "$path" ] || fail "$reason" ;;
        dir)  [ -d "$path" ] || fail "$reason" ;;
        *)    fail "assert_path_exists: unknown kind $kind" ;;
    esac
}

assert_calibration_ready() {
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert paper-quality retail/dev calibration artifact"
        return 0
    fi
    "$PYTHON_BIN" -m ig_pipeline.calibration.validate_artifact \
        --config configs/decomposer_calibrated.yaml \
        --source-split dev \
        --domain retail \
        || fail "Calibration artifact failed quality/provenance gates; delete it and rerun Phase 02b"
}

assert_trainset_ready() {
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert train/val parquet used calibrated thresholds and contain both modes"
        return 0
    fi
    assert_parquet_runtime
    "$PYTHON_BIN" -m ig_pipeline.training.validate_trainset \
        --train data/train.parquet \
        --val data/val.parquet \
        --calibration configs/decomposer_calibrated.yaml \
        || fail "Trainset was not labeled with current calibrated thresholds; rebuild Phase 02 outputs"
}

assert_training_ready() {
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert checkpoint and mode-aware training metrics"
        return 0
    fi
    local metrics_file="outputs/query_generator_config_b/metrics.jsonl"
    "$PYTHON_BIN" -m ig_pipeline.training.validate_training_log \
        --log outputs/query_generator_config_b/train.log \
        --min-valid-ratio "${TRAIN_VALID_RATIO_GATE:-0.01}" \
        || fail "Training log failed reward-signal gates; do not evaluate this checkpoint"
    assert_path_exists file "$metrics_file" "Phase 03 did not produce $metrics_file"
    "$PYTHON_BIN" -m ig_pipeline.training.validate_training_metrics \
        --metrics "$metrics_file" \
        --min-valid-ratio "${TRAIN_VALID_RATIO_GATE:-0.01}" \
        || fail "Training metrics file failed plot-readiness gates; rerun Phase 03"
    "$PYTHON_BIN" -m ig_pipeline.training.checkpoint_manifest \
        --mode validate \
        --manifest outputs/query_generator_config_b/global_step_2010/ig_pipeline_manifest.json \
        --train data/train.parquet \
        --val data/val.parquet \
        --calibration configs/decomposer_calibrated.yaml \
        || fail "Checkpoint manifest does not match current code/inputs. Delete outputs/query_generator_config_b and rerun Phase 03."
}

assert_training_dependencies() {
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert VERL_DIR and the query-generator training dependency are available for Phase 03"
        return 0
    fi
    local verl_dir="${VERL_DIR:-}"
    if [ -z "$verl_dir" ] && [ -d "$REPO_ROOT/../verl" ]; then
        verl_dir="$REPO_ROOT/../verl"
        export VERL_DIR="$verl_dir"
        log "Phase 03: VERL_DIR not set; using sibling checkout at $VERL_DIR"
    fi
    local ig_dir="${IG_DIR:-${IG_QUERY_GENERATOR_DIR:-$REPO_ROOT/../query-generator-training}}"
    [ -n "$verl_dir" ] && [ -d "$verl_dir" ] \
        || fail "Phase 03 prerequisite missing: set VERL_DIR to a verl checkout (or clone to ../verl) before launching the full run"
    [ -d "$ig_dir" ] \
        || fail "Phase 03 prerequisite missing: query-generator training dependency not found at $ig_dir"

    # Preflight import wiring for the training entrypoint. The training script
    # exposes these via PYTHONPATH; failing earlier here makes the auto-run
    # failure mode easier to diagnose.
    PYTHONPATH="${ig_dir}:${ig_dir}/reward:${verl_dir}:${PYTHONPATH:-}" "$PYTHON_BIN" - <<'PY' \
        || fail "Phase 03 prerequisite missing: could not import verl/trainer_patch (install verl editable and expose the reward implementation on PYTHONPATH)"
import verl  # noqa: F401
import trainer_patch  # noqa: F401
print("OK: Phase 03 imports: verl + trainer_patch")
PY
}

assert_parquet_runtime() {
    if [ "$DRY_RUN" -eq 1 ]; then
        log "DRY: assert parquet engine dependency (pyarrow or fastparquet)"
        return 0
    fi
    "$PYTHON_BIN" - <<'PY' || fail "Phase 02/03 prerequisite missing: install pandas + pyarrow (or fastparquet)"
import importlib.util as ilu
import sys

missing = [pkg for pkg in ("pandas",) if ilu.find_spec(pkg) is None]
if missing:
    print("FAIL: missing required package(s): " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)

if ilu.find_spec("pyarrow") is None and ilu.find_spec("fastparquet") is None:
    print("FAIL: parquet engine missing (install pyarrow or fastparquet)", file=sys.stderr)
    sys.exit(1)

print("OK: parquet runtime dependency present")
PY
}

# ---------------------------------------------------------------------------
# Phase 01: Boot vLLM servers
# ---------------------------------------------------------------------------
phase_01() {
    log "=== Phase 01: Boot vLLM servers ==="
    # The model aliases are stable across base/trained or stale services, so
    # endpoint liveness cannot prove which model is serving. Force replacement
    # at the start of an automatic run to establish model provenance.
    local serve_env="FORCE_QWEN_RESTART=1 FORCE_QUERY_GENERATOR_RESTART=1 SKIP_QWEN_32B=1"
    if echo " $PHASES " | grep -q " 03 "; then
        # The QueryGenerator endpoint is not needed before training and Phase 03
        # explicitly stops it again. Skipping it here avoids wasting time and
        # avoids failing early on shared machines where the previous QueryGenerator
        # GPU assignment is no longer usable.
        serve_env="$serve_env SKIP_QUERY_GENERATOR=1"
    fi
    run "$serve_env bash scripts/01_serve_models.sh"
    wait_for_endpoint "$QWEN_PORT" 300 || fail "Phase 01: :$QWEN_PORT timeout"
    if ! echo " $PHASES " | grep -q " 03 "; then
        wait_for_endpoint "$QUERY_GENERATOR_PORT" 300 || fail "Phase 01: :$QUERY_GENERATOR_PORT timeout"
    fi
    log "Phase 01 complete."
}

# ---------------------------------------------------------------------------
# Phase 02: Build training set
# ---------------------------------------------------------------------------
phase_02() {
    log "=== Phase 02: Build training set ==="
    assert_parquet_runtime
    if [ -f data/train.parquet ] && [ -f data/val.parquet ]; then
        assert_calibration_ready
        assert_trainset_ready
        log "Validated data/{train,val}.parquet already exist; skipping build."
        return 0
    fi
    assert_calibration_ready
    require_endpoint_or_fail "$QWEN_PORT" "Phase 02 requires :$QWEN_PORT up. Run Phase 01 first."
    run "bash scripts/02_build_trainset.sh 2>&1 | tee '$LOG_DIR/02_build_trainset.log'"
    assert_path_exists file data/train.parquet "Phase 02 did not produce data/train.parquet"
    assert_path_exists file data/val.parquet   "Phase 02 did not produce data/val.parquet"
    assert_calibration_ready
    assert_trainset_ready
    log "Phase 02 complete."
}

# ---------------------------------------------------------------------------
# Phase 02b: Calibrate Decomposer thresholds (tau_eu, tau_au) on dev data
# ---------------------------------------------------------------------------
phase_02b() {
    log "=== Phase 02b: Calibrate Decomposer thresholds ==="
    local out="configs/decomposer_calibrated.yaml"
    if [ -f "$out" ]; then
        assert_calibration_ready
        log "$out already exists and passes quality/provenance gates; skipping calibration."
        return 0
    fi
    require_endpoint_or_fail "$QWEN_PORT" "Phase 02b requires :$QWEN_PORT up."
    run "bash scripts/02b_calibrate_thresholds.sh 2>&1 | tee '$LOG_DIR/02b_calibrate.log'"
    assert_path_exists file "$out" "Phase 02b did not produce $out"
    assert_calibration_ready
    log "Phase 02b complete; calibrated thresholds at $out"
}

# ---------------------------------------------------------------------------
# Phase 03: Train the QueryGenerator
# ---------------------------------------------------------------------------
phase_03() {
    log "=== Phase 03: Train QueryGenerator ==="
    CKPT_DIR="$REPO_ROOT/outputs/query_generator_config_b/global_step_2010"
    if [ -d "$CKPT_DIR" ]; then
        assert_training_ready
        log "Checkpoint $CKPT_DIR already exists and its training log passes gates; skipping training."
        return 0
    fi
    assert_calibration_ready
    assert_trainset_ready
    # Need :18000 (user-sim + verifier) up.
    require_endpoint_or_fail "$QWEN_PORT" "Phase 03 requires :$QWEN_PORT up. Run Phase 01 first."
    # Free the configured QueryGenerator GPU by stopping the QueryGenerator server (it's the model being trained).
    kill_vllm_on_port "$QUERY_GENERATOR_PORT"
    # On shared servers, allow training on a partially occupied GPU when it
    # still has enough free memory for the 1.7B run. The old strict "no other
    # process at all" gate fails closed even when an alternate workable GPU was
    # auto-selected by scripts/local_env.sh.
    if [ "$DRY_RUN" -eq 0 ]; then
        local min_free_mib="${QUERY_GENERATOR_TRAIN_MIN_FREE_MIB:-35000}"
        local free_mib=""
        for _ in $(seq 1 12); do
            free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$QUERY_GENERATOR_GPU_ID" 2>/dev/null | awk 'NR==1 {gsub(/[^0-9]/, "", $1); print $1}')"
            if [ -n "$free_mib" ] && [ "$free_mib" -ge "$min_free_mib" ]; then
                break
            fi
            sleep 5
        done
        if [ -z "$free_mib" ] || [ "$free_mib" -lt "$min_free_mib" ]; then
            fail "Phase 03: GPU $QUERY_GENERATOR_GPU_ID has only ${free_mib:-unknown} MiB free after stopping :$QUERY_GENERATOR_PORT (need >= ${min_free_mib} MiB)"
        fi
        log "Phase 03: GPU $QUERY_GENERATOR_GPU_ID has ${free_mib} MiB free; proceeding with training."
    fi
    run "bash scripts/03_train_query_generator.sh 2>&1 | tee '$LOG_DIR/03_train_query_generator.log'"
    assert_path_exists dir "$CKPT_DIR" "Phase 03 did not produce $CKPT_DIR"
    assert_training_ready
    log "Phase 03 complete; checkpoint at $CKPT_DIR"
}

# ---------------------------------------------------------------------------
# Phase 03b: Restart :18002 with the trained checkpoint (auto-triggered)
# ---------------------------------------------------------------------------
phase_03b() {
    log "=== Phase 03b: Restart :${QUERY_GENERATOR_PORT} with trained checkpoint ==="
    CKPT_DIR="$REPO_ROOT/outputs/query_generator_config_b/global_step_2010"
    assert_path_exists dir "$CKPT_DIR" "Phase 03b: trained checkpoint not found at $CKPT_DIR"
    assert_calibration_ready
    assert_training_ready
    # Always replace the QueryGenerator port here. The stable served-model alias deliberately
    # makes base and trained QueryGenerator checkpoints advertise the same model id,
    # so `/v1/models` cannot prove that a pre-existing process uses CKPT_DIR.
    kill_vllm_on_port "$QUERY_GENERATOR_PORT"
    # Refresh :18000 as well: evaluation must not rely on a stale Qwen endpoint
    # remaining alive across the long training phase or an eval-only resume.
    # Training/calibration use the normal 8192-token Qwen window. Switch the
    # shared endpoint to the baseline evaluation window only at the train/eval
    # boundary, while restarting the trained QueryGenerator as usual.
    run "FORCE_QWEN_RESTART=1 QWEN_8B_MAX_MODEL_LEN=40960 IG_PIPELINE_MAX_CONTEXT_TOKENS=40960 QUERY_GENERATOR_PATH='$CKPT_DIR' bash scripts/01_serve_models.sh"
    wait_for_endpoint "$QUERY_GENERATOR_PORT" 300 || fail "Phase 03b: :$QUERY_GENERATOR_PORT did not come up with trained ckpt"
    # V3 P0.2: confirm that a real completion under the served-name actually
    # works. The endpoint can answer /v1/models but reject completions if the
    # served-model-name does not match what clients send. Catching this in 03b
    # prevents Phase 04/05 from silently producing all-error eval rows.
    if [ "$DRY_RUN" -eq 0 ]; then
        smoke_query_generator_completion || fail "Phase 03b: QueryGenerator completion smoke failed (model name mismatch?)"
    else
        log "DRY: smoke_query_generator_completion"
    fi
    log "Phase 03b complete."
}

# Probe :${QUERY_GENERATOR_PORT} by issuing one real chat completion under the same model name
# that eval will send (read from configs/models.yaml). Returns 0 on success,
# 1 otherwise. Used by phase_03b to catch the served-model-name mismatch
# that V3 P0.2 flagged.
smoke_query_generator_completion() {
    "$PYTHON_BIN" - <<'PY' || return 1
import json, os, sys, yaml, urllib.request
cfg = yaml.safe_load(open("configs/models.yaml"))
generator_cfg = cfg["query_generator"]
base_url = os.environ.get("IG_QUERY_GENERATOR_BASE_URL", generator_cfg["base_url"])
url = base_url.rstrip("/") + "/chat/completions"
body = json.dumps({
    "model": generator_cfg["model"],
    "messages": [{"role": "user", "content": "ping"}],
    "max_tokens": 1,
    "temperature": 0.0,
}).encode("utf-8")
req = urllib.request.Request(url, data=body, headers={
    "Content-Type": "application/json",
    "Authorization": "Bearer " + (generator_cfg.get("api_key") or "EMPTY"),
})
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    if not data.get("choices"):
        print(f"FAIL: no choices in response: {data}", file=sys.stderr); sys.exit(1)
    print("OK: query_generator completion accepted (model=" + generator_cfg["model"] + ")")
except Exception as exc:
    print(f"FAIL: query_generator completion failed: {exc}", file=sys.stderr); sys.exit(1)
PY
}

# ---------------------------------------------------------------------------
# Phase 04: Eval on retail
# ---------------------------------------------------------------------------
phase_04() {
    log "=== Phase 04: Eval on retail ==="
    # V3 P1.1 fix: use completeness (not "dir is non-empty") as the skip
    # predicate so an interrupted earlier run is properly re-attempted.
    if [ "$DRY_RUN" -eq 0 ] && eval_complete "results" "retail" \
            "${N_TASKS_RETAIL:-115}" "${EVAL_N_TRIALS_DEFAULT}" \
            "${PILOT_METHODS_DEFAULT}" "${EVAL_SEEDS_DEFAULT}" >/dev/null 2>&1; then
        log "All retail evals already complete + error-free; skipping."
        return 0
    fi
    require_endpoint_or_fail "$QWEN_PORT" "Phase 04 requires :$QWEN_PORT up"
    require_endpoint_or_fail "$QUERY_GENERATOR_PORT" "Phase 04 requires :$QUERY_GENERATOR_PORT up (run 03b)"
    run "METHODS='${PILOT_METHODS_DEFAULT}' SEEDS='${EVAL_SEEDS_DEFAULT}' N_TASKS='${N_TASKS_RETAIL:-115}' bash scripts/04_eval_retail.sh"
    assert_eval_complete "results" "retail" "${N_TASKS_RETAIL:-115}" "${EVAL_N_TRIALS_DEFAULT}" \
        "${PILOT_METHODS_DEFAULT}" "${EVAL_SEEDS_DEFAULT}"
    log "Phase 04 complete."
}

# ---------------------------------------------------------------------------
# Phase 05: Eval on airline (OOD)
# ---------------------------------------------------------------------------
phase_05() {
    log "=== Phase 05: Eval on airline (OOD) ==="
    if [ "$DRY_RUN" -eq 0 ] && eval_complete "results" "airline" \
            "${N_TASKS_AIRLINE:-50}" "${EVAL_N_TRIALS_DEFAULT}" \
            "${PILOT_METHODS_DEFAULT}" "${EVAL_SEEDS_DEFAULT}" >/dev/null 2>&1; then
        log "All airline evals already complete + error-free; skipping."
        return 0
    fi
    require_endpoint_or_fail "$QWEN_PORT" "Phase 05 requires :$QWEN_PORT up"
    require_endpoint_or_fail "$QUERY_GENERATOR_PORT" "Phase 05 requires :$QUERY_GENERATOR_PORT up"
    run "METHODS='${PILOT_METHODS_DEFAULT}' SEEDS='${EVAL_SEEDS_DEFAULT}' N_TASKS='${N_TASKS_AIRLINE:-50}' bash scripts/05_eval_airline.sh"
    assert_eval_complete "results" "airline" "${N_TASKS_AIRLINE:-50}" "${EVAL_N_TRIALS_DEFAULT}" \
        "${PILOT_METHODS_DEFAULT}" "${EVAL_SEEDS_DEFAULT}"
    log "Phase 05 complete."
}

# ---------------------------------------------------------------------------
# Phase 06: Aggregate
# ---------------------------------------------------------------------------
phase_06() {
    log "=== Phase 06: Aggregate results ==="
    log "NOTE: current three-method output is a pilot panel, not a paper main-comparison table."
    # V3 P1.1: re-validate immediately before aggregation as defense in depth.
    # If phase 04/05 were skipped (resume path) or were marked complete in error,
    # we still must not aggregate over incomplete or errored data.
    if [ "$DRY_RUN" -eq 0 ]; then
        assert_eval_complete "results" "retail" "${N_TASKS_RETAIL:-115}" "${EVAL_N_TRIALS_DEFAULT}" \
            "${PILOT_METHODS_DEFAULT}" "${EVAL_SEEDS_DEFAULT}"
        assert_eval_complete "results" "airline" "${N_TASKS_AIRLINE:-50}" "${EVAL_N_TRIALS_DEFAULT}" \
            "${PILOT_METHODS_DEFAULT}" "${EVAL_SEEDS_DEFAULT}"
    fi
    run "METHODS='${PILOT_METHODS_DEFAULT}' SEEDS='${EVAL_SEEDS_DEFAULT}' bash scripts/06_aggregate_results.sh"
    assert_path_exists file results/table1.md "Phase 06 did not produce results/table1.md"
    assert_path_exists file results/cost_metrics.md "Phase 06 did not produce results/cost_metrics.md"
    assert_path_exists file results/cost_metrics.json "Phase 06 did not produce results/cost_metrics.json"
    if [ "$DRY_RUN" -eq 0 ]; then
        log "=== Final results (results/table1.md) ==="
        cat results/table1.md | tee -a "$RUN_LOG"
        log "=== Section 4.1 cost metrics (results/cost_metrics.md) ==="
        cat results/cost_metrics.md | tee -a "$RUN_LOG"
    fi
    log "Phase 06 complete."
}

# ---------------------------------------------------------------------------
# Driver: run phases in order. Always inject 03b before the first eval phase
# (04 or 05), even when the user runs PHASES="04 05 06" without 03 — this
# guarantees :18002 serves the trained checkpoint before any non-base eval.
# 03b deliberately restarts :18002 because the stable public model alias cannot
# distinguish the pre-training base model from the trained checkpoint.
# ---------------------------------------------------------------------------
log "==================================================================="
log "run_all.sh starting. PHASES='$PHASES' DRY_RUN=$DRY_RUN"
log "==================================================================="

assert_python_version

# Expand phase list with auto-injected 03b before the first eval phase unless
# the caller explicitly says the trained query_generator endpoint is already up.
expanded=""
b3_injected=0
for p in $PHASES; do
    if [ "$AUTO_03B" != "0" ] && echo "$p" | grep -qE "^0[45]$" && [ "$b3_injected" -eq 0 ]; then
        # Insert 03b before this eval phase (only the first time).
        expanded="$expanded 03b $p"
        b3_injected=1
    else
        expanded="$expanded $p"
        # If 03 was just queued, treat any subsequent eval (04/05/06) as
        # already-protected because the natural 03→03b→04 path is taken.
        [ "$p" = "03" ] && b3_injected=0
    fi
done

if echo " $expanded " | grep -q " 03 " \
    && [ ! -d "$REPO_ROOT/outputs/query_generator_config_b/global_step_2010" ]; then
    assert_training_dependencies
fi

for p in $expanded; do
    case "$p" in
        01)  phase_01 ;;
        02)  phase_02 ;;
        02b) phase_02b ;;
        03)  phase_03 ;;
        03b) phase_03b ;;
        04)  phase_04 ;;
        05)  phase_05 ;;
        06)  phase_06 ;;
        *)   fail "Unknown phase: $p" ;;
    esac
done

log "==================================================================="
log "run_all.sh: ALL REQUESTED PHASES COMPLETE"
log "==================================================================="
