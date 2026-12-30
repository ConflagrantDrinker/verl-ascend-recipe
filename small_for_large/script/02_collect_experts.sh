#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"

# Native HTTP routes replace the old patched forward-pass text logger.
export VLLM_USE_V2_MODEL_RUNNER=1
export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"
export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"
export RESUME_PATH="${RESUME_PATH:-null}"
export ROUTES_DIR="${ROUTES_DIR:-$RUN_DIR/routed_experts}"

# This example uses one 16-device server with TP2 / DP8 / EP16 / PP1.
export NPU_COUNT="${NPU_COUNT:-16}"
export TP_SIZE="${TP_SIZE:-2}"
export DP_SIZE="${DP_SIZE:-8}"
export PP_SIZE="${PP_SIZE:-1}"
export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"
export RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
export REQUEST_CONCURRENCY="${REQUEST_CONCURRENCY:-1024}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export VLLM_PORT="${VLLM_PORT:-8000}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
export SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-2400}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-pruning-model}"
export TEMPERATURE="${TEMPERATURE:-1.0}"
export TOP_P="${TOP_P:-1.0}"
export SEED="${SEED:-0}"

test -f "$DATA_DIR/train.parquet"
test -f "$SOURCE_MODEL/config.json"
mkdir -p "$RUN_DIR"
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"

# Python owns the server and enables native routed experts for this collection.
generation_args=(
  --dataset "$DATA_DIR/train.parquet"
  --model "$SOURCE_MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --npu-count "$NPU_COUNT"
  --tensor-parallel-size "$TP_SIZE"
  --data-parallel-size "$DP_SIZE"
  --pipeline-parallel-size "$PP_SIZE"
  --server-port "$VLLM_PORT"
  --server-log "$RUN_DIR/vllm_collect_${stamp}.log"
  --server-start-timeout "$SERVER_START_TIMEOUT"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$MAX_NUM_SEQS"
  --request-concurrency "$REQUEST_CONCURRENCY"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --output "$COLLECTION_RESULTS"
  --selection "$COLLECTION_SELECTION"
  --capture-routed-experts
  --routes-dir "$ROUTES_DIR"
  --disable-thinking
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --max-tokens "$RESPONSE_LENGTH"
  --seed "$SEED"
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
)
if [[ "$RESUME_PATH" != null && -n "$RESUME_PATH" ]]; then
  generation_args+=(--resume-path "$RESUME_PATH")
fi
python3 "$UTIL_DIR/main_generation_server.py" "${generation_args[@]}" \
  2>&1 | tee "$RUN_DIR/generation_${stamp}.log"

python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \
  --selection "$COLLECTION_SELECTION" --require-routes
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$COLLECTION_RESULTS" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json" \
  2>&1 | tee "$RUN_DIR/train_eval_${stamp}.log"
