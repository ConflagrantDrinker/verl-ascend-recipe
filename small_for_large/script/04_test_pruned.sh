#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"
unset TOPK_SAVE_PATH

# Match the target produced by stage 03.
export TOP_N="${TOP_N:-16}"
export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"
export PRUNE_TEST_SELECTION="${PRUNE_TEST_SELECTION:-null}"
export PRUNE_TEST_RESULTS="${PRUNE_TEST_RESULTS:-$RUN_DIR/prune_train_responses.jsonl}"
export PRUNE_TEST_RESUME_PATH="${PRUNE_TEST_RESUME_PATH:-null}"
export TEST_EVAL_PREFIX="${TEST_EVAL_PREFIX:-$RUN_DIR/prune_train_eval}"

# These defaults are independent of the source-model collection process.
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
export VLLM_PORT="${VLLM_PORT:-8001}"
export SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1800}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-pruning-model}"
export TEMPERATURE="${TEMPERATURE:-1.0}"
export TOP_P="${TOP_P:-1.0}"
export SEED="${SEED:-0}"

test -f "$DATA_DIR/train.parquet"
python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" --top-k "$TOP_N"
python3 "$UTIL_DIR/patch_vllm_ascend030.py" \
  --model "$OUTPUT_MODEL" --ep-size "$((TP_SIZE * DP_SIZE))" \
  --pipeline-parallel-size "$PP_SIZE"
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"

# Select against the complete train file; preserve its IDs and full-file SHA256.
generation_args=(
  --dataset "$DATA_DIR/train.parquet"
  --model "$OUTPUT_MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --npu-count "$NPU_COUNT"
  --tensor-parallel-size "$TP_SIZE"
  --data-parallel-size "$DP_SIZE"
  --pipeline-parallel-size "$PP_SIZE"
  --server-port "$VLLM_PORT"
  --server-log "$RUN_DIR/vllm_prune_${stamp}.log"
  --server-start-timeout "$SERVER_START_TIMEOUT"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$MAX_NUM_SEQS"
  --request-concurrency "$REQUEST_CONCURRENCY"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --output "$PRUNE_TEST_RESULTS"
  --selection "$PRUNE_TEST_SELECTION"
  --disable-thinking
  --temperature "$TEMPERATURE" --top-p "$TOP_P"
  --max-tokens "$RESPONSE_LENGTH" --seed "$SEED"
)
if [[ "$PRUNE_TEST_RESUME_PATH" != null && -n "$PRUNE_TEST_RESUME_PATH" ]]; then
  generation_args+=(--resume-path "$PRUNE_TEST_RESUME_PATH")
fi
python3 "$UTIL_DIR/main_generation_server.py" "${generation_args[@]}" \
  2>&1 | tee "$RUN_DIR/prune_${stamp}.log"

python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$PRUNE_TEST_RESULTS" \
  --selection "$PRUNE_TEST_SELECTION"
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$PRUNE_TEST_RESULTS" \
  +data.details_path="$TEST_EVAL_PREFIX.details.jsonl" \
  +data.summary_path="$TEST_EVAL_PREFIX.summary.json" \
  2>&1 | tee "$RUN_DIR/prune_eval_${stamp}.log"
