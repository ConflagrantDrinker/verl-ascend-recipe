#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"
unset TOPK_SAVE_PATH

# Match the pruning target from stage 03; each stage runs in its own shell.
export TOP_N="${TOP_N:-32}"
export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"

# Pruned-model test selection, results, and evaluation outputs.
export SMOKE_SELECTION="${SMOKE_SELECTION:-:8}"
export SMOKE_RESULTS="${SMOKE_RESULTS:-$RUN_DIR/smoke_responses.jsonl}"
export TEST_EVAL_PREFIX="${TEST_EVAL_PREFIX:-$RUN_DIR/smoke_eval}"

# Inference settings for the pruned model, independent of collection defaults.
export NPU_COUNT="${NPU_COUNT:-16}"
export TP_SIZE="${TP_SIZE:-2}"
export DP_SIZE="${DP_SIZE:-8}"
export EP_SIZE="${EP_SIZE:-16}"
export PP_SIZE="${PP_SIZE:-1}"
export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"
export RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

test -f "$DATA_DIR/test.parquet"
python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" --top-k "$TOP_N"
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"

# Select from the complete test file so IDs and its full-file SHA256 are kept.
python3 "$UTIL_DIR/main_generation_server.py" \
  data.train_files="$DATA_DIR/test.parquet" \
  data.prompt_key=prompt \
  +data.output_path="$SMOKE_RESULTS" \
  "+data.selection=$SMOKE_SELECTION" \
  +data.resume_path=null \
  actor_rollout_ref.model.path="$OUTPUT_MODEL" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP_SIZE" \
  actor_rollout_ref.rollout.data_parallel_size="$DP_SIZE" \
  actor_rollout_ref.rollout.expert_parallel_size="$EP_SIZE" \
  actor_rollout_ref.rollout.pipeline_model_parallel_size="$PP_SIZE" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.prompt_length="$PROMPT_LENGTH" \
  actor_rollout_ref.rollout.response_length="$RESPONSE_LENGTH" \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.max_num_seqs=48 \
  actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_NUM_BATCHED_TOKENS" \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  actor_rollout_ref.rollout.enforce_eager=true \
  actor_rollout_ref.rollout.enable_chunked_prefill=false \
  actor_rollout_ref.rollout.enable_prefix_caching=false \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false \
  trainer.device=npu \
  trainer.n_gpus_per_node="$NPU_COUNT" \
  trainer.nnodes=1 \
  2>&1 | tee "$RUN_DIR/smoke_${stamp}.log"

python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/test.parquet" --results "$SMOKE_RESULTS" \
  --selection "$SMOKE_SELECTION"
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$SMOKE_RESULTS" \
  +data.details_path="$TEST_EVAL_PREFIX.details.jsonl" \
  +data.summary_path="$TEST_EVAL_PREFIX.summary.json" \
  2>&1 | tee "$RUN_DIR/smoke_eval_${stamp}.log"
