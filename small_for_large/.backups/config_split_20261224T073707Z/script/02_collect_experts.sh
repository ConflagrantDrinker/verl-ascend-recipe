#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"

test -f "$DATA_DIR/train.parquet"
test -f "$SOURCE_MODEL/config.json"
mkdir -p "$RUN_DIR"
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"

# This is the customized entry itself, not the installed upstream module.
# Export TOPK_SAVE_PATH before creating local Ray processes.
python3 "$UTIL_DIR/main_generation_server.py" \
  data.train_files="$DATA_DIR/train.parquet" \
  data.prompt_key=prompt \
  +data.output_path="$COLLECTION_RESULTS" \
  "+data.selection=$COLLECTION_SELECTION" \
  "+data.resume_path=$RESUME_PATH" \
  actor_rollout_ref.model.path="$SOURCE_MODEL" \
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
  2>&1 | tee "$RUN_DIR/generation_${stamp}.log"

python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \
  --selection "$COLLECTION_SELECTION"

# Score all completed records in this result file, including imported history.
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$COLLECTION_RESULTS" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json" \
  2>&1 | tee "$RUN_DIR/train_eval_${stamp}.log"
