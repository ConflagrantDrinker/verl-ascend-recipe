#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"

# Pruning target; pass the same values to stage 04 when overriding defaults.
export TOP_N="${TOP_N:-32}"
export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"

# Match these inputs to the collection stage being pruned.
export TOPK_SAVE_PATH="${TOPK_SAVE_PATH:-$RUN_DIR/topk_ids_by_layer}"
export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"
export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"
export NPU_COUNT="${NPU_COUNT:-16}"

python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \
  --selection "$COLLECTION_SELECTION"

stamp="$(date -u +%Y%m%dT%H%M%S_%N)"
merged_logs="${MERGED_LOG_DIR:-$RUN_DIR/topk_merged_${stamp}}"
# Include history from interrupted runs; exclude every warmup directory.
python3 "$UTIL_DIR/merge_topk_logs.py" \
  --capture "$TOPK_SAVE_PATH" --output "$merged_logs" \
  --layers 43 --ranks "$NPU_COUNT"

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" --self-test
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" \
  --model "$SOURCE_MODEL" \
  --logs "$merged_logs" \
  --output "$OUTPUT_MODEL" \
  --top-k "$TOP_N" \
  --workers 8 \
  --layers 43 \
  --ranks "$NPU_COUNT" \
  --experts 256 \
  --hash-layers 3 \
  2>&1 | tee "$RUN_DIR/pruning_${stamp}.log"

python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" --top-k "$TOP_N"
