#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"

# Match the pruning target in stage 04 when overriding these defaults.
export TOP_N="${TOP_N:-16}"
export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"
export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"
export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"

python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \
  --selection "$COLLECTION_SELECTION" --require-routes

stamp="$(date -u +%Y%m%dT%H%M%S_%N)"
frequency_dir="${FREQUENCY_DIR:-$RUN_DIR/frequencies_${stamp}}"
# Only committed, selected sample IDs contribute, once per sample.
python3 "$UTIL_DIR/merge_topk_logs.py" \
  --results "$COLLECTION_RESULTS" --output "$frequency_dir" \
  --dataset "$DATA_DIR/train.parquet" --selection "$COLLECTION_SELECTION" \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_model.py" --self-test
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_model.py" \
  --model "$SOURCE_MODEL" \
  --frequencies "$frequency_dir/expert_frequencies.json" \
  --output "$OUTPUT_MODEL" \
  --top-k "$TOP_N" \
  --workers 8 \
  --layers 43 --experts 256 --hash-layers 3 \
  2>&1 | tee "$RUN_DIR/pruning_${stamp}.log"

python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" --top-k "$TOP_N"
