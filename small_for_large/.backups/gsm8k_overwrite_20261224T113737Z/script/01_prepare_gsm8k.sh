#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"

# Token budget used only by the dataset validation in this stage.
export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"

# Optional raw dataset source: positional argument overrides the environment.
if [[ $# -gt 1 ]]; then
  echo "Usage: bash ${BASH_SOURCE[0]} [GSM8K_DATASET_PATH]" >&2
  exit 2
fi
export GSM8K_DATASET_PATH="${1:-${GSM8K_DATASET_PATH:-}}"

test -f "$SOURCE_MODEL/config.json"
test -f "$SOURCE_MODEL/model.safetensors.index.json"
test -f "$UTIL_DIR/gsm8k.py"
mkdir -p "$RUN_DIR" "$DATA_DIR"

# Keep existing Parquet bytes unchanged so checkpoint SHA256 remains valid.
if [[ -f "$DATA_DIR/train.parquet" && -f "$DATA_DIR/test.parquet" ]]; then
  echo "Reusing existing GSM8K Parquet files: $DATA_DIR"
  if [[ -n "$GSM8K_DATASET_PATH" ]]; then
    echo "Existing Parquet files take precedence; raw source will not be read: $GSM8K_DATASET_PATH (use a new DATA_DIR to prepare it)."
  fi
elif [[ -e "$DATA_DIR/train.parquet" || -e "$DATA_DIR/test.parquet" ]]; then
  echo "Incomplete GSM8K preparation; use a new DATA_DIR instead of overwriting files." >&2
  exit 1
else
  preprocess_args=(--local_save_dir "$DATA_DIR")
  if [[ -n "$GSM8K_DATASET_PATH" ]]; then
    preprocess_args+=(--local_dataset_path "$GSM8K_DATASET_PATH")
  fi
  python3 "$UTIL_DIR/gsm8k.py" "${preprocess_args[@]}"
fi

python3 "$UTIL_DIR/check_pruning_artifacts.py" dataset \
  --data-dir "$DATA_DIR" --model "$SOURCE_MODEL" \
  --max-prompt-tokens "$PROMPT_LENGTH"
sha256sum "$DATA_DIR/train.parquet" "$DATA_DIR/test.parquet" \
  | tee "$RUN_DIR/data.sha256"
