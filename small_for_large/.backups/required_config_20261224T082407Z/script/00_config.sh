#!/usr/bin/env bash
# Shared paths and pruning target only; stage settings live in scripts 01-04.
# Set overrides in the calling shell before running a stage script.
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export UTIL_DIR="$PROJECT_ROOT/util"
export SOURCE_MODEL="${SOURCE_MODEL:-/mnt/share/m00955517/models/DeepSeek-V4-Flash-BF16}"
export RUN_DIR="${RUN_DIR:-/mnt/share/m00955517/outputs/model-pruning/gsm8k-top32-run01}"
export DATA_DIR="${DATA_DIR:-$RUN_DIR/data}"
export TOP_N="${TOP_N:-32}"
export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"
