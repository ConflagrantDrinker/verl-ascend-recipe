#!/usr/bin/env bash
# Shared paths only; stage settings live in scripts 01-04.
# Export SOURCE_MODEL and RUN_DIR in the calling shell before running a stage.
# Other shared settings may be overridden in the calling shell.
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export UTIL_DIR="$PROJECT_ROOT/util"
export SOURCE_MODEL="${SOURCE_MODEL:?Please export SOURCE_MODEL to the source model directory}"
export RUN_DIR="${RUN_DIR:?Please export RUN_DIR to the run output directory}"
export DATA_DIR="${DATA_DIR:-$RUN_DIR/data}"
