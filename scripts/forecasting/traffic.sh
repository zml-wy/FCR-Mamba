#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python}
GPU=${GPU:-0}
SEEDS=${SEEDS:-"2024"}

source "$(dirname -- "${BASH_SOURCE[0]}")/../common.bash"

forecast Traffic "96 192 336 720" "$@"
