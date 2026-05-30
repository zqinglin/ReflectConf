#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export SINGLE_TEST_MODE=false
export DATASET_FILE="${DATASET_FILE:-${ROOT_DIR}/data/aime25.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/benchmark}"

python3 "${ROOT_DIR}/src/main.py"
