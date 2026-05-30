#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export SINGLE_TEST_MODE=true
export QUESTION_ID="${QUESTION_ID:-0}"
export DATASET_FILE="${DATASET_FILE:-${ROOT_DIR}/data/aime25.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/smoke}"

python3 "${ROOT_DIR}/src/main.py"
