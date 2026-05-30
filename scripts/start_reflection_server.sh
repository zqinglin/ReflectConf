#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${REFLECTION_MODEL_PATH:-Qwen/Qwen3-8B}"
PORT="${REFLECTION_PORT:-8002}"
HOST="${REFLECTION_HOST:-0.0.0.0}"

python3 -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --served-model-name "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype auto \
  --gpu-memory-utilization 0.90
