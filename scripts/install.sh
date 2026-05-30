#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DYNASOR_PATH="${DYNASOR_PATH:-${ROOT_DIR}/../Dynasor}"

python3 -m pip install -r "${ROOT_DIR}/requirements.txt"
python3 -m pip install -e "${ROOT_DIR}/third_party/vllm"

if [ -d "${DYNASOR_PATH}" ]; then
  python3 -m pip install -e "${DYNASOR_PATH}"
else
  python3 -m pip install dynasor
fi
