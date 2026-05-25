#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
OUTPUT_DIR="${ROOT_DIR}/output"
mkdir -p "${OUTPUT_DIR}"

CASES=(
  case_bias
  case_bias_target
  case_gbias
)

python -m submit_code.cli run "${CASES[@]}" --output-dir "${OUTPUT_DIR}"
