#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export BENCHMARK_ROOT="${BENCHMARK_ROOT:-/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench}"
export PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_ROOT}/MCQIssue}"
export INPUT_JSONL="${INPUT_JSONL:-${PROJECT_ROOT}/input/mcq.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs}"

export GENERATOR_BASE_URL="${GENERATOR_BASE_URL:-http://127.0.0.1:8001/v1}"
export GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3-4B}"
export GENERATOR_API_KEY="${GENERATOR_API_KEY:-EMPTY}"
export GENERATOR_THINKING_MODE="${GENERATOR_THINKING_MODE:-}"
export GENERATOR_REASONING_EFFORT="${GENERATOR_REASONING_EFFORT:-}"
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-32768}"
export SAVE_REASONING_CONTENT="${SAVE_REASONING_CONTENT:-0}"

export LIMIT="${LIMIT:-all}"
export MODE="${MODE:-full}"
export RUN_ID="${RUN_ID:-}"
export RESUME="${RESUME:-0}"
export EXPECTED_COUNT="${EXPECTED_COUNT:-524}"
export BATCH_SIZE="${BATCH_SIZE:-100}"
export GENERATOR_CONCURRENCY="${GENERATOR_CONCURRENCY:-100}"
export GENERATION_JSONL="${GENERATION_JSONL:-}"

export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-1800}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"

python_default=python3
if [[ -x "${CODE_ROOT}/.venv/bin/python" ]]; then
  python_default="${CODE_ROOT}/.venv/bin/python"
fi
exec "${PYTHON_BIN:-${python_default}}" -m mcq_issue
