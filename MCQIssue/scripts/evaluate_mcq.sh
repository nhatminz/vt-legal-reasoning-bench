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
# Để trống để dùng mặc định của endpoint. Điền JSON theo template của model đang serve.
# Ví dụ GENERATOR_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":true,"force_nonempty_content":true}}'
export GENERATOR_EXTRA_BODY="${GENERATOR_EXTRA_BODY:-}"
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-65536}"
export GENERATOR_CONTEXT_WINDOW="${GENERATOR_CONTEXT_WINDOW:-${CONTEXT_WINDOW:-auto}}"
export SAVE_REASONING_CONTENT="${SAVE_REASONING_CONTENT:-0}"

export LIMIT="${LIMIT:-all}"
export MODE="${MODE:-full}"
export RUN_ID="${RUN_ID:-}"
export RESUME="${RESUME:-0}"
export EXPECTED_COUNT="${EXPECTED_COUNT:-8591}"
export BATCH_SIZE="${BATCH_SIZE:-30}"
export GENERATOR_CONCURRENCY="${GENERATOR_CONCURRENCY:-30}"
# Giới hạn lượt gửi chat mỗi phút, tính cả retry. 0 tắt giới hạn.
export GENERATOR_REQUESTS_PER_MINUTE="${GENERATOR_REQUESTS_PER_MINUTE:-0}"
export GENERATION_JSONL="${GENERATION_JSONL:-}"

export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-1800}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"

exec bash "${CODE_ROOT}/scripts/_run_module.sh" mcq_issue
