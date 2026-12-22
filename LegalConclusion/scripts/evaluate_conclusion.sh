#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export BENCHMARK_ROOT="${BENCHMARK_ROOT:-/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench}"
export PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_ROOT}/LegalConclusion}"
export INPUT_JSONL="${INPUT_JSONL:-${PROJECT_ROOT}/input/rule_conclusion_latest.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs}"

export GENERATOR_BASE_URL="${GENERATOR_BASE_URL:-http://127.0.0.1:8001/v1}"
export GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3-4B}"
export GENERATOR_API_KEY="${GENERATOR_API_KEY:-EMPTY}"
# Để trống để dùng mặc định của endpoint. Điền JSON theo template của model đang serve.
# Ví dụ GENERATOR_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":true,"force_nonempty_content":true}}'
export GENERATOR_EXTRA_BODY="${GENERATOR_EXTRA_BODY:-}"
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-65536}"
export GENERATOR_CONTEXT_WINDOW="${GENERATOR_CONTEXT_WINDOW:-${CONTEXT_WINDOW:-auto}}"
export GENERATOR_CONCURRENCY="${GENERATOR_CONCURRENCY:-30}"
export GENERATOR_REQUESTS_PER_MINUTE="${GENERATOR_REQUESTS_PER_MINUTE:-0}"

export JUDGE_BASE_URL="${JUDGE_BASE_URL:-http://172.29.116.48:8000/v1}"
export JUDGE_MODEL="${JUDGE_MODEL:-DeepSeek-V4.1-Flash-1017}"
export JUDGE_API_KEY="${JUDGE_API_KEY:-EMPTY}"
export JUDGE_THINKING_MODE="${JUDGE_THINKING_MODE:-}"
export JUDGE_REASONING_EFFORT="${JUDGE_REASONING_EFFORT:-}"
export JUDGE_MAX_OUTPUT_TOKENS="${JUDGE_MAX_OUTPUT_TOKENS:-65536}"
export JUDGE_EXTRA_BODY="${JUDGE_EXTRA_BODY:-}"
export JUDGE_CONTEXT_WINDOW="${JUDGE_CONTEXT_WINDOW:-auto}"
export JUDGE_RESPONSE_FORMAT="${JUDGE_RESPONSE_FORMAT:-}"
export JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-30}"
export JUDGE_JSON_RETRIES="${JUDGE_JSON_RETRIES:-5}"

export LIMIT="${LIMIT:-all}"
export MODE="${MODE:-full}"
export RUN_ID="${RUN_ID:-}"
export RESUME="${RESUME:-0}"
export EXPECTED_COUNT="${EXPECTED_COUNT:-}"
export BATCH_SIZE="${BATCH_SIZE:-30}"
export GENERATION_JSONL="${GENERATION_JSONL:-}"

export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-1800}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"

exec bash "${CODE_ROOT}/scripts/_run_module.sh" legal_conclusion_evaluation
