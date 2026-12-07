#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export BENCHMARK_ROOT="${BENCHMARK_ROOT:-/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench}"
export PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_ROOT}/e2e}"
export E2E_STRATEGY="${E2E_STRATEGY:-free}"
export INPUT_JSONL="${INPUT_JSONL:-${PROJECT_ROOT}/input/e2e_latest.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/${E2E_STRATEGY}}"
export CORPUS_DIR="${CORPUS_DIR:-${BENCHMARK_ROOT}/e2e/input/vietnamese-legal-corpus}"

export GENERATOR_BASE_URL="${GENERATOR_BASE_URL:-http://127.0.0.1:8001/v1}"
export GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3-4B}"
export GENERATOR_API_KEY="${GENERATOR_API_KEY:-EMPTY}"
# Để trống cả mode và effort (mặc định) để dùng cấu hình endpoint.
# DeepSeek V4 nhận on, off, low, high, xhigh, max hoặc số nguyên 1–100. Qwen3 nhận qwen3_on hoặc qwen3_off.
export GENERATOR_THINKING_MODE="${GENERATOR_THINKING_MODE:-}"
# Mặc định trống để dùng mức của mode hoặc endpoint. Khi bật thinking cho DeepSeek V4,
# điền 1–100 hoặc low (25), high (50), xhigh (75), max (100). Ví dụ mode=on và effort=75.
# Để trống effort với Qwen3 hoặc khi đặt mode off hay default.
export GENERATOR_REASONING_EFFORT="${GENERATOR_REASONING_EFFORT:-}"
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-131072}"
export GENERATOR_EXTRA_BODY="${GENERATOR_EXTRA_BODY:-}"
export GENERATOR_CONCURRENCY="${GENERATOR_CONCURRENCY:-100}"
export GENERATOR_REASONING_FIELD="${GENERATOR_REASONING_FIELD:-omit}"
export SAVE_REASONING_CONTENT="${SAVE_REASONING_CONTENT:-1}"

export JUDGE_BASE_URL="${JUDGE_BASE_URL:-http://172.29.116.48:8000/v1}"
export JUDGE_MODEL="${JUDGE_MODEL:-DeepSeek-V4.1-Flash-1017}"
export JUDGE_API_KEY="${JUDGE_API_KEY:-EMPTY}"
# The E2E config uses thinking=on and effort=75 for the default DeepSeek Judge.
export JUDGE_THINKING_MODE JUDGE_REASONING_EFFORT
export JUDGE_MAX_OUTPUT_TOKENS="${JUDGE_MAX_OUTPUT_TOKENS:-131072}"
export JUDGE_EXTRA_BODY="${JUDGE_EXTRA_BODY:-}"
export JUDGE_RESPONSE_FORMAT="${JUDGE_RESPONSE_FORMAT:-}"
export JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-100}"
export JUDGE_JSON_RETRIES="${JUDGE_JSON_RETRIES:-2}"

export EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-http://172.29.131.136:8000/v1}"
export EMBEDDING_MODEL="${EMBEDDING_MODEL-Nemotron-3-Embed-8B-BF16}"
export EMBEDDING_INDEX_MODEL="${EMBEDDING_INDEX_MODEL:-}"
export EMBEDDING_API_KEY="${EMBEDDING_API_KEY:-EMPTY}"

export LIMIT="${LIMIT:-all}"
export MODE="${MODE:-full}"
export RUN_ID="${RUN_ID:-}"
export RESUME="${RESUME:-0}"
export EXPECTED_COUNT="${EXPECTED_COUNT:-}"
export BATCH_SIZE="${BATCH_SIZE:-100}"
export GENERATION_JSONL="${GENERATION_JSONL:-}"

export WORKERS="${WORKERS:-100}"
export SEARCH_THREADS="${SEARCH_THREADS:-1}"
export MAX_STEPS="${MAX_STEPS:-64}"
export CONTEXT_WINDOW="${CONTEXT_WINDOW:-262144}"
export VERBOSITY="${VERBOSITY:-0}"

export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-600}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"
export EMBEDDING_TIMEOUT_SECONDS="${EMBEDDING_TIMEOUT_SECONDS:-${API_TIMEOUT_SECONDS}}"

exec bash "${CODE_ROOT}/scripts/_run_module.sh" e2e_evaluation
