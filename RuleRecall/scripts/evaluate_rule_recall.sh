#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export BENCHMARK_ROOT="${BENCHMARK_ROOT:-/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench}"
export PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_ROOT}/RuleRecall}"
export INPUT_JSONL="${INPUT_JSONL:-${PROJECT_ROOT}/input/rule_recall_latest.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs}"
export CORPUS_DIR="${CORPUS_DIR:-${PROJECT_ROOT}/input/vietnamese-legal-corpus}"

export GENERATOR_BASE_URL="${GENERATOR_BASE_URL:-http://127.0.0.1:8001/v1}"
export GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3-4B}"
export GENERATOR_API_KEY="${GENERATOR_API_KEY:-EMPTY}"
# Để trống để dùng mặc định của endpoint. Điền JSON theo template của model đang serve.
# Ví dụ GENERATOR_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":true,"force_nonempty_content":true}}'
export GENERATOR_EXTRA_BODY="${GENERATOR_EXTRA_BODY:-}"
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-131072}"
export GENERATOR_CONTEXT_WINDOW="${GENERATOR_CONTEXT_WINDOW:-${CONTEXT_WINDOW:-auto}}"
export GENERATOR_CONCURRENCY="${GENERATOR_CONCURRENCY:-100}"
export GENERATOR_REASONING_FIELD="${GENERATOR_REASONING_FIELD:-omit}"
export SAVE_REASONING_CONTENT="${SAVE_REASONING_CONTENT:-1}"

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
export RESULTS_JSONL="${RESULTS_JSONL:-}"

export WORKERS="${WORKERS:-100}"
export SEARCH_THREADS="${SEARCH_THREADS:-1}"
export MAX_STEPS="${MAX_STEPS:-64}"
export CHUNK_SCORE_MAX_TOKENS="${CHUNK_SCORE_MAX_TOKENS:-2048}"
export COMPACTION_MAX_TOKENS="${COMPACTION_MAX_TOKENS:-2048}"
export SAVE_TRAJECTORIES="${SAVE_TRAJECTORIES:-1}"
export VERBOSITY="${VERBOSITY:-0}"

export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-600}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"
export EMBEDDING_TIMEOUT_SECONDS="${EMBEDDING_TIMEOUT_SECONDS:-${API_TIMEOUT_SECONDS}}"

exec bash "${CODE_ROOT}/scripts/_run_module.sh" rule_recall
