#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export BENCHMARK_ROOT="${BENCHMARK_ROOT:-${CODE_ROOT}}"
export PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_ROOT}/ablation}"
export INPUT_JSONL="${INPUT_JSONL:-${BENCHMARK_ROOT}/e2e/input/e2e_latest.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs}"

export I_BASE_URL="${I_BASE_URL:-http://127.0.0.1:8101/v1}"
export I_MODEL="${I_MODEL:-}"
export I_API_KEY="${I_API_KEY:-EMPTY}"
export R_BASE_URL="${R_BASE_URL:-http://127.0.0.1:8102/v1}"
export R_MODEL="${R_MODEL:-}"
export R_API_KEY="${R_API_KEY:-EMPTY}"
export A_BASE_URL="${A_BASE_URL:-http://127.0.0.1:8103/v1}"
export A_MODEL="${A_MODEL:-}"
export A_API_KEY="${A_API_KEY:-EMPTY}"
export C_BASE_URL="${C_BASE_URL:-http://127.0.0.1:8104/v1}"
export C_MODEL="${C_MODEL:-}"
export C_API_KEY="${C_API_KEY:-EMPTY}"
# Launcher dùng tên này khi tự tạo RUN_ID. Model của từng bước lấy từ các biến *_MODEL.
export GENERATOR_MODEL="${C_MODEL:-irac-cascade}"

# Có thể ghi đè riêng theo bước, ví dụ I_MAX_OUTPUT_TOKENS và R_EXTRA_BODY.
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-16384}"
export GENERATOR_CONTEXT_WINDOW="${GENERATOR_CONTEXT_WINDOW:-${CONTEXT_WINDOW:-auto}}"
export GENERATOR_CONCURRENCY="${GENERATOR_CONCURRENCY:-100}"
export WORKERS="${WORKERS:-100}"
export STAGE_JSON_RETRIES="${STAGE_JSON_RETRIES:-2}"

export JUDGE_BASE_URL="${JUDGE_BASE_URL:-http://172.29.116.48:8000/v1}"
export JUDGE_MODEL="${JUDGE_MODEL:-DeepSeek-V4.1-Flash-1017}"
export JUDGE_API_KEY="${JUDGE_API_KEY:-EMPTY}"
export JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-100}"
export JUDGE_JSON_RETRIES="${JUDGE_JSON_RETRIES:-5}"

export MODE="${MODE:-full}"
export LIMIT="${LIMIT:-all}"
export RUN_ID="${RUN_ID:-}"
export RESUME="${RESUME:-0}"
export EXPECTED_COUNT="${EXPECTED_COUNT:-}"
export BATCH_SIZE="${BATCH_SIZE:-100}"
export GENERATION_JSONL="${GENERATION_JSONL:-}"
export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-600}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"

exec bash "${CODE_ROOT}/scripts/_run_module.sh" irac_ablation
