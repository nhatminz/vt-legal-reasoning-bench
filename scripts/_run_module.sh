#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

python_bin="${PYTHON_BIN:-}"
if [[ -z "$python_bin" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    python_bin="${VIRTUAL_ENV}/bin/python"
  elif [[ -x "${CODE_ROOT}/.venv/bin/python" ]]; then
    python_bin="${CODE_ROOT}/.venv/bin/python"
  else
    python_bin=python3
  fi
fi

source_path="${CODE_ROOT}:${CODE_ROOT}/MCQIssue/src:${CODE_ROOT}/LegalApplication/src:${CODE_ROOT}/LegalConclusion/src:${CODE_ROOT}/e2e/src:${CODE_ROOT}/RuleRecall/src:${CODE_ROOT}/ablation/src"
export PYTHONPATH="${source_path}${PYTHONPATH:+:${PYTHONPATH}}"
exec "$python_bin" -m vt_legal_reasoning.launch "$1"
