#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
  issue) task_script=MCQIssue/scripts/evaluate_mcq.sh ;;
  application) task_script=LegalApplication/scripts/run_application.sh ;;
  conclusion) task_script=LegalConclusion/scripts/evaluate_conclusion.sh ;;
  e2e) task_script=e2e/scripts/evaluate_e2e.sh ;;
  recall|rule-recall|rule_recall) task_script=RuleRecall/scripts/evaluate_rule_recall.sh ;;
  *) echo "Usage: bash scripts/evaluate.sh {issue|recall|application|conclusion|e2e}" >&2; exit 2 ;;
esac
if [[ "$#" -ne 1 ]]; then
  echo "Configure the task through its environment variables." >&2
  exit 2
fi
exec bash "${CODE_ROOT}/${task_script}"
