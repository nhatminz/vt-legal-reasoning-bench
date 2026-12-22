"""Layer file settings over the task runners' existing environment interface."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

TASK_MODULES = {
    "issue": "mcq_issue",
    "recall": "rule_recall",
    "application": "legal_application",
    "conclusion": "legal_conclusion_evaluation",
    "e2e": "e2e_evaluation",
}
E2E_STRATEGIES = ("free", "irac")
CONFIG_FILENAME = "vt-legal-reasoning.toml"
CONFIG_ENV = "VT_LEGAL_REASONING_CONFIG"

# Accept runner settings from the file without adding arbitrary process variables.
SETTINGS = frozenset({
    "BENCHMARK_ROOT", "PROJECT_ROOT", "INPUT_JSONL", "OUTPUT_DIR", "CORPUS_DIR",
    "MODE", "LIMIT", "EXPECTED_COUNT", "RUN_ID", "RESUME", "BATCH_SIZE",
    "GENERATION_JSONL", "RESULTS_JSONL", "API_TIMEOUT_SECONDS", "API_MAX_RETRIES", "RETRY_BACKOFF_SECONDS",
    "GENERATOR_BASE_URL", "GENERATOR_MODEL", "GENERATOR_API_KEY", "GENERATOR_THINKING_MODE",
    "GENERATOR_REASONING_EFFORT", "GENERATOR_MAX_OUTPUT_TOKENS", "GENERATOR_CONCURRENCY",
    "GENERATOR_REQUESTS_PER_MINUTE",
    "GENERATOR_EXTRA_BODY", "GENERATOR_REASONING_FIELD", "SAVE_REASONING_CONTENT",
    "GENERATOR_CONTEXT_WINDOW", "JUDGE_CONTEXT_WINDOW",
    "JUDGE_BASE_URL", "JUDGE_MODEL", "JUDGE_API_KEY", "JUDGE_THINKING_MODE", "JUDGE_REASONING_EFFORT",
    "JUDGE_MAX_OUTPUT_TOKENS", "JUDGE_CONCURRENCY", "JUDGE_EXTRA_BODY", "JUDGE_RESPONSE_FORMAT", "JUDGE_JSON_RETRIES",
    "EMBEDDING_BASE_URL", "EMBEDDING_MODEL", "EMBEDDING_INDEX_MODEL", "EMBEDDING_API_KEY", "EMBEDDING_TIMEOUT_SECONDS",
    "WORKERS", "SEARCH_THREADS", "MAX_STEPS", "CONTEXT_WINDOW", "VERBOSITY", "E2E_STRATEGY", "MAX_OUTPUT_TOKENS",
    "CHUNK_SCORE_MAX_TOKENS", "COMPACTION_MAX_TOKENS", "SAVE_TRAJECTORIES", "TOKEN_COUNT_URL",
    "TOKEN_COUNT_API_KEY", "TOKEN_COUNT_MODE",
    "JUDGE_TARGETED_RETRIES", "JUDGE_CRITERION_ATTEMPTS", "SECONDARY_JUDGE_ATTEMPTS",
    "SECONDARY_JUDGE_BASE_URL", "SECONDARY_JUDGE_MODEL", "SECONDARY_JUDGE_API_KEY",
    "SECONDARY_JUDGE_CONTEXT_WINDOW", "SECONDARY_JUDGE_MAX_OUTPUT_TOKENS", "SECONDARY_JUDGE_CONCURRENCY",
    "SECONDARY_JUDGE_RESPONSE_FORMAT", "SECONDARY_JUDGE_EXTRA_BODY",
    "SECONDARY_JUDGE_THINKING_MODE", "SECONDARY_JUDGE_REASONING_EFFORT",
})


def find_config(path: Path | None, env: Mapping[str, str]) -> Path | None:
    if path is not None:
        return path.expanduser()
    if configured := env.get(CONFIG_ENV):
        return Path(configured).expanduser()
    config_home = Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config").expanduser()
    candidates = (Path(CONFIG_FILENAME), config_home / "vt-legal-reasoning" / "config.toml")
    return next((candidate for candidate in candidates if candidate.exists()), None)


def _read_section(values: object, section: str) -> dict[str, str]:
    if not isinstance(values, dict):
        raise ValueError(f"[{section}] must be a TOML table")
    settings = {}
    for key, value in values.items():
        name = f"[{section}].{key}"
        if key not in SETTINGS:
            raise ValueError(f"unknown setting {name}")
        if key == "E2E_STRATEGY" and section not in {"common", "e2e"}:
            raise ValueError(f"{name} is invalid. Set {key} in [e2e] or [common]")
        if isinstance(value, bool):
            settings[key] = "1" if value else "0"
        elif isinstance(value, (str, int, float)):
            settings[key] = str(value)
        elif key in {"GENERATOR_EXTRA_BODY", "JUDGE_EXTRA_BODY", "SECONDARY_JUDGE_EXTRA_BODY"} and isinstance(value, dict):
            try:
                settings[key] = json.dumps(value, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must contain JSON-compatible values") from None
        else:
            raise ValueError(f"{name} must be a string, number or boolean")
    return settings


def _load_config(path: Path) -> dict[str, dict[str, str]]:
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
        sections = {}
        for section, values in document.items():
            if section != "common" and section not in TASK_MODULES:
                raise ValueError(f"unknown section [{section}]")
            if section == "e2e" and isinstance(values, dict):
                for strategy in E2E_STRATEGIES:
                    if strategy in values:
                        profile = f"e2e.{strategy}"
                        sections[profile] = _read_section(values[strategy], profile)
                values = {key: value for key, value in values.items() if key not in E2E_STRATEGIES}
            sections[section] = _read_section(values, section)
        return sections
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


def runner_environment(task: str, config_path: Path | None, env: Mapping[str, str],
                       overrides: Mapping[str, str], *, strategy: str | None = None) -> dict[str, str]:
    path = find_config(config_path, env)
    sections = _load_config(path) if path is not None else {}
    settings = {**sections.get("common", {}), **sections.get(task, {})}
    if task == "e2e":
        selected = strategy or env.get("E2E_STRATEGY", settings.get("E2E_STRATEGY", "free")) or "free"
        if selected not in E2E_STRATEGIES:
            raise ValueError("E2E_STRATEGY must be free or irac")
        settings.update(sections.get(f"e2e.{selected}", {}))
        overrides = {**overrides, "E2E_STRATEGY": selected}
    return {**settings, **env, **overrides}
