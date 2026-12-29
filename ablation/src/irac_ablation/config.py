from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from shared.evaluation.config import (
    DEFAULT_AGENT_BATCH_SIZE, DEFAULT_AGENT_CONCURRENCY, Endpoint, JudgeRunConfig, flag, integer, run_identifier,
    seconds, task_paths,
)

STAGES = ("I", "R", "A", "C")


@dataclass(frozen=True, kw_only=True)
class AblationConfig(JudgeRunConfig):
    stages: dict[str, Endpoint]
    workers: int
    stage_json_retries: int


def _stage_endpoint(env, stage: str) -> Endpoint:
    for setting in ("BASE_URL", "MODEL"):
        if not env.get(f"{stage}_{setting}", "").strip():
            raise ValueError(f"Set {stage}_{setting} for the {stage} endpoint")
    settings = {
        "GENERATOR_MAX_OUTPUT_TOKENS": env.get("GENERATOR_MAX_OUTPUT_TOKENS", "16384"),
        "GENERATOR_CONCURRENCY": env.get("GENERATOR_CONCURRENCY", str(DEFAULT_AGENT_CONCURRENCY)),
        "GENERATOR_CONTEXT_WINDOW": env.get("GENERATOR_CONTEXT_WINDOW") or env.get("CONTEXT_WINDOW") or "auto",
    }
    for key in ("GENERATOR_EXTRA_BODY", "GENERATOR_THINKING_MODE", "GENERATOR_REASONING_EFFORT"):
        if key in env:
            settings[key] = env[key]
    prefix = f"{stage}_"
    for key, value in env.items():
        if key.startswith(prefix):
            settings[f"GENERATOR_{key.removeprefix(prefix)}"] = value
    try:
        return Endpoint.from_env(settings, "GENERATOR", "e2e")
    except ValueError as exc:
        raise ValueError(str(exc).replace("GENERATOR_", prefix)) from None


def load_config(env=None) -> AblationConfig:
    env = os.environ if env is None else env
    benchmark, project, _, output = task_paths(env, "ablation", "e2e_latest.jsonl")
    input_path = Path(env.get("INPUT_JSONL") or benchmark / "e2e/input/e2e_latest.jsonl").resolve()
    mode = env.get("MODE", "full")
    if mode == "rejudge":
        mode = "judge-only"
    if mode not in {"full", "generate-only", "judge-only", "validate-only"}:
        raise ValueError("MODE must be full, generate-only, judge-only or validate-only")
    source = env.get("GENERATION_JSONL") if mode == "judge-only" else None
    if mode == "judge-only" and not source:
        raise ValueError("MODE=judge-only requires GENERATION_JSONL")
    resume = flag(env, "RESUME")
    stages = {stage: _stage_endpoint(env, stage) for stage in STAGES} if mode in {"full", "generate-only"} else {}
    limit = env.get("LIMIT", "all").strip().lower()
    generator_concurrency = integer(env, "GENERATOR_CONCURRENCY", DEFAULT_AGENT_CONCURRENCY)
    return AblationConfig(
        task="ablation", benchmark_root=benchmark, project_root=project, input_path=input_path, output_dir=output,
        generation_path=Path(source).resolve() if source else None, run_id=run_identifier(env, resume),
        mode=mode, resume=resume, limit=None if limit in {"", "all", "none"} else integer(env, "LIMIT", 1),
        expected_count=integer(env, "EXPECTED_COUNT", 1) if env.get("EXPECTED_COUNT") else None,
        batch_size=integer(env, "BATCH_SIZE", DEFAULT_AGENT_BATCH_SIZE),
        generator=stages.get("C"),
        judge=Endpoint.from_env(env, "JUDGE", "e2e") if mode in {"full", "judge-only"} else None,
        api_timeout=seconds(env, "API_TIMEOUT_SECONDS", 600),
        api_max_retries=integer(env, "API_MAX_RETRIES", 3, minimum=0),
        judge_json_retries=integer(env, "JUDGE_JSON_RETRIES", 5, minimum=0),
        retry_backoff=seconds(env, "RETRY_BACKOFF_SECONDS", 2, zero_allowed=True),
        stages=stages, workers=min(integer(env, "WORKERS", DEFAULT_AGENT_CONCURRENCY), generator_concurrency),
        stage_json_retries=integer(env, "STAGE_JSON_RETRIES", 2, minimum=0),
    )
