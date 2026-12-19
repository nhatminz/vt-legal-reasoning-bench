from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from shared.evaluation.config import (
    DEFAULT_BATCH_SIZE, DEFAULT_CONCURRENCY, DEFAULT_MAX_OUTPUT_TOKENS,
    GENERATOR_MODEL, GENERATOR_URL, api_base_url, api_key, configured_context_window, flag,
    generator_parameters, integer, run_identifier, seconds, task_paths,
)


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    max_output_tokens: int
    parameters: dict
    context_window: int | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Endpoint:
        url = api_base_url(env.get("GENERATOR_BASE_URL", GENERATOR_URL), "GENERATOR_BASE_URL")
        model = env.get("GENERATOR_MODEL", GENERATOR_MODEL).strip()
        if not model:
            raise ValueError("GENERATOR_MODEL cannot be blank")
        return cls(url, model, api_key(env, "GENERATOR"),
                   integer(env, "GENERATOR_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS),
                   generator_parameters(env, model), configured_context_window(env, "GENERATOR"))

    def request_settings(self) -> dict:
        return {
            "base_url": self.base_url, "model": self.model, "stream": False,
            "max_tokens": self.max_output_tokens, "context_window": self.context_window, **self.parameters,
        }


@dataclass(frozen=True)
class Config:
    benchmark_root: Path
    project_root: Path
    input_path: Path
    output_dir: Path
    run_id: str
    mode: str
    resume: bool
    limit: int | None
    expected_count: int
    batch_size: int
    concurrency: int
    generation_path: Path | None
    generator: Endpoint | None
    save_reasoning: bool
    api_timeout: float
    api_max_retries: int
    retry_backoff: float
    requests_per_minute: int = 0

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_id

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        env = os.environ if env is None else env
        benchmark, project, input_path, output = task_paths(env, "MCQIssue", "mcq.jsonl")
        mode = env.get("MODE", "full")
        if mode not in {"full", "validate-only", "score-only"}:
            raise ValueError("MODE must be full, validate-only or score-only")
        resume = flag(env, "RESUME")
        run_id = run_identifier(env, resume)
        source = env.get("GENERATION_JSONL") if mode == "score-only" else None
        if mode == "score-only" and not source:
            raise ValueError("MODE=score-only requires GENERATION_JSONL")
        return cls(
            benchmark_root=benchmark, project_root=project, input_path=input_path, output_dir=output,
            run_id=run_id, mode=mode, resume=resume,
            limit=None if env.get("LIMIT", "all") == "all" else integer(env, "LIMIT", 1),
            expected_count=integer(env, "EXPECTED_COUNT", 524),
            batch_size=integer(env, "BATCH_SIZE", DEFAULT_BATCH_SIZE),
            concurrency=integer(env, "GENERATOR_CONCURRENCY", DEFAULT_CONCURRENCY),
            generation_path=Path(source).resolve() if source else None,
            generator=Endpoint.from_env(env) if mode == "full" else None,
            save_reasoning=flag(env, "SAVE_REASONING_CONTENT"),
            api_timeout=seconds(env, "API_TIMEOUT_SECONDS", 1800),
            api_max_retries=integer(env, "API_MAX_RETRIES", 3, minimum=0),
            retry_backoff=seconds(env, "RETRY_BACKOFF_SECONDS", 2, zero_allowed=True),
            requests_per_minute=integer(env, "GENERATOR_REQUESTS_PER_MINUTE", 0, minimum=0),
        )

    def runtime_settings(self) -> dict:
        return {
            "expected_count": self.expected_count, "batch_size": self.batch_size,
            "generator_concurrency": self.concurrency, "api_timeout_seconds": self.api_timeout,
            "generator_requests_per_minute": self.requests_per_minute,
            "api_max_retries": self.api_max_retries, "retry_backoff_seconds": self.retry_backoff,
        }
