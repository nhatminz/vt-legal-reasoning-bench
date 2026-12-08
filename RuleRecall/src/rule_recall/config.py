from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from shared.evaluation.config import (
    DEFAULT_AGENT_BATCH_SIZE, Endpoint, flag, integer, run_identifier, seconds, task_paths,
)
from shared.legal_harness.config import AgentSettings

TASK_NAME = "RuleRecall"
DATASET_NAME = "rule_recall_latest.jsonl"


@dataclass(frozen=True)
class RecallConfig(AgentSettings):
    benchmark_root: Path
    project_root: Path
    input_path: Path
    output_dir: Path
    corpus_dir: Path
    source_path: Path | None
    run_id: str
    mode: str
    resume: bool
    limit: int | None
    expected_count: int | None
    batch_size: int
    generator: Endpoint | None
    api_timeout: float
    api_max_retries: int
    retry_backoff: float

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_id

    @property
    def context_window(self) -> int | None:
        return self.generator.context_window if self.generator else None

    @classmethod
    def from_env(cls, env=None) -> RecallConfig:
        env = os.environ if env is None else env
        benchmark, project, input_path, output_dir = task_paths(env, TASK_NAME, DATASET_NAME)
        corpus = Path(env.get("CORPUS_DIR") or project / "input/vietnamese-legal-corpus").resolve()
        mode = env.get("MODE", "full")
        if mode not in {"full", "validate-only", "score-only"}:
            raise ValueError("MODE must be full, validate-only or score-only")
        source = env.get("RESULTS_JSONL") if mode == "score-only" else None
        if mode == "score-only" and not source:
            raise ValueError("MODE=score-only requires RESULTS_JSONL")
        resume = flag(env, "RESUME")
        timeout = seconds(env, "API_TIMEOUT_SECONDS", 600)
        generator = Endpoint.from_env(env, "GENERATOR", TASK_NAME) if mode == "full" else None
        settings = cls.settings_from_env(env, api_timeout=timeout) if generator is not None else {}
        return cls(
            benchmark_root=benchmark, project_root=project, input_path=input_path, output_dir=output_dir,
            corpus_dir=corpus, source_path=Path(source).resolve() if source else None, mode=mode, resume=resume,
            run_id=run_identifier(env, resume),
            limit=None if env.get("LIMIT", "all") in {"", "all"} else integer(env, "LIMIT", 1),
            expected_count=integer(env, "EXPECTED_COUNT", 1) if env.get("EXPECTED_COUNT") else None,
            batch_size=integer(env, "BATCH_SIZE", DEFAULT_AGENT_BATCH_SIZE), generator=generator, api_timeout=timeout,
            api_max_retries=integer(env, "API_MAX_RETRIES", 3, minimum=0),
            retry_backoff=seconds(env, "RETRY_BACKOFF_SECONDS", 2, zero_allowed=True),
            **settings,
        )
