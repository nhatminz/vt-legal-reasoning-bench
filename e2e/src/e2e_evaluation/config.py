from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from shared.evaluation.config import Endpoint, JudgeRunConfig
from shared.legal_harness.config import AgentSettings


@dataclass(frozen=True)
class E2EConfig(AgentSettings):
    run: JudgeRunConfig
    strategy: str
    corpus_dir: Path
    stage_endpoints: dict[str, Endpoint] = field(default_factory=dict)
    ablation_context_mode: str | None = None

    @property
    def mode(self) -> str:
        return self.run.mode

    @property
    def run_id(self) -> str:
        return self.run.run_id

    @property
    def run_dir(self) -> Path:
        return self.run.run_dir

    @property
    def context_window(self) -> int | None:
        return self.run.generator.context_window if self.run.generator else None

    @classmethod
    def from_env(cls, env=None) -> E2EConfig:
        env = os.environ if env is None else env
        strategy = env.get("E2E_STRATEGY", "free")
        if strategy not in {"free", "irac"}:
            raise ValueError("E2E_STRATEGY must be free or irac")
        config = JudgeRunConfig.from_env("e2e", "e2e_latest.jsonl", env, strategy=strategy)
        corpus = Path(env.get("CORPUS_DIR") or config.benchmark_root / "e2e/input/vietnamese-legal-corpus").resolve()
        if config.mode != "full":
            return cls(config, strategy, corpus)
        settings = cls.settings_from_env(env, api_timeout=config.api_timeout)
        return cls(config, strategy, corpus, **settings)
