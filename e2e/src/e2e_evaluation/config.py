from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from shared.evaluation.config import JudgeRunConfig, api_base_url, api_key, flag, integer, seconds

DEFAULT_WORKERS = 30
DEFAULT_EMBEDDING_URL = "http://172.29.131.136:8001/v1"
DEFAULT_EMBEDDING_MODEL = "Nemotron-3-Embed-8B-BF16"
DEFAULT_EMBEDDING_INDEX_MODEL = "nvidia/Nemotron-3-Embed-8B-BF16"


@dataclass(frozen=True)
class E2EConfig:
    run: JudgeRunConfig
    strategy: str
    corpus_dir: Path
    embedding_url: str = ""
    embedding_model: str = ""
    embedding_index_model: str = ""
    embedding_key: str = field(default="", repr=False)
    embedding_timeout: float = 600
    workers: int = DEFAULT_WORKERS
    search_threads: int = 1
    max_steps: int = 24
    context_window: int = 131072
    reasoning_field: str = "omit"
    save_reasoning: bool = True
    verbosity: int = 0

    @property
    def run_id(self) -> str:
        return self.run.run_id

    @property
    def run_dir(self) -> Path:
        return self.run.run_dir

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
        context_window = integer(env, "CONTEXT_WINDOW", 131072, minimum=4096)
        if config.generator.max_output_tokens >= context_window:
            raise ValueError("GENERATOR_MAX_OUTPUT_TOKENS must be smaller than CONTEXT_WINDOW")
        replay_field = env.get("GENERATOR_REASONING_FIELD", "omit")
        if replay_field not in {"omit", "reasoning_content", "reasoning"}:
            raise ValueError("GENERATOR_REASONING_FIELD must be omit, reasoning_content or reasoning")
        return cls(
            config, strategy, corpus,
            embedding_url=api_base_url(env.get("EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_URL),
                                       "EMBEDDING_BASE_URL"),
            embedding_model=env.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip(),
            embedding_index_model=env.get("EMBEDDING_INDEX_MODEL", "").strip(),
            embedding_key=api_key(env, "EMBEDDING"),
            embedding_timeout=seconds(env, "EMBEDDING_TIMEOUT_SECONDS", config.api_timeout),
            workers=integer(env, "WORKERS", DEFAULT_WORKERS, maximum=64),
            search_threads=integer(env, "SEARCH_THREADS", 1, maximum=8),
            max_steps=integer(env, "MAX_STEPS", 24), context_window=context_window,
            reasoning_field=replay_field, save_reasoning=flag(env, "SAVE_REASONING_CONTENT", "1"),
            verbosity=integer(env, "VERBOSITY", 0, minimum=0, maximum=1),
        )

    def served_embedding_model(self, manifest_model: str) -> str:
        index_model = self.embedding_index_model
        if not index_model and self.embedding_model == DEFAULT_EMBEDDING_MODEL and self.embedding_model != manifest_model:
            index_model = DEFAULT_EMBEDDING_INDEX_MODEL
        if index_model and index_model != manifest_model:
            raise ValueError("EMBEDDING_INDEX_MODEL does not match the corpus manifest")
        if self.embedding_model and self.embedding_model != manifest_model and not index_model:
            raise ValueError("EMBEDDING_MODEL differs from the corpus manifest. For a served alias, set "
                             "EMBEDDING_INDEX_MODEL to the manifest model and serve those same model weights.")
        return self.embedding_model or manifest_model
