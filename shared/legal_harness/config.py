"""Shared settings for an agent using the Lebench corpus."""

from __future__ import annotations

from dataclasses import dataclass, field

from shared.evaluation.config import api_base_url, api_key, flag, integer, seconds

from .context_management import DEFAULT_AUXILIARY_TOKENS

DEFAULT_WORKERS = 100
DEFAULT_MAX_STEPS = 64
DEFAULT_EMBEDDING_URL = "http://172.29.131.136:8000/v1"
DEFAULT_EMBEDDING_MODEL = "Nemotron-3-Embed-8B-BF16"
DEFAULT_EMBEDDING_INDEX_MODEL = "nvidia/Nemotron-3-Embed-8B-BF16"


@dataclass(frozen=True, kw_only=True)
class AgentSettings:
    embedding_url: str = ""
    embedding_model: str = ""
    embedding_index_model: str = ""
    embedding_key: str = field(default="", repr=False)
    embedding_timeout: float = 600
    workers: int = DEFAULT_WORKERS
    search_threads: int = 1
    max_steps: int = DEFAULT_MAX_STEPS
    chunk_score_max_tokens: int = DEFAULT_AUXILIARY_TOKENS
    compaction_max_tokens: int = DEFAULT_AUXILIARY_TOKENS
    save_trajectories: bool = True
    token_count_url: str = ""
    token_count_key: str | None = field(default=None, repr=False)
    token_count_mode: str = "tokenizer"
    reasoning_field: str = "omit"
    save_reasoning: bool = True
    verbosity: int = 0

    @staticmethod
    def settings_from_env(env, *, api_timeout: float) -> dict:
        replay_field = env.get("GENERATOR_REASONING_FIELD", "omit")
        if replay_field not in {"omit", "reasoning_content", "reasoning"}:
            raise ValueError("GENERATOR_REASONING_FIELD must be omit, reasoning_content or reasoning")
        count_url = env.get("TOKEN_COUNT_URL", "").strip()
        count_mode = env.get("TOKEN_COUNT_MODE", "tokenizer").strip()
        if count_mode not in {"tokenizer", "estimate"}:
            raise ValueError("TOKEN_COUNT_MODE must be tokenizer or estimate")
        return dict(
            embedding_url=api_base_url(env.get("EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_URL),
                                       "EMBEDDING_BASE_URL"),
            embedding_model=env.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip(),
            embedding_index_model=env.get("EMBEDDING_INDEX_MODEL", "").strip(),
            embedding_key=api_key(env, "EMBEDDING"),
            embedding_timeout=seconds(env, "EMBEDDING_TIMEOUT_SECONDS", api_timeout),
            workers=integer(env, "WORKERS", DEFAULT_WORKERS),
            search_threads=integer(env, "SEARCH_THREADS", 1, maximum=8),
            max_steps=integer(env, "MAX_STEPS", DEFAULT_MAX_STEPS),
            chunk_score_max_tokens=integer(env, "CHUNK_SCORE_MAX_TOKENS", DEFAULT_AUXILIARY_TOKENS),
            compaction_max_tokens=integer(env, "COMPACTION_MAX_TOKENS", DEFAULT_AUXILIARY_TOKENS),
            save_trajectories=flag(env, "SAVE_TRAJECTORIES", "1"),
            token_count_url=api_base_url(count_url, "TOKEN_COUNT_URL") if count_url else "",
            token_count_key=api_key(env, "TOKEN_COUNT") if "TOKEN_COUNT_API_KEY" in env else None,
            token_count_mode=count_mode,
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
