"""Run case agents in worker processes with one corpus service per run."""

from __future__ import annotations

import asyncio
import multiprocessing
import shlex
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from importlib.util import find_spec

from shared.evaluation.api import RequestFailure, redact
from shared.evaluation.storage import canonical_hash

from .chat import ChatClient, TokenCountError, tokenizer_url
from .context_management import CONTEXT_PROTOCOL, input_capacity
from .manager import CorpusManager

_worker_database = None
_worker_client = None
_worker_task = None
_worker_options = None
PREFLIGHT_QUERY = "Bộ luật Dân sự số 91/2015/QH13"


class RetrievalPreflightError(ValueError):
    """The configured embedding endpoint and corpus could not retrieve a document."""


def _open_corpus(manager, config, embedding, *, preflight, keys):
    try:
        database = manager.database(str(config.corpus_dir), embedding, config.search_threads)
        if preflight:
            hits = database.search(PREFLIGHT_QUERY, 1)
            if not hits:
                raise ValueError("FAISS returned no document")
            text = database.get(hits[0]["id"]).get("full_content")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Corpus document {hits[0]['id']} has no text")
        return database
    except Exception as exc:
        if not preflight:
            raise
        cause = f"{exc.kind} after {len(exc.calls)} API attempt(s)" if isinstance(exc, RequestFailure) else type(exc).__name__
        detail = redact(str(exc), keys)
        raise RetrievalPreflightError(
            f"Embedding/FAISS preflight failed at {config.embedding_url} ({cause}): {detail}"
        ) from exc


class RequestPacer:
    def __init__(self, context, requests_per_minute: int):
        self.interval = 60.0 / requests_per_minute
        self.next_start = context.Value("d", 0.0)

    def wait(self) -> None:
        with self.next_start.get_lock():
            delay = self.next_start.value - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.next_start.value = time.monotonic() + self.interval


async def preflight_tokenizer(config, generator, tools, timeout):
    if config.token_count_mode == "estimate":
        if generator.context_window is None:
            raise ValueError("Set GENERATOR_CONTEXT_WINDOW when using TOKEN_COUNT_MODE=estimate without model context metadata")
        return generator
    client = ChatClient(generator.base_url, generator.model, api_key=generator.api_key,
                        extra_body=generator.parameters, timeout=min(timeout, 5), max_retries=0,
                        token_count_url=config.token_count_url, token_count_key=config.token_count_key,
                        reasoning_field=config.reasoning_field)
    messages = [{"role": "user", "content": "Tokenizer preflight"}]
    try:
        _, maximum = await asyncio.to_thread(client.count_tokens, messages, tools=tools)
    except TokenCountError as exc:
        raise ValueError(f"{exc}. Expose vLLM /tokenize or set TOKEN_COUNT_URL to a compatible tokenizer.") from exc
    limits = [window for window in (generator.context_window, maximum) if window is not None]
    return replace(generator, context_window=min(limits, default=None))


def agent_identity(config, corpus, run, tools) -> dict:
    model = config.served_embedding_model(corpus.manifest["embedding_model"])
    if config.context_window is not None:
        budgets = {"GENERATOR_MAX_OUTPUT_TOKENS": run.generator.max_output_tokens,
                   "CHUNK_SCORE_MAX_TOKENS": config.chunk_score_max_tokens,
                   "COMPACTION_MAX_TOKENS": config.compaction_max_tokens}
        for name, value in budgets.items():
            if input_capacity(config.context_window, value) < 512:
                raise ValueError(f"{name}={value} leaves less than 512 prompt tokens after the context margin "
                                 f"(GENERATOR_CONTEXT_WINDOW={config.context_window})")
    return {
        "corpus": {"snapshot_sha256": canonical_hash(corpus.hashes), "file_sha256": corpus.hashes,
                   "version": corpus.manifest["version"], "embedding_model": corpus.manifest["embedding_model"]},
        "embedding": {"base_url": config.embedding_url, "model": model, "timeout_seconds": config.embedding_timeout},
        "tools_sha256": canonical_hash(tools),
        "agent_resources": {"workers": config.workers, "search_threads": config.search_threads,
                            "generator_concurrency": run.generator.concurrency, "batch_size": run.batch_size,
                            "max_steps": config.max_steps, "context_window": config.context_window,
                            "context_protocol": CONTEXT_PROTOCOL, "chunk_score_max_tokens": config.chunk_score_max_tokens,
                            "token_count_mode": config.token_count_mode,
                            "token_count_url": tokenizer_url(run.generator.base_url, config.token_count_url)
                            if config.token_count_mode == "tokenizer" else None,
                            "compaction_max_tokens": config.compaction_max_tokens,
                            "save_trajectories": config.save_trajectories,
                            "reasoning_field": config.reasoning_field, "save_reasoning_content": config.save_reasoning},
    }


def _init_worker(database, client_options, task, task_options) -> None:
    global _worker_database, _worker_client, _worker_task, _worker_options
    _worker_database = database
    clients = {stage: ChatClient(**options) for stage, options in client_options.items()}
    _worker_client = clients[None] if None in clients else clients
    _worker_task = task
    _worker_options = task_options


def run_worker(prompt: str, sample_id: str) -> dict:
    return _worker_task(prompt, _worker_database, _worker_client, sample_id=sample_id, **_worker_options)


def start_agent_workers(stack: ExitStack, config, run, embedding_model: str, skill: str,
                        worker_count: int, task, *, redaction_keys: tuple[str, ...] = (),
                        stage_endpoints=None, task_kwargs=None) -> ProcessPoolExecutor:
    if find_spec("faiss") is None:
        raise ValueError(f"FAISS is required for legal retrieval. Install it with "
                         f"{shlex.quote(sys.executable)} -m pip install 'faiss-cpu>=1.7.4,<2'")
    context = multiprocessing.get_context("spawn")
    manager = stack.enter_context(CorpusManager(ctx=context))
    embedding = {"base_url": config.embedding_url, "model": embedding_model, "api_key": config.embedding_key,
                 "timeout": config.embedding_timeout, "max_retries": run.api_max_retries, "backoff": run.retry_backoff}
    preflight = bool(stage_endpoints) and (task_kwargs or {}).get("ablation_context_mode") != "shared"
    database = _open_corpus(manager, config, embedding, preflight=preflight,
                            keys=(config.embedding_key, *redaction_keys))
    endpoints = stage_endpoints or {None: run.generator}
    client_options = {}
    for stage, endpoint in endpoints.items():
        pacer = RequestPacer(context, endpoint.requests_per_minute) if endpoint.requests_per_minute else None
        client_options[stage] = {
            "base_url": endpoint.base_url, "model": endpoint.model, "api_key": endpoint.api_key,
            "timeout": run.api_timeout, "max_tokens": endpoint.max_output_tokens, "extra_body": endpoint.parameters,
            "context_window": endpoint.context_window,
            "token_count_url": config.token_count_url,
            "token_count_key": config.token_count_key,
            "token_count_mode": config.token_count_mode,
            "wait_for_request": pacer.wait if pacer is not None else None,
            "request_slot": context.BoundedSemaphore(endpoint.concurrency) if stage is not None else None,
            "max_retries": run.api_max_retries, "backoff": run.retry_backoff, "reasoning_field": config.reasoning_field,
            "redaction_keys": (config.embedding_key, *redaction_keys),
        }
    task_options = {"skill": skill, "workspace_root": run.run_dir / "workspaces", "max_steps": config.max_steps,
                    "context_window": config.context_window, "save_reasoning": config.save_reasoning,
                    "score_max_tokens": config.chunk_score_max_tokens,
                    "compaction_max_tokens": config.compaction_max_tokens,
                    "trajectory_root": run.run_dir / "trajectories" if config.save_trajectories else None,
                    "verbosity": config.verbosity, **(task_kwargs or {})}
    return stack.enter_context(ProcessPoolExecutor(
        max_workers=worker_count, mp_context=context, initializer=_init_worker,
        initargs=(database, client_options, task, task_options),
    ))
