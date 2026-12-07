from __future__ import annotations

import asyncio
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from tqdm import tqdm

import legal_conclusion_evaluation
import shared.legal_harness
from legal_conclusion_evaluation.data import read_dataset
from legal_conclusion_evaluation.prompts import judge_protocol, judge_system
from legal_conclusion_evaluation.scoring import CMDRS_METRIC
from shared.evaluation.api import EvaluationClient, RequestFailure, TOKEN_FIELDS
from shared.evaluation.journal import JudgeJournal, check_expected_count, make_snapshot, read_source
from shared.evaluation.judging import evaluate_sample
from shared.evaluation.storage import (
    atomic_json, canonical_hash, file_hash, implementation_hash, prepare_run, read_object, run_lock, sha256,
)
from shared.evaluation.workflow import bounded_map, run_log
from shared.legal_harness.chat import CONCLUSION_TOOLS, ChatClient
from shared.legal_harness.corpus import CorpusSnapshot

from .agent import run_task
from .config import E2EConfig

_WORKER_DATABASE = None
_WORKER_CLIENT = None
_WORKER_OPTIONS = None


@lru_cache
def strategy_prompt(strategy: str) -> str:
    if strategy not in {"free", "irac"}:
        raise ValueError("E2E_STRATEGY must be free or irac")
    content = files(__package__).joinpath("prompts", f"skill_judicial_conclusion_{strategy}.md").read_text("utf-8").strip()
    if not content:
        raise ValueError("E2E system prompt must not be empty")
    return content


def _init_worker(database, client_options, task_options) -> None:
    global _WORKER_DATABASE, _WORKER_CLIENT, _WORKER_OPTIONS
    _WORKER_DATABASE = database
    _WORKER_CLIENT = ChatClient(**client_options)
    _WORKER_OPTIONS = task_options


def _run_worker(facts: str) -> dict:
    return run_task(facts, _WORKER_DATABASE, _WORKER_CLIENT, **_WORKER_OPTIONS)


def _e2e_identity(config: E2EConfig, corpus: CorpusSnapshot) -> dict:
    model = config.served_embedding_model(corpus.manifest["embedding_model"])
    return {
        "e2e_strategy": config.strategy,
        "corpus": {"snapshot_sha256": canonical_hash(corpus.hashes), "file_sha256": corpus.hashes,
                   "version": corpus.manifest["version"], "embedding_model": corpus.manifest["embedding_model"]},
        "embedding": {"base_url": config.embedding_url, "model": model, "timeout_seconds": config.embedding_timeout},
        "tools_sha256": canonical_hash(CONCLUSION_TOOLS),
        "agent_resources": {"workers": config.workers, "search_threads": config.search_threads,
                            "generator_concurrency": config.run.generator.concurrency,
                            "batch_size": config.run.batch_size, "max_steps": config.max_steps,
                            "context_window": config.context_window, "reasoning_field": config.reasoning_field,
                            "save_reasoning_content": config.save_reasoning},
    }


def _start_workers(stack: ExitStack, config: E2EConfig, identity: dict, skill: str,
                   worker_count: int) -> ProcessPoolExecutor:
    from shared.legal_harness.manager import CorpusManager

    endpoint = config.run.generator
    context = multiprocessing.get_context("spawn")
    manager = stack.enter_context(CorpusManager(ctx=context))
    embedding = {"base_url": config.embedding_url, "model": identity["embedding"]["model"],
                 "api_key": config.embedding_key, "timeout": config.embedding_timeout,
                 "max_retries": config.run.api_max_retries, "backoff": config.run.retry_backoff}
    database = manager.database(str(config.corpus_dir), embedding, config.search_threads)
    agent_options = {
        "base_url": endpoint.base_url, "model": endpoint.model, "api_key": endpoint.api_key,
        "timeout": config.run.api_timeout, "max_tokens": endpoint.max_output_tokens,
        "extra_body": endpoint.parameters, "max_retries": config.run.api_max_retries, "backoff": config.run.retry_backoff,
        "reasoning_field": config.reasoning_field, "redaction_keys": (config.embedding_key, config.run.judge.api_key),
    }
    task_options = {"skill": skill, "workspace_root": config.run_dir / "workspaces", "max_steps": config.max_steps,
                    "context_window": config.context_window, "save_reasoning": config.save_reasoning,
                    "verbosity": config.verbosity}
    return stack.enter_context(ProcessPoolExecutor(
        max_workers=worker_count, mp_context=context, initializer=_init_worker,
        initargs=(database, agent_options, task_options),
    ))


def _check_output_dir(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"E2E output path must be a regular directory: {path}")
    path.mkdir(mode=0o700, exist_ok=True)


def _apply_attempt(journal: JudgeJournal, sample, result: dict, trace: Path) -> None:
    metadata = {"harness": result["metrics"], "workspace": result["workspace"],
                "conversation": trace.relative_to(journal.path).as_posix()}
    if result["status"] == "answered":
        journal.save_generation(sample, result["answer"], result["calls"], **metadata)
    else:
        failure = RequestFailure(result["status"], result["error"], result["calls"], failure_type=result["failure_type"])
        journal.save_failure(sample, "generation", failure, **metadata)


def _save_attempt(journal: JudgeJournal, sample, result: dict) -> None:
    folder = journal.path / "conversations" / sample.identity["sample_sha256"]
    _check_output_dir(folder)
    trace = folder / (Path(result["workspace"]).name + ".json")
    if trace.exists() or trace.is_symlink():
        raise ValueError(f"Existing E2E conversation checkpoint: {trace}")
    data = {**result, "sample": sample.identity, "run_fingerprint": journal.snapshot["run_fingerprint"]}
    data["trace_sha256"] = canonical_hash(data)
    atomic_json(trace, data)
    _apply_attempt(journal, sample, result, trace)


def _recover_attempts(journal: JudgeJournal) -> None:
    """Recover an agent turn committed just before its generation journal append."""
    recorded_failures = {row.get("metadata", {}).get("conversation") for row in journal.errors}
    for name, sample in journal.samples.items():
        if name in journal.generations:
            continue
        folder = journal.path / "conversations" / sample.identity["sample_sha256"]
        if folder.is_symlink():
            raise ValueError(f"Invalid E2E conversation directory: {folder}")
        for trace in sorted(folder.glob("*.json")):
            if trace.relative_to(journal.path).as_posix() in recorded_failures:
                continue
            if trace.is_symlink() or not trace.is_file() or trace.stat().st_nlink != 1:
                raise ValueError(f"Invalid E2E conversation file: {trace}")
            result = read_object(trace.read_bytes(), str(trace))
            if (result.pop("trace_sha256", None) != canonical_hash(result)
                    or result.get("sample") != sample.identity
                    or result.get("run_fingerprint") != journal.snapshot["run_fingerprint"]):
                raise ValueError(f"E2E conversation checkpoint identity mismatch for {name!r}")
            _apply_attempt(journal, sample, result, trace)
            if name in journal.generations:
                break


def _summary_telemetry(config: E2EConfig, journal: JudgeJournal, summary: dict) -> dict:
    # Generations imported for rejudging carry their original agent telemetry.
    harness_rows = [row["metadata"]["harness"] for row in journal.generations.values()]
    harness_rows.extend(row["metadata"]["harness"] for row in journal.errors
                        if row["stage"] == "generation" and row["status"] == "failed")
    counts = Counter({spec["function"]["name"]: 0 for spec in CONCLUSION_TOOLS})
    for metrics in harness_rows:
        counts.update(metrics["tool_counts"])
    failures = summary["failures"]
    budget_failures = Counter(row["error_type"] for row in journal.errors if row["status"] == "failed")
    breakdown = {
        category: {**metrics, "e2e_score": metrics["conclusion_score"], "e2e_score_10": metrics["conclusion_score_10"]}
        for category, metrics in summary["by_category"].items()
    }
    return {
        "e2e_strategy": config.strategy,
        "e2e_score": summary["conclusion_score"], "e2e_score_10": summary["conclusion_score_10"],
        "by_category": breakdown,
        "evaluation_configuration": {
            **summary["evaluation_configuration"],
            "agent_resources": journal.identity.get("agent_resources"),
            "embedding": journal.identity.get("embedding"),
            "corpus_sha256": (journal.identity.get("corpus") or {}).get("snapshot_sha256"),
            "tools_sha256": journal.identity["tools_sha256"],
        },
        "harness": {
            "tool_counts": dict(counts), "tool_calls": sum(counts.values()),
            "llm_steps": sum(row["llm_steps"] for row in harness_rows),
            "retrieval_errors": sum(row["retrieval_errors"] for row in harness_rows),
            "failed_tool_calls": sum(row["failed_tool_calls"] for row in harness_rows),
            "agent_errors": sum(row["stage"] == "generation" for row in failures),
            "judge_errors": sum(row["stage"] == "evaluation" for row in failures),
            "agent_token_usage": {key: sum(row["token_usage"][key] for row in harness_rows) for key in TOKEN_FIELDS},
            "agent_latency_seconds": sum(row["latency_seconds"] for row in harness_rows),
            "output_budget_failures": budget_failures["output_budget_failure"],
            "max_step_failures": budget_failures["max_steps"], "context_overflow_failures": budget_failures["context_overflow"],
        },
    }


async def run(config: E2EConfig, *, judge_transport=None) -> dict:
    run_config = config.run
    samples, digest = read_dataset(run_config.input_path, facts_only=True)
    check_expected_count(run_config, len(samples))
    source = read_source(run_config, samples, digest, strategy=config.strategy)
    selected_ids = source.identity["selected_ids"] if source is not None else list(samples)
    selected = {name: samples[name] for name in selected_ids[:run_config.limit]}
    skill = strategy_prompt(config.strategy)
    corpus = None
    if run_config.mode == "full":
        corpus = CorpusSnapshot.inspect(config.corpus_dir)
        extra_identity = _e2e_identity(config, corpus)
    elif source is not None:
        extra_identity = {name: source.identity[name]
                          for name in ("e2e_strategy", "corpus", "embedding", "tools_sha256", "agent_resources")}
    else:
        extra_identity = {"e2e_strategy": config.strategy, "tools_sha256": canonical_hash(CONCLUSION_TOOLS)}
    protocol = judge_protocol(e2e=True)
    snapshot = make_snapshot(
        run_config, digest, len(samples), selected, source, metric=CMDRS_METRIC,
        implementation=implementation_hash(Path(__file__).parent, Path(legal_conclusion_evaluation.__file__).parent,
                                           Path(shared.legal_harness.__file__).parent),
        prompts={"generator": sha256(skill.encode("utf-8")), "judge": sha256(judge_system(True).encode("utf-8"))},
        schema=protocol.schema, additional_identity=extra_identity,
    )
    prepare_run(run_config, protected=(config.corpus_dir,))
    with run_lock(config.run_dir / ".run.lock"), run_log(config.run_dir / "run.log", "e2e") as logger:
        journal = JudgeJournal(run_config, selected, snapshot, source, logger, parse_evaluation=protocol.parse,
                               score_field="sample_score", main_score="conclusion_score")

        def summarize(status, **kwargs):
            return journal.summarize(status, telemetry=lambda value: _summary_telemetry(config, journal, value), **kwargs)

        logger.info("Run start id=%s strategy=%s mode=%s input=%d selected=%d fingerprint=%s",
                    config.run_id, config.strategy, run_config.mode, len(samples), len(selected), snapshot["run_fingerprint"])
        try:
            if file_hash(run_config.input_path) != digest:
                raise ValueError("Input dataset changed during validation")
            if run_config.mode == "validate-only":
                return summarize("input_validated")
            if corpus is not None:
                corpus.verify_unchanged()
                for folder in ("conversations", "workspaces"):
                    _check_output_dir(config.run_dir / folder)
                if run_config.resume:
                    _recover_attempts(journal)
            journal.import_generations()
            summarize("running")
            await _execute(config, journal, extra_identity, skill, protocol, summarize, judge_transport)
            if file_hash(run_config.input_path) != digest:
                raise ValueError("Input dataset changed during evaluation")
            if corpus is not None:
                corpus.verify_unchanged()
            if source is not None:
                source.verify_unchanged()
            result = summarize("finished")
            logger.info("Run end status=%s counts=%s harness=%s", result["status"], result["counts"], result["harness"])
            return result
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
            summarize(status, fatal_error=None if status == "interrupted" else type(exc).__name__)
            logger.error("Run ended status=%s event=%s", status, type(exc).__name__)
            raise


async def _execute(config, journal, identity, skill, protocol, summarize, judge_transport):
    run_config = config.run
    targets = list(journal.samples.values())
    needs_agent = run_config.mode == "full" and len(journal.generations) < len(targets)
    worker_count = (
        min(config.workers, run_config.generator.concurrency, run_config.batch_size) if needs_agent else 0
    )
    with ExitStack() as stack:
        pool = _start_workers(stack, config, identity, skill, worker_count) if worker_count else None
        gen_bar = stack.enter_context(tqdm(total=len(targets), initial=len(journal.generations), desc="E2E agent",
                                          position=0, unit="case", dynamic_ncols=True, disable=None)) if pool else None
        judge_bar = stack.enter_context(tqdm(total=len(targets), initial=len(journal.evaluations), desc="CMDRS Judge",
                                            position=int(pool is not None), unit="case", dynamic_ncols=True, disable=None))
        async with EvaluationClient(run_config, run_config.judge, "evaluation", journal.logger, judge_transport,
                                    extra_redaction_keys=(config.embedding_key,)) as judge:
            async def generate(sample):
                # The worker receives only the visible facts, never a dataset row.
                result = await asyncio.wrap_future(pool.submit(_run_worker, sample.model_input["facts_clean"]))
                _save_attempt(journal, sample, result)
                gen_bar.set_postfix(saved=len(journal.generations), refresh=False)
                gen_bar.update()

            async def evaluate(sample):
                await evaluate_sample(sample, journal, judge, protocol)
                judge_bar.set_postfix(saved=len(journal.evaluations), refresh=False)
                judge_bar.update()

            for start in range(0, len(targets), run_config.batch_size):
                batch = targets[start:start + run_config.batch_size]
                if pool is not None:
                    await bounded_map([sample for sample in batch if sample.doc_name not in journal.generations],
                                      worker_count, generate)
                await bounded_map([sample for sample in batch if sample.doc_name in journal.generations
                                   and sample.doc_name not in journal.evaluations], run_config.judge.concurrency, evaluate)
                summarize("running")
