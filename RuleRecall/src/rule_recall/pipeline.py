from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from tqdm import tqdm

import shared.legal_harness

from shared.evaluation.context import log_contexts, resolve_contexts
from shared.evaluation.storage import (
    append_jsonl, atomic_json, atomic_jsonl, canonical_hash, file_hash, implementation_hash, now, prepare_run,
    read_object, recover_jsonl, run_lock, sha256,
)
from shared.evaluation.workflow import bounded_map, run_log
from shared.legal_harness.chat import TOOLS
from shared.legal_harness.corpus import CorpusSnapshot
from shared.legal_harness.session import CONTEXT_COUNTERS
from shared.legal_harness.workers import agent_identity, preflight_tokenizer, run_worker, start_agent_workers

from .agent import run_task, system_prompt
from .config import TASK_NAME, RecallConfig
from .data import Sample, read_dataset, read_records, record_id
from .results import EVALUATION_METRIC, aggregate, update_result_scores

RESULTS = "rule_recall_results.jsonl"
_TECHNICAL_STATUSES = {
    "llm_error", "context_overflow", "context_error", "auxiliary_error", "token_count_error",
    "runtime_error", "error", "no_finish_reason",
}


def _technical_failure(result: dict) -> bool:
    return result.get("failure_type") == "technical" or result["status"] in _TECHNICAL_STATUSES


def _read_saved_results(path: Path) -> tuple[dict[str, dict], str]:
    records, digest = read_records(path)
    results = {}
    for line, row in records:
        try:
            identifier = record_id(row)
            if identifier in results:
                raise ValueError(f"duplicate ID {identifier!r}")
            if not isinstance(row.get("status"), str) or not row["status"].strip():
                raise ValueError("status must be nonempty text")
            metrics = row.get("metrics")
            if not isinstance(metrics, dict) or any(
                type(metrics[key]) is not int or metrics[key] < 0
                for key in ("tool_calls", "work_calls", "retrieval_calls", *CONTEXT_COUNTERS) if key in metrics
            ):
                raise ValueError("metrics must be an object with valid tool counts")
            if not {"submitted_rule_ids", "expected_answer"} <= row.keys():
                raise ValueError("results require submitted_rule_ids and expected_answer")
            for key in ("conversation", "trace", "trajectory", "result_sha256", "run_fingerprint"):
                row.pop(key, None)
            results[identifier] = update_result_scores({**row, "id": identifier})
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from None
    return results, digest


def _summary(config, results, categories, input_count, snapshot, status) -> dict:
    ordered = [results[name] for name in categories if name in results]
    aggregate_scores = aggregate(ordered)
    scored = aggregate_scores["scored_tasks"]
    failed = sum(_technical_failure(row) for row in ordered)
    needs_review = len(ordered) - scored
    selected = len(categories)
    complete = bool(selected) and scored == selected and not failed
    if status == "finished":
        status = ("completed_with_technical_failures" if failed else "completed_with_needs_review"
                  if needs_review else "completed")

    names_by_category = defaultdict(list)
    for name, category in categories.items():
        names_by_category[category].append(name)
    by_category = {}
    for category, names in names_by_category.items():
        scores = aggregate(results[name] for name in names if name in results)
        by_category[category] = {**scores, "selected_count": len(names), "rule_recall_score": scores.get("macro_f1")}

    summary = {
        **aggregate_scores, "run_id": config.run_id, "task": TASK_NAME, "mode": config.mode, "status": status,
        "run_fingerprint": snapshot["run_fingerprint"], "updated_at": now(),
        "evaluation_metric": EVALUATION_METRIC, "input_count": input_count, "selected_count": selected,
        "scored_count": scored, "failed_count": failed, "needs_review_count": needs_review,
        "score_denominator": scored, "score_coverage": scored / selected if selected else 0.0,
        "score_complete": complete, "score_partial": 0 < scored and not complete,
        "rule_recall_score": aggregate_scores.get("macro_f1"), "by_category": by_category,
        "harness": {key: sum(row["metrics"].get(key, 0) for row in ordered) for key in CONTEXT_COUNTERS},
    }
    atomic_json(config.run_dir / "summary.json", summary)
    return summary


def _restore_results(config, snapshot, categories, logger) -> dict[str, dict]:
    path = config.run_dir / RESULTS
    snapshot_path = config.run_dir / "config.json"
    if not config.resume:
        atomic_jsonl(path, [])
        atomic_json(snapshot_path, snapshot)
        return {}

    previous = read_object(snapshot_path.read_bytes(), str(snapshot_path))
    if (previous.get("run_fingerprint") != snapshot["run_fingerprint"]
            or previous.get("identity") != snapshot["identity"]):
        raise ValueError("Resume identity differs from the saved Rule Recall run. Use a new RUN_ID.")
    results = {}
    for row in recover_jsonl(path, logger):
        identifier = row.get("id")
        if (not isinstance(identifier, str) or identifier not in categories or identifier in results
                or row.get("run_fingerprint") != snapshot["run_fingerprint"]
                or row.get("result_sha256") != canonical_hash({k: v for k, v in row.items() if k != "result_sha256"})):
            raise ValueError(f"Invalid Rule Recall checkpoint for {identifier!r}")
        results[identifier] = row
    return results


def _save_result(config, results, row, fingerprint) -> None:
    identifier = row["id"]
    row["run_fingerprint"] = fingerprint
    row["result_sha256"] = canonical_hash(row)
    path = config.run_dir / RESULTS
    if identifier in results:
        atomic_jsonl(path, (row if key == identifier else earlier for key, earlier in results.items()))
    else:
        append_jsonl(path, row)
    results[identifier] = row


def _save_attempt(config, sample: Sample, attempt: dict, results, fingerprint) -> None:
    conversation = attempt.pop("conversation")
    trace = Path("conversations") / f"{Path(attempt['workspace']).name}.json"
    atomic_json(config.run_dir / trace, {**sample.identity, **conversation, **attempt})
    row = {**sample.identity, **attempt, "expected_answer": sample.expected_answer, "conversation": trace.as_posix()}
    _save_result(config, results, update_result_scores(row), fingerprint)


async def _execute(config, samples, results, agent, skill, fingerprint, summarize, logger) -> None:
    pending = [sample for name, sample in samples.items() if name not in results or _technical_failure(results[name])]
    if not pending:
        return
    worker_count = min(config.workers, config.generator.concurrency, len(pending))
    folders = ("workspaces", "conversations", "trajectories") if config.save_trajectories else ("workspaces", "conversations")
    for name in folders:
        folder = config.run_dir / name
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"Invalid Rule Recall output directory: {folder}")
        folder.mkdir(mode=0o700, exist_ok=True)

    with ExitStack() as stack:
        pool = start_agent_workers(stack, config, config, agent["embedding"]["model"], skill, worker_count, run_task)
        bar = stack.enter_context(tqdm(total=len(samples), initial=len(samples) - len(pending),
                                       desc="Rule Recall", unit="case", dynamic_ncols=True, disable=None))
        completed = 0

        async def evaluate(sample):
            nonlocal completed
            attempt = await asyncio.wrap_future(pool.submit(run_worker, sample.prompt, sample.id))
            _save_attempt(config, sample, attempt, results, fingerprint)
            result = results[sample.id]
            logger.info("Case id=%r status=%s f1=%s tools=%d", sample.id, result["status"],
                        result["metrics"].get("f1"), result["metrics"]["tool_calls"])
            bar.update()
            completed += 1
            if completed % config.batch_size == 0:
                summarize("running")

        await bounded_map(pending, worker_count, evaluate)


async def run(config: RecallConfig) -> dict:
    corpus, agent, saved, samples = None, {}, {}, {}
    input_path = config.source_path if config.mode == "score-only" else config.input_path
    if config.mode == "score-only":
        saved, digest = _read_saved_results(input_path)
        categories = {name: row["category"] if isinstance(row.get("category"), str) and row["category"].strip()
                      else "uncategorized" for name, row in saved.items()}
    else:
        samples, digest = read_dataset(input_path)
        categories = {name: sample.identity.get("category") or "uncategorized" for name, sample in samples.items()}
    count = len(categories)
    if config.expected_count is not None and count != config.expected_count:
        raise ValueError(f"EXPECTED_COUNT={config.expected_count}, found {count} rows")
    categories = {name: categories[name] for name in list(categories)[:config.limit]}
    skill = system_prompt()
    if config.mode == "full":
        corpus = CorpusSnapshot.inspect(config.corpus_dir)
        config = await resolve_contexts(config)
        generator = await preflight_tokenizer(config, config.generator, TOOLS, config.api_timeout)
        config = replace(config, generator=generator)
        agent = agent_identity(config, corpus, config, TOOLS)
    identity = {
        "task": TASK_NAME, "run_id": config.run_id, "mode": config.mode, "input_sha256": digest,
        "selected_ids": list(categories), "generator": config.generator.request_settings() if config.generator else None,
        "prompt_sha256": sha256(skill.encode("utf-8")), "evaluation_metric": EVALUATION_METRIC,
        "implementation_sha256": implementation_hash(Path(__file__).parent, Path(shared.legal_harness.__file__).parent),
        "retry_policy": {"api_timeout_seconds": config.api_timeout, "api_max_retries": config.api_max_retries,
                         "retry_backoff_seconds": config.retry_backoff},
        **agent,
    }
    fingerprint = canonical_hash(identity)
    snapshot = {"identity": identity, "run_fingerprint": fingerprint, "created_at": now(),
                "runtime": {"input_file": str(input_path), "output_dir": str(config.output_dir), "input_count": count,
                            "generator_requests_per_minute": config.generator.requests_per_minute if config.generator else None}}
    source_files = (config.source_path,) if config.source_path is not None else ()
    prepare_run(config, protected=(config.corpus_dir,), extra_files=(RESULTS,), source_files=source_files)
    with run_lock(config.run_dir / ".run.lock"), run_log(config.run_dir / "run.log", TASK_NAME) as logger:
        results = _restore_results(config, snapshot, categories, logger)

        def summarize(status):
            return _summary(config, results, categories, count, snapshot, status)

        try:
            logger.info("Run id=%s mode=%s selected=%d fingerprint=%s", config.run_id, config.mode, len(categories), fingerprint)
            log_contexts(config, logger)
            if file_hash(input_path) != digest:
                raise ValueError("Rule Recall input changed during validation")
            if config.mode == "validate-only":
                return summarize("input_validated")
            summarize("running")
            if config.mode == "score-only":
                for name in tqdm(categories, desc="Rule Recall scoring", unit="case", disable=None):
                    if name not in results:
                        _save_result(config, results, saved[name], fingerprint)
            else:
                await _execute(config, {name: samples[name] for name in categories}, results, agent, skill,
                               fingerprint, summarize, logger)
                corpus.verify_unchanged()
            if file_hash(input_path) != digest:
                raise ValueError("Rule Recall input changed during evaluation")
            summary = summarize("finished")
            logger.info("Run ended status=%s scored=%d failed=%d", summary["status"], summary["scored_count"],
                        summary["failed_count"])
            return summary
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
            summarize(status)
            logger.error("Run ended status=%s error=%s", status, type(exc).__name__)
            raise
