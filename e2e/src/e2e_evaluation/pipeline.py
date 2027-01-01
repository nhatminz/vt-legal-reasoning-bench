from __future__ import annotations

import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from tqdm import tqdm

import legal_conclusion_evaluation
import shared.legal_harness
from legal_conclusion_evaluation.data import read_dataset
from legal_conclusion_evaluation.prompts import judge_protocol, judge_system
from legal_conclusion_evaluation.scoring import CMDRS_METRIC, JUDGE_VALIDATION_PROTOCOL
from shared.evaluation.api import EvaluationClient, RequestFailure, TOKEN_FIELDS
from shared.evaluation.context import log_contexts, resolve_contexts
from shared.evaluation.journal import JudgeJournal, check_expected_count, make_snapshot, read_source
from shared.evaluation.judging import evaluate_sample, stream_evaluation
from shared.evaluation.storage import (
    atomic_json, canonical_hash, file_hash, implementation_hash, prepare_run, read_object, run_lock, sha256,
)
from shared.evaluation.workflow import bounded_map, run_log
from shared.legal_harness.chat import CONCLUSION_TOOLS
from shared.legal_harness.corpus import CorpusSnapshot
from shared.legal_harness.context_management import irac_stage_prompt
from shared.legal_harness.session import CONTEXT_COUNTERS
from shared.legal_harness.workers import (
    RetrievalPreflightError, agent_identity, preflight_tokenizer, run_worker, start_agent_workers,
)

from .agent import run_task
from .config import E2EConfig
from .irac import RULE_HANDOFF_INSTRUCTION, stage_instruction, stage_tools

@lru_cache
def strategy_prompt(strategy: str) -> str:
    if strategy not in {"free", "irac"}:
        raise ValueError("E2E_STRATEGY must be free or irac")
    prompts = files(__package__).joinpath("prompts")
    base = prompts.joinpath("skill_judicial_conclusion_free.md").read_text("utf-8").strip()
    if not base:
        raise ValueError("E2E base system prompt must not be empty")
    if strategy == "free":
        return base
    irac = prompts.joinpath("skill_judicial_conclusion_irac.md").read_text("utf-8").strip()
    if not irac:
        raise ValueError("E2E IRAC instructions must not be empty")
    return f"{base}\n\n{irac}"


def _e2e_identity(config: E2EConfig, corpus: CorpusSnapshot) -> dict:
    identity = {"e2e_strategy": config.strategy, **agent_identity(config, corpus, config.run, CONCLUSION_TOOLS)}
    if config.stage_endpoints:
        mode = config.ablation_context_mode or "private"
        base = strategy_prompt(config.strategy)
        endpoints = {}
        for stage, endpoint in config.stage_endpoints.items():
            stage_run = replace(config.run, generator=endpoint)
            resources = agent_identity(replace(config, run=stage_run), corpus, stage_run, stage_tools(stage, mode))
            instruction = stage_instruction(stage, mode)
            if mode == "private" and stage == "R":
                instruction += f" {RULE_HANDOFF_INSTRUCTION}"
            prompt = irac_stage_prompt(base, stage, instruction) if mode == "shared" else (
                irac_stage_prompt(base, stage) + "\n" + instruction
            )
            endpoints[stage] = {**endpoint.request_settings(), "concurrency": endpoint.concurrency,
                                "prompt_sha256": sha256(prompt.encode("utf-8")),
                                "tools_sha256": resources["tools_sha256"],
                                "token_count_url": resources["agent_resources"]["token_count_url"]}
        identity["irac_endpoints"] = endpoints
    return identity


def _start_workers(stack: ExitStack, config: E2EConfig, identity: dict, skill: str,
                   worker_count: int) -> ProcessPoolExecutor:
    endpoints = [config.run.judge, *config.stage_endpoints.values()]
    return start_agent_workers(stack, config, config.run, identity["embedding"]["model"], skill, worker_count,
                               run_task, redaction_keys=tuple(endpoint.api_key for endpoint in endpoints if endpoint),
                               stage_endpoints=config.stage_endpoints,
                               task_kwargs={"ablation_context_mode": config.ablation_context_mode or "private"}
                               if config.stage_endpoints else None)


def _check_output_dir(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"E2E output path must be a regular directory: {path}")
    path.mkdir(mode=0o700, exist_ok=True)


def _apply_attempt(journal: JudgeJournal, sample, result: dict, trace: Path) -> None:
    metadata = {"harness": result["metrics"], "workspace": result["workspace"],
                "conversation": trace.relative_to(journal.path).as_posix()}
    if "trajectory" in result:
        metadata["trajectory"] = result["trajectory"]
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
    harness_rows = [row["metadata"]["harness"] for row in journal.generations.values()
                    if "harness" in row["metadata"]]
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
    endpoints = journal.identity.get("irac_endpoints", {})
    stage_metrics = {}
    for stage, endpoint in endpoints.items():
        rows = [row.get("irac_stages", {}).get(stage, {}) for row in harness_rows]
        fields = ("model_turns", "llm_requests", "tool_calls", "consultation_calls", "repair_calls", "compaction_calls")
        stage_metrics[stage] = {
            "model": endpoint["model"],
            **{key: sum(row.get(key, 0) for row in rows) for key in fields},
            "token_usage": {key: sum(row.get("token_usage", {}).get(key, 0) for row in rows) for key in TOKEN_FIELDS},
        }
    return {
        "e2e_strategy": config.strategy,
        **({"ablation_context_mode": journal.identity["ablation_context_mode"]}
           if "ablation_context_mode" in journal.identity else {}),
        **({"irac_models": {stage: item["model"] for stage, item in endpoints.items()}} if endpoints else {}),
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
            **({"irac_stages": stage_metrics,
                "consultation_calls": sum(row.get("consultation_calls", 0) for row in harness_rows)} if endpoints else {}),
            "llm_steps": sum(row["llm_steps"] for row in harness_rows),
            **{key: sum(row.get(key, 0) for row in harness_rows) for key in CONTEXT_COUNTERS},
            "retrieval_errors": sum(row["retrieval_errors"] for row in harness_rows),
            "failed_tool_calls": sum(row["failed_tool_calls"] for row in harness_rows),
            "agent_errors": sum(row["stage"] == "generation" for row in failures),
            "judge_errors": sum(row["stage"] == "evaluation" for row in failures),
            "agent_token_usage": {key: sum(row["token_usage"][key] for row in harness_rows) for key in TOKEN_FIELDS},
            "agent_latency_seconds": sum(row["latency_seconds"] for row in harness_rows),
            "output_budget_failures": budget_failures["output_budget_failure"],
            "max_step_failures": budget_failures["max_steps"], "context_overflow_failures": budget_failures["context_overflow"],
            "context_budget_failures": budget_failures["context_error"],
            "auxiliary_failures": budget_failures["auxiliary_error"],
            "token_count_failures": budget_failures["token_count_error"],
        },
    }


async def _resolve_models(config: E2EConfig, judge_transport) -> E2EConfig:
    run_config = config.run
    if not config.stage_endpoints:
        run_config = await resolve_contexts(run_config, judge_transport=judge_transport)
        if run_config.generator is not None:
            generator = await preflight_tokenizer(config, run_config.generator, CONCLUSION_TOOLS, run_config.api_timeout)
            run_config = replace(run_config, generator=generator)
        return replace(config, run=run_config)

    async def stage_endpoint(stage, endpoint):
        stage_run = await resolve_contexts(replace(config.run, generator=endpoint, judge=None))
        return stage, await preflight_tokenizer(
            config, stage_run.generator, stage_tools(stage, config.ablation_context_mode or "private"), stage_run.api_timeout,
        )

    run_config, endpoints = await asyncio.gather(
        resolve_contexts(replace(run_config, generator=None), judge_transport=judge_transport),
        asyncio.gather(*(stage_endpoint(stage, endpoint) for stage, endpoint in config.stage_endpoints.items())),
    )
    stages = dict(endpoints)
    return replace(config, run=replace(run_config, generator=stages["C"]), stage_endpoints=stages)


async def run(config: E2EConfig, *, judge_transport=None) -> dict:
    run_config = config.run
    samples, digest = read_dataset(run_config.input_path, facts_only=True)
    check_expected_count(run_config, len(samples))
    source = read_source(run_config, samples, digest, strategy=config.strategy if run_config.task == "e2e" else None)
    selected_ids = source.identity["selected_ids"] if source is not None else list(samples)
    selected = {name: samples[name] for name in selected_ids[:run_config.limit]}
    skill = strategy_prompt(config.strategy)
    corpus = CorpusSnapshot.inspect(config.corpus_dir) if run_config.generator is not None else None
    config = await _resolve_models(config, judge_transport)
    run_config = config.run
    if corpus is not None:
        extra_identity = _e2e_identity(config, corpus)
    else:
        extra_identity = {"e2e_strategy": config.strategy, "tools_sha256": canonical_hash(CONCLUSION_TOOLS)}
        if source is not None:
            for name in ("corpus", "embedding", "tools_sha256", "agent_resources", "irac_endpoints"):
                if name in source.identity:
                    extra_identity[name] = source.identity[name]
    if config.ablation_context_mode is not None:
        extra_identity["ablation_context_mode"] = (source.identity.get("ablation_context_mode", "private") if source
                                                   else config.ablation_context_mode)
    protocol = judge_protocol(e2e=True)
    snapshot = make_snapshot(
        run_config, digest, len(samples), selected, source, metric=CMDRS_METRIC,
        implementation=implementation_hash(Path(__file__).parent, Path(legal_conclusion_evaluation.__file__).parent,
                                           Path(shared.legal_harness.__file__).parent),
        prompts={"generator": sha256(skill.encode("utf-8")), "judge": sha256(judge_system(True).encode("utf-8"))},
        schema=protocol.schema, additional_identity={
            **extra_identity, "judge_validation_protocol": JUDGE_VALIDATION_PROTOCOL,
        },
    )
    prepare_run(run_config, protected=(config.corpus_dir,))
    with run_lock(config.run_dir / ".run.lock"), run_log(config.run_dir / "run.log", "e2e") as logger:
        journal = JudgeJournal(run_config, selected, snapshot, source, logger, parse_evaluation=protocol.parse,
                               score_field="sample_score", main_score="conclusion_score")

        def summarize(status, **kwargs):
            return journal.summarize(status, telemetry=lambda value: _summary_telemetry(config, journal, value), **kwargs)

        logger.info("Run start id=%s strategy=%s mode=%s input=%d selected=%d fingerprint=%s",
                    config.run_id, config.strategy, run_config.mode, len(samples), len(selected), snapshot["run_fingerprint"])
        if "ablation_context_mode" in extra_identity:
            logger.info("IRAC ablation context mode=%s", extra_identity["ablation_context_mode"])
        log_contexts(run_config, logger)
        try:
            if file_hash(run_config.input_path) != digest:
                raise ValueError("Input dataset changed during validation")
            if run_config.mode == "validate-only":
                return summarize("input_validated")
            if corpus is not None:
                corpus.verify_unchanged()
                for folder in ("conversations", "workspaces"):
                    _check_output_dir(config.run_dir / folder)
                if config.save_trajectories:
                    _check_output_dir(config.run_dir / "trajectories")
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
            detail = str(exc) if isinstance(exc, RetrievalPreflightError) else type(exc).__name__
            summarize(status, fatal_error=None if status == "interrupted" else detail)
            logger.error("Run ended status=%s event=%s", status, detail)
            raise


async def _execute(config, journal, identity, skill, protocol, summarize, judge_transport):
    run_config = config.run
    targets = list(journal.samples.values())
    missing = len(targets) - len(journal.generations)
    worker_count = min(config.workers, missing) if config.stage_endpoints else (
        min(config.workers, run_config.generator.concurrency, missing) if run_config.generator else 0
    )
    secrets = (config.embedding_key, *(endpoint.api_key for endpoint in config.stage_endpoints.values()))
    with ExitStack() as stack:
        pool = _start_workers(stack, config, identity, skill, worker_count) if worker_count else None
        if pool is not None and config.stage_endpoints and config.ablation_context_mode != "shared":
            journal.logger.info("Embedding/FAISS preflight retrieved a corpus document")
        gen_bar = stack.enter_context(tqdm(total=len(targets), initial=len(journal.generations), desc="E2E agent",
                                          position=0, unit="case", dynamic_ncols=True, disable=None)) if pool else None
        generated = 0

        async def generate(sample):
            nonlocal generated
            # The worker receives only the visible facts, never a dataset row.
            result = await asyncio.wrap_future(pool.submit(run_worker, sample.model_input["facts_clean"], sample.doc_name))
            _save_attempt(journal, sample, result)
            gen_bar.set_postfix(saved=len(journal.generations), refresh=False)
            gen_bar.update()
            generated += 1
            if run_config.mode == "generate-only" and generated % run_config.batch_size == 0:
                summarize("running")

        if run_config.mode == "generate-only":
            pending = [sample for sample in targets if sample.doc_name not in journal.generations]
            await bounded_map(pending, worker_count, generate)
            return

        judge_bar = stack.enter_context(tqdm(total=len(targets), initial=len(journal.evaluations), desc="CMDRS Judge",
                                            position=int(pool is not None), unit="case", dynamic_ncols=True, disable=None))
        async with EvaluationClient(run_config, run_config.judge, "evaluation", journal.logger, judge_transport,
                                    extra_redaction_keys=secrets) as judge:
            async def evaluate(sample):
                await evaluate_sample(sample, journal, judge, protocol)
                judge_bar.set_postfix(saved=len(journal.evaluations), refresh=False)
                judge_bar.update()

            await stream_evaluation(journal, generate, evaluate, summarize, generator_concurrency=worker_count)
