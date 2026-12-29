from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path

import legal_application
import legal_conclusion_evaluation
from legal_conclusion_evaluation.data import read_dataset
from legal_conclusion_evaluation.prompts import judge_protocol, judge_system
from legal_conclusion_evaluation.scoring import CMDRS_METRIC, JUDGE_VALIDATION_PROTOCOL
from shared.evaluation.api import TOKEN_FIELDS, EvaluationClient, RequestFailure
from shared.evaluation.context import resolve_contexts
from shared.evaluation.journal import JudgeJournal, check_expected_count, make_snapshot, read_source
from shared.evaluation.judging import evaluate_sample, stream_evaluation
from shared.evaluation.storage import canonical_hash, file_hash, implementation_hash, prepare_run, run_lock, sha256
from shared.evaluation.workflow import bounded_map, run_log
from tqdm import tqdm

from .checkpoint import STAGE_FILE, StageJournal
from .config import STAGES, AblationConfig
from .stages import parse_handoff, stage_messages, stage_prompts


async def _resolve(config, transports, judge_transport):
    async def resolve_stage(stage, endpoint):
        session = await resolve_contexts(replace(config, generator=endpoint, judge=None),
                                         generator_transport=transports.get(stage))
        return stage, session.generator

    judge_config, stages = await asyncio.gather(
        resolve_contexts(replace(config, generator=None), judge_transport=judge_transport),
        asyncio.gather(*(resolve_stage(stage, endpoint) for stage, endpoint in config.stages.items())),
    )
    endpoints = dict(stages)
    return replace(judge_config, stages=endpoints, generator=endpoints.get("C"))


def _telemetry(journal, checkpoints, summary):
    extra = {
        "e2e_strategy": "irac_cascade",
        "e2e_score": summary["conclusion_score"],
        "e2e_score_10": summary["conclusion_score_10"],
        "irac_models": {stage: endpoint["model"] for stage, endpoint in journal.identity["irac_endpoints"].items()},
        "by_category": {
            category: {**metrics, "e2e_score": metrics["conclusion_score"], "e2e_score_10": metrics["conclusion_score_10"]}
            for category, metrics in summary["by_category"].items()
        },
    }
    if checkpoints is None:
        return extra
    rows = [row for case in checkpoints.rows.values() for row in case.values()]
    failures = [row for row in journal.errors if row["stage"] == "generation" and row["status"] == "failed"]
    finish_counts = Counter(row["irac_stage"] for row in rows)
    requests = {call["request_id"]: call for row in (*rows, *failures) for call in row["calls"]}
    extra["irac_failed_cases"] = {row["doc_name"]: row["metadata"]["irac_stage"] for row in failures
                                  if row["doc_name"] not in journal.generations}
    extra["irac_stages"] = {}
    for stage in STAGES:
        calls = [call for call in requests.values() if call["irac_stage"] == stage]
        extra["irac_stages"][stage] = {
            "completed": finish_counts[stage], "api_attempts": len(calls),
            "token_usage": {key: sum(call.get("usage", {}).get(key, 0) for call in calls) for key in TOKEN_FIELDS},
        }
    extra["api_calls_by_stage"] = {**summary["api_calls_by_stage"], "generation": len(requests)}
    extra["token_usage"] = {
        **summary["token_usage"], "generation": {
            key: sum(call.get("usage", {}).get(key, 0) for call in requests.values()) for key in TOKEN_FIELDS},
    }
    extra["api_latency_seconds"] = {
        **summary["api_latency_seconds"],
        "generation": sum(call.get("latency_seconds", 0) for call in requests.values()),
    }
    return extra


async def _generate(sample, clients, slots, checkpoints):
    journal = checkpoints.journal
    steps = checkpoints.rows.get(sample.doc_name, {})
    outputs = {stage: row["output"] for stage, row in steps.items()}
    for stage in STAGES[len(steps):]:
        parser = partial(parse_handoff, stage) if stage in {"I", "R"} else None
        messages = partial(stage_messages, stage, sample.model_input["facts_clean"], outputs)
        try:
            async with slots[stage]:
                text, parsed, calls = await clients[stage].request(sample.doc_name, messages, parse=parser)
        except RequestFailure as exc:
            for call in exc.calls:
                call["irac_stage"] = stage
            message = exc.calls[-1].get("error", str(exc)) if exc.calls else str(exc)
            failure_type = "model" if exc.kind == "invalid_stage_output" else exc.failure_type
            failure = RequestFailure(exc.kind, f"{stage}: {message}", exc.calls, failure_type=failure_type)
            journal.save_failure(sample, "generation", failure, irac_stage=stage)
            return
        for call in calls:
            call["irac_stage"] = stage
        outputs[stage] = text if parser is None else parsed
        checkpoints.save(sample, stage, outputs[stage], calls)

    completed = checkpoints.rows[sample.doc_name]
    journal.save_generation(sample, outputs["C"], [call for stage in STAGES for call in completed[stage]["calls"]])


async def _execute(config, journal, checkpoints, protocol, summarize, transports, judge_transport):
    async with AsyncExitStack() as stack:
        secrets = tuple(endpoint.api_key for endpoint in config.stages.values())
        stage_config = replace(config, judge_json_retries=config.stage_json_retries)
        clients = {
            stage: await stack.enter_async_context(EvaluationClient(
                stage_config, endpoint, "generation", journal.logger, transports.get(stage), extra_redaction_keys=secrets,
            )) for stage, endpoint in config.stages.items()
        }
        slots = {stage: asyncio.Semaphore(endpoint.concurrency) for stage, endpoint in config.stages.items()}
        workers = config.workers if clients else 0
        pending = [sample for name, sample in journal.samples.items() if name not in journal.generations]
        progress = stack.enter_context(tqdm(total=len(pending), desc="I → R → A → C", unit="case", disable=None))
        processed = 0

        async def generate(sample):
            nonlocal processed
            await _generate(sample, clients, slots, checkpoints)
            progress.update()
            processed += 1
            if processed % config.batch_size == 0:
                summarize("running")

        if config.mode == "generate-only":
            await bounded_map(pending, workers, generate)
            return

        judge = await stack.enter_async_context(EvaluationClient(
            config, config.judge, "evaluation", journal.logger, judge_transport, extra_redaction_keys=secrets,
        ))

        async def evaluate(sample):
            await evaluate_sample(sample, journal, judge, protocol)

        await stream_evaluation(journal, generate, evaluate, summarize, generator_concurrency=workers)


async def run(config: AblationConfig, *, stage_transports=None, judge_transport=None) -> dict:
    transports = stage_transports or {}
    samples, digest = read_dataset(config.input_path, facts_only=True)
    check_expected_count(config, len(samples))
    source = read_source(config, samples, digest)
    names = source.identity["selected_ids"] if source is not None else list(samples)
    selected = {name: samples[name] for name in names[:config.limit]}
    config = await _resolve(config, transports, judge_transport)
    protocol = judge_protocol(e2e=True)
    endpoints = {stage: endpoint.request_settings() for stage, endpoint in config.stages.items()}
    if source is not None:
        endpoints = source.identity.get("irac_endpoints")
        if (not isinstance(endpoints, dict) or set(endpoints) != set(STAGES)
                or any(not isinstance(endpoint, dict) or not isinstance(endpoint.get("model"), str)
                       or not endpoint["model"] for endpoint in endpoints.values())):
            raise ValueError("Generation source must identify all four IRAC endpoints")
    snapshot = make_snapshot(
        config, digest, len(samples), selected, source, metric=CMDRS_METRIC,
        implementation=implementation_hash(Path(__file__).parent, Path(legal_application.__file__).parent,
                                           Path(legal_conclusion_evaluation.__file__).parent),
        prompts={"generator": canonical_hash(stage_prompts()), "judge": sha256(judge_system(True).encode("utf-8"))},
        schema=protocol.schema, additional_identity={
            "irac_endpoints": endpoints, "stage_json_retries": config.stage_json_retries if config.stages else None,
            "judge_validation_protocol": JUDGE_VALIDATION_PROTOCOL,
        },
    )
    prepare_run(config, extra_files=(STAGE_FILE,) if config.stages else ())
    with run_lock(config.run_dir / ".run.lock"), run_log(config.run_dir / "run.log", "irac_ablation") as logger:
        journal = JudgeJournal(config, selected, snapshot, source, logger, parse_evaluation=protocol.parse,
                               score_field="sample_score", main_score="conclusion_score")
        checkpoints = StageJournal(journal) if config.stages else None

        def summarize(status, **kwargs):
            return journal.summarize(status, telemetry=lambda value: _telemetry(journal, checkpoints, value), **kwargs)

        logger.info("Run start id=%s mode=%s selected=%d fingerprint=%s",
                    config.run_id, config.mode, len(selected), snapshot["run_fingerprint"])
        try:
            if file_hash(config.input_path) != digest:
                raise ValueError("Input dataset changed during validation")
            if config.mode == "validate-only":
                return summarize("input_validated")
            journal.import_generations()
            summarize("running")
            await _execute(config, journal, checkpoints, protocol, summarize, transports, judge_transport)
            if file_hash(config.input_path) != digest:
                raise ValueError("Input dataset changed during evaluation")
            if source is not None:
                source.verify_unchanged()
            result = summarize("finished")
            logger.info("Run end status=%s counts=%s", result["status"], result["counts"])
            return result
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
            summarize(status, fatal_error=None if status == "interrupted" else type(exc).__name__)
            raise
