from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
from pathlib import Path

from shared.evaluation.api import TOKEN_FIELDS, EvaluationClient
from shared.evaluation.config import JudgeRunConfig
from shared.evaluation.context import resolve_contexts
from shared.evaluation.judging import JudgeProtocol
from shared.evaluation.storage import implementation_hash, sha256
from shared.evaluation.text_pipeline import run_text

from .config import ApplicationConfig, load_config
from .data import canonical_category, read_dataset
from .indexed_judge import judge_schema
from .prompts import EVIDENCE_REPAIR, indexed_judge_messages, prompt_text, rubric_generator_messages
from .recovery import PROGRESS, Progress, parse_indexed_evaluation, restore_evaluation
from .scoring import IMRS_METRIC, JUDGE_VALIDATION_PROTOCOL


def _recovery_summary(journal, summary: dict, progress: Progress | None) -> dict:
    grouped = dict.fromkeys(("full", "targeted", "individual", "secondary", "no_rubric"), 0)
    for row in journal.evaluations.values():
        if row["score_components"]["application_score"] is not None:
            attempts = row["evidence_recovery"]["attempts"]
            grouped[attempts[-1]["phase"]] += 1
        else:
            grouped["no_rubric"] += 1

    calls = {}
    for row in journal.evaluations.values():
        calls.update((call["request_id"], call) for call in row["metadata"]["calls"])
    for row in journal.errors:
        if row["stage"] == "evaluation":
            calls.update((call["request_id"], call) for call in row["calls"])
    if progress is not None:
        for name in progress.history:
            calls.update((call["request_id"], call) for call in progress.calls(name))

    technical_review = [row["doc_name"] for row in summary["failures"] if row["error_type"] == "unresolved_criteria"]
    unresolved = {}
    validated = set()
    for name in technical_review:
        records = [row for row in journal.errors if row["doc_name"] == name
                   and row.get("error_type") == "unresolved_criteria"]
        unresolved[name] = records[-1]["metadata"]["unresolved_criteria"]
    if progress is not None:
        for name, records in progress.history.items():
            validated.update((name, criterion) for row in records
                             for criterion in row["calls"][-1]["imrs_attempt"]["accepted"])
    else:
        for name, row in journal.evaluations.items():
            validated.update((name, criterion) for attempt in row["evidence_recovery"]["attempts"]
                             for criterion in attempt["accepted"])

    return {
        "evaluation_configuration": {**summary["evaluation_configuration"],
                                     "criterion_recovery": journal.identity["criterion_recovery"]},
        "api_calls_by_stage": {**summary["api_calls_by_stage"], "evaluation": len(calls)},
        "token_usage": {**summary["token_usage"], "evaluation": {
            key: sum(call.get("usage", {}).get(key, 0) for call in calls.values()) for key in TOKEN_FIELDS}},
        "api_latency_seconds": {**summary["api_latency_seconds"], "evaluation":
                                sum(call.get("latency_seconds", 0) for call in calls.values())},
        "evidence_recovery": {
            "scored_samples_by_recovery": {key: value for key, value in grouped.items() if key != "no_rubric"},
            "samples_without_rubric": grouped["no_rubric"],
            "validated_criterion_count": len(validated),
            "samples_requiring_technical_review": technical_review,
            "unresolved_criteria": unresolved,
            "validation_errors_by_type": dict(Counter(
                error["kind"] for call in calls.values() for error in call.get("imrs_attempt", {}).get("errors", [])
            )),
        },
    }


async def run(config: JudgeRunConfig, *, generator_transport=None, judge_transport=None,
              secondary_judge_transport=None) -> dict:
    if not isinstance(config, ApplicationConfig):
        config = ApplicationConfig(**vars(config), targeted_retries=min(2, config.judge_json_retries))
    samples, digest, manifest = read_dataset(config.input_path)
    if config.secondary_judge is not None:
        resolved = await resolve_contexts(replace(config, generator=None, judge=config.secondary_judge),
                                          judge_transport=secondary_judge_transport)
        config = replace(config, secondary_judge=resolved.judge)
    progress = None

    async def prepare_evaluator(stack, journal, primary):
        nonlocal progress
        progress = Progress(journal)
        secondary = None
        semaphore = None
        if config.secondary_judge is not None:
            primary.keys += (config.secondary_judge.api_key,)
            secondary = await stack.enter_async_context(EvaluationClient(
                journal.config, config.secondary_judge, "evaluation", journal.logger, secondary_judge_transport,
            ))
            semaphore = asyncio.Semaphore(config.secondary_judge.concurrency)

        async def evaluate(sample):
            await progress.evaluate(sample, primary, secondary, journal.config, semaphore)

        return evaluate

    # The template and implementation identify the schema family. Each request
    # records its own schema hash after substituting the exact sample's IDs.
    template = judge_schema(["I1_C1"], {}, ["E1"])
    protocol = JudgeProtocol(template, "imrs_evidence_ids", indexed_judge_messages, parse_indexed_evaluation,
                             replay=restore_evaluation)
    return await run_text(
        config, samples, digest, generator_messages=rubric_generator_messages, judge=protocol,
        prompts={"generator": sha256(prompt_text("generator_system").encode("utf-8")),
                 "judge": sha256((prompt_text("judge_system") + "\n" + EVIDENCE_REPAIR).encode("utf-8"))},
        implementation=implementation_hash(Path(__file__).parent),
        metric=IMRS_METRIC, score_field="application_score", main_score="application_score",
        category_of=lambda sample: canonical_category(sample.identity["category"]),
        additional_identity={"rubric_manifest_sha256": manifest, "judge_validation_protocol": JUDGE_VALIDATION_PROTOCOL,
                             "criterion_recovery": config.recovery_identity()},
        generator_transport=generator_transport, judge_transport=judge_transport,
        summary_telemetry=lambda journal, summary: _recovery_summary(journal, summary, progress),
        prepare_evaluator=prepare_evaluator, extra_journals=(PROGRESS,),
    )
