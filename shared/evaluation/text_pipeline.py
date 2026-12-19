from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack

from tqdm import tqdm

from .api import EvaluationClient, RequestFailure
from .context import log_contexts, resolve_contexts
from .journal import JudgeJournal, check_expected_count, make_snapshot, read_source
from .judging import JudgeProtocol, evaluate_sample, stream_evaluation
from .storage import atomic_jsonl, file_hash, prepare_run, run_lock
from .workflow import bounded_map, run_log


async def run_text(config, samples, digest: str, *, generator_messages, judge: JudgeProtocol, prompts: dict,
                   implementation: str, metric: str, score_field: str, main_score: str, category_of=None,
                   additional_identity=None, generator_transport=None, judge_transport=None, summary_telemetry=None,
                   prepare_evaluator=None, extra_journals: tuple[str, ...] = ()) -> dict:
    """Stream text-only generation and judging for the two rubric tasks."""
    check_expected_count(config, len(samples))
    source = read_source(config, samples, digest)
    names = source.identity["selected_ids"] if source is not None else list(samples)
    selected = {name: samples[name] for name in names[:config.limit]}
    config = await resolve_contexts(config, generator_transport=generator_transport, judge_transport=judge_transport)
    snapshot = make_snapshot(config, digest, len(samples), selected, source, metric=metric,
                             implementation=implementation, prompts=prompts, schema=judge.schema,
                             additional_identity=additional_identity)
    prepare_run(config, extra_files=extra_journals)
    with run_lock(config.run_dir / ".run.lock"), run_log(config.run_dir / "run.log", config.task) as logger:
        if not config.resume:
            for filename in extra_journals:
                atomic_jsonl(config.run_dir / filename, [])
        journal = JudgeJournal(config, selected, snapshot, source, logger, parse_evaluation=judge.parse,
                               score_field=score_field, main_score=main_score, category_of=category_of,
                               replay_evaluation=judge.replay)
        telemetry = (lambda summary: summary_telemetry(journal, summary)) if summary_telemetry else None

        def summarize(status, **kwargs):
            return journal.summarize(status, telemetry=telemetry, **kwargs)

        logger.info("Run start id=%s mode=%s input=%d selected=%d fingerprint=%s",
                    config.run_id, config.mode, len(samples), len(selected), snapshot["run_fingerprint"])
        log_contexts(config, logger)
        try:
            if file_hash(config.input_path) != digest:
                raise ValueError("Input dataset changed during validation")
            if config.mode == "validate-only":
                return summarize("input_validated")
            journal.import_generations()
            summarize("running")
            await _execute(config, journal, generator_messages, judge, generator_transport, judge_transport, summarize,
                           prepare_evaluator)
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
            logger.error("Run ended status=%s event=%s", status, type(exc).__name__)
            raise


async def _execute(config, journal, generator_messages, protocol, generator_transport, judge_transport, summarize,
                   prepare_evaluator):
    targets = list(journal.samples.values())
    async with AsyncExitStack() as stack:
        generator = None
        if config.generator is not None:
            generator = await stack.enter_async_context(
                EvaluationClient(config, config.generator, "generation", journal.logger, generator_transport),
            )
        gen_bar = stack.enter_context(tqdm(total=len(targets), initial=len(journal.generations), desc="Generation",
                                           position=0, unit="case", dynamic_ncols=True, disable=None)) if generator else None
        generated_attempts = 0

        async def generate(sample):
            nonlocal generated_attempts
            try:
                answer, _, calls = await generator.request(sample.doc_name, lambda _: generator_messages(sample))
            except RequestFailure as exc:
                journal.save_failure(sample, "generation", exc)
            else:
                journal.save_generation(sample, answer, calls)
            gen_bar.set_postfix(saved=len(journal.generations), refresh=False)
            gen_bar.update()
            generated_attempts += 1
            if config.mode == "generate-only" and generated_attempts % config.batch_size == 0:
                summarize("running")

        if config.mode == "generate-only":
            pending = [sample for sample in targets if sample.doc_name not in journal.generations]
            await bounded_map(pending, config.generator.concurrency, generate)
            return

        judge = await stack.enter_async_context(
            EvaluationClient(config, config.judge, "evaluation", journal.logger, judge_transport),
        )
        evaluator = await prepare_evaluator(stack, journal, judge) if prepare_evaluator else None
        judge_bar = stack.enter_context(tqdm(total=len(targets), initial=len(journal.evaluations), desc="Judge",
                                             position=1 if generator else 0, unit="case", dynamic_ncols=True, disable=None))

        async def evaluate(sample):
            if evaluator is None:
                await evaluate_sample(sample, journal, judge, protocol)
            else:
                await evaluator(sample)
            judge_bar.set_postfix(saved=len(journal.evaluations), refresh=False)
            judge_bar.update()

        await stream_evaluation(journal, generate, evaluate, summarize,
                                generator_concurrency=config.generator.concurrency if generator else 0)
