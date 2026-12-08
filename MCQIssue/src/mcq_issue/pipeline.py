from __future__ import annotations

import asyncio
from contextlib import suppress

import httpx

from shared.evaluation.context import log_contexts, resolve_contexts
from tqdm import tqdm

from .api import ChatClient, TechnicalFailure, system_prompt
from .config import Config
from .data import Sample, read_dataset
from .journal import CONFIG, LOCK, LOG, GenerationSource, RunJournal, make_snapshot, read_source
from shared.evaluation.storage import prepare_run, run_lock, sha256
from shared.evaluation.workflow import run_log


async def _summary_heartbeat(journal: RunJournal) -> None:
    while True:
        await asyncio.sleep(5)
        journal.summarize("running")


async def _run_workers(client: ChatClient, journal: RunJournal, config: Config) -> None:
    pending = [sample for sample in journal.samples.values() if sample.id not in journal.generations]
    if not pending:
        return
    completed = list(journal.evaluations.values())
    scored = len(completed)
    f1_sum = sum(row["f1"] for row in completed)
    matches = sum(row["exact_match"] for row in completed)
    parse_errors = sum(row["parse_status"] == "parse_error" for row in completed)
    technical = len(journal.active_failures())
    processed = scored

    with tqdm(total=len(journal.samples), initial=scored, desc="Legal Issue Spotting", unit="sample",
              dynamic_ncols=True, disable=None) as bar:
        def show_progress() -> None:
            bar.set_postfix(processed=processed, exact=matches, parse_errors=parse_errors, technical=technical,
                            F1=f"{f1_sum / scored:.3f}" if scored else "n/a",
                            EM=f"{matches / scored:.3f}" if scored else "n/a", refresh=False)

        async def process(sample: Sample) -> None:
            nonlocal scored, f1_sum, matches, parse_errors, technical, processed
            previous_failure = journal.errors.get(sample.id, {}).get("status") == "technical_failure"
            try:
                result = await client.request(sample.id, sample.user_payload)
            except TechnicalFailure as exc:
                journal.save_failure(sample, exc)
                technical += int(not previous_failure)
            else:
                journal.save_generation(sample, result)
                row = journal.evaluations[sample.id]
                scored += 1
                f1_sum += row["f1"]
                matches += row["exact_match"]
                parse_errors += row["parse_status"] == "parse_error"
                technical -= int(previous_failure)
            processed += 1
            show_progress()
            bar.update()

        async def worker(batch) -> None:
            for sample in batch:
                await process(sample)

        show_progress()
        for start in range(0, len(pending), config.batch_size):
            batch = pending[start:start + config.batch_size]
            shared = iter(batch)
            tasks = [asyncio.create_task(worker(shared)) for _ in range(min(len(batch), config.concurrency))]
            try:
                await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            journal.summarize("running")
        bar.refresh()


async def _score_source(source: GenerationSource, journal: RunJournal, batch_size: int) -> None:
    for sample_id, stored in journal.generations.items():
        if source.generations.get(sample_id) != stored:
            raise ValueError(f"imported checkpoint differs from GENERATION_JSONL for ID {sample_id!r}")
    progress = tqdm(journal.samples.items(), total=len(journal.samples), desc="Score saved MCQ answers",
                    unit="sample", dynamic_ncols=True, disable=None)
    with progress:
        for index, (sample_id, sample) in enumerate(progress, 1):
            if sample_id in source.generations and sample_id not in journal.generations:
                journal.save_generation(sample, source.generations[sample_id], imported=True)
            if index % batch_size == 0:
                journal.summarize("running")
                await asyncio.sleep(0)


async def run(config: Config, *, transport: httpx.AsyncBaseTransport | None = None) -> dict:
    dataset, digest = read_dataset(config.input_path, config.expected_count)
    if config.input_path.is_relative_to(config.run_dir):
        raise ValueError("INPUT_JSONL must be outside the destination run directory")
    source = None
    if config.generation_path is not None:
        if (config.generation_path.is_relative_to(config.run_dir)
                or config.generation_path.with_name(CONFIG).resolve().is_relative_to(config.run_dir)):
            raise ValueError("GENERATION_JSONL and its config.json must be outside the destination run directory")
        source = read_source(config.generation_path, dataset, digest)
    selected_ids = (source.selected_ids if source is not None else list(dataset))[:config.limit]
    selected = {sample_id: dataset[sample_id] for sample_id in selected_ids}
    prompt = system_prompt()
    config = await resolve_contexts(config, generator_transport=transport)
    snapshot = make_snapshot(config, digest, len(dataset), selected_ids, prompt, source)

    prepare_run(config)
    with run_lock(config.run_dir / LOCK), run_log(config.run_dir / LOG, "mcq_issue") as logger:
        logger.info("Start run=%s mode=%s input=%d selected=%d resume=%s fingerprint=%s",
                    config.run_id, config.mode, len(dataset), len(selected), config.resume, snapshot["run_fingerprint"])
        logger.info("Runtime settings %s", config.runtime_settings())
        logger.info("Model request settings %s", snapshot["identity"]["model_request"])
        log_contexts(config, logger)
        journal = RunJournal(config, selected, snapshot, logger)
        if config.mode == "validate-only":
            logger.info("Dataset validated sha256=%s", digest)
            return journal.summarize("input_validated")
        journal.summarize("running")
        heartbeat = asyncio.create_task(_summary_heartbeat(journal))
        try:
            if source is not None:
                await _score_source(source, journal, config.batch_size)
            elif len(journal.generations) != len(selected):
                async with ChatClient(config, prompt, logger, transport=transport) as client:
                    await _run_workers(client, journal, config)
            if sha256(config.input_path.read_bytes()) != digest:
                raise ValueError("INPUT_JSONL changed during the run")
            if len(journal.evaluations) == len(selected):
                status = "completed"
            elif journal.active_failures():
                status = "completed_with_technical_failures"
            else:
                status = "incomplete"
            summary = journal.summarize(status)
            logger.info("Finish status=%s counts=%s", status, summary["counts"])
            return summary
        except BaseException as exc:
            interrupted = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
            status = "interrupted" if interrupted else "failed"
            journal.summarize(status, fatal_error=None if interrupted else type(exc).__name__)
            logger.error("Run ended status=%s event=%s", status, type(exc).__name__)
            raise
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
