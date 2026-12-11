from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager
from pathlib import Path


async def _run_together(coroutines) -> None:
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def bounded_map(items: list, concurrency: int, process) -> None:
    """Keep at most one live task per in-flight sample."""
    iterator = iter(items)

    async def worker():
        for item in iterator:
            await process(item)

    await _run_together(worker() for _ in range(min(concurrency, len(items))))


async def pipelined_samples(pending: list, saved: list, *, generator_concurrency: int,
                            judge_concurrency: int, queue_size: int, generate, judge) -> None:
    """Queue each successful generation as soon as its checkpoint is available."""
    if not pending:
        await bounded_map(saved, judge_concurrency, judge)
        return

    ready = asyncio.Queue(maxsize=queue_size)
    worker_count = min(judge_concurrency, len(pending) + len(saved))
    end = object()

    async def generate_one(sample):
        if await generate(sample):
            await ready.put(sample)

    async def enqueue_saved():
        for sample in saved:
            await ready.put(sample)

    async def feed():
        await _run_together((enqueue_saved(), bounded_map(pending, generator_concurrency, generate_one)))
        for _ in range(worker_count):
            await ready.put(end)

    async def judge_worker():
        while (sample := await ready.get()) is not end:
            await judge(sample)

    await _run_together((feed(), *(judge_worker() for _ in range(worker_count))))


@contextmanager
def run_log(path: Path, name: str):
    logger = logging.Logger(name, level=logging.INFO)
    handler = logging.FileHandler(path, encoding="utf-8", errors="backslashreplace")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        yield logger
    finally:
        logger.removeHandler(handler)
        handler.close()
