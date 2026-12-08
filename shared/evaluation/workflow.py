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


async def pipelined_batches(items: list, batch_size: int, generate_batch, judge_batch) -> None:
    """Process stages concurrently, with at most one completed batch queued for judging."""
    ready = asyncio.Queue(maxsize=1)

    async def generate():
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            await generate_batch(batch)
            await ready.put(batch)
        await ready.put(None)

    async def judge():
        while (batch := await ready.get()) is not None:
            await judge_batch(batch)

    await _run_together((generate(), judge()))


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
