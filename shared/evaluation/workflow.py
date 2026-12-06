from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager
from pathlib import Path


async def bounded_map(items: list, concurrency: int, process) -> None:
    """Keep at most one live task per in-flight sample."""
    iterator = iter(items)

    async def worker():
        for item in iterator:
            await process(item)

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(items)))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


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
