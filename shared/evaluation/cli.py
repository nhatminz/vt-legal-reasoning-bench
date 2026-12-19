import asyncio
import json
import signal
import sys


async def interruptible(coroutine):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    caught = None

    def interrupt(signum):
        nonlocal caught
        if caught is None:
            caught = signum
            task.cancel()

    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, interrupt, signum)
    try:
        return await coroutine
    except asyncio.CancelledError:
        if caught is None:
            raise
        return 128 + caught
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)


def main(load_config, run) -> int:
    try:
        config = load_config()
        print(f"Run {config.run_id} | {config.run_dir}", flush=True)
        summary = asyncio.run(interruptible(run(config)))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    if isinstance(summary, int):
        print(f"Run interrupted | {config.run_dir}", file=sys.stderr)
        return summary
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if config.mode == "generate-only":
        return 0 if summary["status"] == "completed" else 1
    return 0 if summary["status"] == "input_validated" or summary["score_complete"] else 1
