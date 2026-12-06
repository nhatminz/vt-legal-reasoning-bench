from __future__ import annotations

import asyncio
import signal
import sys

if sys.version_info < (3, 10):
    raise SystemExit("MCQIssue requires Python 3.10 or newer. Set PYTHON_BIN to the project virtual environment.")

from .config import Config
from .pipeline import run


async def _execute(config: Config) -> dict | int:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    caught = None

    def interrupt(signum: signal.Signals) -> None:
        nonlocal caught
        if caught is None:
            caught = signum
            task.cancel()

    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, interrupt, signum)
    try:
        return await run(config)
    except asyncio.CancelledError:
        if caught is None:
            raise
        return 128 + caught
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)


def main() -> int:
    try:
        config = Config.from_env()
        print(f"Run {config.run_id} | {config.run_dir}", flush=True)
        summary = asyncio.run(_execute(config))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    if isinstance(summary, int):
        print(f"Run interrupted | {config.run_dir}", file=sys.stderr)
        return summary
    counts = summary["counts"]
    print(f"{summary['status']} | {summary['evaluation_scope']} | Input {counts['input']} | Selected {counts['selected']}")
    if summary["status"] == "input_validated":
        return 0
    print(f"Scored {counts['scored']}/{counts['selected']} | Technical failures {counts['technical_failures']} | "
          f"Parse errors {counts['parse_errors']} | Output budget failures {counts['output_budget_failures']}")
    if summary["issue_score"] is not None:
        score = summary["issue_score"]
        print(f"Issue score (sample-averaged F1) {score:.2%} ({10 * score:.3f}/10) | "
              f"Exact match {summary['exact_match_accuracy']:.2%} | Coverage {summary['score_coverage']:.2%}")
    return 0 if summary["score_complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
