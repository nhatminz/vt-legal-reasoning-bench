"""Dispatch the installed command to the existing task entry points."""

from __future__ import annotations

import argparse
import os
import sys
from importlib.resources import files
from pathlib import Path

from .config import CONFIG_ENV, CONFIG_FILENAME, E2E_STRATEGIES, TASK_MODULES, runner_environment
from .launch import launch

RECALL_ALIASES = ("rule-recall", "rule_recall")
E2E_ALIASES = {"e2e-free": "free", "e2e-irac": "irac", "irac": "irac"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vt-legal-reasoning", description="Run the VT Legal Reasoning Benchmark.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--task", choices=(*TASK_MODULES, *E2E_ALIASES, *RECALL_ALIASES),
                        help="Evaluate one task. 'irac' is shorthand for '--task e2e --strategy irac'.")
    action.add_argument("--print-config-template", action="store_true", help="Write the example TOML to stdout.")
    parser.add_argument("--config", type=Path, metavar="FILE",
                        help=f"TOML file (default: ${CONFIG_ENV}, ./{CONFIG_FILENAME}, then user config).")
    parser.add_argument("--strategy", choices=E2E_STRATEGIES, help="Select the E2E strategy.")
    parser.add_argument("--token-count-url", metavar="URL", help="Override the vLLM tokenizer URL for Rule Recall or E2E.")
    parser.add_argument("--limit", metavar="N|all", help="Override LIMIT for this run.")
    parser.add_argument("--mode", help="Override MODE, for example 'full' or 'validate-only'.")
    parser.add_argument("--run-id", help="Override RUN_ID for this run.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, help="Override RESUME for this run.")
    args = parser.parse_args(argv)

    if args.print_config_template:
        sys.stdout.write(files(__package__).joinpath("config.example.toml").read_text(encoding="utf-8"))
        return 0

    task = args.task
    alias_strategy = E2E_ALIASES.get(task)
    if alias_strategy is not None:
        task = "e2e"
    elif task in RECALL_ALIASES:
        task = "recall"
    if args.strategy is not None and task != "e2e":
        parser.error("--strategy requires an E2E task")
    if args.token_count_url is not None and task not in {"recall", "e2e"}:
        parser.error("--token-count-url requires Rule Recall or E2E")
    if alias_strategy is not None and args.strategy not in (None, alias_strategy):
        parser.error(f"--strategy {args.strategy} conflicts with --task {args.task}")
    overrides = {key: value for key, value in {"LIMIT": args.limit, "MODE": args.mode, "RUN_ID": args.run_id,
                                              "TOKEN_COUNT_URL": args.token_count_url}.items()
                 if value is not None}
    if args.resume is not None:
        overrides["RESUME"] = "1" if args.resume else "0"

    try:
        env = runner_environment(task, args.config, os.environ, overrides, strategy=args.strategy or alias_strategy)
        # Replace the launcher so that signals and exit codes go directly through the existing runner.
        launch(TASK_MODULES[task], env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
