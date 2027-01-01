from __future__ import annotations

import os
from pathlib import Path

from e2e_evaluation.config import E2EConfig
from e2e_evaluation.irac import MIN_STEPS, STAGES
from shared.evaluation.config import BENCHMARK_ROOT, DEFAULT_AGENT_CONCURRENCY, Endpoint, JudgeRunConfig, integer


def _stage_settings(env, stage):
    prefix = f"{stage}_"
    for setting in ("BASE_URL", "MODEL"):
        if not env.get(prefix + setting, "").strip():
            raise ValueError(f"Set {prefix + setting} for the {stage} endpoint")
    settings = {key: value for key, value in env.items() if key.startswith("GENERATOR_") or key == "CONTEXT_WINDOW"}
    settings.update({f"GENERATOR_{key.removeprefix(prefix)}": value for key, value in env.items()
                     if key.startswith(prefix)})
    return settings


def load_config(env=None) -> E2EConfig:
    env = dict(os.environ if env is None else env)
    context_mode = env.get("ABLATION_CONTEXT_MODE", "shared")
    if context_mode not in {"shared", "private"}:
        raise ValueError("ABLATION_CONTEXT_MODE must be shared or private")
    benchmark = Path(env.get("BENCHMARK_ROOT") or BENCHMARK_ROOT).resolve()
    env["INPUT_JSONL"] = env.get("INPUT_JSONL") or str(benchmark / "e2e/input/e2e_latest.jsonl")
    corpus = benchmark / "e2e/input/vietnamese-legal-corpus"
    local = benchmark / "RuleRecall/input/vietnamese-legal-corpus"
    if not corpus.is_dir() and local.is_dir():
        corpus = local
    corpus = Path(env.get("CORPUS_DIR") or corpus).resolve()
    endpoints = {}
    run_env = env
    if env.get("MODE", "full") in {"full", "generate-only"}:
        stages = {stage: _stage_settings(env, stage) for stage in STAGES}
        for stage, settings in stages.items():
            try:
                endpoints[stage] = Endpoint.from_env(settings, "GENERATOR", "ablation")
            except ValueError as exc:
                raise ValueError(str(exc).replace("GENERATOR_", f"{stage}_")) from None
        # The standard generation journal records the concluding model.
        run_env = {**env, **stages["C"]}
    run = JudgeRunConfig.from_env("ablation", "e2e_latest.jsonl", run_env)
    options = {}
    if endpoints:
        options = E2EConfig.settings_from_env(env, api_timeout=run.api_timeout)
        if options["max_steps"] < MIN_STEPS:
            raise ValueError(f"MAX_STEPS must be at least {MIN_STEPS} for the routed IRAC run")
        options["workers"] = min(options["workers"], integer(env, "GENERATOR_CONCURRENCY", DEFAULT_AGENT_CONCURRENCY))
    return E2EConfig(run, "irac", corpus, stage_endpoints=endpoints, ablation_context_mode=context_mode, **options)
