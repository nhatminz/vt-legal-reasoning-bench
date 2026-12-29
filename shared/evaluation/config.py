from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from .storage import strict_json

BENCHMARK_ROOT = Path("/workspace/storage-shared/nlp/projects/vt-legal-reasoning-bench")
GENERATOR_URL = "http://127.0.0.1:8001/v1"
GENERATOR_MODEL = "Qwen/Qwen3-4B"
JUDGE_MODEL = "DeepSeek-V4.1-Flash-1017"
JUDGE_URL = "http://172.29.116.48:8000/v1"
APPLICATION_JUDGE_URL = "http://172.29.62.173:8000/v1"
DEFAULT_MAX_OUTPUT_TOKENS = 65536
DEFAULT_CONCURRENCY = 30
DEFAULT_BATCH_SIZE = 30
DEFAULT_AGENT_MAX_OUTPUT_TOKENS = 128 * 1024
DEFAULT_AGENT_CONCURRENCY = 100
DEFAULT_AGENT_BATCH_SIZE = 100
LEGAL_AGENT_TASKS = {"e2e", "RuleRecall", "ablation"}
TEXT_JUDGE_TASKS = {"LegalApplication", "LegalConclusion"}
DEEPSEEK_EFFORTS = {"low": 25, "high": 50, "xhigh": 75, "max": 100}
THINKING_FIELDS = {"thinking", "enable_thinking", "reasoning_effort"}
REQUEST_FIELDS = {
    "base_url", "model", "messages", "tools", "tool_choice", "functions", "function_call", "max_tokens",
    "max_completion_tokens", "max_output_tokens", "stream", "stream_options", "response_format",
    "n", "best_of", "truncate_prompt_tokens", "truncation", "extra_body", "context_window",
}
CREDENTIAL_FIELDS = {"api_key", "authorization", "headers", "password", "secret", "access_token"}


def integer(env, key: str, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    try:
        value = int(env.get(key, default))
        if value >= minimum and (maximum is None or value <= maximum):
            return value
    except (TypeError, ValueError):
        pass
    bounds = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
    raise ValueError(f"{key} must be an integer {bounds}")


def configured_context_window(env, role: str) -> int | None:
    key = f"{role}_CONTEXT_WINDOW"
    if role == "GENERATOR" and not env.get(key):
        key = "CONTEXT_WINDOW"  # Legacy generator setting.
    value = (env.get(key) or "auto").strip().lower()
    return None if value == "auto" else integer(env, key, 2, minimum=2)


def seconds(env, key: str, default: float, *, zero_allowed: bool = False) -> float:
    try:
        value = float(env.get(key, default))
        if isfinite(value) and (value > 0 or (zero_allowed and value == 0)):
            return value
    except (TypeError, ValueError):
        pass
    requirement = "nonnegative" if zero_allowed else "positive"
    raise ValueError(f"{key} must be finite and {requirement}")


def flag(env, key: str, default: str = "0") -> bool:
    value = env.get(key, default)
    if value not in {"0", "1"}:
        raise ValueError(f"{key} must be 0 or 1")
    return value == "1"


def run_identifier(env, resume: bool) -> str:
    run_id = env.get("RUN_ID")
    if not run_id:
        if resume:
            raise ValueError("RESUME=1 requires the original RUN_ID")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{uuid4().hex[:8]}"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
        raise ValueError("RUN_ID must start with a letter or digit and use letters, digits, _, . or -")
    return run_id


def task_paths(env, task: str, dataset: str, strategy: str | None = None) -> tuple[Path, Path, Path, Path]:
    benchmark = Path(env.get("BENCHMARK_ROOT") or BENCHMARK_ROOT).resolve()
    project = Path(env.get("PROJECT_ROOT") or benchmark / task).resolve()
    output = project / "outputs"
    if strategy is not None:
        output /= strategy
    return (benchmark, project, Path(env.get("INPUT_JSONL") or project / "input" / dataset).resolve(),
            Path(env.get("OUTPUT_DIR") or output).resolve())


def api_base_url(value: str, key: str) -> str:
    url = value.strip().rstrip("/")
    suffix = "/embeddings" if key.startswith("EMBEDDING_") else "/chat/completions"
    url = url.removesuffix(suffix).rstrip("/")
    try:
        parts = urlsplit(url)
        if (parts.scheme in {"http", "https"} and parts.hostname and parts.username is None
                and not parts.query and not parts.fragment and parts.port != 0
                and not any(character.isspace() for character in url)):
            return url
    except ValueError:
        pass
    raise ValueError(f"{key} must be an HTTP(S) URL without credentials, query or fragment")


def api_key(env, role: str) -> str:
    key = f"{role}_API_KEY"
    value = env.get(key, "EMPTY")
    if not value.isascii() or any(not 33 <= ord(character) <= 126 for character in value):
        raise ValueError(f"{key} must contain only printable ASCII without spaces")
    return value


def _deepseek(model: str) -> bool:
    name = model.casefold()
    return ("deepseek" in name and re.search(r"v4(?:\D|$)", name) is not None
            and "qwen" not in name and "llama" not in name)


def _deepseek_effort(value: str, variable: str) -> int:
    if value in DEEPSEEK_EFFORTS:
        return DEEPSEEK_EFFORTS[value]
    if re.fullmatch(r"[0-9]{1,3}", value) and 1 <= int(value) <= 100:
        return int(value)
    raise ValueError(f"{variable} must be low, high, xhigh, max or an integer from 1 to 100")


def thinking_parameters(env, role: str, model: str) -> dict:
    mode_key, effort_key = f"{role}_THINKING_MODE", f"{role}_REASONING_EFFORT"
    mode = env.get(mode_key, "").strip().lower()
    effort = env.get(effort_key, "").strip().lower()
    if not effort and mode in {"", "default", "none"}:
        return {}
    if "qwen3" in model.casefold() and mode in {"qwen3_on", "qwen3_off"} and not effort:
        return {"chat_template_kwargs": {"enable_thinking": mode == "qwen3_on"}}
    if not _deepseek(model):
        raise ValueError(f"{mode_key} or {effort_key} is incompatible with {role}_MODEL")
    native = mode.removeprefix("deepseek_vllm_")
    if mode and not native:
        raise ValueError(f"{mode_key} requires a value after deepseek_vllm_")
    if effort and native in {"off", "default", "none"}:
        raise ValueError(f"{effort_key} requires thinking to be enabled")
    if native in {"default", "none"}:
        return {}
    template = {"thinking": native != "off"}
    if native not in {"", "on", "off"}:
        template["reasoning_effort"] = _deepseek_effort(native, mode_key)
    if effort:
        template["reasoning_effort"] = _deepseek_effort(effort.removeprefix("deepseek_vllm_"), effort_key)
    return {"chat_template_kwargs": template}


def _contains_credentials(value, secrets: tuple[str, ...]) -> bool:
    if isinstance(value, dict):
        return any(key.casefold() in CREDENTIAL_FIELDS or _contains_credentials(key, secrets)
                   or _contains_credentials(item, secrets) for key, item in value.items())
    if isinstance(value, list):
        return any(_contains_credentials(item, secrets) for item in value)
    return isinstance(value, str) and any(secret in value for secret in secrets)


def _extra_body(env, role: str) -> dict:
    variable = f"{role}_EXTRA_BODY"
    text = env.get(variable, "").strip()
    if not text:
        return {}
    try:
        value = strict_json(text)
    except (ValueError, RecursionError):
        raise ValueError(f"{variable} must be a valid JSON object") from None
    if not isinstance(value, dict):
        raise ValueError(f"{variable} must be a JSON object")
    # The OpenAI SDK merges extra_body into the HTTP request.
    if set(value) == {"extra_body"} and isinstance(value["extra_body"], dict):
        value = value["extra_body"]
    reserved = REQUEST_FIELDS - {"response_format"} if role == "JUDGE" else REQUEST_FIELDS
    if conflicts := reserved.intersection(value):
        raise ValueError(f"{variable} cannot override request fields: {', '.join(sorted(conflicts))}")
    secrets = tuple(key for setting in ("GENERATOR", "JUDGE", "EMBEDDING")
                    if (key := env.get(f"{setting}_API_KEY")) and key not in {"EMPTY", "dummy"})
    if _contains_credentials(value, secrets):
        raise ValueError(f"{variable} must not contain API credentials")
    if not isinstance(value.get("chat_template_kwargs", {}), dict):
        raise ValueError(f"{variable} chat_template_kwargs must be an object")
    return value


def generator_parameters(env, model: str) -> dict:
    if "GENERATOR_EXTRA_BODY" in env:
        return _extra_body(env, "GENERATOR")
    return thinking_parameters(env, "GENERATOR", model)


def _judge_parameters(env, model: str) -> dict:
    variable = "JUDGE_EXTRA_BODY"
    value = _extra_body(env, "JUDGE")
    template = value.get("chat_template_kwargs", {})
    thinking = thinking_parameters(env, "JUDGE", model)
    if thinking and (THINKING_FIELDS.intersection(template) or THINKING_FIELDS.intersection(value)):
        raise ValueError(f"{variable} conflicts with explicit JUDGE thinking settings")
    for key in ("thinking", "enable_thinking"):
        if key in template and type(template[key]) is not bool:
            raise ValueError(f"{variable} chat_template_kwargs.{key} must be a JSON boolean")
    if "reasoning_effort" in template:
        budget = template["reasoning_effort"]
        if type(budget) is not int or not 1 <= budget <= 100 or template.get("thinking") is False:
            raise ValueError(f"{variable} chat_template_kwargs.reasoning_effort requires a budget of 1..100 and thinking enabled")
    if (("qwen3" in model.casefold() and {"thinking", "reasoning_effort"}.intersection(template))
            or (_deepseek(model) and "enable_thinking" in template)
            or ("enable_thinking" in template and {"thinking", "reasoning_effort"}.intersection(template))):
        raise ValueError(f"{variable} has incompatible model-specific thinking fields")
    if thinking:
        value["chat_template_kwargs"] = {**template, **thinking["chat_template_kwargs"]}
    return value


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    max_output_tokens: int
    concurrency: int
    parameters: dict
    response_format: str | None
    context_window: int | None = None
    requests_per_minute: int = 0

    @classmethod
    def from_env(cls, env, role: str, task: str) -> Endpoint:
        judge = role == "JUDGE"
        default_url = (APPLICATION_JUDGE_URL if task == "LegalApplication" else JUDGE_URL) if judge else GENERATOR_URL
        url = api_base_url(env.get(f"{role}_BASE_URL", default_url), f"{role}_BASE_URL")
        model = env.get(f"{role}_MODEL", JUDGE_MODEL if judge else GENERATOR_MODEL).strip()
        if not model:
            raise ValueError(f"{role}_MODEL cannot be blank")
        parameters = _judge_parameters(env, model) if judge else generator_parameters(env, model)
        response_format = None
        if judge:
            template = parameters.get("chat_template_kwargs", {})
            if (task in {"e2e", "ablation"} and model == JUDGE_MODEL
                    and "JUDGE_THINKING_MODE" not in env and "JUDGE_REASONING_EFFORT" not in env
                    and THINKING_FIELDS.isdisjoint(template) and THINKING_FIELDS.isdisjoint(parameters)):
                parameters["chat_template_kwargs"] = {
                    **template, "thinking": True, "reasoning_effort": DEEPSEEK_EFFORTS["xhigh"],
                }
            response_format = env.get("JUDGE_RESPONSE_FORMAT", "").strip()
            if "response_format" in parameters:
                extra_format = parameters.pop("response_format")
                if (not isinstance(extra_format, dict) or set(extra_format) != {"type"}
                        or extra_format["type"] not in ("json_schema", "json_object")):
                    raise ValueError("JUDGE_EXTRA_BODY response_format may select json_schema or json_object")
                if response_format and response_format != extra_format["type"]:
                    raise ValueError("JUDGE_EXTRA_BODY response_format conflicts with JUDGE_RESPONSE_FORMAT")
                response_format = extra_format["type"]
            response_format = response_format or "json_schema"
            if response_format not in {"json_schema", "json_object", "none"}:
                raise ValueError("JUDGE_RESPONSE_FORMAT must be json_schema, json_object or none")
        # LegalApplication originally used one MAX_OUTPUT_TOKENS for both roles.
        token_key = f"{role}_MAX_OUTPUT_TOKENS"
        if task == "LegalApplication" and token_key not in env and env.get("MAX_OUTPUT_TOKENS"):
            token_key = "MAX_OUTPUT_TOKENS"
        token_default = DEFAULT_AGENT_MAX_OUTPUT_TOKENS if task in LEGAL_AGENT_TASKS else DEFAULT_MAX_OUTPUT_TOKENS
        concurrency_default = DEFAULT_AGENT_CONCURRENCY if task in LEGAL_AGENT_TASKS else DEFAULT_CONCURRENCY
        requests_per_minute = (integer(env, "GENERATOR_REQUESTS_PER_MINUTE", 0, minimum=0)
                               if not judge and (task in TEXT_JUDGE_TASKS or task == "RuleRecall") else 0)
        return cls(url, model, api_key(env, role), integer(env, token_key, token_default),
                   integer(env, f"{role}_CONCURRENCY", concurrency_default),
                   parameters, response_format, configured_context_window(env, role), requests_per_minute)

    def request_settings(self) -> dict:
        return {"base_url": self.base_url, "model": self.model, "max_output_tokens": self.max_output_tokens,
                "response_format": self.response_format, "context_window": self.context_window, **self.parameters}


@dataclass(frozen=True)
class JudgeRunConfig:
    task: str
    benchmark_root: Path
    project_root: Path
    input_path: Path
    output_dir: Path
    generation_path: Path | None
    run_id: str
    mode: str
    resume: bool
    limit: int | None
    expected_count: int | None
    batch_size: int
    generator: Endpoint | None
    judge: Endpoint | None
    api_timeout: float
    api_max_retries: int
    judge_json_retries: int
    retry_backoff: float

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_id

    @classmethod
    def from_env(cls, task: str, dataset: str, env=None, *, strategy: str | None = None) -> JudgeRunConfig:
        env = os.environ if env is None else env
        benchmark, project, input_path, output = task_paths(env, task, dataset, strategy)
        mode = env.get("MODE", "full")
        if mode == "rejudge":
            mode = "judge-only"
        modes = {"full", "judge-only", "validate-only"}
        if task in TEXT_JUDGE_TASKS or task == "ablation":
            modes.add("generate-only")
        if mode not in modes:
            raise ValueError(f"MODE must be one of: {', '.join(sorted(modes))} (rejudge aliases judge-only)")
        resume = flag(env, "RESUME")
        origin = env.get("GENERATION_JSONL") if mode == "judge-only" else None
        if mode == "judge-only" and not origin:
            raise ValueError("MODE=judge-only requires GENERATION_JSONL")
        minimum = 0 if task == "LegalApplication" else 1
        limit = (None if env.get("LIMIT", "all").strip().lower() in {"", "all", "none"}
                 else integer(env, "LIMIT", 1, minimum=minimum))
        return cls(
            task, benchmark, project, input_path, output, Path(origin).resolve() if origin else None,
            run_identifier(env, resume), mode, resume, limit,
            integer(env, "EXPECTED_COUNT", 1) if env.get("EXPECTED_COUNT") else None,
            integer(env, "BATCH_SIZE", DEFAULT_AGENT_BATCH_SIZE if task in LEGAL_AGENT_TASKS else DEFAULT_BATCH_SIZE),
            Endpoint.from_env(env, "GENERATOR", task) if mode in {"full", "generate-only"} else None,
            Endpoint.from_env(env, "JUDGE", task) if mode in {"full", "judge-only"} else None,
            seconds(env, "API_TIMEOUT_SECONDS", 600 if task in {"e2e", "ablation"} else 1800),
            integer(env, "API_MAX_RETRIES", 3, minimum=0),
            integer(env, "JUDGE_JSON_RETRIES", 5, minimum=0),
            seconds(env, "RETRY_BACKOFF_SECONDS", 2, zero_allowed=True),
        )

    def retry_settings(self) -> dict:
        return {"api_timeout_seconds": self.api_timeout, "api_max_retries": self.api_max_retries,
                "judge_json_retries": self.judge_json_retries, "retry_backoff_seconds": self.retry_backoff}
