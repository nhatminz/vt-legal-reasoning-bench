from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from uuid import uuid4

import httpx

from .config import Endpoint, JudgeRunConfig
from .context import context_overflow_message, output_token_budget, retry_output_budget
from .storage import strict_json
from .validation import JudgeRepair, JudgeValidationError

TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "cached_tokens")
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})
_CONTEXT_ERROR = re.compile(
    r"context[_ -](?:length[_ -]exceeded|window)|maximum (?:model )?context|"
    r"max(?:imum)?[_ ]model[_ ](?:len|length)|input (?:is )?too long|prompt (?:is )?too long|"
    r"input[_ -](?:length[_ -]exceeded|too[_ -]long)|sequence length.*exceed|"
    r"(?:context|prompt|input).{0,80}(?:exceeds|exceeded).{0,80}(?:limit|tokens|length)",
    re.IGNORECASE,
)
_BEARER = re.compile(r"(?i)\bbearer\s+[^\s,;\"']+")
_SECRET_FIELDS = {"api_key", "authorization", "access_token", "password"}


def redact(text: str, keys: tuple[str, ...]) -> str:
    for key in sorted(set(keys) - {"", "EMPTY", "dummy"}, key=len, reverse=True):
        text = text.replace(key, "[redacted]")
    return _BEARER.sub("Bearer [redacted]", text)


def redact_json(value, keys: tuple[str, ...]):
    if isinstance(value, str):
        return redact(value, keys)
    if isinstance(value, dict):
        return {redact(key, keys): ("[redacted]" if key.casefold() in _SECRET_FIELDS else redact_json(item, keys))
                for key, item in value.items()}
    if isinstance(value, list):
        return [redact_json(item, keys) for item in value]
    return value


def response_usage(envelope: dict) -> dict:
    raw = envelope.get("usage")
    if not isinstance(raw, dict):
        return {}
    values = {key: raw[key] for key in TOKEN_FIELDS if type(raw.get(key)) is int and raw[key] >= 0}
    for container, key in (("completion_tokens_details", "reasoning_tokens"), ("prompt_tokens_details", "cached_tokens")):
        details = raw.get(container)
        if isinstance(details, dict) and type(details.get(key)) is int and details[key] >= 0:
            values[key] = details[key]
    return values


def server_error_details(text: str, keys: tuple[str, ...]) -> dict[str, str]:
    try:
        payload = strict_json(text)
    except (ValueError, RecursionError):
        payload = text
    raw = payload.get("error", payload) if isinstance(payload, dict) else payload
    if isinstance(raw, str):
        raw = {"message": raw}
    if not isinstance(raw, dict):
        return {}
    detail = raw.get("detail")
    if isinstance(detail, str):
        raw = {**raw, "message": raw.get("message") or detail}
    elif isinstance(detail, list) and detail and isinstance(detail[0], dict):
        raw = {**raw, "message": raw.get("message") or detail[0].get("msg")}
    return {field: " ".join(redact(str(value), keys).split())[:1000]
            for field in ("message", "type", "code", "param")
            if type(value := raw.get(field)) in {str, int}}


def http_failure(status: int, details: dict[str, str]) -> tuple[str, str, bool]:
    context = bool(_CONTEXT_ERROR.search(" ".join(details.values())))
    kind = "context_overflow" if context else "http_error"
    retryable = not context and (status in {408, 409, 429} or 500 <= status <= 599)
    message = f"HTTP {status}"
    if details.get("message"):
        message += f" ({details['message']})"
    return kind, message, retryable


def retry_after_seconds(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        delay = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            delay = (date - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, OverflowError, TypeError):
            return 0.0
    return min(60.0, max(0.0, delay)) if isfinite(delay) else 0.0


def retry_delay(backoff: float, attempt: int, retry_after: str | None = None) -> float:
    delay = max(retry_after_seconds(retry_after), min(60.0, backoff * 2 ** min(attempt, 30)))
    return delay + random.uniform(0, min(delay / 4, 1.0))


def completion_message(envelope) -> tuple[dict, str | None]:
    if isinstance(envelope, dict):
        choices = envelope.get("choices")
        if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
            choice = choices[0]
            message, finish = choice.get("message"), choice.get("finish_reason")
            if isinstance(message, dict) and (finish is None or isinstance(finish, str)):
                return message, finish
    raise ValueError("Malformed Chat Completions envelope")


class RequestFailure(RuntimeError):
    def __init__(self, kind: str, message: str, calls: list[dict], failure_type: str = "technical"):
        super().__init__(message)
        self.kind = kind
        self.calls = calls
        self.failure_type = failure_type

    def __reduce__(self):
        return type(self), (self.kind, str(self), self.calls, self.failure_type)


class EvaluationClient:
    """Async OpenAI-compatible client for text generation and structured Judge calls."""

    def __init__(self, config: JudgeRunConfig, endpoint: Endpoint, stage: str, logger: logging.Logger,
                 transport=None, *, extra_redaction_keys: tuple[str, ...] = ()):
        self.config = config
        self.endpoint = endpoint
        self.stage = stage
        self.logger = logger
        self._request_interval = 60.0 / endpoint.requests_per_minute if endpoint.requests_per_minute else 0.0
        self._request_lock = asyncio.Lock()
        self._next_request_at = 0.0
        self.keys = (*extra_redaction_keys,
                     *(item.api_key for item in (config.generator, config.judge) if item is not None))
        self.http = httpx.AsyncClient(
            timeout=config.api_timeout, transport=transport, trust_env=False,
            limits=httpx.Limits(max_connections=endpoint.concurrency, max_keepalive_connections=endpoint.concurrency),
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.http.aclose()

    async def _wait_for_request_slot(self) -> None:
        if not self._request_interval:
            return
        async with self._request_lock:
            delay = self._next_request_at - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._next_request_at = time.monotonic() + self._request_interval

    def _body(self, messages: list[dict], schema: dict | None, schema_name: str | None) -> dict:
        body = {
            "model": self.endpoint.model, "stream": False,
            "max_tokens": output_token_budget(self.endpoint.max_output_tokens, self.endpoint.context_window),
            **self.endpoint.parameters, "messages": messages,
        }
        if schema is not None and self.endpoint.response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        elif schema is not None and self.endpoint.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        return body

    async def _post(self, sample_id: str, body: dict, calls: list[dict]) -> tuple[str | None, dict]:
        attempt, transient_retries = 0, 0
        adjusted = False
        while True:
            await self._wait_for_request_slot()
            attempt += 1
            request_id = uuid4().hex
            call = {"request_id": request_id, "stage": self.stage, "attempt": attempt,
                    "max_tokens": body["max_tokens"]}
            calls.append(call)
            start = time.monotonic()
            retry_after = None
            headers = {"X-Request-ID": request_id}
            if self.endpoint.api_key:
                headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
            self.logger.info("API call stage=%s id=%r request=%s attempt=%d",
                             self.stage, sample_id, request_id, attempt)
            try:
                response = await self.http.post(self.endpoint.base_url + "/chat/completions", json=body,
                                                headers=headers)
                call["status_code"] = response.status_code
                server_id = response.headers.get("x-request-id") or response.headers.get("request-id")
                if server_id:
                    call["server_request_id"] = redact(server_id, self.keys)
                if response.is_success:
                    try:
                        envelope = strict_json(response.content.decode("utf-8"))
                        message, finish = completion_message(envelope)
                        content = message.get("content")
                        has_message = {"content", "reasoning_content", "reasoning", "refusal"}.intersection(message)
                        if ((content is not None and not isinstance(content, str))
                                or (not has_message and finish in {None, "stop"})):
                            raise ValueError("Invalid Chat Completions message.content")
                        if content is not None:
                            content.encode("utf-8")
                        call.update(finish_reason=finish, usage=response_usage(envelope))
                        if overflow := context_overflow_message(call["usage"], self.endpoint.context_window):
                            call.update(error_type="context_overflow", error=overflow)
                            raise RequestFailure("context_overflow", overflow, calls)
                        for field in ("id", "model"):
                            if isinstance(envelope.get(field), str):
                                call[f"response_{field}"] = redact(envelope[field], self.keys)
                        return redact(content, self.keys) if content is not None else None, call
                    except (ValueError, RecursionError) as exc:
                        kind, message, retryable = "malformed_envelope", str(exc), True
                        call["raw_response"] = redact(response.text, self.keys)
                else:
                    details = server_error_details(response.text, self.keys)
                    call["server_error"] = details
                    kind, message, retryable = http_failure(response.status_code, details)
                    retry_after = response.headers.get("retry-after")
            except httpx.TransportError as exc:
                kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "transport_error"
                message, retryable = type(exc).__name__, True
            except httpx.DecodingError:
                kind, message, retryable = "malformed_envelope", "Unreadable HTTP response body", True
            finally:
                call["latency_seconds"] = time.monotonic() - start

            message = redact(message, self.keys)
            call.update(error_type=kind, error=message)
            self.logger.warning("API failure stage=%s id=%r request=%s type=%s error=%s",
                                self.stage, sample_id, request_id, kind, message)
            if not adjusted and kind == "context_overflow" and call.get("status_code") in {400, 413, 422}:
                budget = retry_output_budget(message, body["max_tokens"], self.endpoint.context_window)
                if budget is not None:
                    call["retry_max_tokens"] = budget
                    body = {**body, "max_tokens": budget}
                    adjusted = True
                    continue
            if not retryable or transient_retries == self.config.api_max_retries:
                raise RequestFailure(kind, message, calls)
            delay = retry_delay(self.config.retry_backoff, transient_retries, retry_after)
            call["retry_delay_seconds"] = delay
            transient_retries += 1
            await asyncio.sleep(delay)

    async def request(self, sample_id: str, make_messages, *, schema: dict | None = None,
                      schema_name: str | None = None, parse=None, detailed_repair: bool = False):
        calls = []
        repair = None
        attempts = self.config.judge_json_retries + 1 if parse is not None else 1
        for index in range(attempts):
            content, call = await self._post(sample_id, self._body(make_messages(repair), schema, schema_name), calls)
            finish = call["finish_reason"]
            errors = []
            if finish in TRUNCATED_FINISH_REASONS:
                kind, message = "output_budget_failure", "Completion reached the output token budget"
            elif finish not in {"stop", None}:
                kind, message = "incomplete_response", f"Incomplete completion (finish_reason={finish})"
            elif not content or not content.strip():
                kind, message = "empty_answer", "Missing final message.content"
            elif parse is None:
                return content, None, calls
            else:
                try:
                    return content, parse(content), calls
                except JudgeValidationError as exc:
                    kind, message = exc.kind, str(exc)
                    errors = redact_json(exc.errors, self.keys)
                    if exc.recovery is not None:
                        call["validation_recovery"] = redact_json(exc.recovery, self.keys)
                except (ValueError, RecursionError) as exc:
                    kind, message = "invalid_judge_json", str(exc)

            message = redact(message, self.keys)
            call.update(error_type=kind, error=message, raw_response=content)
            if errors:
                call["validation_errors"] = errors
            if parse is None:
                raise RequestFailure(kind, message, calls, failure_type="model")
            self.logger.warning("Judge validation failed id=%r request=%s type=%s details=%s",
                                sample_id, call["request_id"], kind, message)
            repair = JudgeRepair(content, kind, errors or [{"reason": message}]) if detailed_repair else message
            if index + 1 < attempts:
                await asyncio.sleep(retry_delay(self.config.retry_backoff, index))
        raise RequestFailure(kind, f"Judge exhausted structured output attempts: {message}", calls)
