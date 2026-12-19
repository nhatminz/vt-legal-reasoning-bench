from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from importlib.resources import files
from math import isfinite
from uuid import uuid4

import httpx

from .config import Config
from .parsing import NON_ANSWER_FINISH_REASONS, TRUNCATED_FINISH_REASONS
from shared.evaluation.context import context_overflow_message, output_token_budget, retry_output_budget
from shared.evaluation.storage import strict_json

_CONTEXT_ERROR = re.compile(
    r"context[_ -](?:length[_ -]exceeded|window)|maximum (?:model )?context|"
    r"max(?:imum)?[_ ]model[_ ](?:len|length)|input (?:is )?too long|prompt (?:is )?too long|"
    r"input[_ -](?:length[_ -]exceeded|too[_ -]long)|sequence length.*exceed|"
    r"(?:context|prompt|input).{0,80}(?:exceeds|exceeded).{0,80}(?:limit|tokens|length)",
    re.IGNORECASE,
)
_FINISH_REASONS = frozenset({"stop", None}) | TRUNCATED_FINISH_REASONS | NON_ANSWER_FINISH_REASONS
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "cached_tokens")


def system_prompt() -> str:
    return files(__package__).joinpath("prompts", "evaluate_model.txt").read_text("utf-8").strip()


class TechnicalFailure(Exception):
    def __init__(self, kind: str, message: str, attempts: list[dict], raw_final_response: str | None = None):
        super().__init__(message)
        self.kind = kind
        self.attempts = attempts
        self.raw_final_response = raw_final_response


class InvalidCompletion(ValueError):
    def __init__(self, message: str, raw_final: str | None = None):
        super().__init__(message)
        self.raw_final = raw_final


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
    return max(0.0, delay) if isfinite(delay) else 0.0


def _usage(envelope: dict) -> dict:
    raw = envelope.get("usage")
    if not isinstance(raw, dict):
        return {}
    values = {key: raw[key] for key in TOKEN_FIELDS if type(raw.get(key)) is int and raw[key] >= 0}
    for container, key in (("completion_tokens_details", "reasoning_tokens"), ("prompt_tokens_details", "cached_tokens")):
        details = raw.get(container)
        if isinstance(details, dict) and type(details.get(key)) is int and details[key] >= 0:
            values[key] = details[key]
    return values


class ChatClient:
    def __init__(self, config: Config, prompt: str, logger: logging.Logger, transport=None):
        assert config.generator is not None
        self.config = config
        self.endpoint = config.generator
        self.prompt = prompt
        self.logger = logger
        self._request_interval = 60.0 / config.requests_per_minute if config.requests_per_minute else 0.0
        self._request_lock = asyncio.Lock()
        self._next_request_at = 0.0
        self.http = httpx.AsyncClient(
            timeout=config.api_timeout, transport=transport, trust_env=False,
            limits=httpx.Limits(max_connections=config.concurrency, max_keepalive_connections=config.concurrency),
        )

    async def __aenter__(self) -> ChatClient:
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

    def _redact(self, text: str) -> str:
        key = self.endpoint.api_key
        if key and key != "EMPTY":
            text = text.replace(key, "[redacted]")
        return re.sub(r"(?i)\bbearer\s+[^\s,;\"']+", "Bearer [redacted]", text)

    def _identifier(self, value) -> str | None:
        return self._redact(value)[:500] if isinstance(value, str) else None

    def _error_details(self, response: httpx.Response) -> dict[str, str]:
        try:
            body = response.json()
        except (ValueError, RecursionError):
            body = response.text if response.headers.get("content-type", "").startswith("text/plain") else {}
        error = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(error, str):
            error = {"message": error}
        if not isinstance(error, dict):
            return {}
        details = {}
        for key in ("type", "code", "message", "detail"):
            value = error.get(key)
            if isinstance(value, str) or type(value) is int:
                details[key] = " ".join(self._redact(str(value)).split())
        return details

    def _completion(self, response: httpx.Response, attempt: dict) -> dict:
        try:
            envelope = strict_json(response.content.decode("utf-8"))
            choices = envelope["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError
            choice = choices[0]
            message = choice["message"]
            if not isinstance(message, dict):
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError):
            raise InvalidCompletion("malformed Chat Completions envelope") from None

        finish = choice.get("finish_reason")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise InvalidCompletion("message.content must be a string or null")
        raw_final = self._redact(content) if isinstance(content, str) else None
        if finish is not None and not isinstance(finish, str):
            raise InvalidCompletion("invalid finish_reason in Chat Completions envelope", raw_final)
        if finish not in _FINISH_REASONS:
            raise InvalidCompletion("unsupported finish_reason in Chat Completions envelope", raw_final)
        if ("content" not in message and "reasoning_content" not in message and "refusal" not in message
                and finish not in TRUNCATED_FINISH_REASONS and finish not in NON_ANSWER_FINISH_REASONS):
            raise InvalidCompletion("missing message.content in Chat Completions envelope")

        attempt["finish_reason"] = finish
        attempt["usage"] = _usage(envelope)
        result = {
            "raw_final_response": raw_final, "finish_reason": finish, "usage": attempt["usage"],
            "completion_id": self._identifier(envelope.get("id")),
            "response_model": self._identifier(envelope.get("model")),
        }
        reasoning = message.get("reasoning_content")
        if self.config.save_reasoning and isinstance(reasoning, str):
            result["reasoning_content"] = self._redact(reasoning)
        return result

    async def request(self, sample_id: str, user_payload: str) -> dict:
        settings = self.endpoint.request_settings()
        url = settings.pop("base_url") + "/chat/completions"
        window = settings.pop("context_window")
        settings["max_tokens"] = output_token_budget(settings["max_tokens"], window)
        body = {**settings, "messages": [
            {"role": "system", "content": self.prompt}, {"role": "user", "content": user_payload},
        ]}
        attempts = []
        started = time.monotonic()
        transient_retries = 0
        adjusted = False
        while True:
            await self._wait_for_request_slot()
            request_id = uuid4().hex
            headers = {"X-Request-ID": request_id}
            if self.endpoint.api_key:
                headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
            attempt = {"attempt": len(attempts) + 1, "request_id": request_id, "max_tokens": body["max_tokens"]}
            attempts.append(attempt)
            attempt_started = time.monotonic()
            self.logger.info("Request sample=%r request_id=%s attempt=%d", sample_id, request_id, attempt["attempt"])
            try:
                response = await self.http.post(url, json=body, headers=headers)
                attempt["status_code"] = response.status_code
                attempt["server_request_id"] = self._identifier(
                    response.headers.get("x-request-id") or response.headers.get("request-id")
                )
                if response.is_success:
                    try:
                        result = self._completion(response, attempt)
                    except InvalidCompletion as exc:
                        attempt.update(error_type="malformed_envelope", error=str(exc))
                        raise TechnicalFailure("malformed_envelope", str(exc), attempts, exc.raw_final) from None
                    if overflow := context_overflow_message(attempt["usage"], window):
                        attempt.update(error_type="context_overflow", error=overflow)
                        raise TechnicalFailure("context_overflow", overflow, attempts)
                    return {
                        **result, "request_id": request_id, "server_request_id": attempt["server_request_id"],
                        "retry_count": len(attempts) - 1, "attempts": attempts, "latency_seconds": time.monotonic() - started,
                    }

                status = response.status_code
                details = self._error_details(response)
                attempt["server_error"] = {key: value[:500] for key, value in details.items()}
                context_error = bool(_CONTEXT_ERROR.search(" ".join(details.values())))
                kind = "context_overflow" if context_error else "http_error"
                detail = f"HTTP {status}"
                if details.get("message") or details.get("detail"):
                    detail += f" ({(details.get('message') or details['detail'])[:500]})"
                retryable = not context_error and (status in {408, 429} or 500 <= status <= 599)
                retry_after = retry_after_seconds(response.headers.get("retry-after")) if retryable else 0.0
            except httpx.TransportError as exc:
                kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "transport_error"
                detail = type(exc).__name__
                retryable, retry_after = True, 0.0
            except httpx.DecodingError:
                kind, detail = "malformed_envelope", "unreadable HTTP response body"
                retryable, retry_after = False, 0.0
            finally:
                attempt["latency_seconds"] = time.monotonic() - attempt_started

            attempt.update(error_type=kind, error=detail)
            if not adjusted and kind == "context_overflow" and attempt.get("status_code") in {400, 413, 422}:
                budget = retry_output_budget(detail, body["max_tokens"], window)
                if budget is not None:
                    attempt["retry_max_tokens"] = budget
                    body["max_tokens"] = budget
                    adjusted = True
                    continue
            if not retryable or transient_retries == self.config.api_max_retries:
                raise TechnicalFailure(kind, detail, attempts)
            delay = max(retry_after, min(60.0, self.config.retry_backoff * 2 ** min(transient_retries, 30)))
            delay += random.uniform(0, min(delay / 4, 1.0))
            attempt["retry_delay_seconds"] = delay
            transient_retries += 1
            self.logger.warning("Retry sample=%r request_id=%s type=%s delay=%.2fs", sample_id, request_id, kind, delay)
            await asyncio.sleep(delay)
