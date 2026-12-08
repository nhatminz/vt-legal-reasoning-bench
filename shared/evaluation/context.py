"""Context limits advertised by the configured chat endpoints."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace

import httpx

_WINDOW_FIELDS = ("max_model_len", "context_window", "context_length", "max_context_length")
_LIMIT = re.compile(r"maximum (?:model )?context (?:length|window)(?: is| of|:)?\s+(\d[\d,]*)\s+tokens", re.I)
_PROMPT = re.compile(r"(\d[\d,]*)\s+(?:input tokens|prompt tokens|tokens in the input|in the messages)\b", re.I)


async def _read_models(endpoint, timeout: float, transport):
    url = endpoint.base_url + "/models"
    headers = {"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else {}
    if transport is None:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            return await client.get(url, headers=headers)
    request = httpx.Request("GET", url, headers=headers)
    response = await transport.handle_async_request(request)
    response.request = request
    try:
        await response.aread()
        return response
    finally:
        await response.aclose()


async def _resolve_endpoint(endpoint, timeout: float, transport):
    if endpoint.context_window is not None:
        return endpoint
    try:
        response = await asyncio.wait_for(_read_models(endpoint, timeout, transport), timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError, asyncio.TimeoutError, RecursionError):
        return endpoint
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return endpoint
    matches = [model for model in models if isinstance(model, dict) and model.get("id") == endpoint.model]
    if len(matches) == 1:
        for field in _WINDOW_FIELDS:
            value = matches[0].get(field)
            if type(value) is int and value >= 2:
                return replace(endpoint, context_window=value)
    return endpoint


async def resolve_contexts(config, *, generator_transport=None, judge_transport=None):
    endpoints = {
        role: (endpoint, transport)
        for role, transport in (("generator", generator_transport), ("judge", judge_transport))
        if (endpoint := getattr(config, role, None)) is not None
    }
    if not endpoints:
        return config
    results = await asyncio.gather(*(
        _resolve_endpoint(endpoint, min(config.api_timeout, 5.0), transport)
        for endpoint, transport in endpoints.values()
    ))
    return replace(config, **dict(zip(endpoints, results)))


def log_contexts(config, logger) -> None:
    for role in ("generator", "judge"):
        if (endpoint := getattr(config, role, None)) is not None:
            logger.info("Model context role=%s context_window=%s", role,
                        endpoint.context_window or "unavailable from /models (server validation applies)")


def output_token_budget(max_tokens: int, context_window: int | None) -> int:
    return max_tokens if context_window is None else min(max_tokens, context_window - 1)


def retry_output_budget(message: str, requested: int, context_window: int | None) -> int | None:
    """Use the exact rendered prompt length from a rejected request, without shortening its input."""
    limit_match, prompt_match = _LIMIT.search(message), _PROMPT.search(message)
    if prompt_match is None or (limit_match is None and context_window is None):
        return None
    prompt_tokens = int(prompt_match[1].replace(",", ""))
    limit = int(limit_match[1].replace(",", "")) if limit_match else context_window
    if context_window is not None:
        limit = min(limit, context_window)
    remaining = limit - prompt_tokens
    return remaining if 0 < remaining < requested else None


def context_overflow_message(usage: dict, context_window: int | None) -> str | None:
    if context_window is None:
        return None
    total = max(usage.get("total_tokens", 0), usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0))
    if total > context_window:
        return f"Reported tokens exceeded CONTEXT_WINDOW ({total} > {context_window})"
    return None
