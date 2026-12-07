"""Shared tool dispatch and conversation handling for the two legal agents."""

from __future__ import annotations

import json
import time
from collections import Counter

from shared.evaluation.api import RequestFailure, TOKEN_FIELDS, redact
from shared.evaluation.storage import strict_json

from .harness import tool_metrics

_RETRIEVAL_TOOLS = {"search_legal_rules", "get_legal_rule", "check_validity", "check_relationship"}
_TOOL_FILE_FIELDS = {"create_file": ("path", "content"), "append_file": ("path", "content"), "read_file": ("path",)}


def dispatch_calls(session, calls, step, keys, trace, messages) -> None:
    for call in calls:
        function = call["function"]
        action = function["name"]
        started = time.monotonic()
        try:
            arguments = strict_json(function["arguments"])
            if action not in session.allowed_tools or not isinstance(arguments, dict):
                raise ValueError("Unknown tool or invalid arguments")
            if session.submitted is not None:
                raise ValueError("Task has already been submitted")
            for field in _TOOL_FILE_FIELDS.get(action, ()):
                if isinstance(arguments.get(field), str):
                    arguments[field] = redact(arguments[field], keys)
            observation = session.dispatch(action, arguments)
        except RequestFailure as exc:
            observation = {"error": redact(str(exc), keys), "error_type": exc.kind}
        except Exception as exc:
            observation = {"error": redact(f"{type(exc).__name__}: {exc}", keys)}
        trace.append({"step": step, "call_id": call["id"], "action": action, "tool_called": True,
                      "observation": observation, "latency_seconds": time.monotonic() - started})
        messages.append({"role": "tool", "tool_call_id": call["id"],
                         "content": json.dumps(observation, ensure_ascii=False, allow_nan=False)})


def response_token_count(usage: dict) -> int:
    return max(usage.get("total_tokens", 0), usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0))


def session_metrics(trace, calls, llm_steps: int, started: float) -> dict:
    return {
        **tool_metrics(trace), "llm_steps": llm_steps,
        "tool_counts": dict(Counter(row["action"] for row in trace)),
        "retrieval_errors": sum(row["action"] in _RETRIEVAL_TOOLS and "error" in row["observation"] for row in trace),
        "latency_seconds": time.monotonic() - started,
        "token_usage": {key: sum(call.get("usage", {}).get(key, 0) for call in calls) for key in TOKEN_FIELDS},
    }


def conversation_log(messages, tools, trace, *, save_reasoning: bool) -> dict:
    if not save_reasoning:
        messages = [{key: value for key, value in message.items() if key != "reasoning_content"} for message in messages]
    return {"messages": messages, "tools": tools, "tool_trace": trace}
