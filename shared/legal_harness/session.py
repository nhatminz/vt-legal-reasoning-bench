"""Shared tool dispatch and conversation handling for the two legal agents."""

from __future__ import annotations

import time
from collections import Counter

from shared.evaluation.api import RequestFailure, TOKEN_FIELDS, redact
from shared.evaluation.storage import strict_json

from .chat import TokenCountError
from .context_management import AuxiliaryModelError, ContextBudgetError
from .harness import tool_metrics

_RETRIEVAL_TOOLS = {"search_legal_rules", "get_legal_rule", "check_validity", "check_relationship"}
_TOOL_FILE_FIELDS = {"create_file": ("path", "content"), "append_file": ("path", "content"), "read_file": ("path",)}
CONTEXT_COUNTERS = ("llm_requests", "chunk_scoring_calls", "compactions", "compaction_calls")


def dispatch_calls(session, calls, step, keys, trace, context) -> None:
    for index, call in enumerate(calls):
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
        if action == "get_legal_rule":
            try:
                observation = context.score_large_document(observation, step=step, call_id=call["id"])
            except (ContextBudgetError, AuxiliaryModelError, TokenCountError) as exc:
                failure = {"error": redact(str(exc), keys), "error_type": context_error_status(exc)}
                _record_tool(trace, context, step, call, failure, started)
                for skipped in calls[index + 1:]:
                    context.append_tool_result(skipped["id"], {"error": "Skipped after context handling failed"})
                raise
        _record_tool(trace, context, step, call, observation, started)


def _record_tool(trace, context, step, call, observation, started):
    trace.append({"step": step, "call_id": call["id"], "action": call["function"]["name"], "tool_called": True,
                  "observation": observation, "latency_seconds": time.monotonic() - started})
    context.append_tool_result(call["id"], observation)


def context_error_status(exc):
    if isinstance(exc, TokenCountError):
        return "token_count_error"
    return "context_error" if isinstance(exc, ContextBudgetError) else "auxiliary_error"


def session_metrics(trace, context, llm_steps: int, started: float) -> dict:
    return {
        **tool_metrics(trace), "llm_steps": llm_steps,
        "llm_requests": len(context.requests), "compactions": len(context.compactions),
        "compaction_calls": sum(call["kind"] == "compaction" for call in context.requests),
        "chunk_scoring_calls": sum(call["kind"].startswith("chunk_scoring") for call in context.requests),
        "tool_counts": dict(Counter(row["action"] for row in trace)),
        "retrieval_errors": sum(row["action"] in _RETRIEVAL_TOOLS and "error" in row["observation"] for row in trace),
        "latency_seconds": time.monotonic() - started,
        "token_usage": {key: sum(call.get("usage", {}).get(key, 0) for call in context.requests) for key in TOKEN_FIELDS},
    }


def conversation_log(context, trace) -> dict:
    messages = context.audit
    if not context.save_reasoning:
        messages = [{key: value for key, value in message.items() if key != "reasoning_content"} for message in messages]
    return {"messages": messages, "tools": context.tools, "tool_trace": trace,
            "compactions": context.compactions, "document_scoring": context.document_scoring}
