"""Shared tool dispatch and conversation handling for the two legal agents."""

from __future__ import annotations

import time
from collections import Counter

from shared.evaluation.api import RequestFailure, TOKEN_FIELDS, redact
from shared.evaluation.storage import strict_json

from .chat import TokenCountError
from .context_management import AuxiliaryModelError, ContextBudgetError
from .harness import RETRIEVAL_TOOLS, ToolArgumentError, tool_metrics

_TOOL_FILE_FIELDS = {"create_file": ("path", "content"), "append_file": ("path", "content"), "read_file": ("path",)}
CONTEXT_COUNTERS = ("llm_requests", "chunk_scoring_calls", "compactions", "compaction_calls", "repair_calls")


def dispatch_calls(session, calls, step, keys, trace, context, *, allowed_tools=None, fail_on_retrieval_error=True) -> None:
    for index, call in enumerate(calls):
        function = call["function"]
        action = function["name"]
        started = time.monotonic()
        if allowed_tools is not None and action not in allowed_tools:
            detail = "Công cụ này không khả dụng ở lượt hiện tại."
            if action in RETRIEVAL_TOOLS and context.irac_stage != "R":
                detail = "Chỉ R được tra cứu luật trực tiếp. Dùng ask_irac để hỏi R nếu còn ngân sách công cụ."
            _record_tool(trace, context, step, call, {"error": detail, "error_type": "tool_not_allowed"}, started)
            continue
        try:
            arguments = _tool_arguments(session, function)
            for field in _TOOL_FILE_FIELDS.get(action, ()):
                if isinstance(arguments.get(field), str):
                    arguments[field] = redact(arguments[field], keys)
            observation = session.dispatch(action, arguments)
        except ToolArgumentError as exc:
            detail = redact(str(exc), keys)
            observation = ({"error": f"ValueError: {detail}"} if allowed_tools is None or not fail_on_retrieval_error
                           else {"error": detail, "error_type": "invalid_tool_arguments"})
        except Exception as exc:
            if isinstance(exc, RequestFailure):
                observation = {"error": redact(str(exc), keys), "error_type": exc.kind}
            else:
                observation = {"error": redact(f"{type(exc).__name__}: {exc}", keys)}
            if allowed_tools is not None and fail_on_retrieval_error and action in RETRIEVAL_TOOLS:
                attempts = exc.calls if isinstance(exc, RequestFailure) else []
                cause = observation.get("error_type", type(exc).__name__)
                detail = f"{action} failed ({cause}): {observation['error']}"
                _record_tool(trace, context, step, call,
                             {**observation, "failure_type": "technical", "attempts": attempts}, started)
                _skip_calls(calls[index + 1:], context, "Skipped after a retrieval infrastructure failure")
                raise RequestFailure("retrieval_error", detail, attempts) from exc
        source = None
        if action == "get_legal_rule":
            if context.irac_stage == "R" and "full_content" in observation:
                source = observation
            try:
                observation = context.score_large_document(observation, step=step, call_id=call["id"])
            except (ContextBudgetError, AuxiliaryModelError, TokenCountError) as exc:
                failure = {"error": redact(str(exc), keys), "error_type": context_error_status(exc)}
                _record_tool(trace, context, step, call, failure, started, source=source)
                _skip_calls(calls[index + 1:], context, "Skipped after context handling failed")
                raise
        _record_tool(trace, context, step, call, observation, started,
                     source=source if source is not observation else None)


def _tool_arguments(session, function):
    try:
        arguments = strict_json(function["arguments"])
    except (ValueError, RecursionError) as exc:
        raise ToolArgumentError(str(exc)) from exc
    if function["name"] not in session.allowed_tools or not isinstance(arguments, dict):
        raise ToolArgumentError("Unknown tool or invalid arguments")
    if session.submitted is not None:
        raise ToolArgumentError("Task has already been submitted")
    return arguments


def _skip_calls(calls, context, reason):
    for call in calls:
        context.append_tool_result(call["id"], {"error": reason})


def _record_tool(trace, context, step, call, observation, started, *, source=None):
    record = {"step": step, "call_id": call["id"], "action": call["function"]["name"], "tool_called": True,
              "observation": observation, "latency_seconds": time.monotonic() - started}
    if context.irac_stage is not None:
        record["irac_stage"] = context.irac_stage
    if source is not None:
        record["source_observation"] = source
    trace.append(record)
    context.append_tool_result(call["id"], observation)


def context_error_status(exc):
    if isinstance(exc, TokenCountError):
        return "token_count_error"
    return "context_error" if isinstance(exc, ContextBudgetError) else "auxiliary_error"


def session_metrics(trace, context, llm_steps: int, started: float) -> dict:
    return {
        **tool_metrics(trace), "llm_steps": llm_steps,
        "llm_requests": len(context.requests), "compactions": len(context.compactions),
        "compaction_calls": sum(call["kind"].startswith("compaction") for call in context.requests),
        "repair_calls": sum("repair_reason" in call for call in context.requests),
        "chunk_scoring_calls": sum(call["kind"].startswith("chunk_scoring") for call in context.requests),
        "tool_counts": dict(Counter(row["action"] for row in trace)),
        "retrieval_errors": sum(row["action"] in RETRIEVAL_TOOLS and "error" in row["observation"] for row in trace),
        "latency_seconds": time.monotonic() - started,
        "token_usage": {key: sum(call.get("usage", {}).get(key, 0) for call in context.requests) for key in TOKEN_FIELDS},
    }


def conversation_log(context, trace) -> dict:
    messages = context.audit
    if not context.save_reasoning:
        messages = [{key: value for key, value in message.items() if key != "reasoning_content"} for message in messages]
    result = {"messages": messages, "tools": context.tools, "tool_trace": trace,
              "compactions": context.compactions, "document_scoring": context.document_scoring}
    if context.private_stage_messages:
        key = "shared_stage_message_indices" if context.shared_irac_context else "private_stage_message_indices"
        result[key] = context.private_stage_messages
    return result
