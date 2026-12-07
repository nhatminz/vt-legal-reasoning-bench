"""Lebench's native-tool conclusion loop, isolated from dataset records and grading."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

from shared.evaluation.api import RequestFailure, TOKEN_FIELDS, TRUNCATED_FINISH_REASONS, redact, redact_json
from shared.evaluation.storage import strict_json
from shared.legal_harness.chat import CONCLUSION_TOOLS
from shared.legal_harness.harness import CONCLUSION_TOOL_NAMES, ToolSession, tool_metrics

_RETRIEVAL_TOOLS = {"search_legal_rules", "get_legal_rule", "check_validity", "check_relationship"}
_TOOL_FILE_FIELDS = {"create_file": ("path", "content"), "append_file": ("path", "content"), "read_file": ("path",)}
FINALIZATION_INSTRUCTION = (
    "Ngân sách sử dụng công cụ đã kết thúc. Không tiếp tục gọi công cụ hoặc tìm kiếm thêm thông tin. "
    "Dựa trên tình tiết đầu vào, các thông tin đã thu thập và kết quả xử lý trước đó, hãy tiếp tục và hoàn thành "
    "tất cả các bước còn lại của nhiệm vụ theo quy trình được hướng dẫn trong system prompt. "
    "Đưa ra câu trả lời cuối cùng đầy đủ, nhất quán và đúng định dạng yêu cầu. "
    "Không dừng lại ở một bước trung gian và không trả về câu trả lời rỗng."
)


def run_task(facts: str, database, agent, *, skill: str, workspace_root: Path, max_steps: int,
             context_window: int, save_reasoning: bool = True, verbosity: int = 0) -> dict:
    if not isinstance(facts, str) or not facts.strip():
        raise ValueError("E2E agent requires non-blank facts_clean")
    session = ToolSession(database, workspace_root, uuid4().hex, allowed_tools=CONCLUSION_TOOL_NAMES)
    messages = [{"role": "system", "content": skill}, {"role": "user", "content": facts}]
    trace, calls = [], []
    started = time.monotonic()
    status, error, failure_type, answer = "max_steps", "Final step returned a tool call", "model", None
    keys = agent.redaction_keys
    steps = 0
    for step in range(1, max_steps + 1):
        steps = step
        if verbosity:
            print(f"E2E agent step {step}/{max_steps} | {session.workspace.name}", file=sys.stderr, flush=True)
        if step == max_steps:
            active_tools = []
            messages.append({"role": "user", "content": FINALIZATION_INSTRUCTION})
        else:
            active_tools = CONCLUSION_TOOLS
        try:
            assistant, requests = agent.complete(messages, tools=active_tools)
        except RequestFailure as exc:
            calls.extend({"step": step, **call} for call in exc.calls)
            status, error, failure_type = exc.kind, str(exc), exc.failure_type
            break
        calls.extend({"step": step, **call} for call in requests)
        messages.append(assistant)
        finish = requests[-1]["finish_reason"]
        usage = requests[-1]["usage"]
        total = max(usage.get("total_tokens", 0), usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0))
        if total > context_window:
            status, error, failure_type = "context_overflow", "Reported tokens exceeded CONTEXT_WINDOW", "technical"
            break
        if finish in TRUNCATED_FINISH_REASONS:
            status, error = "output_budget_failure", "Agent completion reached the output token budget"
            break
        if finish not in {"stop", "tool_calls", None}:
            status, error = "incomplete_response", f"Agent completion ended with {finish}"
            break
        tool_calls = assistant.get("tool_calls", [])
        if not tool_calls:
            text = assistant["content"].strip()
            if text:
                status, error, answer = "answered", None, redact(text, keys)
            else:
                status, error = "empty_answer", "Agent returned no final message.content"
            break
        if not active_tools:
            break

        for call in tool_calls:
            function = call["function"]
            action = function["name"]
            tool_started = time.monotonic()
            try:
                arguments = strict_json(function["arguments"])
                if action not in CONCLUSION_TOOL_NAMES or not isinstance(arguments, dict):
                    raise ValueError("Unknown tool or invalid arguments")
                for field in _TOOL_FILE_FIELDS.get(action, ()):
                    if isinstance(arguments.get(field), str):
                        arguments[field] = redact(arguments[field], keys)
                observation = session.dispatch(action, arguments)
            except RequestFailure as exc:
                observation = {"error": redact(str(exc), keys), "error_type": exc.kind}
            except Exception as exc:
                observation = {"error": redact(f"{type(exc).__name__}: {exc}", keys)}
            trace.append({"step": step, "call_id": call["id"], "action": action, "tool_called": True,
                          "observation": observation, "latency_seconds": time.monotonic() - tool_started})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(observation, ensure_ascii=False, allow_nan=False)})

    metrics = tool_metrics(trace)
    metrics.update(
        llm_steps=steps, tool_counts=dict(Counter(row["action"] for row in trace)),
        retrieval_errors=sum(row["action"] in _RETRIEVAL_TOOLS and "error" in row["observation"] for row in trace),
        latency_seconds=time.monotonic() - started,
        token_usage={key: sum(call.get("usage", {}).get(key, 0) for call in calls) for key in TOKEN_FIELDS},
    )
    saved_messages = messages if save_reasoning else [
        {key: value for key, value in message.items() if key != "reasoning_content"} for message in messages
    ]
    return redact_json({
        "status": status, "failure_type": None if error is None else failure_type, "error": error,
        "answer": answer, "calls": calls, "metrics": metrics, "workspace": str(session.workspace.relative_to(workspace_root.parent)),
        "conversation": {"messages": saved_messages, "tools": CONCLUSION_TOOLS, "tool_trace": trace},
    }, keys)
