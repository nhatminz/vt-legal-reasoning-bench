"""Lebench's native-tool conclusion loop, isolated from dataset records and grading."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from uuid import uuid4

from shared.evaluation.api import RequestFailure, TRUNCATED_FINISH_REASONS, redact, redact_json
from shared.evaluation.context import context_overflow_message
from shared.legal_harness.chat import CONCLUSION_TOOLS
from shared.legal_harness.harness import CONCLUSION_TOOL_NAMES, ToolSession
from shared.legal_harness.session import conversation_log, dispatch_calls, session_metrics

FINALIZATION_INSTRUCTION = (
    "Ngân sách sử dụng công cụ đã kết thúc. Không tiếp tục gọi công cụ hoặc tìm kiếm thêm thông tin. "
    "Dựa trên tình tiết đầu vào, các thông tin đã thu thập và kết quả xử lý trước đó, hãy tiếp tục và hoàn thành "
    "tất cả các bước còn lại của nhiệm vụ theo quy trình được hướng dẫn trong system prompt. "
    "Đưa ra câu trả lời cuối cùng đầy đủ, nhất quán và đúng định dạng yêu cầu. "
    "Không dừng lại ở một bước trung gian và không trả về câu trả lời rỗng."
)


def run_task(facts: str, database, agent, *, skill: str, workspace_root: Path, max_steps: int,
             context_window: int | None, save_reasoning: bool = True, verbosity: int = 0) -> dict:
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
        if overflow := context_overflow_message(requests[-1]["usage"], context_window):
            status, error, failure_type = "context_overflow", overflow, "technical"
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

        dispatch_calls(session, tool_calls, step, keys, trace, messages)

    return redact_json({
        "status": status, "failure_type": None if error is None else failure_type, "error": error,
        "answer": answer, "calls": calls, "metrics": session_metrics(trace, calls, steps, started),
        "workspace": session.workspace.relative_to(workspace_root.parent).as_posix(),
        "conversation": conversation_log(messages, CONCLUSION_TOOLS, trace, save_reasoning=save_reasoning),
    }, keys)
