"""Lebench's native-tool conclusion loop, isolated from dataset records and grading."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from uuid import uuid4

from shared.evaluation.api import RequestFailure, TRUNCATED_FINISH_REASONS, redact, redact_json
from shared.evaluation.context import context_overflow_message
from shared.legal_harness.chat import CONCLUSION_TOOLS, TokenCountError
from shared.legal_harness.context_management import (
    DEFAULT_AUXILIARY_TOKENS, AuxiliaryModelError, ContextBudgetError, ContextController,
)
from shared.legal_harness.harness import CONCLUSION_TOOL_NAMES, ToolSession
from shared.legal_harness.session import context_error_status, conversation_log, dispatch_calls, session_metrics

FINALIZATION_INSTRUCTION = (
    "Ngân sách sử dụng công cụ đã kết thúc. Không tiếp tục gọi công cụ hoặc tìm kiếm thêm thông tin. "
    "Dựa trên tình tiết đầu vào, các thông tin đã thu thập và kết quả xử lý trước đó, hãy tiếp tục và hoàn thành "
    "tất cả các bước còn lại của nhiệm vụ theo quy trình được hướng dẫn trong system prompt. "
    "Đưa ra câu trả lời cuối cùng đầy đủ, nhất quán và đúng định dạng yêu cầu. "
    "Không dừng lại ở một bước trung gian và không trả về câu trả lời rỗng."
)


def run_task(facts: str, database, agent, *, skill: str, workspace_root: Path, max_steps: int,
             context_window: int | None, save_reasoning: bool = True, verbosity: int = 0,
             score_max_tokens=DEFAULT_AUXILIARY_TOKENS, compaction_max_tokens=DEFAULT_AUXILIARY_TOKENS,
             trajectory_root: Path | None = None, sample_id: str | None = None) -> dict:
    if not isinstance(facts, str) or not facts.strip():
        raise ValueError("E2E agent requires non-blank facts_clean")
    session = ToolSession(database, workspace_root, uuid4().hex, allowed_tools=CONCLUSION_TOOL_NAMES)
    messages = [{"role": "system", "content": skill}, {"role": "user", "content": facts}]
    trajectory = trajectory_root / f"{session.workspace.name}.jsonl.gz" if trajectory_root is not None else None
    context = ContextController(agent, messages, CONCLUSION_TOOLS, context_window=context_window,
                                score_max_tokens=score_max_tokens, compaction_max_tokens=compaction_max_tokens,
                                trajectory=trajectory, sample_id=sample_id, save_reasoning=save_reasoning,
                                verbosity=verbosity)
    trace = []
    started = time.monotonic()
    status, error, failure_type, answer = "max_steps", "Final step returned a tool call", "model", None
    keys = agent.redaction_keys
    for step in range(1, max_steps + 1):
        if verbosity:
            print(f"E2E agent step {step}/{max_steps} | {session.workspace.name}", file=sys.stderr, flush=True)
        if step == max_steps:
            active_tools = []
            suffix = ({"role": "user", "content": FINALIZATION_INSTRUCTION},)
        else:
            active_tools, suffix = CONCLUSION_TOOLS, ()
        try:
            assistant, request = context.agent_call(step, tools=active_tools, suffix=suffix)
        except (ContextBudgetError, AuxiliaryModelError, TokenCountError) as exc:
            status, error, failure_type = context_error_status(exc), str(exc), "technical"
            break
        except RequestFailure as exc:
            status, error, failure_type = exc.kind, str(exc), exc.failure_type
            break
        context.append(assistant)
        finish = request["finish_reason"]
        if overflow := context_overflow_message(request["usage"], context.window):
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

        try:
            dispatch_calls(session, tool_calls, step, keys, trace, context)
        except (ContextBudgetError, AuxiliaryModelError, TokenCountError) as exc:
            status, error, failure_type = context_error_status(exc), str(exc), "technical"
            break

    steps = sum(message["role"] == "assistant" for message in context.audit)
    return redact_json({
        "status": status, "failure_type": None if error is None else failure_type, "error": error,
        "answer": answer, "calls": context.requests, "metrics": session_metrics(trace, context, steps, started),
        "workspace": session.workspace.relative_to(workspace_root.parent).as_posix(),
        "conversation": conversation_log(context, trace),
        **({"trajectory": trajectory.relative_to(workspace_root.parent).as_posix()} if context.has_trajectory else {}),
    }, keys)
