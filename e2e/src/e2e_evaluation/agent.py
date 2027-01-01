"""Lebench's native-tool conclusion loop, isolated from dataset records and grading."""

from __future__ import annotations

import sys
import time
from collections import Counter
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

from .irac import CONSULT_TOOL, IRACRouting, STAGE_TOOLS

FINALIZATION_INSTRUCTION = (
    "Ngân sách sử dụng công cụ đã kết thúc. Không tiếp tục gọi công cụ hoặc tìm kiếm thêm thông tin. "
    "Dựa trên tình tiết đầu vào, các thông tin đã thu thập và kết quả xử lý trước đó, hãy tiếp tục và hoàn thành "
    "tất cả các bước còn lại của nhiệm vụ theo quy trình được hướng dẫn trong system prompt. "
    "Đưa ra câu trả lời cuối cùng đầy đủ, nhất quán và đúng định dạng yêu cầu. "
    "Không dừng lại ở một bước trung gian và không trả về câu trả lời rỗng."
)

_REPAIRS = {
    "empty_answer": (2, "Phản hồi trước thiếu nội dung văn bản. Tiếp tục đúng bước hiện tại và ghi kết quả "
                        "vào câu trả lời hiển thị. Nếu cần, sử dụng công cụ đang khả dụng."),
    "truncated_response": (1, "Phản hồi trước bị cắt do hết ngân sách token. Hãy hoàn thành đúng bước hiện tại "
                              "bằng câu trả lời ngắn gọn hơn, giữ các thông tin quyết định."),
    "tool_budget_exhausted": (1, "Ngân sách công cụ đã hết. Hoàn thành riêng bước hiện tại bằng văn bản không rỗng "
                                 "dựa trên thông tin đã có."),
    "rule_handoff": (1, "Rút gọn kết quả bằng lời của bạn. Chỉ giữ căn cứ cần thiết. "
                       "Bỏ toàn văn văn bản và lịch sử tra cứu."),
}


def _routed_turn(context, routing, session, trace, step, keys, tools, suffix):
    """Repair a turn on the active model without advancing the IRAC route."""
    attempts = Counter()
    reason = None
    while True:
        repair = ({"role": "user", "content": _REPAIRS[reason][1]},) if reason else ()
        assistant, request = context.agent_call(step, tools=tools, suffix=(*suffix, *repair), repair_reason=reason)
        finish = request["finish_reason"]
        if context_overflow_message(request["usage"], context.window):
            return assistant, request
        calls = assistant.get("tool_calls", [])
        text = assistant["content"].strip()
        if finish in TRUNCATED_FINISH_REASONS:
            reason = "truncated_response"
        elif calls and not tools:
            reason = "tool_budget_exhausted"
        elif finish in {None, "stop"} and not calls:
            if not text:
                reason = "empty_answer"
            elif routing.output_error(text, trace):
                reason = "rule_handoff"
            else:
                return assistant, request
        else:
            return assistant, request
        if attempts[reason] >= _REPAIRS[reason][0]:
            return assistant, request
        attempts[reason] += 1
        if reason == "tool_budget_exhausted":
            context.append(assistant)
            dispatch_calls(session, calls, step, keys, trace, context, allowed_tools=())
        else:
            context.record_audit(assistant)


def run_task(facts: str, database, agent, *, skill: str, workspace_root: Path, max_steps: int,
             context_window: int | None, save_reasoning: bool = True, verbosity: int = 0,
             score_max_tokens=DEFAULT_AUXILIARY_TOKENS, compaction_max_tokens=DEFAULT_AUXILIARY_TOKENS,
             trajectory_root: Path | None = None, sample_id: str | None = None,
             ablation_context_mode: str = "private") -> dict:
    if not isinstance(facts, str) or not facts.strip():
        raise ValueError("E2E agent requires non-blank facts_clean")
    routing = IRACRouting(agent, ablation_context_mode) if isinstance(agent, dict) else None
    if routing:
        agent = routing.agents[routing.stage]
    session = ToolSession(database, workspace_root, uuid4().hex, allowed_tools=CONCLUSION_TOOL_NAMES)
    messages = [{"role": "system", "content": skill}, {"role": "user", "content": facts}]
    trajectory = trajectory_root / f"{session.workspace.name}.jsonl.gz" if trajectory_root is not None else None
    context = ContextController(agent, messages, STAGE_TOOLS["R"] if routing else CONCLUSION_TOOLS,
                                context_window=context_window,
                                score_max_tokens=score_max_tokens, compaction_max_tokens=compaction_max_tokens,
                                trajectory=trajectory, sample_id=sample_id, save_reasoning=save_reasoning,
                                verbosity=verbosity)
    if routing:
        routing.enter(context, initial=True)
    trace = []
    started = time.monotonic()
    status, error, failure_type, answer = "max_steps", "Final step returned a tool call", "model", None
    keys = agent.redaction_keys
    legacy_repairs = routing is not None and not routing.shared
    for step in range(1, max_steps + 1):
        if verbosity:
            print(f"E2E agent step {step}/{max_steps} | {session.workspace.name}", file=sys.stderr, flush=True)
        steps_left = max_steps - step
        if routing:
            active_tools = routing.tools(steps_left)
            instruction = (FINALIZATION_INSTRUCTION if routing.shared and not steps_left else
                           f"Hoàn thành riêng bước {routing.stage} theo mục 5 bằng văn bản không rỗng, "
                           "dựa trên thông tin đã có trong hội thoại.")
            suffix = () if active_tools else ({"role": "user", "content": instruction},)
        elif not steps_left:
            active_tools = []
            suffix = ({"role": "user", "content": FINALIZATION_INSTRUCTION},)
        else:
            active_tools, suffix = CONCLUSION_TOOLS, ()
        try:
            if legacy_repairs:
                assistant, request = _routed_turn(context, routing, session, trace, step, keys, active_tools, suffix)
            else:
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
            if legacy_repairs:
                error += " after the concise-response repair"
            break
        if finish not in {"stop", "tool_calls", None}:
            status, error = "incomplete_response", f"Agent completion ended with {finish}"
            break
        tool_calls = assistant.get("tool_calls", [])
        if not tool_calls:
            text = assistant["content"].strip()
            if text:
                if routing and (detail := routing.output_error(text, trace)):
                    status, error = "invalid_rule_handoff", f"{detail} after repair"
                    break
                text = redact(text, keys)
                if routing and not routing.finish(context, text, step=step):
                    continue
                status, error, answer = "answered", None, text
            else:
                status, error = "empty_answer", "Agent returned no final message.content"
                if legacy_repairs:
                    error += " after two retries"
            break
        allowed = None
        if not active_tools and not legacy_repairs:
            break
        if routing:
            allowed = {tool["function"]["name"] for tool in active_tools}
            names = {call["function"]["name"] for call in tool_calls}
            if CONSULT_TOOL in names and names <= allowed:
                routing.consult(context, tool_calls, step=step)
                continue
        try:
            dispatch_calls(session, tool_calls, step, keys, trace, context, allowed_tools=allowed,
                           fail_on_retrieval_error=legacy_repairs)
        except (ContextBudgetError, AuxiliaryModelError, TokenCountError) as exc:
            status, error, failure_type = context_error_status(exc), str(exc), "technical"
            break
        except RequestFailure as exc:
            status, error, failure_type = exc.kind, str(exc), exc.failure_type
            break
        if routing and not active_tools:
            status, error = "incomplete_response", f"Agent requested a tool unavailable during step {routing.stage} after repair"
            break

    steps = sum(message["role"] == "assistant" for message in context.audit)
    conversation = conversation_log(context, trace)
    metrics = session_metrics(trace, context, steps, started)
    if routing:
        conversation["irac_consultations"] = routing.consultations
        conversation["irac_handoffs"] = routing.handoffs
        conversation["irac_transitions"] = routing.transitions
        conversation["ablation_context_mode"] = routing.context_mode
        metrics["irac_stages"] = routing.stage_metrics(context, trace)
        metrics["consultation_calls"] = len(routing.consultations)
    return redact_json({
        "status": status, "failure_type": None if error is None else failure_type, "error": error,
        "answer": answer, "calls": context.requests, "metrics": metrics,
        "workspace": session.workspace.relative_to(workspace_root.parent).as_posix(),
        "conversation": conversation,
        **({"trajectory": trajectory.relative_to(workspace_root.parent).as_posix()} if context.has_trajectory else {}),
    }, keys)
