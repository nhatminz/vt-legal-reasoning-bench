"""Route IRAC turns and their explicit handoffs."""

import json
from dataclasses import dataclass

from shared.evaluation.api import TOKEN_FIELDS, redact
from shared.evaluation.schema import require_text
from shared.evaluation.storage import strict_json
from shared.legal_harness.chat import CONCLUSION_TOOLS
from shared.legal_harness.harness import RETRIEVAL_TOOLS

STAGES = ("I", "R", "A", "C")
MIN_STEPS = 6  # Four stage responses, one search request, and one document read request.
CONSULT_TOOL = "ask_irac"
NON_RETRIEVAL_TOOLS = [tool for tool in CONCLUSION_TOOLS if tool["function"]["name"] not in RETRIEVAL_TOOLS]
WORK_TOOLS = {"I": [], "R": CONCLUSION_TOOLS, "A": NON_RETRIEVAL_TOOLS, "C": NON_RETRIEVAL_TOOLS}
INSTRUCTIONS = {
    "I": "Chỉ thực hiện bước I theo mục 5 và trình bày các vấn đề pháp lý cần giải quyết.",
    "R": "Chỉ thực hiện bước R theo mục 5. Tra cứu, đọc và tóm tắt các căn cứ đã xác minh cùng giới hạn liên quan.",
    "A": "Chỉ thực hiện bước A theo mục 5. Trình bày kết quả đối chiếu quy định với tình tiết.",
    "C": "Chỉ thực hiện bước C theo mục 5. Ở lượt C chính, trả lời cuối cùng theo mục 4.",
}
CONSULT_INSTRUCTION = (
    "Chỉ bước R được gọi trực tiếp các công cụ tra cứu corpus. I, A và C cần hỏi R qua ask_irac "
    "khi muốn tra cứu hoặc xác minh căn cứ. Khi cần ý kiến thuộc vai trò khác, dùng ask_irac nếu công cụ còn khả dụng. "
    "Chọn đúng bước cần hỏi và tiếp tục nhiệm vụ của mình sau khi nhận câu trả lời."
)
RULE_HANDOFF_INSTRUCTION = (
    "Bàn giao ngắn gọn các căn cứ thực sự cần cho A và C. Với mỗi văn bản, ghi tên, số hiệu, "
    "Document ID trong corpus, Điều/Khoản/Điểm liên quan và tóm tắt quy định bằng lời của bạn. "
    "Nêu thông tin hiệu lực, ngoại lệ quan trọng và phần chưa xác minh nếu có. "
    "Chỉ trả bản bàn giao, không chép toàn văn, nhật ký tra cứu, tool calls, tool responses hoặc reasoning."
)
SHARED_INSTRUCTIONS = {**INSTRUCTIONS, "R": "Thực hiện bước R theo mục 5 và xác minh căn cứ bằng công cụ tra cứu."}


def stage_instruction(stage: str, mode: str) -> str:
    instructions = SHARED_INSTRUCTIONS if mode == "shared" else INSTRUCTIONS
    return f"{instructions[stage]} {CONSULT_INSTRUCTION}"


def _consult_tool(stage: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": CONSULT_TOOL,
            "description": "Gửi một câu hỏi cụ thể cho model phụ trách một bước IRAC khác. "
                           "Gọi riêng công cụ này và tiếp tục nhiệm vụ khi có câu trả lời.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_stage": {"type": "string", "enum": [target for target in STAGES if target != stage]},
                    "question": {"type": "string"},
                },
                "required": ["target_stage", "question"],
                "additionalProperties": False,
            },
        },
    }


STAGE_TOOLS = {stage: [*WORK_TOOLS[stage], _consult_tool(stage)] for stage in STAGES}
SHARED_WORK_TOOLS = {**WORK_TOOLS, "I": NON_RETRIEVAL_TOOLS}
SHARED_STAGE_TOOLS = {**STAGE_TOOLS, "I": [*NON_RETRIEVAL_TOOLS, *STAGE_TOOLS["I"]]}


def stage_tools(stage: str, mode: str) -> list[dict]:
    return (SHARED_STAGE_TOOLS if mode == "shared" else STAGE_TOOLS)[stage]


@dataclass(frozen=True)
class Turn:
    stage: str
    number: int
    consultation: dict | None = None

    @property
    def context_id(self) -> int | str:
        # Consultations in R reuse its retrieval history. Each other turn can be suspended independently.
        return "R" if self.stage == "R" else self.number


class IRACRouting:
    def __init__(self, agents, context_mode: str = "private"):
        self.agents = agents
        self.context_mode = context_mode
        self.turns = [Turn("I", 0)]
        self._next_turn = 1
        self.consultations = []
        self.transitions = []
        self.handoffs: dict[str, str] = {}

    def _new_turn(self, stage, consultation=None) -> Turn:
        turn = Turn(stage, self._next_turn, consultation)
        self._next_turn += 1
        return turn

    @property
    def stage(self) -> str:
        return self.turns[-1].stage

    @property
    def shared(self) -> bool:
        return self.context_mode == "shared"

    def enter(self, context, *, initial=False, reply=None, step=0) -> None:
        turn = self.turns[-1]
        instruction = stage_instruction(turn.stage, self.context_mode)
        reason = "start" if initial else "return" if reply else "consult" if turn.consultation else "advance"
        self.transitions.append({"step": step, "from_stage": context.irac_stage, "to_stage": turn.stage,
                                 "turn": turn.number, "reason": reason})
        if self.shared:
            self._enter_shared(context, turn, instruction, initial, reply)
            return
        if turn.consultation is not None:
            caller = turn.consultation["from_stage"]
            question = json.dumps(turn.consultation["question"], ensure_ascii=False)
            instruction += (f" Bước {caller} gửi câu hỏi sau. Chỉ trả lời phần được hỏi thuộc bước {turn.stage}, "
                            f"sau đó trả lượt về {caller}.\n{question}")
            if turn.stage == "R":
                instruction += ("\nChỉ trả lời trực tiếp câu hỏi. Trích đúng phần điều luật được hỏi nếu cần; "
                                "lược bỏ toàn văn và lịch sử tra cứu.")
        elif turn.stage == "R":
            instruction += f" {RULE_HANDOFF_INSTRUCTION}"
        upstream = STAGES[:STAGES.index(turn.stage)]
        handoffs = {stage: self.handoffs[stage] for stage in upstream if stage in self.handoffs}
        context.enter_irac_stage(turn.stage, self.agents[turn.stage], instruction,
                                 context_id=turn.context_id, handoffs=handoffs)
        if not initial:
            note = {"role": "user", "content": instruction}
            if reply is not None:
                answer = json.dumps({"from_stage": reply["to_stage"], "answer": reply["answer"]}, ensure_ascii=False)
                note["content"] = f"Kết quả hỏi lại (dữ liệu JSON):\n{answer}\nTiếp tục đúng bước {turn.stage}."
            if reply is not None or len(context.active) > 2:
                context.append(note)
            else:
                context.record_audit(note)

    def _enter_shared(self, context, turn: Turn, instruction: str, initial: bool, reply: dict | None) -> None:
        note = f"Tiếp tục bước {turn.stage}."
        if turn.consultation is not None:
            caller = turn.consultation["from_stage"]
            instruction += f" Trả lời câu hỏi của bước {caller} trong phạm vi bước {turn.stage}."
            if reply is None:
                question = json.dumps(turn.consultation["question"], ensure_ascii=False)
                note = f"Bước {caller} hỏi (dữ liệu JSON):\n{question}"
        if reply is not None:
            note = f"Bước {reply['to_stage']} đã trả lời. Tiếp tục lượt {turn.stage} đang thực hiện."
        context.enter_irac_stage(turn.stage, self.agents[turn.stage], instruction)
        if not initial:
            context.append({"role": "user", "content": note})

    def tools(self, steps_left: int) -> list[dict]:
        # Reserve one turn to finish each suspended and remaining primary stage.
        primary = self.turns[0].stage
        primary_remaining = len(STAGES) - STAGES.index(primary) - 1
        if primary == "I":
            primary_remaining += 2  # Leave the primary R turn time to search and read.
        available = steps_left - primary_remaining - (len(self.turns) - 1)
        if available <= 0:
            return []
        # A consultation needs a reply, a resumed turn, and room to search and read in R.
        if available >= 4:
            return stage_tools(self.stage, self.context_mode)
        return (SHARED_WORK_TOOLS if self.shared else WORK_TOOLS)[self.stage]

    def output_error(self, text: str, trace: list[dict]) -> str | None:
        if self.shared or self.stage != "R":
            return None
        if self.turns[-1].consultation is None:
            handoff = " ".join(text.split())
            for row in trace:
                source = row.get("source_observation", row["observation"])
                if row["action"] != "get_legal_rule" or source.get("partial_document"):
                    continue
                content = source.get("full_content")
                if isinstance(content, str):
                    document = " ".join(content.split())
                    if document and (document == handoff or len(document) >= 200 and document in handoff):
                        return "R handoff copies a complete corpus document"
        return None

    def finish(self, context, text: str, *, step=0) -> bool:
        if len(self.turns) > 1:
            reply = self.turns.pop().consultation
            reply["answer"] = text
            self.enter(context, reply=reply, step=step)
        elif self.stage != "C":
            self.handoffs[self.stage] = text
            self.turns[0] = self._new_turn(STAGES[STAGES.index(self.stage) + 1])
            self.enter(context, step=step)
        else:
            return True
        return False

    def consult(self, context, calls: list[dict], *, step: int) -> None:
        if len(calls) != 1:
            for call in calls:
                context.append_tool_result(call["id"], {"error": "Gọi ask_irac riêng trong một lượt."})
            return
        call = calls[0]
        try:
            arguments = strict_json(call["function"]["arguments"])
            if not isinstance(arguments, dict) or arguments.keys() != {"target_stage", "question"}:
                raise ValueError("Expected a target stage and one question")
            target = arguments["target_stage"]
            question = require_text(arguments["question"], "question").strip()
            question.encode("utf-8")
        except (ValueError, RecursionError):
            context.append_tool_result(call["id"], {"error": "Cần target_stage và một chuỗi question có nội dung."})
            return
        caller = self.stage
        if target not in STAGES or target == caller:
            context.append_tool_result(call["id"], {"error": "target_stage phải là một bước IRAC khác.",
                                                    "allowed_stages": [stage for stage in STAGES if stage != caller]})
            return
        question = redact(question, context.agent.redaction_keys)
        consultation = {"step": step, "call_id": call["id"], "from_stage": caller, "to_stage": target, "question": question}
        self.consultations.append(consultation)
        # Complete the native tool pair before suspending the caller, including if a nested question re-enters its stage.
        context.append_tool_result(call["id"], {"forwarded_to": target})
        self.turns.append(self._new_turn(target, consultation))
        self.enter(context, step=step)

    def stage_metrics(self, context, trace: list[dict]) -> dict:
        metrics = {}
        for stage in STAGES:
            requests = [call for call in context.requests if call["irac_stage"] == stage]
            metrics[stage] = {
                "model_turns": sum(context.audit[i]["role"] == "assistant"
                                   for i in context.private_stage_messages.get(stage, ())),
                "llm_requests": len(requests),
                "tool_calls": sum(call["irac_stage"] == stage for call in trace),
                "consultation_calls": sum(call["from_stage"] == stage for call in self.consultations),
                "repair_calls": sum("repair_reason" in call for call in requests),
                "compaction_calls": sum(call["kind"].startswith("compaction") for call in requests),
                "token_usage": {key: sum(call.get("usage", {}).get(key, 0) for call in requests) for key in TOKEN_FIELDS},
            }
        return metrics
