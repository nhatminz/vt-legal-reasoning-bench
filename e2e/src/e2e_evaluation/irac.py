"""Route IRAC turns within one E2E agent conversation."""

import json
from dataclasses import dataclass

from shared.evaluation.api import redact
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


@dataclass(frozen=True)
class Turn:
    stage: str
    question: str | None = None


class IRACRouting:
    def __init__(self, agents):
        self.agents = agents
        self.turns = [Turn("I")]
        self.consultations = []

    @property
    def stage(self) -> str:
        return self.turns[-1].stage

    def enter(self, context, *, initial=False, returning_from=None) -> None:
        turn = self.turns[-1]
        instruction = f"{INSTRUCTIONS[turn.stage]} {CONSULT_INSTRUCTION}"
        if turn.question is not None:
            caller = self.turns[-2].stage
            question = json.dumps(turn.question, ensure_ascii=False)
            instruction += (f" Bước {caller} gửi câu hỏi sau. Chỉ trả lời phần được hỏi thuộc bước {turn.stage}, "
                            f"sau đó trả lượt về {caller}.\n{question}")
        if returning_from is not None:
            instruction += f" Bước {returning_from} đã phản hồi. Tiếp tục bước {turn.stage} với thông tin vừa nhận."
        context.enter_irac_stage(turn.stage, self.agents[turn.stage], instruction)
        if not initial:
            context.append({"role": "user", "content": instruction})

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
        return STAGE_TOOLS[self.stage] if available >= 4 else WORK_TOOLS[self.stage]

    def finish(self, context) -> bool:
        if len(self.turns) > 1:
            prior = self.turns.pop()
            self.enter(context, returning_from=prior.stage)
        elif self.stage != "C":
            self.turns[0] = Turn(STAGES[STAGES.index(self.stage) + 1])
            self.enter(context)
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
        self.consultations.append({"step": step, "from_stage": caller, "to_stage": target, "question": question})
        context.append_tool_result(call["id"], {"forwarded_to": target})
        self.turns.append(Turn(target, question))
        self.enter(context)
