from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from shared.evaluation.judging import JudgeProtocol

from .data import Sample
from .scoring import judge_schema, parse_evaluation

E2E_JUDGE_INSTRUCTIONS = """
Trong thiết lập End-to-End, agent ban đầu chỉ được cung cấp facts_clean và được phép truy xuất văn bản
pháp luật qua legal corpus. Gold issues, rules và application trong input chỉ là tài liệu tham chiếu cho Judge.
Chỉ chấm nội dung trong model_answer, tức kết luận cuối cùng của agent. Đừng chấm cách trình bày IRAC,
số lần gọi công cụ hoặc độ dài phần lập luận.

Phân biệt nội dung agent bỏ sót dù có thể suy ra từ facts_clean và pháp luật có thể truy xuất với vấn đề
tham chiếu ảnh hưởng đến việc chấm. Nếu một kết quả phụ thuộc vào tình tiết quyết định
chỉ xuất hiện trong tham chiếu, không có trong facts_clean, không thể suy ra và cũng không thể xác định
bằng truy xuất văn bản pháp luật, nêu rõ tình tiết thiếu trong reference_problem và vẫn trả điểm
0, 1 hoặc 2 cho tiêu chí dựa trên tình tiết và căn cứ pháp luật xác định được.
Độ khó của thiết lập, việc agent truy xuất sai luật hoặc bỏ sót nội dung có thể suy ra được chấm theo thang 0–1–2.
""".strip()


@lru_cache
def prompt_text(name: str) -> str:
    return files(__package__).joinpath("prompts", f"evaluate_{name}.txt").read_text("utf-8")


def generator_messages(sample: Sample) -> list[dict]:
    payload = sample.model_input
    return [
        {"role": "system", "content": prompt_text("model")},
        {"role": "user", "content": payload if isinstance(payload, str) else json.dumps(
            payload, ensure_ascii=False, allow_nan=False,
        )},
    ]


@lru_cache
def judge_system(e2e: bool = False) -> str:
    system = prompt_text("judge")
    if e2e:
        system += "\n\n" + E2E_JUDGE_INSTRUCTIONS
    return system + "\nSchema JSON bắt buộc:\n" + json.dumps(judge_schema(), ensure_ascii=False)


def judge_protocol(*, e2e: bool = False) -> JudgeProtocol:
    def messages(sample: Sample, answer: str, repair: str | None) -> list[dict]:
        system = judge_system(e2e)
        if repair:
            system += "\nPhản hồi trước chưa hợp lệ. " + repair + ". Trả lại JSON đầy đủ theo schema."
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(sample.judge_input(answer), ensure_ascii=False, allow_nan=False)},
        ]

    return JudgeProtocol(judge_schema(), "conclusion_evaluation", messages, parse_evaluation)
