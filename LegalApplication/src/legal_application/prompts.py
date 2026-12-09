from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from shared.evaluation.validation import JudgeRepair

from .data import Sample
from .scoring import RUBRIC_JUDGE_SCHEMA, evaluation_plan

EVIDENCE_REPAIR = """
Sửa theo repair.validation_errors. issue_id là I + issue_index. evidence_index bắt đầu từ 0 và
null chỉ toàn bộ trường. candidate_excerpts là gợi ý trích nguyên văn từ model_answer. Kiểm tra
đoạn đó có hỗ trợ điểm theo rubric, hoặc tự tìm đoạn khác trong model_answer. Giữ nguyên tiêu chí
đã hợp lệ, trạng thái review, và các đoạn trích đã hợp lệ. Khi chỉ sửa evidence, giữ score và
explanation. Chỉ đổi điểm của tiêu chí có lỗi nếu câu trả lời gốc thiếu căn cứ cho điểm cũ. Khi
đổi điểm, viết explanation mới chỉ rõ yêu cầu rubric và căn cứ của điểm mới. Với lỗi JSON hoặc
schema, sửa cấu trúc và giữ nội dung hợp lệ. Trả JSON đầy đủ theo schema và escape đúng mọi chuỗi.
""".strip()


@lru_cache
def prompt_text(name: str) -> str:
    return files(__package__).joinpath("prompts", name + ".txt").read_text("utf-8")


def rubric_generator_messages(sample: Sample) -> list[dict]:
    payload = sample.raw["input"]
    parts = ["FACTS", payload["facts_clean"], "LEGAL ISSUES"]
    parts.extend(f"{i}. {issue}" for i, issue in enumerate(payload["issues"], 1))
    parts.append("APPLICABLE LAWS")
    for rule in payload["rules"]:
        parts.append(f"Tên luật: {rule['law_str']}")
        if rule["citation_str"] is not None:
            parts.append(f"Điều luật: {rule['citation_str']}")
        parts.append(rule["context_text"])
    return [{"role": "system", "content": prompt_text("generator_system")},
            {"role": "user", "content": "\n\n".join(parts)}]


def rubric_judge_messages(sample: Sample, response: str, repair: JudgeRepair | None) -> list[dict]:
    raw = sample.raw
    payload = {"doc_name": sample.doc_name, "category": raw["category"], **raw["input"],
               "expected_answer": raw["expected_answer"], "rubrics": raw["rubrics"],
               "model_answer": response, "evaluation_plan": evaluation_plan(sample)}
    system = prompt_text("judge_system") + "\nJSON SCHEMA:\n" + json.dumps(RUBRIC_JUDGE_SCHEMA, ensure_ascii=False)
    if repair:
        system += "\n\n" + EVIDENCE_REPAIR
        payload["repair"] = {"previous_judge_response": repair.previous_judge_response, "error_type": repair.error_type,
                             "validation_errors": repair.validation_errors}
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
