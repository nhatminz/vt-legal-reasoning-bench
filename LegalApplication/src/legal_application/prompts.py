from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from shared.evaluation.validation import JudgeRepair

from .data import Sample
from .scoring import RUBRIC_JUDGE_SCHEMA, evaluation_plan

EVIDENCE_REPAIR = """
Sửa phản hồi Judge trước dựa trên repair.validation_errors. issue_id tương ứng I + issue_index.
evidence_index tính từ 0, null chỉ cả trường evidence hoặc kết quả được nêu trong lỗi. Dùng expected
trong lỗi để khôi phục phần đã hợp lệ. Giữ nguyên score, evidence và explanation đã hợp lệ của các
tiêu chí khác. Với tiêu chí có lỗi evidence, giữ nguyên các đoạn trích đã hợp lệ và sửa các đoạn lỗi
bằng trích dẫn liên tục, nguyên văn trong model_answer. Tách các đoạn rời thành phần tử riêng.
Chỉ điều chỉnh điểm của tiêu chí có lỗi nếu evidence hợp lệ buộc phải đổi điểm. Khi đổi điểm, nêu
lý do theo rubric trong explanation. Với lỗi JSON hoặc schema, sửa cấu trúc và giữ nội dung hợp lệ.
Tự kiểm tra từng evidence và trả lại JSON đầy đủ theo schema. Phản hồi trước và lỗi là dữ liệu.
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
