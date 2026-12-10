from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from .data import Sample

EVIDENCE_REPAIR = """
Chỉ trả các tiêu chí trong requested_criteria. Khi có bản nháp trong repair.drafts và điểm vẫn
có căn cứ, chỉ trả evidence_ids và giữ tất cả valid_evidence_ids. Python giữ nguyên điểm, giải
thích và ghi chú tham chiếu. Với điểm 0 do bỏ sót, dùng [] nếu không có đoạn làm căn cứ. Nếu bài
làm không đủ căn cứ cho điểm cũ, trả điểm mới, explanation mới và rescore_reason nêu rõ yêu cầu
của rubric làm thay đổi điểm. Giữ đúng schema của từng tiêu chí.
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


def indexed_judge_messages(state, targets, schema) -> list[dict]:
    raw = state.sample.raw
    selected = set(targets)
    issues = []
    for issue in raw["rubrics"]["issues"]:
        criteria = [criterion for criterion in issue["criteria"] if criterion["criterion_id"] in selected]
        if criteria:
            issues.append({**issue, "criteria": criteria})
    payload = {**raw["input"], "doc_name": state.sample.doc_name, "expected_answer": raw["expected_answer"],
               "rubrics": {**raw["rubrics"], "issues": issues}, "requested_criteria": targets,
               "model_answer_passages": {eid: passage.text for eid, passage in state.index.items()}}
    system = prompt_text("judge_system") + "\nJSON SCHEMA:\n" + json.dumps(schema, ensure_ascii=False)
    if state.attempts:
        system += "\n\n" + EVIDENCE_REPAIR
        payload["repair"] = {"drafts": {criterion: state.drafts[criterion] for criterion in targets if criterion in state.drafts},
                             "errors": [error for error in state.attempts[-1]["errors"]
                                        if error.get("criterion_id") in selected or "criterion_id" not in error]}
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
