from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from .data import Sample
from .scoring import RUBRIC_JUDGE_SCHEMA, evaluation_plan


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


def rubric_judge_messages(sample: Sample, response: str, repair: str | None) -> list[dict]:
    raw = sample.raw
    payload = {"doc_name": sample.doc_name, "category": raw["category"], **raw["input"],
               "expected_answer": raw["expected_answer"], "rubrics": raw["rubrics"],
               "model_answer": response, "evaluation_plan": evaluation_plan(sample)}
    system = prompt_text("judge_system") + "\nJSON SCHEMA:\n" + json.dumps(RUBRIC_JUDGE_SCHEMA, ensure_ascii=False)
    if repair:
        system += "\nSửa lỗi validation sau và trả lại JSON đầy đủ: " + repair
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
