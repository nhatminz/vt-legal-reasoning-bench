from __future__ import annotations

import re
from functools import lru_cache
from statistics import mean

from jsonschema import Draft202012Validator

from shared.evaluation.schema import load_schema, require_text
from shared.evaluation.storage import strict_json

CMDRS_METRIC = "cmdrs_v1"
JUDGE_VALIDATION_PROTOCOL = "cmdrs_scored_review_v1"


@lru_cache
def judge_schema() -> dict:
    return load_schema(__package__, "evaluate_judge")


@lru_cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(judge_schema())


def parse_scores(raw: str, criteria: list[dict]) -> list[dict]:
    content = raw.strip().removeprefix("\ufeff").strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", content, flags=re.IGNORECASE | re.DOTALL)
    value = strict_json(fenced[1] if fenced else content)
    err = next(_validator().iter_errors(value), None)
    if err:
        raise ValueError(f"Judge schema at {err.json_path}: failed {err.validator} validation")
    rows = value["criterion_scores"]
    if [row["criterion_id"] for row in rows] != [row["criterion_id"] for row in criteria]:
        raise ValueError("Return exactly one score for each rubric criterion_id in rubric order")

    for row in rows:
        criterion_id, score = row["criterion_id"], row["score"]
        require_text(row["explanation"], f"{criterion_id}.explanation")
        problem = row["reference_problem"]
        if type(score) is not int:
            raise ValueError(f"{criterion_id} requires integer score 0–2")
        if problem is not None:
            require_text(problem, f"{criterion_id}.reference_problem")
    return rows


def score_components(criteria_scores: list[dict]) -> dict:
    count = len(criteria_scores)
    if not count:
        raise ValueError("Scoring requires at least one criterion")
    earned = sum(row["score"] for row in criteria_scores)
    sample_score = earned / (2 * count)
    return {
        "criterion_count": count, "max_points": 2 * count, "earned_points": earned,
        "sample_score": sample_score, "sample_score_10": sample_score * 10,
    }


def aggregate(sample_scores: list[float], selected: int) -> dict:
    conclusion_score = mean(sample_scores) if sample_scores else None
    return {
        "conclusion_score": conclusion_score,
        "conclusion_score_10": None if conclusion_score is None else conclusion_score * 10,
        "score_denominator": len(sample_scores), "complete_score": bool(selected) and len(sample_scores) == selected,
    }


def parse_evaluation(sample, answer: str, raw: str) -> dict:
    scores = parse_scores(raw, sample.criteria)
    components = score_components(scores)
    return {"criterion_scores": scores, "score_components": components,
            "needs_review": any(row["reference_problem"] is not None for row in scores)}
