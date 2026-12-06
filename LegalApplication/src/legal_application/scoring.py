from __future__ import annotations

from statistics import mean
from unicodedata import normalize

from jsonschema import Draft202012Validator

from shared.evaluation.schema import load_schema
from shared.evaluation.storage import strict_json

from .data import Sample

IMRS_METRIC = "imrs_v1"
RUBRIC_JUDGE_SCHEMA = load_schema(__package__, "rubric_judge")
_VALIDATOR = Draft202012Validator(RUBRIC_JUDGE_SCHEMA)


class LabelError(ValueError):
    pass


def evaluation_plan(sample: Sample) -> dict:
    issues = [
        {"issue_index": issue["issue_index"], "criterion_ids": [c["criterion_id"] for c in issue["criteria"]],
         "evaluation_status": "scored" if issue["criteria"] else "unscorable"}
        for issue in sample.raw["rubrics"]["issues"]
    ]
    return {"issues": issues, "needs_review": any(not issue["criterion_ids"] for issue in issues)}


def normalized_excerpt(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def score_rubric_labels(labels: dict, sample: Sample, answer: str) -> dict:
    error = next(_VALIDATOR.iter_errors(labels), None)
    if error:
        raise LabelError(f"rubric Judge schema at {error.json_path}: {error.validator}")
    if labels["doc_name"] != sample.doc_name or labels["category"] != sample.raw["category"]:
        raise LabelError("Judge doc_name/category mismatch")
    planned_issues = evaluation_plan(sample)["issues"]
    rows = labels["issues_evaluation"]
    if len(rows) != len(planned_issues):
        raise LabelError("Judge must return exactly one result per issue")
    issue_results = []
    normalized_answer = normalized_excerpt(answer)
    for row, planned in zip(rows, planned_issues):
        issue = planned["issue_index"]
        status = row["evaluation_status"]
        reference_review = status == "needs_review" and planned["evaluation_status"] == "scored"
        if row["issue_index"] != issue or (status != planned["evaluation_status"] and not reference_review):
            raise LabelError(f"Issue {issue}: index or review status mismatch")
        reason = row.get("review_reason")
        if reference_review and not (reason or "").strip():
            raise LabelError(f"Issue {issue}: reference review requires a reason")
        if reason is not None and (not reason.strip() or status == "scored"):
            raise LabelError(f"Issue {issue}: review_reason must explain an unscored issue")
        scores = row["criterion_scores"]
        ids = [item["criterion_id"] for item in scores]
        expected_ids = [] if reference_review else planned["criterion_ids"]
        if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
            raise LabelError(f"Issue {issue}: must score every eligible criterion exactly once")
        for item in scores:
            if type(item["score"]) is not int:
                raise LabelError(f"{item['criterion_id']}: score must be integer 0, 1 or 2")
            quotes = [normalized_excerpt(quote) for quote in item["evidence_from_model_answer"]]
            if ((item["score"] > 0 and not quotes)
                    or any(not quote or quote not in normalized_answer for quote in quotes)):
                raise LabelError(f"{item['criterion_id']}: evidence must be a continuous verbatim excerpt of model_answer")
            if not item["explanation"].strip():
                raise LabelError(f"{item['criterion_id']}: missing explanation")
        issue_score = sum(item["score"] for item in scores) / (2 * len(expected_ids)) if status == "scored" else None
        issue_results.append({"issue_index": issue, "scored_criteria": len(scores), "evaluation_status": status,
                              "application_score": issue_score})
    review = any(row["evaluation_status"] != "scored" for row in issue_results)
    if labels["needs_review"] != review or labels["evaluation_status"] != ("needs_review" if review else "completed"):
        raise LabelError("Judge sample review status is inconsistent with its issue evaluations")
    application = None if review else mean(row["application_score"] for row in issue_results)
    return {"application_score": application, "application_score_10": 10 * application if application is not None else None,
            "issues": issue_results}


def parse_evaluation(sample: Sample, answer: str, raw: str) -> dict:
    try:
        labels = strict_json(raw)
    except ValueError:
        raise LabelError("response is not a strict JSON object") from None
    return {**labels, "score_components": score_rubric_labels(labels, sample, answer)}
