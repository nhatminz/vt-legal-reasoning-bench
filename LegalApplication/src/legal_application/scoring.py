from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from statistics import mean

from jsonschema import Draft202012Validator

from shared.evaluation.schema import load_schema
from shared.evaluation.storage import strict_json
from shared.evaluation.validation import JudgeValidationError

from .data import Sample
from .evidence import EvidenceMatcher

IMRS_METRIC = "imrs_v1"
JUDGE_VALIDATION_PROTOCOL = "imrs_evidence_v3"
RUBRIC_JUDGE_SCHEMA = load_schema(__package__, "rubric_judge")
_EVIDENCE = "evidence_from_model_answer"


def _structure_validator() -> Draft202012Validator:
    # Validate evidence separately so missing, malformed and invalid quotes get precise diagnostics.
    schema = deepcopy(RUBRIC_JUDGE_SCHEMA)
    issue = schema["properties"]["issues_evaluation"]["items"]
    for criterion in issue["properties"]["criterion_scores"]["items"]["anyOf"]:
        criterion["required"].remove(_EVIDENCE)
        criterion["properties"][_EVIDENCE] = {}
    return Draft202012Validator(schema)


_VALIDATOR = _structure_validator()


class LabelError(JudgeValidationError):
    def __init__(self, message: str, *, kind: str = "invalid_judge_schema", errors: list[dict] | None = None):
        super().__init__(kind, message, errors or [{"reason": message}])


def evaluation_plan(sample: Sample) -> dict:
    issues = [
        {"issue_index": issue["issue_index"], "criterion_ids": [c["criterion_id"] for c in issue["criteria"]],
         "evaluation_status": "scored" if issue["criteria"] else "unscorable"}
        for issue in sample.raw["rubrics"]["issues"]
    ]
    return {"issues": issues, "needs_review": any(not issue["criterion_ids"] for issue in issues)}


def _evidence_issue(issue: int, criterion_id: str | None, index: int | None, evidence, reason: str, **details) -> dict:
    return {"issue_id": f"I{issue}", "criterion_id": criterion_id, "evidence_index": index,
            "evidence": evidence, "reason": reason, **details}


def _check_evidence(item: dict, issue: int, matcher: EvidenceMatcher, errors: list[dict]) -> dict:
    quotes = item.get(_EVIDENCE)
    identifier = item["criterion_id"]
    if not isinstance(quotes, list):
        reason = "missing evidence_from_model_answer" if _EVIDENCE not in item else "evidence must be an array of excerpts"
        errors.append(_evidence_issue(issue, identifier, None, quotes, reason))
        return item
    if item["score"] > 0 and not quotes:
        errors.append(_evidence_issue(issue, identifier, None, quotes, "score 1 or 2 requires at least one excerpt"))
    excerpts = []
    for index, quote in enumerate(quotes):
        if not isinstance(quote, str) or not quote.strip():
            reason = "evidence must be a non-blank string"
        elif (excerpt := matcher.match(quote)) is not None:
            excerpts.append(excerpt)
            continue
        else:
            reason = "evidence must be a continuous verbatim excerpt of model_answer"
        errors.append(_evidence_issue(issue, identifier, index, quote, reason))
        excerpts.append(quote)
    return {**item, _EVIDENCE: excerpts}


def _validate_labels(labels: dict, sample: Sample, answer: str) -> tuple[dict, list[dict]]:
    error = next(_VALIDATOR.iter_errors(labels), None)
    if error:
        raise LabelError(f"rubric Judge schema at {error.json_path}: {error.message}")
    if labels["doc_name"] != sample.doc_name or labels["category"] != sample.raw["category"]:
        raise LabelError("Judge doc_name/category mismatch")
    planned_issues = evaluation_plan(sample)["issues"]
    rows = labels["issues_evaluation"]
    if len(rows) != len(planned_issues):
        raise LabelError("Judge must return exactly one result per issue")
    issue_results = []
    validated_rows = []
    evidence_errors = []
    matcher = EvidenceMatcher(answer)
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
            raise LabelError(f"Issue {issue}: review_reason must explain why the issue needs review")
        scores = row["criterion_scores"]
        ids = [item["criterion_id"] for item in scores]
        expected_ids = planned["criterion_ids"]
        if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
            raise LabelError(f"Issue {issue}: must score every eligible criterion exactly once")
        validated_scores = []
        for item in scores:
            if type(item["score"]) is not int:
                raise LabelError(f"{item['criterion_id']}: score must be integer 0, 1 or 2")
            if not item["explanation"].strip():
                raise LabelError(f"{item['criterion_id']}: missing explanation")
            validated_scores.append(_check_evidence(item, issue, matcher, evidence_errors))
        validated_rows.append({**row, "criterion_scores": validated_scores})
        issue_score = sum(item["score"] for item in scores) / (2 * len(expected_ids)) if expected_ids else None
        issue_results.append({"issue_index": issue, "scored_criteria": len(scores), "evaluation_status": status,
                              "application_score": issue_score})
    review = any(row["evaluation_status"] != "scored" for row in issue_results)
    if labels["needs_review"] != review or labels["evaluation_status"] != ("needs_review" if review else "completed"):
        raise LabelError("Judge sample review status is inconsistent with its issue evaluations")
    issue_scores = [row["application_score"] for row in issue_results if row["application_score"] is not None]
    application = mean(issue_scores) if issue_scores else None
    components = {"application_score": application,
                  "application_score_10": 10 * application if application is not None else None, "issues": issue_results}
    return {**labels, "issues_evaluation": validated_rows, "score_components": components}, evidence_errors


def _raise_evidence_errors(errors: list[dict]) -> None:
    message = "Invalid Judge evidence: " + json.dumps(errors, ensure_ascii=False)
    raise LabelError(message, kind="invalid_judge_evidence", errors=errors)


def score_rubric_labels(labels: dict, sample: Sample, answer: str) -> dict:
    parsed, errors = _validate_labels(labels, sample, answer)
    if errors:
        _raise_evidence_errors(errors)
    return parsed["score_components"]


def _parse_labels(raw: str):
    try:
        labels = strict_json(raw)
        # Reject lone surrogate escapes before labels can enter a UTF-8 checkpoint or repair request.
        if "\\u" in raw:
            json.dumps(labels, ensure_ascii=False).encode("utf-8")
        return labels
    except (ValueError, RecursionError) as exc:
        raise LabelError(f"response is not strict JSON: {exc}", kind="invalid_judge_json") from None


def parse_evaluation(sample: Sample, answer: str, raw: str) -> dict:
    parsed, errors = _validate_labels(_parse_labels(raw), sample, answer)
    if errors:
        _raise_evidence_errors(errors)
    return parsed


def _repair_conflicts(previous: dict, current: dict, prior_errors: list[dict]) -> list[dict]:
    invalid = {}
    for error in prior_errors:
        invalid.setdefault(error["criterion_id"], set()).add(error["evidence_index"])
    errors = []
    for old, new in zip(previous["issues_evaluation"], current["issues_evaluation"]):
        issue = old["issue_index"]
        header = {key: old[key] for key in ("issue_index", "evaluation_status", "review_reason") if key in old}
        if old["evaluation_status"] != new["evaluation_status"] or old.get("review_reason") != new.get("review_reason"):
            errors.append(_evidence_issue(issue, None, None, None, "keep the existing issue status and review reason",
                                          expected=header))
            continue
        updated = {item["criterion_id"]: item for item in new["criterion_scores"]}
        for old_item in old["criterion_scores"]:
            identifier = old_item["criterion_id"]
            new_item = updated[identifier]
            if identifier not in invalid:
                if old_item != new_item:
                    errors.append(_evidence_issue(issue, identifier, None, new_item.get(_EVIDENCE),
                                                  "keep the valid criterion result unchanged", expected=old_item))
                continue
            old_quotes = old_item.get(_EVIDENCE)
            if not isinstance(old_quotes, list):
                continue
            good = [(i, quote) for i, quote in enumerate(old_quotes) if i not in invalid[identifier]]
            new_quotes = new_item.get(_EVIDENCE)
            remaining = Counter(quote for quote in (new_quotes if isinstance(new_quotes, list) else [])
                                if isinstance(quote, str))
            for index, quote in good:
                if remaining[quote] == 0:
                    errors.append(_evidence_issue(issue, identifier, index, quote, "restore the previously valid excerpt"))
                else:
                    remaining[quote] -= 1
    return errors


def repair_parser(sample: Sample, answer: str):
    previous = None
    previous_errors = []

    def parse(raw: str) -> dict:
        nonlocal previous, previous_errors
        parsed, errors = _validate_labels(_parse_labels(raw), sample, answer)
        if previous is not None and (conflicts := _repair_conflicts(previous, parsed, previous_errors)):
            _raise_evidence_errors(errors + conflicts)
        if errors:
            previous, previous_errors = parsed, errors
            _raise_evidence_errors(errors)
        return parsed

    return parse
