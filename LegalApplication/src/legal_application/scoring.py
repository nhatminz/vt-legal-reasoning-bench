"""IMRS score aggregation and legacy quote-based evidence validation."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from statistics import mean

from jsonschema import Draft202012Validator

from shared.evaluation.schema import load_schema
from shared.evaluation.storage import sha256, strict_json
from shared.evaluation.validation import JudgeValidationError

from .data import Sample
from .evidence import EvidenceMatcher

IMRS_METRIC = "imrs_v1"
JUDGE_VALIDATION_PROTOCOL = "imrs_evidence_v5"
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


def application_components(issue_results: list[dict]) -> dict:
    scores = [issue["application_score"] for issue in issue_results if issue["application_score"] is not None]
    average = mean(scores) if scores else None
    return {"application_score": average, "application_score_10": 10 * average if average is not None else None,
            "issues": issue_results}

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


def _check_evidence(item: dict, issue: int, matcher: EvidenceMatcher, errors: list[dict], events: list[dict]) -> dict:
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
        else:
            result = matcher.resolve(quote)
            if result.span:
                span = result.span.audit(matcher.answer)
                excerpts.append(span["recovered_evidence"])
                if result.span.method != "exact":
                    events.append(_evidence_issue(issue, identifier, index, quote, **span))
                continue
            reason = "evidence must be a continuous verbatim excerpt of model_answer: " + result.reason
        error = _evidence_issue(issue, identifier, index, quote, reason)
        if isinstance(quote, str) and quote.strip() and result.suggestions:
            error["candidate_excerpts"] = [span.audit(matcher.answer) for span in result.suggestions]
        errors.append(error)
        excerpts.append(quote)
    return {**item, _EVIDENCE: excerpts}


def _validate_labels(labels: dict, sample: Sample, matcher: EvidenceMatcher) -> tuple[dict, list[dict], list[dict]]:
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
    events = []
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
            validated_scores.append(_check_evidence(item, issue, matcher, evidence_errors, events))
        validated_rows.append({**row, "criterion_scores": validated_scores})
        issue_score = sum(item["score"] for item in scores) / (2 * len(expected_ids)) if expected_ids else None
        issue_results.append({"issue_index": issue, "scored_criteria": len(scores), "evaluation_status": status,
                              "application_score": issue_score})
    review = any(row["evaluation_status"] != "scored" for row in issue_results)
    if labels["needs_review"] != review or labels["evaluation_status"] != ("needs_review" if review else "completed"):
        raise LabelError("Judge sample review status is inconsistent with its issue evaluations")
    components = application_components(issue_results)
    return {**labels, "issues_evaluation": validated_rows, "score_components": components}, evidence_errors, events


def _raise_evidence_errors(errors: list[dict]) -> None:
    locations = ", ".join(f"{item['criterion_id']}[{item['evidence_index']}]" for item in errors)
    message = f"Invalid Judge evidence at {locations}: {errors[0]['reason']}"
    raise LabelError(message, kind="invalid_judge_evidence", errors=errors)


def score_rubric_labels(labels: dict, sample: Sample, answer: str) -> dict:
    parsed, errors, _ = _validate_labels(labels, sample, EvidenceMatcher(answer))
    if errors:
        _raise_evidence_errors(errors)
    return parsed["score_components"]


def _escape_controls(raw: str) -> tuple[str, list[int]]:
    parts, offsets = [], []
    quoted = escaped = False
    last = 0
    for index, char in enumerate(raw):
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif quoted and ord(char) < 32:
            parts.extend((raw[last:index], json.dumps(char)[1:-1]))
            offsets.append(index)
            last = index + 1
    parts.append(raw[last:])
    return "".join(parts), offsets


def _parse_labels(raw: str, audit: dict):
    try:
        try:
            labels = strict_json(raw)
        except json.JSONDecodeError as exc:
            if not exc.msg.startswith("Invalid control character"):
                raise
            escaped, offsets = _escape_controls(raw)
            labels = strict_json(escaped)
            audit["json_control_offsets"] = offsets
        # Reject lone surrogate escapes before labels can enter a UTF-8 checkpoint or repair request.
        if "\\u" in raw:
            json.dumps(labels, ensure_ascii=False).encode("utf-8")
        return labels
    except (ValueError, RecursionError) as exc:
        raise LabelError(f"response is not strict JSON: {exc}", kind="invalid_judge_json") from None


def parse_evaluation(sample: Sample, answer: str, raw: str) -> dict:
    return repair_parser(sample, answer)(raw)


def _by_criterion(errors: list[dict]) -> dict[str, dict]:
    indexed = {}
    for error in errors:
        indexed.setdefault(error["criterion_id"], {})[error["evidence_index"]] = error
    return indexed


def _valid_quotes(item: dict, problems: dict) -> list[tuple[int, str]]:
    quotes = item.get(_EVIDENCE)
    if not isinstance(quotes, list) or None in problems:
        return []
    return [(i, quote) for i, quote in enumerate(quotes) if i not in problems]


def _repair_event(error: dict, quote: str | None, matcher: EvidenceMatcher, reason: str) -> dict:
    span = matcher.resolve(quote).span if quote is not None else None
    source = span.audit(matcher.answer) if span else {}
    return {**error, **source, "method": "judge_repair", "reason": reason}


def _restore_locked(labels: dict, previous: dict, prior_errors: list[dict]) -> tuple[dict, list[dict]]:
    # Restore locked entries only when the document, issue headers and set of
    # criterion IDs identify every original entry unambiguously.
    if not isinstance(labels, dict) or any(labels.get(key) != previous[key] for key in
                                           ("doc_name", "category", "needs_review", "evaluation_status")):
        return labels, []
    rows = labels.get("issues_evaluation")
    if not isinstance(rows, list) or len(rows) != len(previous["issues_evaluation"]):
        return labels, []
    affected = _by_criterion(prior_errors)
    restored, events = [], []
    for old, new in zip(previous["issues_evaluation"], rows):
        if not isinstance(new, dict) or any(new.get(key) != old.get(key) for key in
                                            ("issue_index", "evaluation_status", "review_reason")):
            return labels, []
        scores = new.get("criterion_scores")
        if not isinstance(scores, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("criterion_id"), str) for item in scores
        ):
            return labels, []
        locked = {item["criterion_id"]: item for item in old["criterion_scores"]}
        ids = [item["criterion_id"] for item in scores]
        if len(ids) != len(locked) or set(ids) != locked.keys():
            return labels, []
        kept = []
        for item in scores:
            identifier = item["criterion_id"]
            value = item if identifier in affected else locked[identifier]
            if value != item:
                events.append(_evidence_issue(old["issue_index"], identifier, None, None,
                                             "restored a previously validated criterion", method="locked_criterion"))
            kept.append(value)
        restored.append({**new, "criterion_scores": kept})
    return {**labels, "issues_evaluation": restored}, events


def _merge_evidence(old, new, prior, current, matcher, events):
    good = _valid_quotes(old, prior)
    echoes = Counter(quote for _, quote in good)
    replacements = []
    for index, quote in _valid_quotes(new, current):
        if echoes[quote]:
            echoes[quote] -= 1
        else:
            replacements.append((index, quote))
    if None in prior:
        if not replacements:
            if old["score"] == 0 and not current and new.get(_EVIDENCE) == []:
                return {**old, _EVIDENCE: []}, []
            return old, []
        events.extend(_repair_event(prior[None], quote, matcher, "Judge supplied previously missing evidence")
                      for _, quote in replacements)
        return {**old, _EVIDENCE: [quote for _, quote in replacements]}, [index for index, _ in replacements]

    repaired, adopted = [], []
    remaining = iter(replacements)
    # A complete response that echoes all locked evidence may explicitly omit an
    # invalid excerpt. A partial response cannot erase the unresolved slots.
    may_omit = (old["score"] == 0 or bool(good or replacements)) and not any(echoes.values()) and not current
    for index, quote in enumerate(old[_EVIDENCE]):
        if index not in prior:
            repaired.append(quote)
        elif replacement := next(remaining, None):
            proposed_index, proposed_quote = replacement
            repaired.append(proposed_quote)
            adopted.append(proposed_index)
            events.append(_repair_event(prior[index], proposed_quote, matcher, "Judge replaced the invalid excerpt"))
        elif may_omit:
            events.append({**prior[index], "method": "judge_omit",
                           "reason": "Judge omitted the invalid excerpt and supplied valid evidence"})
        else:
            repaired.append(quote)
    if not current:
        for proposed_index, proposed_quote in remaining:
            repaired.append(proposed_quote)
            adopted.append(proposed_index)
            events.append(_repair_event(prior[next(reversed(prior))], proposed_quote, matcher,
                                        "Judge supplied an additional excerpt for the affected criterion"))
    return {**old, _EVIDENCE: repaired}, adopted


def _merge_repair(previous: dict, current: dict, prior_errors: list[dict], errors: list[dict],
                  matcher: EvidenceMatcher) -> tuple[dict, list[dict], set[tuple[str, int]]]:
    prior = _by_criterion(prior_errors)
    pending = _by_criterion(errors)
    rows, events, adopted = [], [], set()
    for old, new in zip(previous["issues_evaluation"], current["issues_evaluation"]):
        issue = old["issue_index"]
        header = {key: old[key] for key in ("issue_index", "evaluation_status", "review_reason") if key in old}
        if old["evaluation_status"] != new["evaluation_status"] or old.get("review_reason") != new.get("review_reason"):
            conflict = _evidence_issue(issue, None, None, None, "keep the existing issue status and review reason",
                                       expected=header)
            raise LabelError("Judge repair changed an issue review status or reason",
                             kind="invalid_judge_evidence", errors=[conflict, *prior_errors])
        updated = {item["criterion_id"]: item for item in new["criterion_scores"]}
        scores = []
        for old_item in old["criterion_scores"]:
            identifier = old_item["criterion_id"]
            new_item = updated[identifier]
            affected = prior.get(identifier)
            if not affected:
                scores.append(old_item)
            elif old_item["score"] == new_item["score"]:
                repaired, indices = _merge_evidence(old_item, new_item, affected, pending.get(identifier, {}),
                                                    matcher, events)
                scores.append(repaired)
                adopted.update((identifier, index) for index in indices)
            elif identifier not in pending and old_item["explanation"].strip() != new_item["explanation"].strip():
                scores.append(new_item)
                events.append(_evidence_issue(issue, identifier, None, None,
                                             "Judge rescored an affected criterion and supplied a new explanation",
                                             method="judge_rescore", old_score=old_item["score"], score=new_item["score"]))
                for index, quote in enumerate(new_item[_EVIDENCE]):
                    location = _evidence_issue(issue, identifier, index, None, "")
                    events.append(_repair_event(location, quote, matcher, "Judge supplied evidence for the new score"))
                    adopted.add((identifier, index))
            else:
                scores.append(old_item)
                reason = ("revised score still has invalid evidence" if identifier in pending
                          else "score change requires a new rubric-grounded explanation")
                events.append(_evidence_issue(issue, identifier, None, None, reason, method="rejected_rescore",
                                             proposed_errors=list(pending.get(identifier, {}).values())))
        rows.append({**header, "criterion_scores": scores})
    return {"doc_name": previous["doc_name"], "category": previous["category"], "issues_evaluation": rows,
            "needs_review": previous["needs_review"], "evaluation_status": previous["evaluation_status"]}, events, adopted


def repair_parser(sample: Sample, answer: str):
    matcher = EvidenceMatcher(answer)
    previous, previous_errors = None, []
    history = []
    attempt = 0

    def parse(raw: str) -> dict:
        nonlocal previous, previous_errors, attempt
        attempt += 1
        audit = {"attempt": attempt, "judge_retry_required": attempt > 1, "events": [],
                 "response_sha256": sha256(raw.encode("utf-8", errors="surrogatepass"))}
        starting_errors = previous_errors
        try:
            labels = _parse_labels(raw, audit)
            if previous is not None:
                labels, audit["events"] = _restore_locked(labels, previous, starting_errors)
            parsed, errors, events = _validate_labels(labels, sample, matcher)
            if previous is not None:
                merged, changes, adopted = _merge_repair(previous, parsed, starting_errors, errors, matcher)
                audit["events"].extend([
                    event for event in events if (event["criterion_id"], event["evidence_index"]) in adopted
                ] + changes)
                parsed, errors, _ = _validate_labels(merged, sample, matcher)
            else:
                audit["events"] = events
            previous, previous_errors = parsed, errors
            if errors:
                rejected_rescores = [event for event in audit["events"] if event["method"] == "rejected_rescore"]
                _raise_evidence_errors([*errors, *rejected_rescores])
        except LabelError as exc:
            if exc.kind != "invalid_judge_evidence" and previous_errors:
                exc.errors = [*exc.errors, *previous_errors]
            exc.errors = [_audit_location(item, sample.doc_name, audit) for item in exc.errors]
            if exc.kind == "invalid_judge_evidence":
                exc.errors = [{**item, "method": "rejected"} for item in exc.errors]
            _record_audit(history, audit, sample.doc_name)
            exc.recovery = audit
            raise
        _record_audit(history, audit, sample.doc_name)
        return {**parsed, "evidence_recovery": {"judge_attempts": attempt, "attempts": history.copy()}}

    return parse


def _audit_location(item, doc_name, audit):
    return {**item, "doc_name": doc_name, "attempt": audit["attempt"],
            "judge_retry_required": audit["judge_retry_required"]}


def _record_audit(history, audit, doc_name):
    audit["events"] = [_audit_location(event, doc_name, audit) for event in audit["events"]]
    history.append(audit)


def restore_evaluation(sample: Sample, answer: str, raw: str, calls: list[dict]) -> dict:
    if not calls or any(not isinstance(call, dict) for call in calls) or calls[-1].get("error_type"):
        raise ValueError("Invalid Judge call checkpoint")
    parse = repair_parser(sample, answer)
    for call in calls:
        kind = call.get("error_type")
        if kind in {"invalid_judge_json", "invalid_judge_schema", "invalid_judge_evidence"}:
            failed = call.get("raw_response")
            if not isinstance(failed, str) or call.get("finish_reason") not in (None, "stop"):
                raise ValueError("Invalid Judge repair attempt checkpoint")
            try:
                parse(failed)
            except LabelError as exc:
                if exc.kind == kind:
                    continue
            raise ValueError("Judge repair attempt does not replay as recorded")
    return parse(raw)
