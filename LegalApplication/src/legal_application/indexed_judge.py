"""The IMRS v5 wire schema and replayable criterion-level validation."""

from __future__ import annotations

import json
from math import isfinite

from shared.evaluation.storage import canonical_hash, sha256

from .evidence_index import index_evidence
from .scoring import _escape_controls, application_components


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _grade_schema(scores, evidence, *, rescore=False):
    properties = {
        "score": {"type": "integer", "enum": scores},
        "explanation": {"type": "string", "minLength": 1},
        "evidence_ids": evidence,
        "reference_problem": {"type": ["string", "null"], "minLength": 1},
    }
    if rescore:
        properties["rescore_reason"] = {"type": "string", "minLength": 1}
    return _object(properties)


def judge_schema(targets, drafts, evidence_ids) -> dict:
    ids = list(evidence_ids)
    evidence = {"type": "array", "items": {"$ref": "#/$defs/evidence_id"}}
    positive = {**evidence, "minItems": 1}
    criteria = {}
    for criterion in targets:
        if criterion in drafts:
            score = drafts[criterion]["score"]
            repair = _object({"evidence_ids": positive if score else evidence})
            variants = [repair]
            if score:
                variants.append(_grade_schema([0], evidence, rescore=True))
            higher = [value for value in (1, 2) if value != score]
            variants.append(_grade_schema(higher, positive, rescore=True))
        else:
            variants = [_grade_schema([0], evidence), _grade_schema([1, 2], positive)]
        criteria[criterion] = {"anyOf": variants}
    schema = _object({"criteria": _object(criteria)})
    if targets:
        schema["$defs"] = {"evidence_id": {"type": "string", "enum": ids} if ids else {"not": {}}}
    return schema


class _JSONObject(dict):
    def __init__(self, pairs):
        super().__init__()
        self.duplicates = set()
        for key, value in pairs:
            if key in self:
                self.duplicates.add(key)
            self[key] = value


def _finite_number(raw):
    value = float(raw)
    if not isfinite(value):
        raise ValueError("JSON number must be finite")
    return value


def _decode(raw: str):
    def decode(text):
        return json.loads(text, object_pairs_hook=_JSONObject, parse_float=_finite_number,
                          parse_constant=_finite_number)

    try:
        decoded, offsets = decode(raw), []
    except json.JSONDecodeError as exc:
        if not exc.msg.startswith("Invalid control character"):
            raise
        repaired, offsets = _escape_controls(raw)
        decoded = decode(repaired)
    if "\\u" in raw:
        json.dumps(decoded, ensure_ascii=False).encode("utf-8")
    return decoded, offsets


def _diagnostic(kind, reason, criterion=None, **details):
    result = {"kind": kind, "reason": reason, **details}
    if criterion is not None:
        result.update(criterion_id=criterion, issue_id=criterion.split("_", 1)[0])
    return result


def _text(value):
    return isinstance(value, str) and bool(value.strip())


class IndexedEvaluation:
    """Accumulate immutable validated criteria and evidence-only repair drafts."""

    def __init__(self, sample, answer):
        self.sample = sample
        self.index = index_evidence(answer)
        self.target_ids = tuple(criterion["criterion_id"] for issue in sample.raw["rubrics"]["issues"]
                                for criterion in issue["criteria"])
        self.accepted = {}
        self.drafts = {}
        self.attempts = []

    @property
    def pending(self) -> list[str]:
        return [criterion for criterion in self.target_ids if criterion not in self.accepted]

    def schema(self, targets):
        selectable = [identifier for identifier, passage in self.index.items() if passage.text.strip()]
        return judge_schema(targets, self.drafts, selectable)

    def _apply_grade(self, criterion, row):
        schema_issue = lambda reason: _diagnostic("invalid_judge_schema", reason, criterion)
        if not isinstance(row, _JSONObject) or row.duplicates:
            return schema_issue("criterion must be an object with unique fields")
        prior = self.drafts.get(criterion)
        evidence_only = prior is not None and row.keys() == {"evidence_ids"}
        if evidence_only:
            base = {key: prior[key] for key in ("score", "explanation", "reference_problem")}
        else:
            fields = {"score", "explanation", "reference_problem", "evidence_ids"}
            if set(row) - fields != ({"rescore_reason"} if prior is not None else set()):
                return schema_issue("unexpected fields or missing explicit rescore_reason")
            score = row.get("score")
            explanation = row.get("explanation")
            problem = row.get("reference_problem")
            if (type(score) is not int or score not in (0, 1, 2) or not _text(explanation)
                    or "reference_problem" not in row or (problem is not None and not _text(problem))):
                return schema_issue("score, explanation and reference_problem must conform to the criterion schema")
            if prior is not None and (score == prior["score"] or not _text(row.get("rescore_reason"))
                                      or explanation.strip() == prior["explanation"].strip()):
                return schema_issue("rescore requires a changed score, a new explanation and a rubric-grounded reason")
            base = {"score": score, "explanation": explanation, "reference_problem": problem}
        ids = row.get("evidence_ids")
        valid = []
        seen = set()
        invalid = []
        if isinstance(ids, list):
            for index, evidence in enumerate(ids):
                if (not isinstance(evidence, str) or evidence not in self.index
                        or not self.index[evidence].text.strip() or evidence in seen):
                    invalid.append({"evidence_index": index, "evidence_id": evidence})
                else:
                    valid.append(evidence)
                    seen.add(evidence)
        preserved = prior["valid_evidence_ids"] if evidence_only else []
        if (not isinstance(ids, list) or invalid or (base["score"] > 0 and not valid)
                or not set(preserved).issubset(valid)):
            # A rejected rescore cannot replace the original draft or its locked evidence.
            if prior is None or evidence_only:
                self.drafts[criterion] = {**base, "valid_evidence_ids": list(dict.fromkeys([*preserved, *valid]))}
            return _diagnostic("invalid_judge_evidence",
                               "provide valid distinct evidence_ids, preserve valid IDs during repair, "
                               "and cite at least one passage for a positive score",
                               criterion, invalid_evidence=invalid)
        self.accepted[criterion] = {**base, "evidence_ids": valid,
                                    **({"rescore_reason": row["rescore_reason"]} if prior and not evidence_only else {})}
        self.drafts.pop(criterion, None)
        return None

    def _apply_response(self, targets, raw: str) -> tuple[list[str], list[dict], list[int]]:
        try:
            response, offsets = _decode(raw)
        except (ValueError, RecursionError) as exc:
            return [], [_diagnostic("invalid_judge_json", str(exc))], []
        if not isinstance(response, _JSONObject) or "criteria" in response.duplicates:
            return [], [_diagnostic("invalid_judge_schema", "expected a unique criteria object")], offsets
        rows = response.get("criteria")
        if not isinstance(rows, _JSONObject):
            return [], [_diagnostic("invalid_judge_schema", "missing keyed criteria object")], offsets

        errors, accepted = [], []
        if set(response) != {"criteria"}:
            errors.append(_diagnostic("invalid_judge_schema", "unexpected top-level fields"))
        if unexpected := sorted(rows.keys() - set(targets)):
            errors.append(_diagnostic("invalid_judge_schema", "unexpected criteria", unexpected=unexpected))
        for criterion in targets:
            if criterion in rows.duplicates:
                errors.append(_diagnostic("invalid_judge_schema", "duplicate criterion key", criterion))
            elif criterion not in rows:
                errors.append(_diagnostic("invalid_judge_schema", "missing criterion", criterion))
            elif error := self._apply_grade(criterion, rows[criterion]):
                errors.append(error)
            else:
                accepted.append(criterion)
        return accepted, errors, offsets

    def apply_attempt(self, phase, targets, raw, transport_error=None):
        if (phase not in {"full", "targeted", "individual", "secondary"} or not targets
                or (phase == "full" and self.attempts)
                or (phase in {"full", "targeted"} and targets != self.pending)
                or (phase in {"individual", "secondary"} and (len(targets) != 1 or targets[0] not in self.pending))):
            raise ValueError("Invalid IMRS recovery phase or criterion selection")
        schema_hash = canonical_hash(self.schema(targets))
        if transport_error is None:
            accepted, errors, offsets = self._apply_response(targets, raw)
        else:
            accepted, errors, offsets = [], [_diagnostic(transport_error, "Judge request failed")], []
        attempt = {"phase": phase, "targets": targets, "schema_sha256": schema_hash,
                   "transport_error": transport_error, "accepted": accepted, "errors": errors,
                   "response_sha256": sha256(raw.encode("utf-8")) if raw is not None else None}
        if offsets:
            attempt["json_control_offsets"] = offsets
        self.attempts.append(attempt)
        return attempt

    def result(self):
        if self.pending:
            raise ValueError("Cannot score an incomplete criterion checkpoint")
        issues, components = [], []
        for issue in self.sample.raw["rubrics"]["issues"]:
            index = issue["issue_index"]
            scores, reasons = [], []
            for criterion in issue["criteria"]:
                identifier = criterion["criterion_id"]
                row = self.accepted[identifier]
                evidence = [{"evidence_id": eid, "start": self.index[eid].start, "end": self.index[eid].end}
                            for eid in row["evidence_ids"]]
                scores.append({**row, "criterion_id": identifier, "evidence_spans": evidence,
                               "evidence_from_model_answer": [self.index[eid].text for eid in row["evidence_ids"]]})
                if row["reference_problem"] and row["reference_problem"] not in reasons:
                    reasons.append(row["reference_problem"])
            status = ("needs_review" if reasons else "scored") if scores else "unscorable"
            issues.append({"issue_index": index, "evaluation_status": status, "criterion_scores": scores,
                           **({"review_reason": "\n".join(reasons)} if reasons else {})})
            components.append({"issue_index": index, "evaluation_status": status, "scored_criteria": len(scores),
                               "application_score": sum(row["score"] for row in scores) / (2 * len(scores))
                               if scores else None})
        review = any(issue["evaluation_status"] != "scored" for issue in issues)
        return {"doc_name": self.sample.doc_name, "category": self.sample.raw["category"], "issues_evaluation": issues,
                "needs_review": review, "evaluation_status": "needs_review" if review else "completed",
                "score_components": application_components(components),
                "evidence_recovery": {"attempts": self.attempts.copy(),
                                      "indexed_passage_count": len(self.index)}}
