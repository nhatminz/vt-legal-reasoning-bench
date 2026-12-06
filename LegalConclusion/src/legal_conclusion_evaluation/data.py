from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from shared.evaluation.schema import load_schema, require_text
from shared.evaluation.storage import canonical_hash, read_hashed_jsonl, strict_json

RULE_FIELDS = ("law_str", "citation_str", "context_text")


@dataclass(frozen=True)
class Sample:
    identity: dict
    model_input: dict | str
    expected_answer: str
    criteria: list[dict]

    @property
    def doc_name(self) -> str:
        return self.identity["doc_name"]

    def judge_input(self, model_answer: str) -> dict:
        return {"input": self.model_input, "expected_answer": self.expected_answer,
                "rubrics": {"criteria": self.criteria}, "model_answer": model_answer}


@lru_cache
def _text_input_validator() -> Draft202012Validator:
    definition = load_schema(__package__, "final_dataset")
    return Draft202012Validator({
        **definition, "properties": {**definition["properties"], "input": {"type": "string", "minLength": 1}},
    })


@lru_cache
def _input_validator() -> Draft202012Validator:
    return Draft202012Validator(load_schema(__package__, "final_dataset"))


def _model_input(row: dict) -> dict | str:
    original = row.get("input")
    if isinstance(original, str):
        require_text(original, "input")
        stripped = original.lstrip()
        if not stripped.startswith("{"):
            error = next(_text_input_validator().iter_errors(row), None)
            if error is not None:
                raise ValueError(f"evaluation dataset at {error.json_path}: failed {error.validator} validation")
            return original
        try:
            original = strict_json(stripped)
        except ValueError as exc:
            raise ValueError(f"input contains an invalid JSON object: {exc}") from None
    if not isinstance(original, dict):
        raise ValueError(f"input must be a JSON object or non-blank text, got {type(original).__name__}")

    error = next(_input_validator().iter_errors({**row, "input": original}), None)
    if error is not None:
        raise ValueError(f"evaluation dataset at {error.json_path}: failed {error.validator} validation")
    return {
        "facts_clean": require_text(original["facts_clean"], "input.facts_clean"),
        "issues": original["issues"],
        "rules": [{key: rule[key] for key in RULE_FIELDS} for rule in original["rules"]],
        "application": original["application"],
    }


def read_dataset(path: Path, *, facts_only: bool = False) -> tuple[dict[str, Sample], str]:
    rows, digest = read_hashed_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: dataset is empty")
    samples = {}
    for line, row in enumerate(rows, 1):
        try:
            model_input = _model_input(row)
            if facts_only and not isinstance(model_input, dict):
                raise ValueError("E2E requires structured input with a separate facts_clean field")
            name = require_text(row["doc_name"], "doc_name")
            if name in samples:
                raise ValueError(f"duplicate doc_name {name!r}")
            criteria = row["rubrics"]["criteria"]
            if len({criterion["criterion_id"] for criterion in criteria}) != len(criteria):
                raise ValueError("duplicate rubric criterion_id")
            for criterion in criteria:
                criterion_id = criterion["criterion_id"]
                require_text(criterion["description"], f"{criterion_id}.description")
                require_text(criterion["evidence"], f"{criterion_id}.evidence")
            identity = {
                "doc_name": name, "category": require_text(row["category"], "category"), "input_line": line,
                "sample_sha256": canonical_hash(row), "input_sha256": canonical_hash(model_input),
            }
            actual_input = model_input["facts_clean"] if facts_only else model_input
            identity["model_input_sha256"] = canonical_hash(actual_input)
            samples[name] = Sample(identity, model_input, require_text(row["expected_answer"], "expected_answer"), criteria)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"{path}:{line}: {exc}") from None
    return samples, digest
