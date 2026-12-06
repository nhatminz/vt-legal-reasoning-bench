from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from shared.evaluation.schema import load_schema, require_text
from shared.evaluation.storage import canonical_hash, read_hashed_jsonl, read_object

CATEGORY_ALIASES = {
    "criminal": "Criminal", "hình sự": "Criminal",
    "civil": "Civil", "dân sự": "Civil",
    "commercial": "Commercial", "kinh doanh thương mại": "Commercial", "kinh doanh, thương mại": "Commercial",
    "marriage & family": "Marriage & Family", "marriage and family": "Marriage & Family",
    "hôn nhân và gia đình": "Marriage & Family", "hngđ": "Marriage & Family",
    "labor": "Labor", "labour": "Labor", "lao động": "Labor",
    "administrative": "Administrative", "hành chính": "Administrative",
}


def canonical_category(value: str) -> str:
    if not isinstance(value, str) or value.strip().casefold() not in CATEGORY_ALIASES:
        raise ValueError(f"Unsupported category {value!r}")
    return CATEGORY_ALIASES[value.strip().casefold()]


@dataclass(frozen=True)
class Sample:
    identity: dict
    raw: dict

    @property
    def doc_name(self) -> str:
        return self.identity["doc_name"]


@lru_cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(load_schema(__package__, "rule_application_dataset"))


def rubric_sample(raw: dict, index: int) -> Sample:
    error = next(_validator().iter_errors(raw), None)
    if error is not None:
        raise ValueError(f"Rule Application v4 schema at {error.json_path}: {error.validator}")
    canonical_category(raw["category"])
    payload = raw["input"]
    for field, value in [("doc_name", raw["doc_name"]), ("facts_clean", payload["facts_clean"]),
                         ("expected_answer", raw["expected_answer"])]:
        require_text(value, field)
    for rule in payload["rules"]:
        for key, value in rule.items():
            if key != "citation_str" or value is not None:
                require_text(value, f"rule.{key}")
    issues = raw["rubrics"]["issues"]
    if [issue["issue_text"] for issue in issues] != payload["issues"]:
        raise ValueError("Rubric issues must match input issues exactly and in order")
    for i, issue in enumerate(issues, 1):
        require_text(issue["issue_text"], "issue_text")
        if issue["issue_index"] != i:
            raise ValueError(f"Expected rubric issue_index={i}")
        if issue["reference_verdict"] is not None:
            require_text(issue["reference_verdict"], "reference_verdict")
        for j, criterion in enumerate(issue["criteria"], 1):
            if criterion["criterion_id"] != f"I{i}_C{j}":
                raise ValueError("Criterion IDs must be unique and in issue order")
            require_text(criterion["description"], "description")
            require_text(criterion["reference_reasoning"], "reference_reasoning")
    return Sample({"doc_name": raw["doc_name"], "category": raw["category"], "input_index": index,
                   "input_line": index + 1, "sample_sha256": canonical_hash(raw),
                   "input_sha256": canonical_hash(payload)}, raw)


def read_dataset(path: Path) -> tuple[dict[str, Sample], str, str | None]:
    rows, digest = read_hashed_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: dataset is empty")
    samples = {}
    for index, row in enumerate(rows):
        try:
            sample = rubric_sample(row, index)
            if sample.doc_name in samples:
                raise ValueError(f"duplicate doc_name {sample.doc_name!r}")
        except ValueError as exc:
            raise ValueError(f"{path}:{index + 1}: {exc}") from None
        samples[sample.doc_name] = sample
    manifest_path = path.with_name(path.name + ".manifest.json")
    manifest_hash = None
    if manifest_path.is_file():
        manifest = read_object(manifest_path.read_bytes(), str(manifest_path))
        if (manifest.get("kind") != "rule_application_rubrics" or manifest.get("complete") is not True
                or manifest.get("sample_count") != len(samples) or not isinstance(manifest.get("application"), dict)
                or manifest["application"].get("sha256") != digest):
            raise ValueError("Rubric dataset does not match its publication manifest")
        manifest_hash = canonical_hash(manifest)
    return samples, digest, manifest_hash
