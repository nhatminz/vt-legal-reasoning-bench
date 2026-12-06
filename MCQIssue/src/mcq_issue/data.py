from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from shared.evaluation.storage import canonical_hash, jsonl_objects, sha256

FIELDS = {"id", "category", "muc_do", "question", "options", "answer", "num_correct"}


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-blank text")
    value.encode("utf-8")
    return value


@dataclass(frozen=True)
class Sample:
    id: str
    category: str
    muc_do: str
    options: dict[str, str]
    gold_answers: tuple[str, ...]
    num_correct: int
    user_payload: str
    sample_sha256: str
    model_input_sha256: str

    @property
    def provenance(self) -> dict:
        return {"id": self.id, "sample_sha256": self.sample_sha256, "model_input_sha256": self.model_input_sha256}


def _sample(row: dict) -> Sample:
    missing = FIELDS.difference(row)
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    sample_id = _text(row["id"], "id")
    category = _text(row["category"], "category")
    muc_do = _text(row["muc_do"], "muc_do")
    question = _text(row["question"], "question")
    options = row["options"]
    if not isinstance(options, dict) or not options:
        raise ValueError("options must be a non-empty JSON object")
    for label, option in options.items():
        if not re.fullmatch(r"[A-Z]", label):
            raise ValueError(f"invalid option label {label!r}; expected one uppercase letter")
        _text(option, f"options.{label}")

    gold = row["answer"]
    if not isinstance(gold, list) or not gold:
        raise ValueError("answer must be a non-empty JSON array")
    if any(not isinstance(label, str) or label not in options for label in gold):
        raise ValueError("answer must contain only labels present in options")
    if len(set(gold)) != len(gold):
        raise ValueError("answer contains duplicate labels")
    count = row["num_correct"]
    if type(count) is not int or count != len(gold):
        raise ValueError("num_correct must be an integer equal to len(answer)")

    payload = json.dumps({"question": question, "options": options}, ensure_ascii=False, separators=(",", ":"))
    return Sample(sample_id, category, muc_do, options, tuple(gold), count, payload, canonical_hash(row),
                  sha256(payload.encode("utf-8")))


def read_dataset(path: Path, expected_count: int) -> tuple[dict[str, Sample], str]:
    payload = path.read_bytes()
    samples = {}
    for line, row in jsonl_objects(payload, path):
        try:
            sample = _sample(row)
            if sample.id in samples:
                raise ValueError("duplicate sample ID")
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{path}:{line} (id={row.get('id')!r}): {exc}") from None
        samples[sample.id] = sample
    if len(samples) != expected_count:
        raise ValueError(f"{path}: found {len(samples)} records; EXPECTED_COUNT={expected_count}")
    return samples, sha256(payload)
