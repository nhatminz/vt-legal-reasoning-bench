from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from shared.evaluation.storage import canonical_hash, read_object, sha256

from .citation_scoring import score_submission


@dataclass(frozen=True)
class Sample:
    identity: dict
    prompt: str
    expected_answer: list[str]

    @property
    def id(self) -> str:
        return self.identity["id"]


def read_records(path: Path) -> tuple[list[tuple[int, dict]], str]:
    payload = path.read_bytes()
    records = []
    for line, raw in enumerate(BytesIO(payload), 1):
        if line == 1:
            raw = raw.removeprefix(b"\xef\xbb\xbf")
        if raw.strip():
            records.append((line, read_object(raw, f"{path}:{line}")))
    if not records:
        raise ValueError(f"{path}: no records found")
    return records, sha256(payload)


def record_id(row: dict) -> str:
    value = row.get("id")
    if value is None or value == "":
        value = row.get("doc_name")
    if type(value) not in {str, int} or not str(value).strip():
        raise ValueError("id or doc_name must identify the case")
    return str(value)


def read_dataset(path: Path) -> tuple[dict[str, Sample], str]:
    rows, digest = read_records(path)
    samples = {}
    for line, row in rows:
        try:
            identifier = record_id(row)
            if identifier in samples:
                raise ValueError(f"duplicate ID {identifier!r}")
            prompt = row.get("input")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("input must be a nonempty string")
            prompt.encode("utf-8")
            expected = row.get("expected_answer")
            score_submission([], expected)
            identity = {"id": identifier, "input_line": line, "sample_sha256": canonical_hash(row)}
            for field in ("category", "difficulty", "doc_name"):
                if isinstance(row.get(field), str):
                    identity[field] = row[field]
            samples[identifier] = Sample(identity, prompt, expected)
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from None
    return samples, digest
