from __future__ import annotations

from shared.evaluation.storage import append_jsonl, atomic_jsonl, canonical_hash, recover_jsonl

from .config import STAGES
from .stages import validate_output

STAGE_FILE = "irac_stages.jsonl"


class StageJournal:
    def __init__(self, journal):
        self.journal = journal
        self.path = journal.path / STAGE_FILE
        self.rows: dict[str, dict[str, dict]] = {}
        if not journal.config.resume:
            atomic_jsonl(self.path, [])
            return
        for row in recover_jsonl(self.path, journal.logger):
            self._restore(row)
        for name, generation in journal.generations.items():
            conclusion = self.rows.get(name, {}).get("C")
            if conclusion is None or conclusion["output"] != generation["raw_response"]:
                raise ValueError(f"Conclusion checkpoint differs from generation for {name!r}")

    def _restore(self, row: dict) -> None:
        name, stage = row.get("doc_name"), row.get("irac_stage")
        sample = self.journal.samples.get(name) if isinstance(name, str) else None
        steps = self.rows.get(name, {}) if sample is not None else {}
        calls = row.get("calls")
        if (sample is None or len(steps) == len(STAGES) or stage != STAGES[len(steps)]
                or row.get("sample_sha256") != sample.identity["sample_sha256"]
                or row.get("run_fingerprint") != self.journal.snapshot["run_fingerprint"]
                or row.get("model") != self.journal.config.stages[stage].model
                or row.get("stage_sha256") != canonical_hash({k: v for k, v in row.items() if k != "stage_sha256"})
                or not isinstance(calls, list) or not calls
                or any(not isinstance(call, dict) or call.get("irac_stage") != stage
                       or not isinstance(call.get("request_id"), str) for call in calls)
                or "finish_reason" not in calls[-1]
                or calls[-1].get("finish_reason") not in (None, "stop")):
            raise ValueError(f"Invalid IRAC checkpoint for {name!r} stage {stage!r}")
        validate_output(stage, row.get("output"))
        self.rows.setdefault(name, {})[stage] = row

    def save(self, sample, stage, output, calls) -> None:
        row = {
            "doc_name": sample.doc_name, "sample_sha256": sample.identity["sample_sha256"],
            "run_fingerprint": self.journal.snapshot["run_fingerprint"], "irac_stage": stage,
            "model": self.journal.config.stages[stage].model, "output": output, "calls": calls,
        }
        row["stage_sha256"] = canonical_hash(row)
        append_jsonl(self.path, row)
        self.rows.setdefault(sample.doc_name, {})[stage] = row
        self.journal.logger.info("IRAC checkpoint id=%r stage=%s", sample.doc_name, stage)
