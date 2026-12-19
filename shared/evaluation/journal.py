from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .api import RequestFailure, TOKEN_FIELDS
from .config import JudgeRunConfig
from .storage import (
    JOURNALS, append_jsonl, atomic_json, atomic_jsonl, canonical_hash, file_hash, jsonl_objects,
    now, read_object, recover_jsonl, sha256,
)

GENERATIONS, EVALUATIONS, ERRORS = JOURNALS
SCHEMA_VERSION = 1


def check_expected_count(config: JudgeRunConfig, count: int) -> None:
    if config.expected_count is not None and count != config.expected_count:
        raise ValueError(f"EXPECTED_COUNT={config.expected_count}, found {count} dataset rows")


def _snapshot_identity(snapshot: dict) -> dict:
    identity = snapshot.get("identity")
    if (not isinstance(identity, dict) or type(identity.get("schema_version")) is not int
            or identity["schema_version"] != SCHEMA_VERSION
            or snapshot.get("run_fingerprint") != canonical_hash(identity)):
        raise ValueError("Invalid or unsupported config.json run fingerprint")
    return identity


def _index(rows, samples, fingerprint: str, model: str) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        name = row.get("doc_name")
        sample = samples.get(name) if isinstance(name, str) else None
        if sample is None or any(row.get(key) != value for key, value in sample.identity.items()):
            raise ValueError(f"Generation sample identity mismatch for {name!r}")
        if name in indexed:
            raise ValueError(f"Duplicate generation for {name!r}")
        if row.get("generation_fingerprint") != fingerprint or row.get("model") != model:
            raise ValueError(f"Generation run or model mismatch for {name!r}")
        text, metadata = row.get("raw_response"), row.get("metadata")
        if (row.get("status") != "completed" or not isinstance(text, str) or not text.strip()
                or not isinstance(metadata, dict) or "finish_reason" not in metadata
                or metadata["finish_reason"] not in (None, "stop")
                or not isinstance(metadata.get("calls"), list)):
            raise ValueError(f"Invalid or incomplete final answer for {name!r}")
        if row.get("generation_sha256") != canonical_hash({k: v for k, v in row.items() if k != "generation_sha256"}):
            raise ValueError(f"Generation hash mismatch for {name!r}")
        indexed[name] = row
    return indexed


@dataclass(frozen=True)
class GenerationSource:
    path: Path
    identity: dict
    fingerprint: str
    rows: dict[str, dict]
    provenance: dict

    def verify_unchanged(self) -> None:
        if (file_hash(self.path) != self.provenance["generation_jsonl_sha256"]
                or file_hash(self.path.with_name("config.json")) != self.provenance["config_json_sha256"]):
            raise ValueError("Generation source changed during evaluation")


def read_source(config: JudgeRunConfig, samples, digest: str, *, strategy: str | None = None) -> GenerationSource | None:
    path = config.generation_path
    if path is None:
        return None
    config_path = path.with_name("config.json")
    raw_config = config_path.read_bytes()
    snapshot = read_object(raw_config, str(config_path))
    identity = _snapshot_identity(snapshot)
    if (identity.get("task") != config.task or identity.get("dataset_sha256") != digest
            or identity.get("input_count") != len(samples)):
        raise ValueError("Generation source task or dataset identity mismatch")
    if strategy is not None and identity.get("e2e_strategy") != strategy:
        raise ValueError("Generation source E2E_STRATEGY differs from this run")
    names = identity.get("selected_ids")
    if not isinstance(names, list) or names != list(samples)[:len(names)]:
        raise ValueError("Generation source sample selection mismatch")
    generator = identity.get("generator")
    mode = identity.get("mode")
    provenance = identity.get("source")
    fingerprint = None
    if mode in {"full", "generate-only"}:
        fingerprint = snapshot["run_fingerprint"]
    elif mode == "judge-only" and isinstance(provenance, dict):
        fingerprint = provenance.get("generation_fingerprint")
    prompts = identity.get("prompt_sha256")
    if (not isinstance(generator, dict) or not isinstance(generator.get("model"), str) or not generator["model"]
            or not isinstance(prompts, dict) or not isinstance(prompts.get("generator"), str)
            or not isinstance(fingerprint, str) or not fingerprint):
        raise ValueError("config.json does not identify a generation run")
    payload = path.read_bytes()
    rows = _index((row for _, row in jsonl_objects(payload, path)), {name: samples[name] for name in names},
                  fingerprint, generator["model"])
    provenance = {
        "generation_jsonl": str(path), "generation_jsonl_sha256": sha256(payload),
        "config_json_sha256": sha256(raw_config), "run_fingerprint": snapshot["run_fingerprint"],
        "generation_fingerprint": fingerprint,
    }
    return GenerationSource(path, identity, fingerprint, rows, provenance)


def make_snapshot(config, digest: str, input_count: int, selected, source: GenerationSource | None,
                  *, metric: str, implementation: str, prompts: dict, schema: dict,
                  additional_identity: dict | None = None) -> dict:
    generator = config.generator.request_settings() if config.generator is not None else None
    if source is not None:
        generator = source.identity["generator"]
        prompts = {**prompts, "generator": source.identity["prompt_sha256"]["generator"]}
    identity = {
        "schema_version": SCHEMA_VERSION, "task": config.task, "mode": config.mode, "run_id": config.run_id,
        "dataset_sha256": digest, "input_count": input_count, "selected_ids": list(selected),
        "generator": generator, "judge": config.judge.request_settings() if config.judge is not None else None,
        "prompt_sha256": prompts, "judge_schema_sha256": canonical_hash(schema),
        "evaluation_metric": metric, "implementation_sha256": implementation,
        "retry_policy": config.retry_settings(), "source": source.provenance if source is not None else None,
        **(additional_identity or {}),
    }
    return {
        "identity": identity, "run_fingerprint": canonical_hash(identity), "created_at": now(),
        "runtime": {"input_jsonl": str(config.input_path), "output_dir": str(config.output_dir),
                    "limit": config.limit, "batch_size": config.batch_size,
                    "generator_concurrency": config.generator.concurrency if config.generator else None,
                    "generator_requests_per_minute": config.generator.requests_per_minute if config.generator else None,
                    "judge_concurrency": config.judge.concurrency if config.judge else None},
    }


class JudgeJournal:
    """One writer for generation and Judge checkpoints, including worker-process runs."""

    def __init__(self, config, samples, snapshot: dict, source: GenerationSource | None, logger, *,
                 parse_evaluation, score_field: str, main_score: str, category_of=None, replay_evaluation=None):
        self.config = config
        self.path = config.run_dir
        self.samples = samples
        self.snapshot = snapshot
        self.identity = snapshot["identity"]
        self.source = source
        self.logger = logger
        self.parse_evaluation = parse_evaluation
        self.replay_evaluation = replay_evaluation
        self.score_field = score_field
        self.main_score = main_score
        self.category_of = category_of or (lambda sample: sample.identity["category"])
        self.generator = self.identity["generator"]
        self.judge = self.identity["judge"]
        self.generation_fingerprint = source.fingerprint if source is not None else snapshot["run_fingerprint"]
        self.generations, self.evaluations = {}, {}
        self.errors = []
        self.started = time.monotonic()
        self.previous_elapsed = 0.0
        if config.resume:
            self._restore()
        else:
            for filename in JOURNALS:
                atomic_jsonl(self.path / filename, [])
            atomic_json(self.path / "config.json", snapshot)

    def _restore(self) -> None:
        config_path = self.path / "config.json"
        saved = read_object(config_path.read_bytes(), str(config_path))
        previous = _snapshot_identity(saved)
        if saved["run_fingerprint"] != self.snapshot["run_fingerprint"]:
            changed = sorted(key for key in previous.keys() | self.identity.keys()
                             if previous.get(key) != self.identity.get(key))
            message = f"Resume fingerprint mismatch. Changed fields: {', '.join(changed)}"
            if "judge_validation_protocol" in changed:
                message += ". Use MODE=judge-only with the existing GENERATION_JSONL and a new RUN_ID"
            raise ValueError(message)
        rows = recover_jsonl(self.path / GENERATIONS, self.logger)
        if self.generator is None and rows:
            raise ValueError("Unexpected generations in a validate-only run")
        if self.generator is not None:
            self.generations = _index(rows, self.samples, self.generation_fingerprint, self.generator["model"])
        if self.source is not None and any(row != self.source.rows.get(name) for name, row in self.generations.items()):
            raise ValueError("Imported checkpoint differs from the generation source")
        for row in recover_jsonl(self.path / EVALUATIONS, self.logger):
            name = row.get("doc_name")
            generation = self.generations.get(name) if isinstance(name, str) else None
            metadata = row.get("metadata")
            if (generation is None or self.judge is None or name in self.evaluations
                    or any(row.get(key) != value for key, value in self.samples[name].identity.items())
                    or row.get("generation_sha256") != generation["generation_sha256"]
                    or row.get("judge_model") != self.judge["model"]
                    or row.get("evaluation_fingerprint") != self.snapshot["run_fingerprint"]
                    or row.get("evaluation_metric") != self.identity["evaluation_metric"]
                    or row.get("judge_validation_protocol") != self.identity.get("judge_validation_protocol")
                    or not isinstance(row.get("raw_judge_response"), str)
                    or not isinstance(metadata, dict) or not isinstance(metadata.get("calls"), list)):
                raise ValueError(f"Invalid evaluation checkpoint for {name!r}")
            arguments = self.samples[name], generation["raw_response"], row["raw_judge_response"]
            parsed = (self.replay_evaluation(*arguments, metadata["calls"]) if self.replay_evaluation
                      else self.parse_evaluation(*arguments))
            if any(row.get(key) != value for key, value in parsed.items()):
                raise ValueError(f"Evaluation score data mismatch for {name!r}")
            self.evaluations[name] = row
        for row in recover_jsonl(self.path / ERRORS, self.logger):
            name = row.get("doc_name")
            sample = self.samples.get(name) if isinstance(name, str) else None
            if (sample is None or any(row.get(key) != value for key, value in sample.identity.items())
                    or row.get("stage") not in {"generation", "evaluation"}
                    or row.get("status") not in {"failed", "recovered"} or not isinstance(row.get("calls"), list)
                    or (row["status"] == "failed" and row.get("failure_type") not in {"technical", "model"})):
                raise ValueError(f"Invalid error checkpoint for {name!r}")
            self.errors.append(row)
        previous_summary = self.path / "summary.json"
        if previous_summary.is_file():
            elapsed = read_object(previous_summary.read_bytes(), str(previous_summary)).get("elapsed_seconds")
            if type(elapsed) in (int, float) and elapsed >= 0:
                self.previous_elapsed = elapsed

    def import_generations(self) -> None:
        if self.source is not None:
            for name in self.samples:
                if name not in self.generations and name in self.source.rows:
                    self._save_generation(self.source.rows[name])

    def _save_generation(self, row: dict) -> None:
        name = row["doc_name"]
        if name in self.generations:
            raise ValueError(f"Duplicate generation for {name!r}")
        append_jsonl(self.path / GENERATIONS, row)
        self.generations[name] = row
        self.logger.info("Generation checkpoint id=%r", name)

    def save_generation(self, sample, answer: str, calls: list[dict], **metadata) -> None:
        finish = calls[-1]["finish_reason"]
        if finish not in (None, "stop") or not answer.strip():
            raise ValueError("Only complete final answers can be checkpointed as valid generations")
        row = {**sample.identity, "run_id": self.config.run_id, "model": self.generator["model"],
               "status": "completed", "raw_response": answer, "generation_fingerprint": self.generation_fingerprint,
               "metadata": {"calls": calls, "finish_reason": finish, "completed_at": now(), **metadata}}
        row["generation_sha256"] = canonical_hash(row)
        self._save_generation(row)
        self.record_retries(sample, "generation", calls)

    def save_evaluation(self, sample, parsed: dict, raw: str, calls: list[dict]) -> None:
        name = sample.doc_name
        row = {**parsed, **sample.identity, "run_id": self.config.run_id,
               "judge_model": self.judge["model"], "raw_judge_response": raw,
               "evaluation_metric": self.identity["evaluation_metric"],
               "evaluation_fingerprint": self.snapshot["run_fingerprint"],
               "generation_sha256": self.generations[name]["generation_sha256"],
               "metadata": {"calls": calls, "completed_at": now()}}
        if "judge_validation_protocol" in self.identity:
            row["judge_validation_protocol"] = self.identity["judge_validation_protocol"]
        append_jsonl(self.path / EVALUATIONS, row)
        self.evaluations[name] = row
        self.record_retries(sample, "evaluation", calls)
        self.logger.info("Evaluation checkpoint id=%r needs_review=%s score=%s",
                         name, row["needs_review"], row["score_components"][self.score_field])

    def _save_error(self, sample, stage: str, calls: list[dict], *, status: str, **fields) -> None:
        row = {**sample.identity, "stage": stage, "status": status, "calls": calls, "recorded_at": now(), **fields}
        append_jsonl(self.path / ERRORS, row)
        self.errors.append(row)

    def record_retries(self, sample, stage: str, calls: list[dict]) -> None:
        rejected = [call for call in calls if "error" in call]
        if rejected:
            self._save_error(sample, stage, rejected, status="recovered", error=None)

    def save_failure(self, sample, stage: str, exc: RequestFailure, **metadata) -> None:
        self._save_error(sample, stage, exc.calls, status="failed", error=str(exc), error_type=exc.kind,
                         failure_type=exc.failure_type, metadata=metadata)
        self.logger.warning("Sample failed stage=%s id=%r type=%s detail=%s", stage, sample.doc_name, exc.kind, exc)

    def _active_failures(self) -> dict[str, dict]:
        stages = {"generation": self.generations, "evaluation": self.evaluations}
        return {row["doc_name"]: row for row in self.errors
                if row["status"] == "failed" and row["doc_name"] not in stages[row["stage"]]}

    def _api_totals(self) -> dict:
        calls = {
            "generation": [] if self.source is not None else [
                call for row in self.generations.values() for call in row["metadata"]["calls"]
            ],
            "evaluation": [call for row in self.evaluations.values() for call in row["metadata"]["calls"]],
        }
        for error in self.errors:
            if error["status"] == "failed":
                calls[error["stage"]].extend(error["calls"])
        return {
            "api_calls_by_stage": {stage: len(attempts) for stage, attempts in calls.items()},
            "token_usage": {
                stage: {key: sum(call.get("usage", {}).get(key, 0) for call in attempts) for key in TOKEN_FIELDS}
                for stage, attempts in calls.items()
            },
            "api_latency_seconds": {
                stage: sum(call.get("latency_seconds", 0) for call in attempts) for stage, attempts in calls.items()
            },
        }

    def summarize(self, status: str, *, fatal_error: str | None = None, telemetry=None) -> dict:
        failures = self._active_failures()
        generation_only = self.config.mode == "generate-only"
        scores = {name: row["score_components"][self.score_field] for name, row in self.evaluations.items()
                  if row["score_components"][self.score_field] is not None}
        review_names = {name for name, row in self.evaluations.items() if row["needs_review"]}

        def breakdown(names: list[str]) -> dict:
            selected = len(names)
            values = [scores[name] for name in names if name in scores]
            scored = len(values)
            generated = sum(name in self.generations for name in names)
            evaluated = sum(name in self.evaluations for name in names)
            reviewed = sum(name in review_names for name in names)
            failed = sum(name in failures for name in names)
            score = mean(values) if values else None
            counts = {
                "selected": selected, "generated": generated,
                "evaluated": evaluated, "scored": scored, "needs_review": reviewed,
                "failed": failed, "pending": selected - (generated if generation_only else evaluated) - failed,
            }
            return {
                "counts": counts, "selected_count": selected, "scored_count": scored, "needs_review_count": reviewed,
                "failed_count": failed, self.main_score: score,
                f"{self.main_score}_10": None if score is None else 10 * score,
                "score_denominator": scored, "score_coverage": scored / selected if selected else 0.0,
                "score_complete": bool(selected) and scored == selected, "score_partial": 0 < scored < selected,
            }

        categories = defaultdict(list)
        for name, sample in self.samples.items():
            categories[self.category_of(sample)].append(name)
        metrics = breakdown(list(self.samples))
        metrics["counts"]["input"] = self.identity["input_count"]
        if status == "finished":
            if failures:
                status = "completed_with_errors"
            elif metrics["needs_review_count"]:
                status = "completed_with_needs_review"
            elif metrics["score_complete"] or (generation_only and len(self.generations) == len(self.samples)):
                status = "completed"
            else:
                status = "incomplete"
        failed_types = Counter(error["failure_type"] for error in failures.values())
        summary = {
            "run_id": self.config.run_id, "task": self.config.task, "mode": self.config.mode, "status": status,
            "run_fingerprint": self.snapshot["run_fingerprint"], "updated_at": now(),
            "elapsed_seconds": self.previous_elapsed + time.monotonic() - self.started,
            "input_count": self.identity["input_count"], **metrics,
            "evaluation_metric": self.identity["evaluation_metric"],
            "evaluation_scope": "full_dataset" if len(self.samples) == self.identity["input_count"] else "subset",
            "by_category": {name: breakdown(ids) for name, ids in categories.items()},
            "evaluated_model": self.generator["model"] if self.generator is not None else None,
            "judge_model": self.judge["model"] if self.judge is not None else None,
            "model_configuration": {"generator": self.generator, "judge": self.judge},
            "evaluation_configuration": {
                "retry_policy": self.identity["retry_policy"], "prompt_sha256": self.identity["prompt_sha256"],
                "runtime": self.snapshot["runtime"],
            },
            "technical_failure_count": failed_types["technical"], "model_failure_count": failed_types["model"],
            "unscored_doc_names": [name for name in self.samples if name not in scores],
            "needs_review_doc_names": [name for name in self.samples if name in review_names],
            "failures": [{key: failures[name][key] for key in ("doc_name", "stage", "error", "error_type", "failure_type")}
                         for name in self.samples if name in failures],
            **self._api_totals(),
        }
        if self.source is not None or generation_only:
            summary["missing_generation_doc_names"] = [name for name in self.samples if name not in self.generations]
        if fatal_error:
            summary["fatal_error"] = fatal_error
        if "judge_validation_protocol" in self.identity:
            summary["evaluation_configuration"]["judge_validation_protocol"] = self.identity["judge_validation_protocol"]
        if telemetry is not None:
            summary.update(telemetry(summary))
        atomic_json(self.path / "summary.json", summary)
        return summary
