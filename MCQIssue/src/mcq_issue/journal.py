from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .api import TOKEN_FIELDS, TechnicalFailure
from .config import Config
from .data import Sample
from .parsing import NON_ANSWER_FINISH_REASONS, PARSER_VERSION, TRUNCATED_FINISH_REASONS
from .scoring import SCORING_VERSION, aggregate, breakdowns, evaluate
from shared.evaluation.storage import (
    append_jsonl, atomic_json, atomic_jsonl, canonical_hash, implementation_hash as package_hash, jsonl_objects,
    now, read_object, recover_jsonl, sha256,
)

GENERATIONS = "generations.jsonl"
EVALUATIONS = "evaluations.jsonl"
ERRORS = "errors.jsonl"
CONFIG = "config.json"
SUMMARY = "summary.json"
LOG = "run.log"
LOCK = ".run.lock"
SCHEMA_VERSION = 1
EVALUATION_METRIC = "sample_averaged_f1_v1"


def implementation_hash() -> str:
    return package_hash(Path(__file__).parent)


def _check_snapshot(snapshot: dict) -> dict:
    identity = snapshot.get("identity")
    if (not isinstance(identity, dict) or type(identity.get("schema_version")) is not int
            or identity["schema_version"] != SCHEMA_VERSION or snapshot.get("run_fingerprint") != canonical_hash(identity)):
        raise ValueError("invalid or unsupported config.json run fingerprint")
    return identity


def _generation_fingerprint(snapshot: dict) -> str:
    identity = snapshot["identity"]
    if identity.get("mode") == "full":
        return snapshot["run_fingerprint"]
    source = identity.get("source")
    fingerprint = source.get("generation_fingerprint") if isinstance(source, dict) else None
    if identity.get("mode") != "score-only" or not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("config.json does not identify a generation run")
    return fingerprint


def _index_generations(rows, samples: dict[str, Sample], fingerprint: str, model: str) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        sample_id = row.get("id")
        sample = samples.get(sample_id) if isinstance(sample_id, str) else None
        if sample is None or any(row.get(key) != value for key, value in sample.provenance.items()):
            raise ValueError(f"generation sample provenance mismatch for ID {sample_id!r}")
        if sample_id in indexed:
            raise ValueError(f"duplicate generation for ID {sample_id!r}")
        if row.get("generation_fingerprint") != fingerprint or row.get("model") != model:
            raise ValueError(f"generation run or model provenance mismatch for ID {sample_id!r}")
        expected = canonical_hash({key: value for key, value in row.items() if key != "generation_sha256"})
        if row.get("generation_sha256") != expected:
            raise ValueError(f"generation hash mismatch for ID {sample_id!r}")
        required = {"raw_final_response", "finish_reason", "request_id", "retry_count", "usage", "latency_seconds", "attempts"}
        if (not required.issubset(row) or not isinstance(row["attempts"], list) or not row["attempts"]
                or not isinstance(row["usage"], dict) or type(row["retry_count"]) is not int
                or row["retry_count"] != len(row["attempts"]) - 1
                or (row["raw_final_response"] is not None and not isinstance(row["raw_final_response"], str))
                or (row["finish_reason"] is not None and not isinstance(row["finish_reason"], str))
                or any(type(value) is not int or value < 0 for value in row["usage"].values())):
            raise ValueError(f"invalid generation metadata for ID {sample_id!r}")
        indexed[sample_id] = row
    return indexed


@dataclass(frozen=True)
class GenerationSource:
    selected_ids: list[str]
    generations: dict[str, dict]
    model_request: dict
    save_reasoning: bool
    provenance: dict


def read_source(path: Path, samples: dict[str, Sample], dataset_hash: str) -> GenerationSource:
    config_path = path.with_name(CONFIG)
    raw_config = config_path.read_bytes()
    snapshot = read_object(raw_config, str(config_path))
    identity = _check_snapshot(snapshot)
    if identity.get("dataset_sha256") != dataset_hash or identity.get("input_count") != len(samples):
        raise ValueError("generation source dataset provenance mismatch")
    ids = identity.get("selected_ids")
    if (not isinstance(ids, list) or not ids or ids != list(samples)[:len(ids)]
            or identity.get("selected_ids_sha256") != canonical_hash(ids)):
        raise ValueError("generation source sample selection provenance mismatch")
    request = identity.get("model_request")
    if not isinstance(request, dict) or not isinstance(request.get("model"), str) or not request["model"]:
        raise ValueError("generation source has no evaluated model in config.json")
    fingerprint = _generation_fingerprint(snapshot)
    payload = path.read_bytes()
    generations = _index_generations((row for _, row in jsonl_objects(payload, path)),
                                     {name: samples[name] for name in ids}, fingerprint, request["model"])
    provenance = {
        "generation_jsonl": str(path), "generation_jsonl_sha256": sha256(payload),
        "config_json_sha256": sha256(raw_config), "run_fingerprint": snapshot["run_fingerprint"],
        "generation_fingerprint": fingerprint, "prompt_sha256": identity.get("prompt_sha256"),
    }
    return GenerationSource(ids, generations, request, identity.get("save_reasoning_content") is True, provenance)


def make_snapshot(config: Config, dataset_hash: str, input_count: int, selected_ids: list[str], prompt: str,
                  source: GenerationSource | None) -> dict:
    model_request = config.generator.request_settings() if config.generator is not None else None
    identity = {
        "schema_version": SCHEMA_VERSION, "run_id": config.run_id, "mode": config.mode,
        "dataset_sha256": dataset_hash, "input_count": input_count, "selected_ids": selected_ids,
        "selected_ids_sha256": canonical_hash(selected_ids),
        "model_request": source.model_request if source is not None else model_request,
        "save_reasoning_content": source.save_reasoning if source is not None else config.save_reasoning,
        "prompt_sha256": source.provenance["prompt_sha256"] if source is not None else sha256(prompt.encode("utf-8")),
        "parser_version": PARSER_VERSION, "scoring_version": SCORING_VERSION, "evaluation_metric": EVALUATION_METRIC,
        "implementation_version": __version__, "implementation_sha256": implementation_hash(),
        "source": source.provenance if source is not None else None,
    }
    return {
        "identity": identity, "run_fingerprint": canonical_hash(identity), "created_at": now(),
        "runtime": {"input_jsonl": str(config.input_path), "limit": config.limit or "all", **config.runtime_settings()},
    }


class RunJournal:
    def __init__(self, config: Config, samples: dict[str, Sample], snapshot: dict, logger: logging.Logger):
        self.path = config.run_dir
        self.snapshot = snapshot
        self.samples = samples
        self.logger = logger
        self.started = time.monotonic()
        self.previous_elapsed = 0.0
        self.generations: dict[str, dict] = {}
        self.evaluations: dict[str, dict] = {}
        self.errors: dict[str, dict] = {}
        self.last_summary_at = self.started
        request = snapshot["identity"]["model_request"]
        self.model = request["model"] if request is not None else None
        self.generation_fingerprint = _generation_fingerprint(snapshot) if self.model is not None else None

        if config.resume:
            self._restore()
        else:
            for name in (GENERATIONS, EVALUATIONS, ERRORS):
                atomic_jsonl(self.path / name, [])
            atomic_json(self.path / CONFIG, snapshot)

    def _restore(self) -> None:
        config_path = self.path / CONFIG
        saved = read_object(config_path.read_bytes(), str(config_path))
        original = _check_snapshot(saved)
        current = self.snapshot["identity"]
        if saved["run_fingerprint"] != self.snapshot["run_fingerprint"]:
            changed = sorted(key for key in original.keys() | current.keys() if original.get(key) != current.get(key))
            raise ValueError(f"resume fingerprint mismatch. Changed fields: {', '.join(changed)}")

        rows = recover_jsonl(self.path / GENERATIONS, self.logger)
        if rows and self.model is None:
            raise ValueError("unexpected generations in a validate-only run")
        self.generations = _index_generations(rows, self.samples, self.generation_fingerprint, self.model)
        for row in recover_jsonl(self.path / ERRORS, self.logger):
            sample_id = row.get("id")
            sample = self.samples.get(sample_id) if isinstance(sample_id, str) else None
            if (sample is None or sample_id in self.errors or row.get("sample_sha256") != sample.sample_sha256
                    or row.get("status") not in ("technical_failure", "technical_recovered", "model_failure")
                    or not isinstance(row.get("error_type"), str) or not isinstance(row.get("attempts"), list)
                    or "error" not in row
                    or not isinstance(row.get("technical_history"), list)
                    or any(not isinstance(item, dict) or not isinstance(item.get("attempts"), list)
                           for item in row["technical_history"])):
                raise ValueError(f"invalid or duplicate error record for ID {sample_id!r}")
            self.errors[sample_id] = row
        for sample_id, generation in self.generations.items():
            sample = self.samples[sample_id]
            row = evaluate(sample, generation)
            self.evaluations[sample_id] = row
            error = self._generation_error(sample, generation, row)
            if error is not None:
                self.errors[sample_id] = error
        atomic_jsonl(self.path / EVALUATIONS, self.evaluations.values())
        atomic_jsonl(self.path / ERRORS, self.errors.values())

        summary_path = self.path / SUMMARY
        if summary_path.exists():
            elapsed = read_object(summary_path.read_bytes(), str(summary_path)).get("elapsed_seconds")
            if type(elapsed) in {int, float} and elapsed >= 0:
                self.previous_elapsed = elapsed

    def _store_error(self, row: dict) -> None:
        sample_id = row["id"]
        if sample_id in self.errors:
            self.errors[sample_id] = row
            atomic_jsonl(self.path / ERRORS, self.errors.values())
        else:
            append_jsonl(self.path / ERRORS, row)
            self.errors[sample_id] = row

    def save_failure(self, sample: Sample, failure: TechnicalFailure) -> None:
        previous = self.errors.get(sample.id, {}).get("technical_history", [])
        event = {
            "error_type": failure.kind, "error": str(failure), "attempts": failure.attempts,
            "retry_count": len(failure.attempts) - 1, "raw_final_response": failure.raw_final_response,
            "recorded_at": now(),
        }
        self._store_error({
            **sample.provenance, **event, "status": "technical_failure", "technical_history": [*previous, event],
        })
        self.logger.warning("Technical failure sample=%r type=%s attempts=%d detail=%s",
                            sample.id, failure.kind, len(failure.attempts), failure)

    def _generation_error(self, sample: Sample, generation: dict, row: dict) -> dict | None:
        history = self.errors.get(sample.id, {}).get("technical_history", [])
        status = row["parse_status"]
        if status == "parsed" and not history:
            return None
        return {
            **sample.provenance, "status": "technical_recovered" if status == "parsed" else "model_failure",
            "error_type": "technical_recovered" if status == "parsed" else status,
            "error": row["parse_error"], "attempts": generation["attempts"], "technical_history": history,
            "retry_count": generation["retry_count"],
            "raw_final_response": generation["raw_final_response"], "recorded_at": generation["completed_at"],
        }

    def save_generation(self, sample: Sample, result: dict, *, imported: bool = False) -> None:
        if sample.id in self.generations:
            raise ValueError(f"duplicate generation for ID {sample.id!r}")
        if imported:
            generation = result
        else:
            incomplete = (result["finish_reason"] in TRUNCATED_FINISH_REASONS | NON_ANSWER_FINISH_REASONS
                          or not (result["raw_final_response"] or "").strip())
            generation = {
                "generation_status": "model_failure" if incomplete else "completed",
                **sample.provenance, **result, "model": self.model,
                "generation_fingerprint": self.generation_fingerprint, "completed_at": now(),
            }
            generation["generation_sha256"] = canonical_hash(generation)

        append_jsonl(self.path / GENERATIONS, generation)
        self.generations[sample.id] = generation
        evaluation = evaluate(sample, generation)
        append_jsonl(self.path / EVALUATIONS, evaluation)
        self.evaluations[sample.id] = evaluation
        error = self._generation_error(sample, generation, evaluation)
        if error is not None:
            self._store_error(error)
        self.logger.info("Scored sample=%r status=%s f1=%.4f exact_match=%d request_id=%s",
                         sample.id, evaluation["parse_status"], evaluation["f1"], evaluation["exact_match"],
                         generation["request_id"])

    def active_failures(self) -> dict[str, dict]:
        return {name: row for name, row in self.errors.items()
                if row["status"] == "technical_failure" and name not in self.generations}

    def summarize(self, status: str, *, fatal_error: str | None = None) -> dict:
        identity = self.snapshot["identity"]
        scores = list(self.evaluations.values())
        metrics = aggregate(scores, len(self.samples))
        failures = self.active_failures()
        full = len(self.samples) == identity["input_count"]
        usage = {key: sum(row["usage"].get(key, 0) for row in self.generations.values()) for key in TOKEN_FIELDS}
        call_groups = [row["attempts"] for row in self.generations.values()]
        call_groups.extend(event["attempts"] for row in self.errors.values() for event in row["technical_history"])
        made_api_calls = identity["mode"] == "full"
        result = {
            "run_id": identity["run_id"], "mode": identity["mode"], "run_fingerprint": self.snapshot["run_fingerprint"],
            "status": status, "evaluation_scope": "full_dataset" if full else "subset", "evaluated_model": self.model,
            "input_count": identity["input_count"], "scored_count": len(scores), "failed_count": len(failures),
            "model_failure_count": sum(row["parse_status"] != "parsed" for row in scores),
            "score_partial": 0 < len(scores) < len(self.samples), "evaluation_metric": EVALUATION_METRIC,
            "model_configuration": {"generator": identity["model_request"]},
            "evaluation_configuration": {"prompt_sha256": identity["prompt_sha256"], "runtime": self.snapshot["runtime"]},
            "updated_at": now(), "elapsed_seconds": self.previous_elapsed + time.monotonic() - self.started,
            "counts": {
                "input": identity["input_count"], "selected": len(self.samples), "generated": len(self.generations),
                "scored": len(scores), "processed": len(scores) + len(failures),
                "pending": len(self.samples) - len(scores) - len(failures), "technical_failures": len(failures),
                "exact_matches": sum(row["exact_match"] for row in scores),
                "parse_errors": sum(row["parse_status"] == "parse_error" for row in scores),
                "empty_predictions": sum(row["parse_status"] == "empty_prediction" for row in scores),
                "output_budget_failures": sum(row["parse_status"] == "output_budget_failure" for row in scores),
                "samples_with_reported_usage": sum(bool(row["usage"]) for row in self.generations.values()),
            },
            **metrics, **breakdowns(self.samples, self.evaluations), "token_usage": usage,
            "api_attempts": sum(map(len, call_groups)) if made_api_calls else 0,
            "api_retries": sum(max(0, len(calls) - 1) for calls in call_groups) if made_api_calls else 0,
            "technical_failures": [{"id": name, "error_type": failures[name]["error_type"],
                                    "error": failures[name]["error"], "attempts": len(failures[name]["attempts"])}
                                   for name in self.samples if name in failures],
            "unscored_ids": [name for name in self.samples if name not in self.evaluations],
        }
        if fatal_error:
            result["fatal_error"] = fatal_error
        atomic_json(self.path / SUMMARY, result)
        self.last_summary_at = time.monotonic()
        return result
