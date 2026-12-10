"""Run and restore bounded IMRS v5 criterion recovery."""

from __future__ import annotations

from collections import defaultdict

from shared.evaluation.api import RequestFailure
from shared.evaluation.storage import append_jsonl, canonical_hash, recover_jsonl

from .indexed_judge import IndexedEvaluation
from .prompts import indexed_judge_messages

PROGRESS = "judge_progress.jsonl"
_ATTEMPT = "imrs_attempt"


def _replay_call(state, call):
    recorded = call[_ATTEMPT]
    raw = call.get("raw_response")
    if (not isinstance(recorded, dict) or (raw is not None and not isinstance(raw, str))
            or not {"phase", "targets", "transport_error"} <= recorded.keys()
            or not isinstance(recorded["targets"], list)
            or (recorded.get("transport_error") is None
                and (not raw or not raw.strip() or call.get("finish_reason") not in (None, "stop")))):
        raise ValueError("Invalid IMRS attempt checkpoint")
    result = state.apply_attempt(recorded["phase"], recorded["targets"], raw, recorded["transport_error"])
    if result != recorded:
        raise ValueError("IMRS attempt checkpoint differs from replayed labels")
    return raw


def restore_evaluation(sample, answer, raw, calls):
    state = IndexedEvaluation(sample, answer)
    if calls and not (isinstance(calls[-1], dict) and _ATTEMPT in calls[-1]):
        raise ValueError("Missing IMRS logical attempt in completed Judge checkpoint")
    last = ""
    for call in calls:
        if not isinstance(call, dict):
            raise ValueError("Invalid Judge call checkpoint")
        if _ATTEMPT in call:
            last = _replay_call(state, call) or ""
    if last != raw:
        raise ValueError("IMRS final raw response differs from Judge replay")
    return state.result()


def parse_indexed_evaluation(sample, answer, raw):
    state = IndexedEvaluation(sample, answer)
    if state.pending:
        state.apply_attempt("full", state.pending, raw)
    return state.result()


class Progress:
    """Append each attempt before issuing the next request, bound to its generation."""

    def __init__(self, journal):
        self.journal = journal
        self.path = journal.path / PROGRESS
        self.history = defaultdict(list)
        if journal.config.resume:
            for row in recover_jsonl(self.path, journal.logger):
                self._load(row)
            for name, row in journal.evaluations.items():
                if self.calls(name) != row["metadata"]["calls"]:
                    raise ValueError(f"IMRS progress differs from completed evaluation for {name!r}")

    def _load(self, row):
        name = row.get("doc_name")
        generation = self.journal.generations.get(name) if isinstance(name, str) else None
        previous = self.history.get(name) if generation else None
        calls = row.get("calls")
        if (generation is None or row.get("evaluation_fingerprint") != self.journal.snapshot["run_fingerprint"]
                or row.get("generation_sha256") != generation["generation_sha256"]
                or row.get("previous_sha256") != (previous[-1]["attempt_sha256"] if previous else None)
                or not isinstance(calls, list) or not calls or any(not isinstance(call, dict) for call in calls)
                or _ATTEMPT not in calls[-1] or any(_ATTEMPT in call for call in calls[:-1])
                or row.get("attempt_sha256") != canonical_hash({key: value for key, value in row.items()
                                                                if key != "attempt_sha256"})):
            raise ValueError(f"Invalid IMRS progress checkpoint for {name!r}")
        attempt = calls[-1][_ATTEMPT]
        if not isinstance(attempt, dict):
            raise ValueError(f"Invalid IMRS attempt for {name!r}")
        fallback = attempt.get("phase") == "secondary"
        role = "secondary" if fallback else "primary"
        endpoint = (self.journal.identity["criterion_recovery"]["secondary_judge"] if fallback else self.journal.judge)
        if endpoint is None or any(call.get("judge_model") != endpoint["model"] or call.get("judge_role") != role
                                   or not isinstance(call.get("request_id"), str) for call in calls):
            raise ValueError(f"IMRS Judge provenance differs from the run configuration for {name!r}")
        self.history[name].append(row)

    def append(self, name, calls):
        history = self.history[name]
        row = {"doc_name": name, "calls": calls,
               "evaluation_fingerprint": self.journal.snapshot["run_fingerprint"],
               "generation_sha256": self.journal.generations[name]["generation_sha256"],
               "previous_sha256": history[-1]["attempt_sha256"] if history else None}
        row["attempt_sha256"] = canonical_hash(row)
        append_jsonl(self.path, row)
        history.append(row)

    def calls(self, name):
        return [call for row in self.history.get(name, ()) for call in row["calls"]]

    async def evaluate(self, sample, primary, secondary, config, semaphore):
        name = sample.doc_name
        state = IndexedEvaluation(sample, self.journal.generations[name]["raw_response"])
        raw = ""
        old_call_count = len(self.calls(name))
        for row in self.history.get(name, ()):
            raw = _replay_call(state, row["calls"][-1]) or ""

        async def attempt(phase, targets, client):
            schema = state.schema(targets)
            messages = indexed_judge_messages(state, targets, schema)
            try:
                response, _, calls = await client.request(name, lambda _: messages, schema=schema,
                                                           schema_name="imrs_evidence_ids")
            except RequestFailure as exc:
                calls, transport_error = exc.calls, exc.kind
                response = calls[-1].get("raw_response")
            else:
                transport_error = None
            report = state.apply_attempt(phase, targets, response, transport_error)
            for call in calls:
                call["judge_role"] = "secondary" if phase == "secondary" else "primary"
                call["judge_model"] = client.endpoint.model
            terminal = calls[-1]
            terminal.update({_ATTEMPT: report, "raw_response": response})
            if report["errors"] and transport_error is None:
                terminal.update(error_type=report["errors"][0]["kind"], error="IMRS criterion validation failed",
                                validation_errors=report["errors"])
            self.append(name, calls)
            return response or ""

        if state.pending and not state.attempts:
            raw = await attempt("full", state.pending, primary)
        for _ in range(config.targeted_retries):
            if not state.pending:
                break
            raw = await attempt("targeted", state.pending, primary)
        for criterion in state.pending:
            for _ in range(config.criterion_attempts):
                if criterion in state.accepted:
                    break
                raw = await attempt("individual", [criterion], primary)
        if secondary is not None:
            for criterion in state.pending:
                for _ in range(config.secondary_attempts):
                    if criterion in state.accepted:
                        break
                    async with semaphore:
                        raw = await attempt("secondary", [criterion], secondary)
        calls = self.calls(name)
        if state.pending:
            description = f"Unresolved IMRS criteria: {', '.join(state.pending)}"
            failure = RequestFailure("unresolved_criteria", description, calls[old_call_count:])
            self.journal.save_failure(sample, "evaluation", failure, review_status="unresolved_criteria",
                                      validated_criteria=list(state.accepted), unresolved_criteria=state.pending)
        else:
            self.journal.save_evaluation(sample, state.result(), raw, calls)
