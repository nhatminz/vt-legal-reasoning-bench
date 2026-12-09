from collections import Counter
from pathlib import Path

from shared.evaluation.config import JudgeRunConfig
from shared.evaluation.judging import JudgeProtocol
from shared.evaluation.storage import implementation_hash, sha256
from shared.evaluation.text_pipeline import run_text

from .data import canonical_category, read_dataset
from .prompts import prompt_text, rubric_generator_messages, rubric_judge_messages
from .scoring import (
    IMRS_METRIC, JUDGE_VALIDATION_PROTOCOL, RUBRIC_JUDGE_SCHEMA, parse_evaluation, repair_parser, restore_evaluation,
)

_LOCAL_EVIDENCE_METHODS = ("unicode_whitespace", "formatting", "latex_unicode", "fuzzy_alignment")
_REPAIR_RETRY_ERRORS = frozenset({
    "invalid_judge_json", "invalid_judge_schema", "invalid_judge_evidence",
    "empty_answer", "incomplete_response", "output_budget_failure",
})


def load_config(env=None) -> JudgeRunConfig:
    return JudgeRunConfig.from_env("LegalApplication", "rule_application_latest.jsonl", env)


def _recovery_summary(journal, summary: dict) -> dict:
    sample_counts = dict.fromkeys(("without_recovery", "unicode_whitespace", "formatting",
                                   "fuzzy_alignment", "json_syntax", "judge_repair"), 0)
    evidence_counts = Counter(dict.fromkeys((*_LOCAL_EVIDENCE_METHODS, "judge_repair"), 0))
    calls, json_successes = {}, set()
    for name, row in journal.evaluations.items():
        attempts = row["evidence_recovery"]["attempts"]
        requests = row["metadata"]["calls"]
        calls.update((call["request_id"], (name, call)) for call in requests)
        if attempts[-1].get("json_control_offsets"):
            json_successes.add(requests[-1]["request_id"])
        if row["score_components"]["application_score"] is None:
            continue
        methods = Counter()
        for attempt in attempts:
            recovered_in_repair = Counter(
                (event["criterion_id"], event["recovered_evidence"])
                for event in attempt["events"] if event["method"] == "judge_repair"
            )
            methods["judge_repair"] += sum(recovered_in_repair.values())
            for event in attempt["events"]:
                method = event["method"]
                if method in _LOCAL_EVIDENCE_METHODS:
                    key = event["criterion_id"], event["recovered_evidence"]
                    if recovered_in_repair[key]:
                        recovered_in_repair[key] -= 1
                    else:
                        methods[method] += 1
        evidence_counts.update(methods)
        if any(call.get("error_type") in _REPAIR_RETRY_ERRORS for call in requests):
            category = "judge_repair"
        elif methods["fuzzy_alignment"]:
            category = "fuzzy_alignment"
        elif methods["formatting"] or methods["latex_unicode"]:
            category = "formatting"
        elif methods["unicode_whitespace"]:
            category = "unicode_whitespace"
        elif attempts[-1].get("json_control_offsets"):
            category = "json_syntax"
        else:
            category = "without_recovery"
        sample_counts[category] += 1
    for row in journal.errors:
        if row["stage"] == "evaluation":
            calls.update((call["request_id"], (row["doc_name"], call)) for call in row["calls"])
    failed = {row["doc_name"] for row in summary["failures"] if row["stage"] == "evaluation"}
    unresolved, json_failed = set(), 0
    for request_id, (name, call) in calls.items():
        kind = call.get("error_type")
        if kind == "invalid_judge_evidence" and name in failed:
            unresolved.add(name)
        if kind == "invalid_judge_json":
            json_failed += 1
        if call.get("validation_recovery", {}).get("json_control_offsets"):
            json_successes.add(request_id)
    return {"evidence_recovery": {
        "scored_samples_by_recovery": sample_counts, "accepted_excerpt_events": evidence_counts,
        "samples_with_unresolved_evidence": len(unresolved),
        "judge_responses_with_json_syntax_repair": len(json_successes),
        "judge_responses_with_invalid_json": json_failed,
    }}


async def run(config: JudgeRunConfig, *, generator_transport=None, judge_transport=None) -> dict:
    samples, digest, manifest = read_dataset(config.input_path)
    return await run_text(
        config, samples, digest, generator_messages=rubric_generator_messages,
        judge=JudgeProtocol(RUBRIC_JUDGE_SCHEMA, "judge", rubric_judge_messages, parse_evaluation,
                            repair_parser, replay=restore_evaluation),
        prompts={"generator": sha256(prompt_text("generator_system").encode("utf-8")),
                 "judge": sha256(prompt_text("judge_system").encode("utf-8"))},
        implementation=implementation_hash(Path(__file__).parent),
        metric=IMRS_METRIC, score_field="application_score", main_score="application_score",
        category_of=lambda sample: canonical_category(sample.identity["category"]),
        additional_identity={"rubric_manifest_sha256": manifest, "judge_validation_protocol": JUDGE_VALIDATION_PROTOCOL},
        generator_transport=generator_transport, judge_transport=judge_transport,
        summary_telemetry=_recovery_summary,
    )
