from __future__ import annotations

from collections import defaultdict
from math import fsum

from .data import Sample
from .parsing import parse_answer

SCORING_VERSION = "1"


def evaluate(sample: Sample, generation: dict) -> dict:
    parsed = parse_answer(generation["raw_final_response"], sample.options, generation["finish_reason"])
    predicted, gold = set(parsed.predicted_answers), set(sample.gold_answers)
    tp, fp, fn = len(predicted & gold), len(predicted - gold), len(gold - predicted)
    return {
        **sample.provenance, "category": sample.category, "muc_do": sample.muc_do, "num_correct": sample.num_correct,
        "gold_answers": list(sample.gold_answers), "predicted_answers": list(parsed.predicted_answers),
        "parse_status": parsed.parse_status, "parsing_strategy": parsed.parsing_strategy,
        "parse_error": parsed.parse_error, "duplicate_labels": list(parsed.duplicate_labels),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "exact_match": int(predicted == gold),
        "model": generation["model"], "finish_reason": generation["finish_reason"],
        "generation_sha256": generation["generation_sha256"], "request_id": generation["request_id"],
        "retry_count": generation["retry_count"], "latency_seconds": generation["latency_seconds"],
        "usage": generation["usage"],
    }


def aggregate(rows: list[dict], selected_count: int) -> dict:
    denominator = len(rows)
    metrics = {
        metric: fsum(row[field] for row in rows) / denominator if denominator else None
        for metric, field in (("issue_score", "f1"), ("macro_precision", "precision"),
                              ("macro_recall", "recall"), ("exact_match_accuracy", "exact_match"))
    }
    return {
        **metrics, "macro_f1": metrics["issue_score"], "score_denominator": denominator,
        "score_coverage": denominator / selected_count if selected_count else 0.0,
        "score_complete": denominator == selected_count, "selected_count": selected_count,
    }


def breakdowns(samples: dict[str, Sample], evaluations: dict[str, dict]) -> dict:
    groups = {key: defaultdict(list) for key in ("by_category", "by_muc_do", "by_num_correct", "by_answer_type")}
    for sample in samples.values():
        groups["by_category"][sample.category].append(sample.id)
        groups["by_muc_do"][sample.muc_do].append(sample.id)
        groups["by_num_correct"][str(sample.num_correct)].append(sample.id)
        answer_type = "single_answer" if sample.num_correct == 1 else "multiple_answer"
        groups["by_answer_type"][answer_type].append(sample.id)
    return {
        dimension: {
            value: aggregate([evaluations[sample_id] for sample_id in ids if sample_id in evaluations], len(ids))
            for value, ids in values.items()
        }
        for dimension, values in groups.items()
    }
