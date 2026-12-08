from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from unicodedata import normalize

import httpx
import pytest

from legal_application.data import rubric_sample
from legal_application.pipeline import load_config, run
from legal_application.scoring import IMRS_METRIC, LabelError, evaluation_plan, score_rubric_labels
from shared.evaluation.storage import atomic_jsonl, read_hashed_jsonl

ANSWER = "B thừa nhận khoản nợ.\n Vì vậy, B phải hoàn tất nghĩa vụ thanh toán."
REFERENCE = "Tòa xác định B đã ký xác nhận khoản vay.\n  Đối chiếu giấy nhận nợ và giải quyết yêu cầu trả tiền.\n"
QUOTE = "B thừa nhận khoản nợ."


def audited_case(doc="case-1", sizes=(1,)):
    issues = [f"Xác định nghĩa vụ đang tranh chấp số {i}?" for i in range(1, len(sizes) + 1)]
    return {"doc_name": doc, "category": "Civil",
            "input": {"facts_clean": "B ký văn bản xác nhận đã vay tiền.", "issues": issues,
                      "rules": [{"law_str": "Bộ luật Dân sự", "citation_str": None,
                                 "context_text": "Khoản vay tới hạn phải được hoàn trả."}]},
            "expected_answer": REFERENCE,
            "rubrics": {"version": 4, "issues": [
                {"issue_index": i, "issue_text": issue, "reference_verdict": None,
                 "criteria": [{"criterion_id": f"I{i}_C{j}", "description": f"Áp dụng điều kiện trả nợ {j}.",
                               "reference_reasoning": "B xác nhận khoản vay và thời hạn thanh toán."}
                              for j in range(1, size + 1)]}
                for i, (issue, size) in enumerate(zip(issues, sizes), 1)]}}


def rubric_labels(raw, scores):
    plan = evaluation_plan(rubric_sample(raw, 0))
    issues = [
        {"issue_index": issue["issue_index"], "evaluation_status": issue["evaluation_status"],
         "criterion_scores": [{"criterion_id": identifier, "score": score,
                               "evidence_from_model_answer": [QUOTE] if score else [],
                               "explanation": "B xác nhận nợ, làm rõ căn cứ phát sinh nghĩa vụ." if score
                               else "Bài làm bỏ sót nội dung áp dụng điều kiện của tiêu chí."}
                              for identifier, score in zip(issue["criterion_ids"], values)]}
        for issue, values in zip(plan["issues"], scores)
    ]
    return {"doc_name": raw["doc_name"], "category": raw["category"], "issues_evaluation": issues,
            "needs_review": plan["needs_review"],
            "evaluation_status": "needs_review" if plan["needs_review"] else "completed"}


@pytest.mark.parametrize("score,expected", [(0, 0), (1, 0.5), (2, 1)])
def test_imrs_evidence_allows_nfc_and_whitespace_without_altering_judge_output(score, expected):
    raw = audited_case()
    labels = rubric_labels(raw, [[score]])
    item = labels["issues_evaluation"][0]["criterion_scores"][0]
    # Evidence remains verbatim after Unicode/whitespace normalization, including spans across lines.
    quote = normalize("NFD", "B thừa\t  nhận khoản nợ. Vì vậy, B phải hoàn tất")
    item["evidence_from_model_answer"] = [quote]
    result = score_rubric_labels(labels, rubric_sample(raw, 0), ANSWER)
    assert result["application_score"] == expected
    assert result["application_score_10"] == 10 * expected
    assert item["evidence_from_model_answer"] == [quote]


@pytest.mark.parametrize("score,evidence", [
    (1, []), (2, []), (1, [" \n\t "]), (1, ["B đã ký xác nhận khoản vay"]),
    (2, ["B thừa nhận khoản nợ. B phải hoàn tất"]),  # Discontinuous text.
    (2, ["B THỪA NHẬN KHOẢN NỢ."]),  # Not exact after normalization.
    (1, [QUOTE, "Không có đoạn này"]), (0, ["Model làm sai"]),
])
def test_imrs_rejects_invalid_evidence(score, evidence):
    raw = audited_case()
    labels = rubric_labels(raw, [[score]])
    labels["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = evidence
    with pytest.raises(LabelError):
        score_rubric_labels(labels, rubric_sample(raw, 0), ANSWER)


def test_imrs_requires_explanation_and_rejects_outcome_labels():
    raw = audited_case()
    sample = rubric_sample(raw, 0)
    labels = rubric_labels(raw, [[1]])
    issue = labels["issues_evaluation"][0]
    issue["criterion_scores"][0]["explanation"] = " \n "
    with pytest.raises(LabelError, match="missing explanation"):
        score_rubric_labels(labels, sample, ANSWER)
    issue["criterion_scores"][0]["explanation"] = "Đã áp dụng một phần."
    issue["outcome_correct"] = True
    with pytest.raises(LabelError, match="schema"):
        score_rubric_labels(labels, sample, ANSWER)


def test_imrs_can_report_unusable_reference_without_recording_zero():
    raw = audited_case(sizes=(2, 1))
    rubric = rubric_sample(raw, 0)
    labels = rubric_labels(raw, [[2, 1], [2]])
    issue = labels["issues_evaluation"][1]
    issue.update(evaluation_status="needs_review", criterion_scores=[])
    labels.update(evaluation_status="needs_review", needs_review=True)
    with pytest.raises(LabelError, match="requires a reason"):
        score_rubric_labels(labels, rubric, ANSWER)
    issue["review_reason"] = "Quy định được cung cấp mâu thuẫn với căn cứ của tiêu chí."
    result = score_rubric_labels(labels, rubric, ANSWER)
    assert result["application_score"] is result["application_score_10"] is None
    assert [i["application_score"] for i in result["issues"]] == [0.75, None]
    assert result["issues"][1]["evaluation_status"] == "needs_review"


def completion(content, finish="stop"):
    if isinstance(content, dict):
        content = json.dumps(content, ensure_ascii=False)
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": finish}]})


def test_imrs_full_partial_resume_and_rejudge(tmp_path):
    cases = {name: audited_case(name, sizes) for name, sizes in
             [("first", (1, 4)), ("review", (1,)), ("judge-failure", (1,)), ("truncated", (1,))]}
    cases["first"]["rubrics"]["issues"][0]["reference_verdict"] = "THAM CHIẾU PHÁN QUYẾT"
    for name, row in cases.items():
        row["input"]["facts_clean"] += f" Dữ kiện {name}."
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, cases.values())
    original = path.read_bytes()
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"),
                          "RUN_ID": "full", "API_MAX_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0",
                          "BATCH_SIZE": "1", "JUDGE_JSON_RETRIES": "1",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})

    def generate(request):
        body = json.loads(request.content)
        prompt = body["messages"][1]["content"]
        assert all(secret not in prompt for secret in
                   (REFERENCE, "THAM CHIẾU PHÁN QUYẾT", "reference_verdict", "expected_answer", "criterion_id"))
        assert "Khoản vay tới hạn phải được hoàn trả." in prompt
        return completion(ANSWER, "length" if "Dữ kiện truncated." in prompt else "stop")

    judge_calls = []

    def judge(request):
        body = json.loads(request.content)
        payload = json.loads(body["messages"][1]["content"])
        name = payload["doc_name"]
        judge_calls.append(name)
        assert payload["expected_answer"] == REFERENCE and payload["model_answer"] == ANSWER
        assert payload["rubrics"] == cases[name]["rubrics"]
        assert "outcome_correct" not in body["messages"][0]["content"]
        if name == "judge-failure":
            return httpx.Response(503)
        values = [[2], [0, 1, 1, 0]] if name == "first" else [[2]]
        labels = rubric_labels(cases[name], values)
        if name == "first" and judge_calls.count(name) == 1:
            labels["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = [
                "B đã ký xác nhận khoản vay"
            ]
        elif name == "first":
            assert "continuous verbatim excerpt" in body["messages"][0]["content"]
        if name == "review":
            labels["issues_evaluation"][0].update(evaluation_status="needs_review", criterion_scores=[],
                                                    review_reason="Thiếu dữ kiện quyết định.")
            labels.update(needs_review=True, evaluation_status="needs_review")
        return completion(labels)

    summary = asyncio.run(run(config, generator_transport=httpx.MockTransport(generate),
                              judge_transport=httpx.MockTransport(judge)))
    assert summary["application_score"] == 0.625
    assert summary["score_denominator"] == 1 and summary["score_coverage"] == 0.25
    assert not summary["score_complete"] and summary["score_partial"]
    assert summary["evaluation_metric"] == IMRS_METRIC
    assert summary["failed_count"] == 2 and summary["needs_review_count"] == 1
    assert summary["by_category"]["Civil"]["application_score"] == 0.625
    assert "outcome_accuracy" not in summary
    assert judge_calls == ["first", "first", "review", "judge-failure"]
    assert path.read_bytes() == original

    source = config.run_dir / "generations.jsonl"
    saved, _ = read_hashed_jsonl(source)
    assert [row["doc_name"] for row in saved] == ["first", "review", "judge-failure"]
    errors, _ = read_hashed_jsonl(config.run_dir / "errors.jsonl")
    assert any(row["error_type"] == "output_budget_failure" for row in errors if row["status"] == "failed")

    def recovered(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        name = payload["doc_name"]
        assert name in {"judge-failure", "truncated"}
        return completion(rubric_labels(cases[name], [[0]]))

    def only_truncated(request):
        assert "Dữ kiện truncated." in json.loads(request.content)["messages"][1]["content"]
        return completion(ANSWER)

    resumed = asyncio.run(run(replace(config, resume=True), generator_transport=httpx.MockTransport(only_truncated),
                              judge_transport=httpx.MockTransport(recovered)))
    assert resumed["application_score"] == pytest.approx(0.625 / 3)
    assert resumed["score_denominator"] == 3 and resumed["failed_count"] == 0
    assert resumed["needs_review_count"] == 1

    source_hash = source.read_bytes()
    imported = replace(config, mode="judge-only", run_id="rejudge", generation_path=source, generator=None, limit=1)

    def judge_again(request):
        return completion(rubric_labels(cases["first"], [[2], [2, 2, 2, 2]]))

    result = asyncio.run(run(imported, generator_transport=httpx.MockTransport(lambda _: pytest.fail("generator")),
                             judge_transport=httpx.MockTransport(judge_again)))
    assert result["score_complete"] and result["application_score"] == 1
    assert source.read_bytes() == source_hash


@pytest.mark.parametrize("invalid", ["version", "issue", "rule", "criterion", "duplicate"])
def test_validation_checks_entire_input_even_when_limited(tmp_path, invalid):
    row = audited_case("first")
    bad = audited_case("second")
    if invalid == "version":
        bad["rubrics"]["version"] = 3
    elif invalid == "issue":
        bad["rubrics"]["issues"][0]["issue_text"] = "Lệch câu hỏi"
    elif invalid == "rule":
        bad["input"]["rules"][0]["context_text"] = " "
    elif invalid == "criterion":
        bad["rubrics"]["issues"][0]["criteria"][0]["criterion_id"] = "C1"
    else:
        bad["doc_name"] = row["doc_name"]
    path = tmp_path / "invalid.jsonl"
    atomic_jsonl(path, [row, bad])
    config = load_config({"MODE": "validate-only", "INPUT_JSONL": str(path), "LIMIT": "1",
                          "OUTPUT_DIR": str(tmp_path / "out")})
    with pytest.raises(ValueError, match="invalid.jsonl:2"):
        asyncio.run(run(config))
    assert not config.run_dir.exists()
