from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from unicodedata import normalize

import httpx
import pytest

from legal_application.data import rubric_sample
from legal_application.pipeline import load_config, run
from legal_application.scoring import (
    IMRS_METRIC, JUDGE_VALIDATION_PROTOCOL, LabelError, evaluation_plan, parse_evaluation, score_rubric_labels,
)
from shared.evaluation.storage import atomic_json, atomic_jsonl, canonical_hash, read_hashed_jsonl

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
    parsed = parse_evaluation(rubric_sample(raw, 0), ANSWER, json.dumps(labels))
    assert parsed["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] == [
        "B thừa nhận khoản nợ.\n Vì vậy, B phải hoàn tất"
    ]


@pytest.mark.parametrize(("answer", "quote", "original"), [
    ('“Điều 12” và "Điều 12"', '"Điều 12"', '"Điều 12"'),  # Exact match takes priority.
    ('Tòa áp dụng **“Điều 12”**. Hết.', '"Điều 12"', '**“Điều 12”**'),
    ('Tòa áp dụng Điều 12.', '__Điều 12__', 'Điều 12'),
    ('Căn cứ _Điều 12_ và `BLDS_2015`.', 'Điều 12 và BLDS_2015', '_Điều 12_ và `BLDS_2015`'),
    (normalize('NFD', 'Đã xác định nghĩa vụ.'), 'xác định', normalize('NFD', 'xác định')),
])
def test_imrs_normalized_evidence_is_saved_as_original_span(answer, quote, original):
    raw = audited_case()
    labels = rubric_labels(raw, [[2]])
    labels["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = [quote]
    parsed = parse_evaluation(rubric_sample(raw, 0), answer, json.dumps(labels))
    assert parsed["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] == [original]
    assert original in answer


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
    with pytest.raises(LabelError) as failure:
        score_rubric_labels(labels, rubric_sample(raw, 0), ANSWER)
    assert failure.value.kind == "invalid_judge_evidence"


@pytest.mark.parametrize("quote", [
    "B phải hoàn trả 20.000 đồng", "B phải hoàn trả 10.000 đồng",  # Negation or amount changed.
    "ngày 12/5/2026", "Điều 13", "B không phải hoàn trả 20.000 đồng theo Điều 12",  # Discontinuous.
    "B ko phải hoàn trả", "B không phải trả lại", "Điều 12 và Điều 13", "Điều 12."
])
def test_imrs_does_not_normalize_substantive_changes(quote):
    raw = audited_case()
    labels = rubric_labels(raw, [[2]])
    labels["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = [quote]
    answer = "B **không** phải hoàn trả 20.000 đồng trước ngày 11/5/2026 theo Điều 12 và Điều 15."
    with pytest.raises(LabelError, match="continuous verbatim excerpt"):
        parse_evaluation(rubric_sample(raw, 0), answer, json.dumps(labels))


def test_imrs_reports_all_evidence_errors_with_locations_and_reasons():
    raw = audited_case(sizes=(2, 2))
    labels = rubric_labels(raw, [[2, 1], [2, 0]])
    first, second = (row["criterion_scores"] for row in labels["issues_evaluation"])
    first[0]["evidence_from_model_answer"] = [QUOTE, "B phủ nhận nợ", " "]
    del first[1]["evidence_from_model_answer"]
    second[0]["evidence_from_model_answer"] = []
    second[1]["evidence_from_model_answer"] = [17]
    with pytest.raises(LabelError) as failure:
        parse_evaluation(rubric_sample(raw, 0), ANSWER, json.dumps(labels, ensure_ascii=False))
    assert failure.value.kind == "invalid_judge_evidence"
    errors = failure.value.errors
    assert [(e["issue_id"], e["criterion_id"], e["evidence_index"], e["evidence"]) for e in errors] == [
        ("I1", "I1_C1", 1, "B phủ nhận nợ"), ("I1", "I1_C1", 2, " "), ("I1", "I1_C2", None, None),
        ("I2", "I2_C1", None, []), ("I2", "I2_C2", 0, 17),
    ]
    assert ["continuous verbatim" in e["reason"] for e in errors] == [True, False, False, False, False]
    assert "missing evidence" in errors[2]["reason"] and "requires at least one" in errors[3]["reason"]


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


def test_imrs_review_still_requires_scores_and_evidence():
    raw = audited_case(sizes=(2, 1))
    rubric = rubric_sample(raw, 0)
    labels = rubric_labels(raw, [[2, 1], [2]])
    issue = labels["issues_evaluation"][1]
    issue["evaluation_status"] = "needs_review"
    labels.update(evaluation_status="needs_review", needs_review=True)
    with pytest.raises(LabelError, match="requires a reason"):
        score_rubric_labels(labels, rubric, ANSWER)
    issue["review_reason"] = "Quy định được cung cấp mâu thuẫn với căn cứ của tiêu chí."
    scores = issue["criterion_scores"]
    issue["criterion_scores"] = []
    with pytest.raises(LabelError, match="must score every eligible criterion"):
        score_rubric_labels(labels, rubric, ANSWER)
    issue["criterion_scores"] = scores
    scores[0]["evidence_from_model_answer"] = []
    with pytest.raises(LabelError, match="requires at least one excerpt"):
        score_rubric_labels(labels, rubric, ANSWER)
    scores[0]["evidence_from_model_answer"] = [QUOTE]
    result = score_rubric_labels(labels, rubric, ANSWER)
    assert result["application_score"] == 0.875 and result["application_score_10"] == 8.75
    assert [i["application_score"] for i in result["issues"]] == [0.75, 1]
    assert result["issues"][1]["evaluation_status"] == "needs_review"


@pytest.mark.parametrize(("sizes", "scores", "issue_scores", "sample_score"), [
    ((1, 0), [[1], []], [0.5, None], 0.5),
    ((1, 0), [[0], []], [0, None], 0),
    ((0,), [[]], [None], None),
])
def test_imrs_review_averages_only_issues_with_rubric_criteria(sizes, scores, issue_scores, sample_score):
    raw = audited_case(sizes=sizes)
    parsed = parse_evaluation(rubric_sample(raw, 0), ANSWER, json.dumps(rubric_labels(raw, scores)))
    assert parsed["needs_review"]
    assert parsed["score_components"]["application_score"] == sample_score
    assert [issue["application_score"] for issue in parsed["score_components"]["issues"]] == issue_scores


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
            repair = payload["repair"]
            bad = json.loads(repair["previous_judge_response"])["issues_evaluation"][0]["criterion_scores"][0]
            assert bad["evidence_from_model_answer"] == ["B đã ký xác nhận khoản vay"]
            assert repair["error_type"] == "invalid_judge_evidence"
            assert repair["validation_errors"][0]["criterion_id"] == "I1_C1"
        if name == "review":
            labels["issues_evaluation"][0].update(evaluation_status="needs_review",
                                                   review_reason="Thiếu dữ kiện quyết định.")
            labels.update(needs_review=True, evaluation_status="needs_review")
        return completion(labels)

    summary = asyncio.run(run(config, generator_transport=httpx.MockTransport(generate),
                              judge_transport=httpx.MockTransport(judge)))
    assert summary["application_score"] == 0.8125
    assert summary["score_denominator"] == 2 and summary["score_coverage"] == 0.5
    assert not summary["score_complete"] and summary["score_partial"]
    assert summary["evaluation_metric"] == IMRS_METRIC
    assert summary["evaluation_configuration"]["judge_validation_protocol"] == JUDGE_VALIDATION_PROTOCOL
    assert summary["failed_count"] == 2 and summary["needs_review_count"] == 1
    assert summary["by_category"]["Civil"]["application_score"] == 0.8125
    assert summary["needs_review_doc_names"] == ["review"]
    assert summary["unscored_doc_names"] == ["judge-failure", "truncated"]
    assert summary["counts"]["evaluated"] == 2 and summary["counts"]["pending"] == 0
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
    assert resumed["application_score"] == 0.40625
    assert resumed["score_denominator"] == 4 and resumed["failed_count"] == 0
    assert resumed["needs_review_count"] == 1 and resumed["score_complete"]
    assert resumed["status"] == "completed_with_needs_review"

    source_hash = source.read_bytes()
    imported = replace(config, mode="judge-only", run_id="rejudge", generation_path=source, generator=None, limit=1)

    def judge_again(request):
        return completion(rubric_labels(cases["first"], [[2], [2, 2, 2, 2]]))

    result = asyncio.run(run(imported, generator_transport=httpx.MockTransport(lambda _: pytest.fail("generator")),
                             judge_transport=httpx.MockTransport(judge_again)))
    assert result["score_complete"] and result["application_score"] == 1
    assert source.read_bytes() == source_hash


def test_targeted_repair_restores_locked_scores_and_quotes_after_invalid_json(tmp_path):
    raw = audited_case(sizes=(2, 1))
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [raw])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "targeted",
                          "API_MAX_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    invalid = rubric_labels(raw, [[2, 1], [2]])
    invalid["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] += ["B đồng ý trả nợ"]
    invalid["issues_evaluation"][1]["criterion_scores"][0]["evidence_from_model_answer"] = []
    valid = rubric_labels(raw, [[2, 1], [0]])
    valid["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] += [
        "Vì vậy, B phải hoàn tất nghĩa vụ thanh toán."
    ]
    unrelated = rubric_labels(raw, [[2, 2], [0]])
    unrelated["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = [
        "Vì vậy, B phải hoàn tất nghĩa vụ thanh toán."
    ]
    changed = unrelated["issues_evaluation"][0]["criterion_scores"][1]
    changed["score"] = 99  # A locked criterion can be restored even if its new score is malformed.
    unrelated["issues_evaluation"][0]["criterion_scores"][0]["explanation"] = "Sửa lời giải thích ngoài yêu cầu."
    responses = [invalid, "{", unrelated]
    requests = []

    def judge(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        index = len(requests)
        requests.append(payload)
        assert payload["model_answer"] == ANSWER
        if index:
            repair = payload["repair"]
            if index == 2:
                assert repair["previous_judge_response"] == "{" and repair["error_type"] == "invalid_judge_json"
                assert "I1_C1" in {error.get("criterion_id") for error in repair["validation_errors"]}
            else:
                assert json.loads(repair["previous_judge_response"]) == responses[index - 1]
                assert repair["error_type"] == "invalid_judge_evidence"
                errors = repair["validation_errors"]
                assert {error["criterion_id"] for error in errors} == {"I1_C1", "I2_C1"}
        else:
            assert "repair" not in payload
        return completion(responses[index])

    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)),
                             judge_transport=httpx.MockTransport(judge)))
    assert result["score_complete"] and result["application_score"] == 0.375
    saved, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    assert saved[0]["issues_evaluation"] == valid["issues_evaluation"]
    assert saved[0]["judge_validation_protocol"] == JUDGE_VALIDATION_PROTOCOL
    assert json.loads(saved[0]["raw_judge_response"]) == unrelated
    assert saved[0]["evidence_recovery"]["judge_attempts"] == 3
    events = saved[0]["evidence_recovery"]["attempts"][-1]["events"]
    assert {entry["method"] for entry in events} == {"locked_criterion", "judge_repair", "judge_rescore"}
    assert result["evidence_recovery"]["scored_samples_by_recovery"]["judge_repair"] == 1
    recovered, _ = read_hashed_jsonl(config.run_dir / "errors.jsonl")
    assert recovered[0]["status"] == "recovered"
    assert [call["error_type"] for call in recovered[0]["calls"]] == [
        "invalid_judge_evidence", "invalid_judge_json"
    ]
    blocked = httpx.MockTransport(lambda _: pytest.fail("resume called an endpoint"))
    resumed = asyncio.run(run(replace(config, resume=True), generator_transport=blocked, judge_transport=blocked))
    assert resumed["score_complete"] and resumed["application_score"] == result["application_score"]
    saved[0]["metadata"]["calls"][0]["raw_response"] += " "
    atomic_jsonl(config.run_dir / "evaluations.jsonl", saved)
    with pytest.raises(ValueError, match="Evaluation score data mismatch"):
        asyncio.run(run(replace(config, resume=True), generator_transport=blocked, judge_transport=blocked))


def test_partial_repairs_lock_new_evidence_across_later_attempts():
    from legal_application.scoring import repair_parser

    raw = audited_case(sizes=(2,))
    answer = "B thừa nhận khoản nợ. Khoản vay đến hạn. B phải trả tiền. Tòa đã giải thích đủ điều kiện."
    parser = repair_parser(rubric_sample(raw, 0), answer)
    labels = rubric_labels(raw, [[2, 1]])
    first, second = labels["issues_evaluation"][0]["criterion_scores"]
    first["evidence_from_model_answer"] = [QUOTE, "Khoản vay bị sửa", "B chưa đồng ý"]
    second["evidence_from_model_answer"] = ["Câu không có thật"]
    for invalid in (labels, None):
        with pytest.raises(LabelError):
            parser(json.dumps(invalid))
    first["evidence_from_model_answer"] = [QUOTE, "Khoản vay đến hạn.", "B chưa đồng ý"]
    with pytest.raises(LabelError):
        parser(json.dumps(labels))
    first["evidence_from_model_answer"] = ["B phải trả tiền."]
    second["evidence_from_model_answer"] = ["Tòa đã giải thích đủ điều kiện."]
    result = parser(json.dumps(labels))
    first, second = result["issues_evaluation"][0]["criterion_scores"]
    assert first["evidence_from_model_answer"] == [QUOTE, "Khoản vay đến hạn.", "B phải trả tiền."]
    assert second["evidence_from_model_answer"] == ["Tòa đã giải thích đủ điều kiện."]
    assert result["score_components"]["application_score"] == 0.75


def test_judge_selects_verbatim_candidate_when_paraphrase_needs_repair(tmp_path):
    raw = audited_case()
    answer = 'hai bên "không có giá trị pháp lý"'
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [raw])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"),
                          "RUN_ID": "candidate", "JUDGE_JSON_RETRIES": "1", "RETRY_BACKOFF_SECONDS": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    labels = rubric_labels(raw, [[1]])
    item = labels["issues_evaluation"][0]["criterion_scores"][0]
    explanation = item["explanation"]
    seen = []

    def judge(request):
        messages = json.loads(request.content)["messages"]
        payload = json.loads(messages[1]["content"])
        seen.append(payload)
        if "repair" not in payload:
            item["evidence_from_model_answer"] = ["hai bên đã được hiểu là không có giá trị pháp lý", REFERENCE]
        else:
            paraphrase, reference = payload["repair"]["validation_errors"]
            suggestion, = paraphrase["candidate_excerpts"]
            assert suggestion["recovered_evidence"] == answer[suggestion["start"]:suggestion["end"]] == answer
            assert "candidate_excerpts" not in reference
            assert "là gợi ý" in messages[0]["content"]
            item["evidence_from_model_answer"] = [answer]
            item["explanation"] = "Lời giải thích mới ngoài phạm vi sửa evidence."
        return completion(labels)

    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(answer)),
                             judge_transport=httpx.MockTransport(judge)))
    assert len(seen) == 2 and result["application_score"] == 0.5
    saved, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    repaired, = saved[0]["issues_evaluation"][0]["criterion_scores"]
    assert repaired["explanation"] == explanation
    assert repaired["evidence_from_model_answer"] == [answer]


def test_json_control_character_recovery_and_fuzzy_evidence_without_extra_api_calls(tmp_path):
    raw = audited_case()
    answer = "Khi xem xét từng yêu tố trong hồ sơ, hội đồng phân tích đầy đủ tình tiết đã nêu.\nKết thúc."
    quote = answer.replace("yêu tố", "yếu tố")
    labels = rubric_labels(raw, [[2]])
    criterion = labels["issues_evaluation"][0]["criterion_scores"][0]
    criterion["evidence_from_model_answer"] = [quote]
    malformed = json.dumps(labels, ensure_ascii=False).replace(r"\n", "\n")
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [raw])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"),
                          "RUN_ID": "local-recovery", "JUDGE_JSON_RETRIES": "0", "API_MAX_RETRIES": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(answer)),
                             judge_transport=httpx.MockTransport(lambda _: completion(malformed))))
    assert result["api_calls_by_stage"] == {"generation": 1, "evaluation": 1}
    assert result["application_score"] == 1 and result["score_complete"]
    stats = result["evidence_recovery"]
    assert stats["scored_samples_by_recovery"]["fuzzy_alignment"] == 1
    assert stats["judge_responses_with_json_syntax_repair"] == 1
    saved, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    assert saved[0]["raw_judge_response"] == malformed
    attempt, = saved[0]["evidence_recovery"]["attempts"]
    event, = attempt["events"]
    assert malformed[attempt["json_control_offsets"][0]] == "\n"
    assert event["method"] == "fuzzy_alignment" and not event["judge_retry_required"]
    assert event["evidence"] == quote
    assert event["recovered_evidence"] == answer[event["start"]:event["end"]] == answer
    stored, = saved[0]["issues_evaluation"][0]["criterion_scores"]
    assert stored == {**criterion, "evidence_from_model_answer": [answer]}
    blocked = httpx.MockTransport(lambda _: pytest.fail("resume called an endpoint"))
    assert asyncio.run(run(replace(config, resume=True), generator_transport=blocked, judge_transport=blocked))[
        "application_score"
    ] == 1


@pytest.mark.parametrize("raw", [
    '{"a":"line\nbreak","a":1}', '{"a":"line\nbreak","b":NaN}', '{"a":"line\nbreak","b":Infinity}',
    '{"a":"line\nbreak"', '{"a":"line\nbreak","b":"invalid\\q"}', '{"a":"line\\\nbreak"}',
])
def test_json_recovery_rejects_unsupported_malformed_content(raw):
    with pytest.raises(LabelError) as failure:
        parse_evaluation(rubric_sample(audited_case(), 0), ANSWER, raw)
    assert failure.value.kind == "invalid_judge_json"


def test_retry_errors_and_exhaustion_resume_without_regenerating(tmp_path):
    cases = {name: audited_case(name) for name in ("good", "bad")}
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, cases.values())
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "full",
                          "API_MAX_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    assert config.judge_json_retries == 5
    assert load_config({"JUDGE_JSON_RETRIES": "0"}).judge_json_retries == 0
    schema = rubric_labels(cases["bad"], [[2]])
    del schema["category"]
    evidence = rubric_labels(cases["bad"], [[2]])
    evidence["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = []
    responses = ["{", schema, *[evidence] * 4]
    kinds = ["invalid_judge_json", "invalid_judge_schema", *["invalid_judge_evidence"] * 4]
    attempts = []

    def judge(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        if payload["doc_name"] == "good":
            return completion(rubric_labels(cases["good"], [[2]]))
        index = len(attempts)
        attempts.append(payload)
        if index:
            assert payload["repair"]["error_type"] == kinds[index - 1]
            previous = responses[index - 1]
            assert payload["repair"]["previous_judge_response"] == (
                previous if isinstance(previous, str) else json.dumps(previous, ensure_ascii=False)
            )
            assert payload["repair"]["validation_errors"]
        return completion(responses[index])

    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)),
                             judge_transport=httpx.MockTransport(judge)))
    assert len(attempts) == 6 and result["score_denominator"] == 1 and result["failed_count"] == 1
    assert result["application_score"] == 1
    assert result["evidence_recovery"]["samples_with_unresolved_evidence"] == 1
    assert result["evidence_recovery"]["judge_responses_with_invalid_json"] == 1
    assert result["technical_failure_count"] == 1
    errors, _ = read_hashed_jsonl(config.run_dir / "errors.jsonl")
    assert errors[0]["error_type"] == "invalid_judge_evidence"
    assert [call["error_type"] for call in errors[0]["calls"]] == kinds
    assert errors[0]["calls"][-1]["validation_errors"][0]["evidence_index"] is None
    generations = config.run_dir / "generations.jsonl"
    before = generations.read_bytes()

    def resume_judge(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        assert payload["doc_name"] == "bad" and payload["model_answer"] == ANSWER
        fixed = rubric_labels(cases["bad"], [[2]])
        fixed["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = ["B thừa   nhận khoản nợ."]
        return completion(fixed)

    resumed = replace(config, resume=True)
    no_generator = httpx.MockTransport(lambda _: pytest.fail("regenerated a saved answer"))
    result = asyncio.run(run(resumed, generator_transport=no_generator, judge_transport=httpx.MockTransport(resume_judge)))
    assert result["score_complete"] and result["application_score"] == 1
    assert generations.read_bytes() == before
    result = asyncio.run(run(resumed, generator_transport=no_generator,
                             judge_transport=httpx.MockTransport(lambda _: pytest.fail("rejudged a saved result"))))
    assert result["score_complete"]
    evaluated, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    assert evaluated[-1]["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] == [QUOTE]


def test_judge_only_imports_legacy_generations_without_mixing_protocols(tmp_path):
    raw = audited_case()
    input_path = tmp_path / "input.jsonl"
    atomic_jsonl(input_path, [raw])
    config = load_config({"INPUT_JSONL": str(input_path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "legacy",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    judge = httpx.MockTransport(lambda _: completion(rubric_labels(raw, [[2]])))
    asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)), judge_transport=judge))

    snapshot_path = config.run_dir / "config.json"
    generation_path = config.run_dir / "generations.jsonl"
    snapshot = json.loads(snapshot_path.read_bytes())
    snapshot["identity"]["judge_validation_protocol"] = "imrs_evidence_v3"
    snapshot["identity"]["retry_policy"]["judge_json_retries"] = 2
    snapshot["run_fingerprint"] = canonical_hash(snapshot["identity"])
    atomic_json(snapshot_path, snapshot)
    generations, _ = read_hashed_jsonl(generation_path)
    for row in generations:
        row["generation_fingerprint"] = snapshot["run_fingerprint"]
        row.pop("generation_sha256")
        row["generation_sha256"] = canonical_hash(row)
    atomic_jsonl(generation_path, generations)
    before = {path.name: path.read_bytes() for path in config.run_dir.glob("*.json*")}

    with pytest.raises(ValueError, match="judge_validation_protocol.*MODE=judge-only"):
        asyncio.run(run(replace(config, resume=True)))
    imported = replace(config, run_id="v4", mode="judge-only", generator=None, generation_path=generation_path)
    result = asyncio.run(run(imported, generator_transport=httpx.MockTransport(lambda _: pytest.fail("generator")),
                             judge_transport=judge))
    assert result["score_complete"] and result["api_calls_by_stage"] == {"generation": 0, "evaluation": 1}
    assert {path.name: path.read_bytes() for path in config.run_dir.glob("*.json*")} == before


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
