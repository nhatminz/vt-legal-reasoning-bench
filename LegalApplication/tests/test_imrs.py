from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unicodedata import normalize

import httpx
import pytest
from jsonschema import Draft202012Validator

from legal_application.data import rubric_sample
from legal_application.evidence_index import index_evidence
from legal_application.indexed_judge import IndexedEvaluation
from legal_application.pipeline import load_config, run
from legal_application.scoring import (
    IMRS_METRIC, JUDGE_VALIDATION_PROTOCOL, LabelError, evaluation_plan, parse_evaluation, score_rubric_labels,
)
from shared.evaluation import api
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


def indexed_grade(score=2, ids=None, *, explanation="Áp dụng căn cứ đã nêu.", reference_problem=None):
    return {"score": score, "evidence_ids": (["E1"] if score else []) if ids is None else ids,
            "explanation": explanation, "reference_problem": reference_problem}


def indexed_labels(raw, scores):
    rows = rubric_labels(raw, scores)["issues_evaluation"]
    return {"criteria": {item["criterion_id"]: indexed_grade(item["score"])
                         for issue in rows for item in issue["criterion_scores"]}}


def test_evidence_index_is_lossless_with_sentences_tables_lists_and_long_lines():
    answer = ("  \r\n" + normalize("NFD", "Đoạn đầu.") + " Câu thứ hai.\r\n\r\n"
              "- Mức lãi 2.5%. Căn cứ bổ sung.\n| Điều | Mức |\n| 1 | 3 đồng |\n"
              + "x" * 2700 + "\n  ")
    spans = index_evidence(answer)
    assert spans == index_evidence(answer)
    assert list(spans) == [f"E{i}" for i in range(1, len(spans) + 1)]
    offset = 0
    for passage in spans.values():
        assert passage.start == offset and passage.text == answer[passage.start:passage.end]
        offset = passage.end
    assert offset == len(answer)
    assert any(p.text.strip() == "Câu thứ hai." for p in spans.values())
    assert any(p.text == "| 1 | 3 đồng |\n" for p in spans.values())
    assert any(p.text.lstrip("\r\n") == "- Mức lãi 2.5%. Căn cứ bổ sung.\n" for p in spans.values())


def test_schema_constrains_the_current_criterion_and_evidence_ids():
    state = IndexedEvaluation(rubric_sample(audited_case(sizes=(2,)), 0), ANSWER)
    schema = state.schema(state.pending)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    first = indexed_grade(2)
    both = {"criteria": {"I1_C1": first, "I1_C2": indexed_grade(0)}}
    assert validator.is_valid(both)
    for invalid in (
        {"I1_C1": first},
        {**both["criteria"], "I1_C3": first},
        {**both["criteria"], "I1_C1": indexed_grade(1, ["E999"])},
        {**both["criteria"], "I1_C1": indexed_grade(1, [])},
    ):
        assert not validator.is_valid({"criteria": invalid})
    assert schema["$defs"]["evidence_id"]["enum"] == list(index_evidence(ANSWER))


@pytest.mark.parametrize("invalid_score", [True, 1.0, "1", 3])
def test_local_validation_can_recover_valid_criteria_from_partial_json(invalid_score):
    state = IndexedEvaluation(rubric_sample(audited_case(sizes=(3,)), 0), ANSWER)
    grade = json.dumps(indexed_grade(), ensure_ascii=False)
    invalid = json.dumps(indexed_grade(invalid_score), ensure_ascii=False)
    raw = ('{"criteria":{"I1_C1":' + grade + ',"I1_C2":' + grade
           + ',"I1_C2":' + grade + ',"I1_C3":' + invalid + '}}')
    result = state.apply_attempt("full", state.pending, raw)
    assert result["accepted"] == ["I1_C1"] and state.pending == ["I1_C2", "I1_C3"]
    assert [(error["criterion_id"], error["kind"]) for error in result["errors"]] == [
        ("I1_C2", "invalid_judge_schema"), ("I1_C3", "invalid_judge_schema"),
    ]
    with pytest.raises(ValueError, match="incomplete"):
        state.result()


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
                          "BATCH_SIZE": "1", "JUDGE_JSON_RETRIES": "1", "JUDGE_CRITERION_ATTEMPTS": "0",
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
        assert payload["expected_answer"] == REFERENCE
        assert "".join(payload["model_answer_passages"].values()) == ANSWER
        assert "outcome_correct" not in body["messages"][0]["content"]
        if name == "judge-failure":
            return httpx.Response(503)
        values = [[2], [0, 1, 1, 0]] if name == "first" else [[2]]
        labels = indexed_labels(cases[name], values)
        if name == "first" and judge_calls.count(name) == 1:
            assert payload["rubrics"] == cases[name]["rubrics"]
            labels["criteria"]["I1_C1"]["evidence_ids"] = ["E999"]
        elif name == "first":
            repair = payload["repair"]
            assert payload["requested_criteria"] == ["I1_C1"]
            assert repair["drafts"]["I1_C1"]["score"] == 2
            assert repair["errors"][0]["invalid_evidence"] == [{"evidence_index": 0, "evidence_id": "E999"}]
            labels = {"criteria": {"I1_C1": {"evidence_ids": ["E1"]}}}
        if name == "review":
            labels["criteria"]["I1_C1"]["reference_problem"] = "Thiếu dữ kiện quyết định."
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
    assert sorted(judge_calls) == ["first", "first", "judge-failure", "judge-failure", "review"]
    assert path.read_bytes() == original

    source = config.run_dir / "generations.jsonl"
    saved, _ = read_hashed_jsonl(source)
    assert {row["doc_name"] for row in saved} == {"first", "review", "judge-failure"}
    errors, _ = read_hashed_jsonl(config.run_dir / "errors.jsonl")
    assert any(row["error_type"] == "output_budget_failure" for row in errors if row["status"] == "failed")

    def recovered(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        name = payload["doc_name"]
        assert name in {"judge-failure", "truncated"}
        return completion(indexed_labels(cases[name], [[0]]))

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
        return completion(indexed_labels(cases["first"], [[2], [2, 2, 2, 2]]))

    result = asyncio.run(run(imported, generator_transport=httpx.MockTransport(lambda _: pytest.fail("generator")),
                             judge_transport=httpx.MockTransport(judge_again)))
    assert result["score_complete"] and result["application_score"] == 1
    assert source.read_bytes() == source_hash


def test_generate_only_resume_and_portable_judge_handoff(tmp_path, monkeypatch):
    cases = {name: audited_case(name) for name in ("first", "second")}
    cases["second"]["input"]["facts_clean"] = "Dữ kiện mẫu thứ hai."
    dataset = tmp_path / "input.jsonl"
    atomic_jsonl(dataset, cases.values())
    config = load_config({"MODE": "generate-only", "INPUT_JSONL": str(dataset),
                          "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "generate",
                          "GENERATOR_CONCURRENCY": "2", "GENERATOR_REQUESTS_PER_MINUTE": "20",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_BASE_URL": "unused",
                          "API_MAX_RETRIES": "1", "RETRY_BACKOFF_SECONDS": "0"})
    assert config.judge is None
    clock = 100.0

    async def sleep(delay):
        nonlocal clock
        clock += delay
        await asyncio.sleep(0)

    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(api, "asyncio", SimpleNamespace(Lock=asyncio.Lock, sleep=sleep))
    calls = []

    def generate(request):
        second = "Dữ kiện mẫu thứ hai." in json.loads(request.content)["messages"][1]["content"]
        calls.append((second, clock))
        if second:
            return completion(ANSWER)
        return httpx.Response(429 if len(calls) == 1 else 503)

    blocked = httpx.MockTransport(lambda _: pytest.fail("called an unused endpoint"))
    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(generate), judge_transport=blocked))
    assert calls == [(False, 100.0), (True, 103.0), (False, 106.0)]
    assert result["status"] == "completed_with_errors"
    assert result["missing_generation_doc_names"] == ["first"]
    assert result["counts"]["generated"] == result["technical_failure_count"] == 1
    assert result["api_calls_by_stage"]["evaluation"] == 0

    def resume_generate(request):
        assert "Dữ kiện mẫu thứ hai." not in json.loads(request.content)["messages"][1]["content"]
        return completion(ANSWER)

    result = asyncio.run(run(replace(config, resume=True), generator_transport=httpx.MockTransport(resume_generate),
                             judge_transport=blocked))
    assert result["status"] == "completed"
    assert result["counts"]["generated"] == 2 and result["counts"]["pending"] == 0
    assert (config.run_dir / "evaluations.jsonl").read_bytes() == b""

    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / dataset.name).write_bytes(dataset.read_bytes())
    artifacts = {name: (config.run_dir / name).read_bytes() for name in ("generations.jsonl", "config.json")}
    for name, content in artifacts.items():
        (remote / name).write_bytes(content)
    judge_config = load_config({"MODE": "judge-only", "INPUT_JSONL": str(remote / dataset.name),
                                "GENERATION_JSONL": str(remote / "generations.jsonl"),
                                "OUTPUT_DIR": str(remote / "runs"), "RUN_ID": "judge",
                                "JUDGE_CONTEXT_WINDOW": "262144"})

    def judge(request):
        name = json.loads(json.loads(request.content)["messages"][1]["content"])["doc_name"]
        return completion(indexed_labels(cases[name], [[2]]))

    result = asyncio.run(run(judge_config, generator_transport=blocked, judge_transport=httpx.MockTransport(judge)))
    assert result["score_complete"] and result["application_score"] == 1
    assert result["api_calls_by_stage"] == {"generation": 0, "evaluation": 2}
    assert all((remote / name).read_bytes() == content for name, content in artifacts.items())


def test_targeted_repair_keeps_locked_criteria_after_invalid_json(tmp_path):
    raw = audited_case(sizes=(2, 1))
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [raw])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "targeted",
                          "API_MAX_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    first = {"criteria": {"I1_C1": indexed_grade(2, ["E1", "bad"]), "I1_C2": indexed_grade(1)}}
    final = {"criteria": {"I1_C1": {"evidence_ids": ["E1", "E2"]}, "I2_C1": indexed_grade(0),
                          "I1_C2": indexed_grade(99)}}
    responses = [first, "{", final]
    requested = []

    def judge(request):
        body = json.loads(request.content)
        payload = json.loads(body["messages"][1]["content"])
        targets = payload["requested_criteria"]
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["criteria"]["required"] == targets
        if requested:
            assert targets == ["I1_C1", "I2_C1"]
            assert payload["repair"]["drafts"]["I1_C1"]["valid_evidence_ids"] == ["E1"]
        else:
            assert targets == ["I1_C1", "I1_C2", "I2_C1"]
        index = len(requested)
        requested.append(targets)
        return completion(responses[index])

    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)),
                             judge_transport=httpx.MockTransport(judge)))
    assert result["score_complete"] and result["application_score"] == 0.375
    assert result["evidence_recovery"]["scored_samples_by_recovery"]["targeted"] == 1
    saved, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    record = saved[0]
    assert json.loads(record["raw_judge_response"]) == final
    repaired, locked = record["issues_evaluation"][0]["criterion_scores"]
    assert locked["score"] == 1 and locked["evidence_ids"] == ["E1"]
    assert repaired["explanation"] == first["criteria"]["I1_C1"]["explanation"]
    assert repaired["evidence_ids"] == ["E1", "E2"]
    for excerpt, span in zip(repaired["evidence_from_model_answer"], repaired["evidence_spans"]):
        assert excerpt == ANSWER[span["start"]:span["end"]]
    assert [item["phase"] for item in record["evidence_recovery"]["attempts"]] == ["full", "targeted", "targeted"]
    blocked = httpx.MockTransport(lambda _: pytest.fail("resume called an endpoint"))
    resumed = asyncio.run(run(replace(config, resume=True), generator_transport=blocked, judge_transport=blocked))
    assert resumed["score_complete"] and resumed["application_score"] == result["application_score"]
    record["metadata"]["calls"][0]["raw_response"] += " "
    atomic_jsonl(config.run_dir / "evaluations.jsonl", saved)
    with pytest.raises(ValueError, match="differs from replayed"):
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


def test_legacy_score_zero_can_remove_its_last_invalid_excerpt():
    from legal_application.scoring import repair_parser

    raw = audited_case()
    labels = rubric_labels(raw, [[0]])
    criterion = labels["issues_evaluation"][0]["criterion_scores"][0]
    criterion["evidence_from_model_answer"] = ["Nội dung không có trong câu trả lời."]
    parser = repair_parser(rubric_sample(raw, 0), ANSWER)
    with pytest.raises(LabelError, match="continuous verbatim"):
        parser(json.dumps(labels))
    criterion["evidence_from_model_answer"] = []
    assert parser(json.dumps(labels))["score_components"]["application_score"] == 0


def test_indexed_score_zero_can_remove_its_last_invalid_id(tmp_path):
    raw = audited_case()
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [raw])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"),
                          "RUN_ID": "zero", "JUDGE_JSON_RETRIES": "1", "RETRY_BACKOFF_SECONDS": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144",
                          "JUDGE_RESPONSE_FORMAT": "none"})
    explanation = "Bỏ sót tình tiết được yêu cầu."
    responses = iter([{"criteria": {"I1_C1": indexed_grade(0, ["E999"], explanation=explanation)}},
                      {"criteria": {"I1_C1": {"evidence_ids": []}}}])
    def judge(request):
        assert "response_format" not in json.loads(request.content)
        return completion(next(responses))

    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)),
                             judge_transport=httpx.MockTransport(judge)))
    assert result["application_score"] == 0 and result["score_complete"]
    saved, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    repaired, = saved[0]["issues_evaluation"][0]["criterion_scores"]
    assert repaired["explanation"] == explanation
    assert repaired["evidence_from_model_answer"] == []


def test_json_control_character_repair_preserves_indexed_source_verbatim(tmp_path):
    raw = audited_case()
    answer = "Khi xem xét từng yêu tố trong hồ sơ, hội đồng phân tích đầy đủ tình tiết.\nKết thúc."
    quote = index_evidence(answer)["E1"].text
    labels = {"criteria": {"I1_C1": indexed_grade(2, explanation="Tên nhận xét.\nCó căn cứ.")}}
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
    saved, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    assert saved[0]["raw_judge_response"] == malformed
    attempt, = saved[0]["evidence_recovery"]["attempts"]
    assert malformed[attempt["json_control_offsets"][0]] == "\n"
    stored, = saved[0]["issues_evaluation"][0]["criterion_scores"]
    assert stored["evidence_from_model_answer"] == [quote] and "yêu tố" in quote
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


def test_retry_exhaustion_persists_partial_criteria_for_resume(tmp_path):
    cases = {"good": audited_case("good"), "bad": audited_case("bad", (2,))}
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, cases.values())
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "full",
                          "API_MAX_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    assert config.judge_json_retries == 5 and config.targeted_retries == 2
    assert load_config({"JUDGE_JSON_RETRIES": "0"}).targeted_retries == 0
    labels = {"criteria": {"I1_C1": indexed_grade(2), "I1_C2": indexed_grade(1, [])}}
    responses = iter([labels, "{", {"invalid_schema": {}}, {"criteria": {"I1_C2": {"evidence_ids": []}}}])
    attempts = []

    def judge(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        if payload["doc_name"] == "good":
            return completion(indexed_labels(cases["good"], [[2]]))
        attempts.append(payload["requested_criteria"])
        return completion(next(responses))

    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)),
                             judge_transport=httpx.MockTransport(judge)))
    assert attempts == [["I1_C1", "I1_C2"], ["I1_C2"], ["I1_C2"], ["I1_C2"]]
    assert result["score_denominator"] == 1 and result["technical_failure_count"] == 1
    assert result["application_score"] == 1 and not result["score_complete"]
    assert result["needs_review_count"] == 0
    assert result["evidence_recovery"]["unresolved_criteria"] == {"bad": ["I1_C2"]}
    assert result["evidence_recovery"]["validated_criterion_count"] == 2
    errors, _ = read_hashed_jsonl(config.run_dir / "errors.jsonl")
    assert errors[0]["error_type"] == "unresolved_criteria"
    assert [call["error_type"] for call in errors[0]["calls"]] == [
        "invalid_judge_evidence", "invalid_judge_json", "invalid_judge_schema", "invalid_judge_evidence",
    ]
    generations = config.run_dir / "generations.jsonl"
    before = generations.read_bytes()

    def resume_judge(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        assert payload["doc_name"] == "bad" and payload["requested_criteria"] == ["I1_C2"]
        assert payload["repair"]["drafts"]["I1_C2"]["score"] == 1
        return completion({"criteria": {"I1_C2": {"evidence_ids": ["E1"]}}})

    resumed = replace(config, resume=True)
    blocked = httpx.MockTransport(lambda _: pytest.fail("regenerated a saved answer or rejudged a saved result"))
    result = asyncio.run(run(resumed, generator_transport=blocked, judge_transport=httpx.MockTransport(resume_judge)))
    assert result["score_complete"] and result["application_score"] == 0.875
    assert result["api_calls_by_stage"] == {"generation": 2, "evaluation": 6}
    assert generations.read_bytes() == before
    result = asyncio.run(run(resumed, generator_transport=blocked, judge_transport=blocked))
    assert result["score_complete"]
    evaluated, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    assert evaluated[-1]["issues_evaluation"][0]["criterion_scores"][1]["evidence_from_model_answer"] == [
        index_evidence(ANSWER)["E1"].text
    ]


def test_judge_only_imports_legacy_generations_without_mixing_protocols(tmp_path):
    raw = audited_case()
    input_path = tmp_path / "input.jsonl"
    atomic_jsonl(input_path, [raw])
    config = load_config({"INPUT_JSONL": str(input_path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "legacy",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    judge = httpx.MockTransport(lambda _: completion(indexed_labels(raw, [[2]])))
    asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)), judge_transport=judge))

    snapshot_path = config.run_dir / "config.json"
    generation_path = config.run_dir / "generations.jsonl"
    snapshot = json.loads(snapshot_path.read_bytes())
    snapshot["identity"]["judge_validation_protocol"] = "imrs_evidence_v4"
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
    imported = replace(config, run_id="v5", mode="judge-only", generator=None, generation_path=generation_path)
    result = asyncio.run(run(imported, generator_transport=httpx.MockTransport(lambda _: pytest.fail("generator")),
                             judge_transport=judge))
    assert result["score_complete"] and result["api_calls_by_stage"] == {"generation": 0, "evaluation": 1}
    assert {path.name: path.read_bytes() for path in config.run_dir.glob("*.json*")} == before


def test_individual_rescore_and_secondary_fallback_only_receive_pending_criteria(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [audited_case(sizes=(3,))])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "fallback",
                          "JUDGE_TARGETED_RETRIES": "1", "JUDGE_CRITERION_ATTEMPTS": "1", "API_MAX_RETRIES": "0",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144",
                          "SECONDARY_JUDGE_BASE_URL": "http://secondary/v1", "SECONDARY_JUDGE_MODEL": "fallback-judge",
                          "SECONDARY_JUDGE_CONTEXT_WINDOW": "262144", "SECONDARY_JUDGE_API_KEY": "private-fallback"})
    rejected = indexed_grade(2, ["bad"])
    rescore = {**indexed_grade(0, explanation="Bỏ sót hoàn toàn thời hạn được rubric yêu cầu."),
               "rescore_reason": "Bài làm xác nhận khoản nợ nhưng rubric yêu cầu xác định thời hạn."}
    invalid_rescore = {**rescore, "explanation": rejected["explanation"]}
    replies = iter([(["I1_C1", "I1_C2", "I1_C3"], {"criteria": {"I1_C1": rejected, "I1_C3": indexed_grade()}}),
                    (["I1_C1", "I1_C2"], {"criteria": {"I1_C1": invalid_rescore}}),
                    (["I1_C1"], {"criteria": {"I1_C1": rescore}}),
                    (["I1_C2"], "{")])

    def judge(request):
        expected, raw = next(replies)
        body = json.loads(request.content)
        payload = json.loads(body["messages"][1]["content"])
        assert payload["requested_criteria"] == expected
        assert body["response_format"]["json_schema"]["schema"]["properties"]["criteria"]["required"] == expected
        return completion(raw)

    def fallback(request):
        body = json.loads(request.content)
        targets = json.loads(body["messages"][1]["content"])["requested_criteria"]
        assert targets == ["I1_C2"] and body["model"] == "fallback-judge"
        assert request.headers["authorization"] == "Bearer private-fallback"
        return completion({"criteria": {"I1_C2": indexed_grade(1, ["E2"])}})

    gen = httpx.MockTransport(lambda _: completion(ANSWER))
    result = asyncio.run(run(config, generator_transport=gen, judge_transport=httpx.MockTransport(judge),
                             secondary_judge_transport=httpx.MockTransport(fallback)))
    assert result["score_complete"] and result["application_score"] == 0.5
    assert result["evidence_recovery"]["scored_samples_by_recovery"]["secondary"] == 1
    rows, _ = read_hashed_jsonl(config.run_dir / "evaluations.jsonl")
    row, = rows
    assert row["issues_evaluation"][0]["criterion_scores"][0]["rescore_reason"] == rescore["rescore_reason"]
    assert row["metadata"]["calls"][-1]["judge_role"] == "secondary"
    assert row["metadata"]["calls"][-1]["judge_model"] == "fallback-judge"
    assert b"private-fallback" not in (config.run_dir / "config.json").read_bytes()
    assert result["api_calls_by_stage"]["evaluation"] == 5


def test_complete_progress_can_be_committed_after_interruption_without_api_calls(tmp_path, monkeypatch):
    from shared.evaluation.journal import JudgeJournal

    raw = audited_case()
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [raw])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "interrupted",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})

    def interrupt(*_):
        raise RuntimeError("interrupted before final commit")

    with monkeypatch.context() as patch:
        patch.setattr(JudgeJournal, "save_evaluation", interrupt)
        with pytest.raises(RuntimeError, match="interrupted before final commit"):
            asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)),
                            judge_transport=httpx.MockTransport(lambda _: completion(indexed_labels(raw, [[2]])))))
    assert (config.run_dir / "judge_progress.jsonl").stat().st_size > 0
    blocked = httpx.MockTransport(lambda _: pytest.fail("saved progress should replace API calls"))
    result = asyncio.run(run(replace(config, resume=True), generator_transport=blocked, judge_transport=blocked))
    assert result["score_complete"] and result["application_score"] == 1
    assert result["api_calls_by_stage"] == {"generation": 1, "evaluation": 1}


def test_empty_rubric_is_reference_review_without_a_judge_request(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [audited_case(sizes=(0,))])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "no-rubric",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    blocked = httpx.MockTransport(lambda _: pytest.fail("empty rubric does not need a Judge"))
    result = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion(ANSWER)),
                             judge_transport=blocked))
    assert result["needs_review_count"] == 1 and result["scored_count"] == result["failed_count"] == 0
    result = asyncio.run(run(replace(config, resume=True), generator_transport=blocked, judge_transport=blocked))
    assert result["counts"]["evaluated"] == 1 and result["api_calls_by_stage"]["evaluation"] == 0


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
