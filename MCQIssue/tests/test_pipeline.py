import asyncio
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

import mcq_issue.journal as journal
import mcq_issue.pipeline as pipeline
import mcq_issue.scoring as scoring_module
from mcq_issue.api import retry_after_seconds
from mcq_issue.config import Config
from mcq_issue.journal import ERRORS, EVALUATIONS, GENERATIONS, LOCK
from mcq_issue.parsing import PARSER_VERSION, ParseResult, parse_answer
from shared.evaluation.storage import atomic_jsonl, canonical_hash, run_lock


def sample(index, **values):
    return {
        "id": f"id-{index}", "category": "Civil", "muc_do": "de", "question": f"Tình huống {index}?",
        "options": {label: f"Phương án {label}" for label in "BACDE"}, "answer": ["A"], "num_correct": 1,
        **values,
    }


@pytest.fixture
def setup_run(tmp_path):
    def setup(rows, **settings):
        input_path = tmp_path / "input.jsonl"
        atomic_jsonl(input_path, rows)
        settings.setdefault("GENERATOR_CONTEXT_WINDOW", "262144")
        return Config.from_env({"INPUT_JSONL": str(input_path), "OUTPUT_DIR": str(tmp_path / "outputs"),
                                "EXPECTED_COUNT": str(len(rows)), "RUN_ID": "test-run",
                                "RETRY_BACKOFF_SECONDS": "0", **settings})
    return setup


def execute(config, handler):
    return asyncio.run(pipeline.run(config, transport=httpx.MockTransport(handler)))


def completion(content='{"answer":["A"]}', finish="stop", *, reasoning=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return httpx.Response(200, headers={"X-Request-ID": "server-id"}, json={
        "id": "completion-id", "model": "served-name", "choices": [{"finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19,
                  "completion_tokens_details": {"reasoning_tokens": 6}},
    })


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def unpack(request):
    body = json.loads(request.content)
    return body, json.loads(body["messages"][1]["content"])


def request_index(request):
    return int(unpack(request)[1]["question"].split()[-1].rstrip("?"))


def no_api(*_args, **_kwargs):
    pytest.fail("unexpected API access")


def test_mock_smoke_metrics_and_payload(setup_run):
    rows = [
        sample(0, extra_gold_metadata="secret field"),
        sample(1, answer=["C", "A"], num_correct=2, muc_do="kho"),
        sample(2, category="Labor", answer=["B"], options={label: label for label in "ABCDEFG"}),
        sample(3, category="Labor", answer=["D"], muc_do="kho"),
        sample(4, answer=["A", "C"], num_correct=2, muc_do="kho"),
        sample(5, category="Criminal"),
    ]
    config = setup_run(rows, SAVE_REASONING_CONTENT="1", BATCH_SIZE="4", GENERATOR_CONTEXT_WINDOW="auto",
                       GENERATOR_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":true,"force_nonempty_content":true}}')
    calls, metadata_calls = [], []

    def handler(request):
        if request.method == "GET":
            metadata_calls.append(request.url.path)
            return httpx.Response(200, json={"data": [{"id": config.generator.model, "max_model_len": 1_048_576}]})
        index = request_index(request)
        row = rows[index]
        calls.append(index)
        body, user = unpack(request)
        assert request.url.path == "/v1/chat/completions" and request.headers["Authorization"] == "Bearer EMPTY"
        assert request.headers["X-Request-ID"] != row["id"]
        assert list(user) == ["question", "options"] and user == {key: row[key] for key in ("question", "options")}
        assert list(user["options"]) == list(row["options"])
        assert body["chat_template_kwargs"] == {"enable_thinking": True, "force_nonempty_content": True}
        assert body["model"] == config.generator.model and body["max_tokens"] == 65536 and body["stream"] is False
        assert "response_format" not in body
        assert body["messages"][0]["role"] == "system" and "Chọn tất cả phương án đúng" in body["messages"][0]["content"]
        assert body["messages"][1]["role"] == "user"
        if index == 5:
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        raw = ['{"answer":["A"]}', '```json\n["C"]\n```', "Đáp án: B, E", "D", "Answer: C\nAnswer: A"][index]
        return completion(raw, "length" if index == 3 else "stop", reasoning='{"answer":["B"]}')

    summary = execute(config, handler)
    assert metadata_calls == ["/v1/models"]
    snapshot = json.loads((config.run_dir / "config.json").read_bytes())
    assert snapshot["identity"]["model_request"]["context_window"] == 1_048_576
    assert sorted(calls) == list(range(6))
    assert summary["status"] == "completed_with_technical_failures" and summary["evaluation_scope"] == "full_dataset"
    assert summary["issue_score"] == summary["macro_f1"] == pytest.approx(7 / 15)
    assert summary["macro_precision"] == summary["macro_recall"] == pytest.approx(0.5)
    assert summary["exact_match_accuracy"] == pytest.approx(0.2)
    assert summary["score_denominator"] == 5 and summary["score_coverage"] == pytest.approx(5 / 6)
    assert not summary["score_complete"]
    assert summary["by_category"]["Civil"]["issue_score"] == pytest.approx(5 / 9)
    assert summary["by_category"]["Labor"]["issue_score"] == pytest.approx(1 / 3)
    assert summary["by_category"]["Criminal"]["issue_score"] is None
    assert summary["by_muc_do"]["kho"]["issue_score"] == pytest.approx(2 / 9)
    assert summary["by_num_correct"]["2"]["issue_score"] == pytest.approx(1 / 3)
    assert summary["by_answer_type"]["single_answer"]["issue_score"] == pytest.approx(5 / 9)
    assert summary["by_answer_type"]["multiple_answer"]["issue_score"] == pytest.approx(1 / 3)
    assert summary["api_attempts"] == 6 and summary["api_retries"] == 0
    assert summary["counts"]["parse_errors"] == summary["counts"]["output_budget_failures"] == 1
    assert summary["technical_failures"][0]["error_type"] == "context_overflow"
    assert summary["token_usage"]["reasoning_tokens"] == 30 and summary["token_usage"]["total_tokens"] == 95

    generations = {row["id"]: row for row in read_rows(config.run_dir / GENERATIONS)}
    evaluations = {row["id"]: row for row in read_rows(config.run_dir / EVALUATIONS)}
    errors = {row["id"]: row for row in read_rows(config.run_dir / ERRORS)}
    assert len(generations) == len(evaluations) == 5 and len(errors) == 3
    assert evaluations["id-0"]["predicted_answers"] == ["A"]
    assert generations["id-0"]["reasoning_content"] == '{"answer":["B"]}'
    assert generations["id-0"]["server_request_id"] == "server-id" and generations["id-0"]["request_id"]
    assert generations["id-0"]["completion_id"] == "completion-id" and generations["id-0"]["latency_seconds"] >= 0
    assert evaluations["id-3"]["f1"] == 0 and evaluations["id-3"]["predicted_answers"] == []
    assert errors["id-3"]["raw_final_response"] == "D"
    assert errors["id-4"]["error_type"] == "parse_error"
    assert json.loads((config.run_dir / "summary.json").read_text("utf-8")) == summary


def test_429_502_and_timeout_are_retried(setup_run):
    config = setup_run([sample(0)], API_MAX_RETRIES="3", GENERATOR_MODEL="DeepSeek-V4", GENERATOR_REASONING_EFFORT="37",
                       GENERATOR_MAX_OUTPUT_TOKENS="12345")
    calls = []

    def handler(request):
        calls.append(request.headers["X-Request-ID"])
        body, _ = unpack(request)
        assert body["chat_template_kwargs"] == {"thinking": True, "reasoning_effort": 37}
        assert body["max_tokens"] == 12345
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        if len(calls) == 2:
            return httpx.Response(502)
        if len(calls) == 3:
            raise httpx.ReadTimeout("request timed out", request=request)
        return completion(reasoning="Answer: C")

    summary = execute(config, handler)
    assert len(set(calls)) == 4 and summary["api_attempts"] == 4 and summary["api_retries"] == 3
    assert summary["score_complete"] and summary["issue_score"] == 1
    [row] = read_rows(config.run_dir / GENERATIONS)
    assert row["retry_count"] == 3 and "reasoning_content" not in row
    assert row["attempts"][0]["status_code"] == 429 and row["attempts"][0]["retry_delay_seconds"] >= 0.01
    assert row["attempts"][1]["status_code"] == 502 and row["attempts"][2]["error_type"] == "timeout"
    assert (config.run_dir / ERRORS).read_bytes() == b""


def test_retry_after_http_date():
    when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 28 < retry_after_seconds(when) <= 30
    assert retry_after_seconds("invalid") == retry_after_seconds("nan") == retry_after_seconds("-5") == 0


@pytest.mark.parametrize(("response", "kind"), [
    (lambda: httpx.Response(400, json={"error": "bad configuration"}), "http_error"),
    (lambda: httpx.Response(401, json={"error": "unauthorized"}), "http_error"),
    (lambda: httpx.Response(429, json={"error": {"message": "maximum context length exceeded"}}), "context_overflow"),
    (lambda: httpx.Response(200, json={"choices": []}), "malformed_envelope"),
    (lambda: completion([{"text": "A"}]), "malformed_envelope"),
    (lambda: completion("A", "unknown"), "malformed_envelope"),
])
def test_permanent_failures_do_not_become_scores_or_retry(setup_run, response, kind):
    config = setup_run([sample(0)], GENERATOR_MODEL="generic")
    calls = []

    def handler(request):
        calls.append(request)
        body, _ = unpack(request)
        assert "chat_template_kwargs" not in body
        return response()

    summary = execute(config, handler)
    assert len(calls) == 1 and summary["counts"]["technical_failures"] == 1
    assert summary["issue_score"] is None and not summary["score_complete"] and summary["score_coverage"] == 0
    assert summary["technical_failures"][0]["error_type"] == kind


def test_timeout_exhausts_retries(setup_run):
    config = setup_run([sample(0)], API_MAX_RETRIES="1")

    def handler(request):
        raise httpx.ConnectTimeout("timed out", request=request)

    summary = execute(config, handler)
    assert summary["api_attempts"] == 2 and summary["api_retries"] == 1
    assert summary["technical_failures"][0]["error_type"] == "timeout" and summary["issue_score"] is None


def test_reasoning_only_and_invalid_label_are_model_failures(setup_run):
    config = setup_run([sample(0), sample(1), sample(2)])
    responses = [completion(None, reasoning='{"answer":["A"]}'), completion("A, H"), completion('{"answer":[]}')]
    summary = execute(config, lambda request: responses[request_index(request)])
    assert summary["score_complete"] and summary["issue_score"] == 0 and summary["api_attempts"] == 3
    assert summary["counts"]["parse_errors"] == 2 and summary["counts"]["empty_predictions"] == 1


def test_api_key_is_removed_from_persisted_provider_data(setup_run):
    api_key = "private-token-for-test"
    config = setup_run([sample(0), sample(1)], GENERATOR_API_KEY=api_key, SAVE_REASONING_CONTENT="1")

    def handler(request):
        assert request.headers["Authorization"] == f"Bearer {api_key}"
        if request_index(request) == 0:
            return httpx.Response(401, json={"error": f"invalid token Bearer {api_key}"})
        return completion(f"Unexpected {api_key}", reasoning=api_key)

    execute(config, handler)
    for path in config.run_dir.iterdir():
        assert api_key.encode() not in path.read_bytes()


@pytest.mark.parametrize(("limit", "batch_size", "concurrency", "selected_count"), [
    ("8", 3, 2, 8), ("all", 2, 5, 11), ("2000", 4, 3, 11),
])
def test_limit_and_continuous_concurrency(setup_run, limit, batch_size, concurrency, selected_count):
    config = setup_run([sample(i) for i in range(11)], LIMIT=limit, BATCH_SIZE=str(batch_size),
                       GENERATOR_CONCURRENCY=str(concurrency))
    started, active = [], set()
    peak = 0
    refilled = asyncio.Event()
    refill_index = max(batch_size, concurrency)

    async def handler(request):
        nonlocal peak
        index = request_index(request)
        started.append(index)
        active.add(index)
        peak = max(peak, len(active))
        if index == 0:
            await asyncio.wait_for(refilled.wait(), timeout=3)
        else:
            if index == refill_index:
                assert 0 in active
                refilled.set()
            await asyncio.sleep(0.002)
        active.remove(index)
        return completion()

    summary = execute(config, handler)
    assert sorted(started) == list(range(selected_count)) and peak == concurrency
    assert summary["score_denominator"] == selected_count
    assert summary["evaluation_scope"] == ("full_dataset" if selected_count == 11 else "subset")


def test_validate_only_selects_beyond_1000_and_validates_beyond_limit(setup_run):
    rows = [sample(i) for i in range(1007)]
    config = setup_run(rows, MODE="validate-only")
    summary = execute(config, no_api)
    assert summary["status"] == "input_validated" and summary["counts"]["selected"] == 1007
    rows[-1]["answer"] = ["Z"]
    config = setup_run(rows, MODE="validate-only", LIMIT="1", RUN_ID="invalid-run")
    with pytest.raises(ValueError, match="input.jsonl:1007.*id-1006"):
        execute(config, no_api)
    assert not config.run_dir.exists()


def test_resume_recovers_torn_checkpoint_and_retries_only_technical_failure(setup_run):
    config = setup_run([sample(i) for i in range(5)], API_MAX_RETRIES="0")

    def first(request):
        index = request_index(request)
        if index == 4:
            return httpx.Response(502)
        return [completion(), completion("Reasoning only"), completion("B"), completion("A", "length")][index]

    summary = execute(config, first)
    assert summary["score_denominator"] == 4 and not summary["score_complete"]
    generation_path = config.run_dir / GENERATIONS
    with generation_path.open("ab") as output:
        output.write(b'{"id":"id-4","broken":')
    (config.run_dir / EVALUATIONS).write_text('torn projection', encoding="utf-8")
    calls = []

    def second(request):
        calls.append(request_index(request))
        return completion()

    resumed = replace(config, resume=True, concurrency=1, batch_size=1, api_max_retries=2)
    final = execute(resumed, second)
    assert calls == [4] and final["score_complete"] and final["issue_score"] == pytest.approx(0.4)
    assert final["api_attempts"] == 6 and final["technical_failures"] == []
    assert len(read_rows(generation_path)) == len(read_rows(config.run_dir / EVALUATIONS)) == 5
    recovered_errors = {row["id"]: row for row in read_rows(config.run_dir / ERRORS)}
    assert recovered_errors["id-4"]["status"] == "technical_recovered"
    assert recovered_errors["id-4"]["technical_history"][0]["error_type"] == "http_error"
    [backup] = list(config.run_dir.glob("generations.jsonl.torn-tail.*.bak"))
    assert backup.read_bytes() == b'{"id":"id-4","broken":'
    assert execute(resumed, no_api)["score_complete"]


def test_resume_rejects_changed_identity_and_concurrent_writer(setup_run, monkeypatch):
    rows = [sample(0), sample(1)]
    config = setup_run(rows)
    execute(config, lambda request: completion())
    resumed = replace(config, resume=True)
    with pytest.raises(ValueError, match="fingerprint mismatch.*model_request"):
        execute(replace(resumed, generator=replace(config.generator, model="other")), no_api)
    with pytest.raises(ValueError, match="fingerprint mismatch.*selected_ids"):
        execute(replace(resumed, limit=1), no_api)
    with run_lock(config.run_dir / LOCK), pytest.raises(ValueError, match="Another process"):
        execute(resumed, no_api)
    with monkeypatch.context() as patch:
        patch.setattr("mcq_issue.journal.implementation_hash", lambda: "changed")
        with pytest.raises(ValueError, match="fingerprint mismatch.*implementation_sha256"):
            execute(resumed, no_api)
    rows[1]["muc_do"] = "kho"
    atomic_jsonl(config.input_path, rows)
    with pytest.raises(ValueError, match="fingerprint mismatch.*dataset_sha256"):
        execute(resumed, no_api)


def test_interruption_preserves_finished_sample_and_pending_can_resume(setup_run):
    config = setup_run([sample(0), sample(1), sample(2)], GENERATOR_CONCURRENCY="1")

    async def interrupt():
        blocked = asyncio.Event()

        async def handler(request):
            if request_index(request) == 0:
                return completion()
            blocked.set()
            await asyncio.Future()

        task = asyncio.create_task(pipeline.run(config, transport=httpx.MockTransport(handler)))
        await asyncio.wait_for(blocked.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(interrupt())
    summary = json.loads((config.run_dir / "summary.json").read_text("utf-8"))
    assert summary["status"] == "interrupted" and summary["counts"]["scored"] == 1
    assert summary["unscored_ids"] == ["id-1", "id-2"]
    requests = []

    def handler(request):
        requests.append(request_index(request))
        return completion()

    assert execute(replace(config, resume=True), handler)["score_complete"] and requests == [1, 2]


@pytest.mark.parametrize(("version", "prefix", "parse_error"), [
    ("1", "", "no unique final answer in a supported format"),
    ("2", 'Bản nháp.\n{"answer": ["B"]}\n</think>\n', "unbalanced reasoning tags"),
])
def test_score_only_recomputes_from_generation_and_keeps_source_read_only(setup_run, monkeypatch, version, prefix, parse_error):
    config = setup_run([sample(0), sample(1, answer=["C", "A"], num_correct=2), sample(2)], LIMIT="2")
    terminal_json = prefix + 'Xem xét các phương án.\n{"answer": ["A", "C"]}'

    def legacy_parse(content, valid_labels, finish_reason):
        if content == terminal_json:
            return ParseResult("parse_error", parse_error=parse_error)
        return parse_answer(content, valid_labels, finish_reason)

    with monkeypatch.context() as legacy:
        legacy.setattr(journal, "PARSER_VERSION", version)
        legacy.setattr(scoring_module, "parse_answer", legacy_parse)
        original = execute(config, lambda request: completion(["A", terminal_json][request_index(request)]))
    assert original["issue_score"] == 0.5 and original["counts"]["parse_errors"] == 1
    (config.run_dir / EVALUATIONS).write_text("old evaluation should be ignored", encoding="utf-8")
    source_files = {path: path.read_bytes() for path in config.run_dir.iterdir()}
    scoring = replace(config, mode="score-only", run_id="rescore", generation_path=config.run_dir / GENERATIONS,
                      limit=None, generator=None)
    monkeypatch.setattr(pipeline, "ChatClient", no_api)
    result = execute(scoring, no_api)
    assert result["score_complete"] and result["score_denominator"] == 2 and result["evaluation_scope"] == "subset"
    assert result["api_attempts"] == 0 and result["evaluated_model"] == config.generator.model
    assert result["issue_score"] == 1 and result["counts"]["parse_errors"] == 0
    assert result["token_usage"] == original["token_usage"]
    snapshot = json.loads((scoring.run_dir / "config.json").read_bytes())
    assert snapshot["identity"]["parser_version"] == PARSER_VERSION
    assert all(path.read_bytes() == payload for path, payload in source_files.items())
    assert read_rows(scoring.run_dir / GENERATIONS) == read_rows(config.run_dir / GENERATIONS)
    assert execute(replace(scoring, resume=True), no_api)["score_complete"]
    second = replace(scoring, run_id="rescore-again", generation_path=scoring.run_dir / GENERATIONS)
    assert execute(second, no_api)["score_complete"]


def test_score_only_partial_checkpoint_reports_coverage(setup_run, monkeypatch):
    config = setup_run([sample(0), sample(1)], API_MAX_RETRIES="0")
    execute(config, lambda request: completion() if request_index(request) == 0 else httpx.Response(502))
    monkeypatch.setattr(pipeline, "ChatClient", no_api)
    scoring = replace(config, mode="score-only", run_id="rescore", generation_path=config.run_dir / GENERATIONS)
    result = execute(scoring, no_api)
    assert result["status"] == "incomplete" and result["issue_score"] == 1
    assert result["unscored_ids"] == ["id-1"] and result["score_coverage"] == 0.5 and result["api_attempts"] == 0


@pytest.mark.parametrize(("field", "value", "message"), [
    ("raw_final_response", "C", "generation hash mismatch"),
    ("model", "other", "model provenance mismatch"),
    ("sample_sha256", "other", "sample provenance mismatch"),
    ("generation_fingerprint", "other", "run or model provenance mismatch"),
])
def test_score_only_rejects_tampered_generations(setup_run, field, value, message):
    config = setup_run([sample(0)])
    execute(config, lambda request: completion())
    source = config.run_dir / GENERATIONS
    [row] = read_rows(source)
    row[field] = value
    atomic_jsonl(source, [row])
    scoring = replace(config, mode="score-only", run_id="rescore", generation_path=source)
    with pytest.raises(ValueError, match=message):
        execute(scoring, no_api)
    assert not scoring.run_dir.exists()


def test_score_only_rejects_dataset_and_selection_provenance_mismatch(setup_run):
    rows = [sample(0), sample(1)]
    config = setup_run(rows)
    execute(config, lambda request: completion())
    scoring = replace(config, mode="score-only", run_id="rescore", generation_path=config.run_dir / GENERATIONS)
    rows[1]["question"] += " updated"
    atomic_jsonl(config.input_path, rows)
    with pytest.raises(ValueError, match="dataset provenance mismatch"):
        execute(scoring, no_api)
    rows[1]["question"] = sample(1)["question"]
    atomic_jsonl(config.input_path, rows)
    snapshot_path = config.run_dir / "config.json"
    snapshot = json.loads(snapshot_path.read_text("utf-8"))
    identity = snapshot["identity"]
    identity["selected_ids"] = ["id-1", "id-0"]
    identity["selected_ids_sha256"] = canonical_hash(identity["selected_ids"])
    snapshot["run_fingerprint"] = canonical_hash(identity)
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="sample selection provenance mismatch"):
        execute(scoring, no_api)
