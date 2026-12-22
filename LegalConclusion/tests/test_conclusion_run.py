from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from legal_conclusion_evaluation.pipeline import load_config, run
from legal_conclusion_evaluation.scoring import JUDGE_VALIDATION_PROTOCOL
from shared.evaluation.storage import atomic_jsonl, read_hashed_jsonl


def case(index, *, serialized=False):
    visible = {
        "facts_clean": f"Vụ việc {index}.", "issues": ["Nghĩa vụ trả nợ"],
        "rules": [{"law_str": "Luật", "citation_str": None, "context_text": "Quy định",
                   "rule_metadata": "PRIVATE_RULE_METADATA"}],
        "application": "Khoản vay đến hạn.", "metadata": "PRIVATE_INPUT_METADATA",
    }
    return {
        "doc_name": f"doc-{index}", "category": "Civil" if index < 4 else "Criminal",
        "input": json.dumps(visible, ensure_ascii=False) if serialized else visible,
        "expected_answer": "PRIVATE_EXPECTED_ANSWER",
        "rubrics": {"criteria": [{"criterion_id": "C1", "description": "PRIVATE_CRITERION", "evidence": "evidence"}]},
    }


def completion(text, *, finish="stop", reason="PRIVATE_REASONING"):
    return httpx.Response(200, json={"choices": [{"message": {"content": text, "reasoning_content": reason},
                                                "finish_reason": finish}]},
                          headers={"x-request-id": "test-response"})


def labels(score, *, explanation="Bài làm đã xác định nghĩa vụ.", reference_problem=None):
    return json.dumps({"criterion_scores": [{
        "criterion_id": "C1", "score": score, "explanation": explanation,
        "reference_problem": reference_problem,
    }]})


def test_conclusion_allowlist_retries_and_independent_concurrency(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [case(index, serialized=index % 2 == 0) for index in range(7)])
    config = load_config({
        "INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "out"), "RUN_ID": "test",
        "BATCH_SIZE": "4", "LIMIT": "6", "GENERATOR_CONCURRENCY": "2", "JUDGE_CONCURRENCY": "3",
        "API_MAX_RETRIES": "2", "RETRY_BACKOFF_SECONDS": "0",
        "GENERATOR_MAX_OUTPUT_TOKENS": "80", "JUDGE_MAX_OUTPUT_TOKENS": "120",
        "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144",
        "GENERATOR_THINKING_MODE": "qwen3_on", "JUDGE_REASONING_EFFORT": "25",
        "GENERATOR_API_KEY": "private-generator-key", "JUDGE_API_KEY": "private-judge-key",
    })
    active = {"generator": 0, "judge": 0}
    peak = dict(active)
    generator_calls, judge_calls = [], []
    case_facts = {f"Vụ việc {index}.": index for index in range(7)}

    async def measure(role):
        active[role] += 1
        peak[role] = max(peak[role], active[role])
        await asyncio.sleep(0.03 if role == "judge" else 0.01)
        active[role] -= 1

    async def generator(request):
        await measure("generator")
        payload = json.loads(request.content)
        assert payload["max_tokens"] == 80
        assert payload["chat_template_kwargs"] == {"enable_thinking": True}
        message = payload["messages"][1]["content"]
        assert "PRIVATE" not in message and "doc-" not in message
        values = json.loads(message)
        assert set(values) == {"facts_clean", "issues", "rules", "application"}
        n = case_facts[values["facts_clean"]]
        generator_calls.append(n)
        if n == 4:
            return httpx.Response(400, json={"error": {"message": "Maximum model context exceeded private-generator-key"}})
        if n == 0 and generator_calls.count(n) == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        if n == 0 and generator_calls.count(n) == 2:
            return httpx.Response(200, content=b'{"choices": []}')
        return completion("Bên vay phải trả tiền.")

    async def judge(request):
        await measure("judge")
        body = json.loads(request.content)
        assert body["max_tokens"] == 120
        assert body["chat_template_kwargs"] == {"thinking": True, "reasoning_effort": 25}
        assert "PRIVATE_REASONING" not in body["messages"][1]["content"]
        payload = json.loads(body["messages"][1]["content"])
        assert payload["expected_answer"] == "PRIVATE_EXPECTED_ANSWER" and payload["model_answer"] == "Bên vay phải trả tiền."
        n = case_facts[payload["input"]["facts_clean"]]
        judge_calls.append(n)
        if n == 3:
            return completion(labels(1, reference_problem="Tham chiếu thiếu dữ liệu."))
        if n == 5 and judge_calls.count(n) == 1:
            return completion("JSON hỏng private-judge-key")
        if n == 5:
            assert "Phản hồi trước chưa hợp lệ" in body["messages"][0]["content"]
        return completion(labels(n % 3))

    summary = asyncio.run(run(config, generator_transport=httpx.MockTransport(generator),
                              judge_transport=httpx.MockTransport(judge)))
    assert peak == {"generator": 2, "judge": 3}
    assert generator_calls.count(0) == 3 and generator_calls.count(4) == 1 and 6 not in generator_calls
    assert 4 not in judge_calls and judge_calls.count(5) == 2
    assert summary["conclusion_score"] == 0.6
    assert summary["score_denominator"] == 5 and summary["score_coverage"] == pytest.approx(5 / 6)
    assert summary["needs_review_count"] == summary["failed_count"] == 1
    assert summary["needs_review_doc_names"] == ["doc-3"] and summary["unscored_doc_names"] == ["doc-4"]
    assert summary["by_category"]["Civil"]["score_complete"]
    assert summary["evaluation_configuration"]["judge_validation_protocol"] == JUDGE_VALIDATION_PROTOCOL
    assert summary["evaluation_metric"] == "cmdrs_v1"
    context_failure, = summary["failures"]
    assert context_failure["error_type"] == "context_overflow"
    errors, _ = read_hashed_jsonl(config.run_dir / "errors.jsonl")
    assert "invalid_judge_json" in json.dumps(errors) and "malformed_envelope" in json.dumps(errors)
    for artifact in config.run_dir.iterdir():
        if artifact.is_file():
            assert b"private-generator-key" not in artifact.read_bytes()
            assert b"private-judge-key" not in artifact.read_bytes()

    pending = config.run_dir / "generations.jsonl"
    with pending.open("ab") as stream:
        stream.write(b'{"broken":')
    used = []

    def resume_generator(request):
        used.append(json.loads(request.content)["messages"][1]["content"])
        return completion("Bên vay phải trả tiền.")

    resumed = asyncio.run(run(replace(config, resume=True), generator_transport=httpx.MockTransport(resume_generator),
                              judge_transport=httpx.MockTransport(judge)))
    assert len(used) == 1 and "Vụ việc 4." in used[0]
    assert judge_calls.count(3) == 1
    assert resumed["failed_count"] == 0 and resumed["score_denominator"] == 6
    assert resumed["score_complete"] and resumed["status"] == "completed_with_needs_review"
    assert len(list(config.run_dir.glob("generations.jsonl.torn-tail.*.bak"))) == 1


def test_conclusion_generate_only_checkpoint_can_be_judged(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [case(0)])
    env = {"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "out"),
           "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144",
           "GENERATOR_REQUESTS_PER_MINUTE": "22"}
    config = load_config({**env, "MODE": "generate-only", "RUN_ID": "generate"})
    assert config.judge is None and config.generator.requests_per_minute == 22
    blocked = httpx.MockTransport(lambda _: pytest.fail("called an unused endpoint"))
    summary = asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion("Trả tiền.")),
                              judge_transport=blocked))
    assert summary["status"] == "completed"
    assert summary["api_calls_by_stage"] == {"generation": 1, "evaluation": 0}

    judge = load_config({**env, "MODE": "judge-only", "RUN_ID": "judge",
                         "GENERATION_JSONL": str(config.run_dir / "generations.jsonl")})
    summary = asyncio.run(run(judge, generator_transport=blocked,
                              judge_transport=httpx.MockTransport(lambda _: completion(labels(2)))))
    assert summary["score_complete"] and summary["conclusion_score"] == 1


def test_conclusion_rejudge_rejects_tampered_final_answer(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [case(0)])
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "out"), "RUN_ID": "full",
                          "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144"})
    asyncio.run(run(config, generator_transport=httpx.MockTransport(lambda _: completion("Trả tiền.")),
                    judge_transport=httpx.MockTransport(lambda _: completion(labels(2)))))
    generation = config.run_dir / "generations.jsonl"
    rows, _ = read_hashed_jsonl(generation)
    rows[0]["raw_response"] = "Bản làm đã bị đổi"
    atomic_jsonl(generation, rows)
    with pytest.raises(ValueError, match="Generation hash mismatch"):
        asyncio.run(run(replace(config, generator=None, mode="judge-only", run_id="again", generation_path=generation),
                        judge_transport=httpx.MockTransport(lambda _: pytest.fail("Source validation must precede API"))))


def test_conclusion_overlaps_stages_and_uses_independent_server_contexts(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [case(0), case(1)])
    config = load_config({
        "INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "out"), "RUN_ID": "overlap", "BATCH_SIZE": "1",
        "GENERATOR_MODEL": "gen", "JUDGE_MODEL": "judge", "API_MAX_RETRIES": "0",
        "GENERATOR_MAX_OUTPUT_TOKENS": "131072", "JUDGE_MAX_OUTPUT_TOKENS": "131072",
    })

    async def execute():
        judging_first = asyncio.Event()
        generating_second = asyncio.Event()
        metadata = []
        judge_bodies = []

        def model_card(request, name, limit):
            assert request.url.path == "/v1/models"
            metadata.append(name)
            return httpx.Response(200, json={"data": [
                {"id": "other-model", "max_model_len": 4096}, {"id": name, "max_model_len": limit},
            ]})

        async def generator(request):
            if request.method == "GET":
                return model_card(request, "gen", 1_048_576)
            body = json.loads(request.content)
            assert body["max_tokens"] == 131072
            if "Vụ việc 1." in body["messages"][-1]["content"]:
                await asyncio.wait_for(judging_first.wait(), timeout=3)
                generating_second.set()
            response = completion("Bên vay phải trả tiền.").json()
            return httpx.Response(200, json={**response, "usage": {"prompt_tokens": 600000, "completion_tokens": 2,
                                                                  "total_tokens": 600002}})

        async def judge(request):
            if request.method == "GET":
                return model_card(request, "judge", 262144)
            body = json.loads(request.content)
            judge_bodies.append(body)
            facts = json.loads(body["messages"][-1]["content"])["input"]["facts_clean"]
            name = "doc-0" if facts == "Vụ việc 0." else "doc-1"
            saved, _ = read_hashed_jsonl(config.run_dir / "generations.jsonl")
            assert any(row["doc_name"] == name for row in saved)
            if name == "doc-0" and body["max_tokens"] == 131072:
                judging_first.set()
                await asyncio.wait_for(generating_second.wait(), timeout=3)
                return httpx.Response(400, json={"error": {"message": "This model's maximum context length is "
                                                                      "262144 tokens and your request has "
                                                                      "240000 input tokens."}})
            return completion(labels(2))

        result = await run(config, generator_transport=httpx.MockTransport(generator),
                           judge_transport=httpx.MockTransport(judge))
        assert sorted(metadata) == ["gen", "judge"]
        first, retry = [body for body in judge_bodies if
                        json.loads(body["messages"][-1]["content"])["input"]["facts_clean"] == "Vụ việc 0."]
        assert retry == {**first, "max_tokens": 22144}
        return result

    result = asyncio.run(execute())
    assert result["score_complete"] and result["conclusion_score"] == 1
    identity = json.loads((config.run_dir / "config.json").read_bytes())["identity"]
    assert identity["generator"]["context_window"] == 1_048_576
    assert identity["judge"]["context_window"] == 262144


def test_generation_and_judge_refill_behind_slow_samples_including_judge_only(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [case(index) for index in range(4)])
    config = load_config({
        "INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "out"), "RUN_ID": "stream",
        "BATCH_SIZE": "2", "GENERATOR_CONCURRENCY": "2", "JUDGE_CONCURRENCY": "2",
        "GENERATOR_CONTEXT_WINDOW": "262144", "JUDGE_CONTEXT_WINDOW": "262144", "API_MAX_RETRIES": "0",
    })

    async def execute():
        last_judge_started = asyncio.Event()
        slow_generator_completed = asyncio.Event()
        slow_judge_started = asyncio.Event()
        slow_saved_judge_started = asyncio.Event()
        saved_refilled = asyncio.Event()

        def facts(request):
            return json.loads(json.loads(request.content)["messages"][-1]["content"])

        async def generator(request):
            message = facts(request)
            if message["facts_clean"] == "Vụ việc 0.":
                await asyncio.wait_for(last_judge_started.wait(), timeout=3)
                slow_generator_completed.set()
            return completion("Bên vay phải trả tiền.")

        async def judge(request):
            message = facts(request)["input"]["facts_clean"]
            if message == "Vụ việc 1.":
                assert not slow_generator_completed.is_set()
                slow_judge_started.set()
                await asyncio.wait_for(last_judge_started.wait(), timeout=3)
            elif message == "Vụ việc 3.":
                await asyncio.wait_for(slow_judge_started.wait(), timeout=3)
                assert not slow_generator_completed.is_set()
                last_judge_started.set()
            return completion(labels(2))

        result = await run(config, generator_transport=httpx.MockTransport(generator),
                           judge_transport=httpx.MockTransport(judge))
        assert result["score_complete"]
        source = config.run_dir / "generations.jsonl"
        rejudge = replace(config, mode="judge-only", run_id="rejudge", generation_path=source, generator=None)

        async def saved_judge(request):
            message = facts(request)["input"]["facts_clean"]
            if message == "Vụ việc 0.":
                slow_saved_judge_started.set()
                await asyncio.wait_for(saved_refilled.wait(), timeout=3)
            elif message == "Vụ việc 2.":
                await asyncio.wait_for(slow_saved_judge_started.wait(), timeout=3)
                saved_refilled.set()
            return completion(labels(2))

        no_generator = httpx.MockTransport(lambda _: pytest.fail("judge-only called Generator"))
        return await run(rejudge, generator_transport=no_generator, judge_transport=httpx.MockTransport(saved_judge))

    result = asyncio.run(execute())
    assert result["score_complete"] and result["api_calls_by_stage"] == {"generation": 0, "evaluation": 4}


def test_validate_only_rejects_incomplete_utf8_beyond_limit(tmp_path):
    path = tmp_path / "input.jsonl"
    atomic_jsonl(path, [case(0)])
    with path.open("ab") as stream:
        stream.write(b'{"doc_name":"\xc4')
    original = path.read_bytes()
    config = load_config({"INPUT_JSONL": str(path), "OUTPUT_DIR": str(tmp_path / "runs"),
                          "MODE": "validate-only", "LIMIT": "1"})
    with pytest.raises(ValueError, match="input.jsonl:2:.*utf-8"):
        asyncio.run(run(config))
    assert path.read_bytes() == original
    assert not config.run_dir.exists()
