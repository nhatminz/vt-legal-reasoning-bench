from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from irac_ablation.config import STAGES, load_config
from irac_ablation.pipeline import run
from shared.evaluation.storage import atomic_jsonl, read_hashed_jsonl


@pytest.fixture
def settings(tmp_path):
    dataset = tmp_path / "e2e.jsonl"
    atomic_jsonl(dataset, [{
        "doc_name": "sample", "category": "Civil",
        "input": {"facts_clean": "Tình tiết riêng của vụ việc.", "issues": ["GOLD_ISSUE"],
                  "rules": [{"law_str": "GOLD_LAW", "citation_str": None, "context_text": "GOLD_RULE"}],
                  "application": "GOLD_APPLICATION"},
        "expected_answer": "GOLD_OUTCOME",
        "rubrics": {"criteria": [{"criterion_id": "C1", "description": "GOLD_RUBRIC", "evidence": "GOLD_EVIDENCE"}]},
    }])
    return {"INPUT_JSONL": str(dataset), "OUTPUT_DIR": str(tmp_path / "outputs"), "RUN_ID": "cascade",
            "GENERATOR_CONTEXT_WINDOW": "16384", "JUDGE_CONTEXT_WINDOW": "16384",
            "API_MAX_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0", "EXPECTED_COUNT": "1"}


def endpoints():
    return {f"{stage}_{field}": value for stage in STAGES for field, value in (
        ("BASE_URL", f"http://endpoint-{stage.lower()}/v1"), ("MODEL", f"model-{stage}"),
        ("API_KEY", f"private-key-{stage}"),
    )}


RULES = [{"law_str": "Văn bản từ R", "citation_str": None, "context_text": "Quy phạm từ R"}]
OUT = {"I": json.dumps({"issues": ["Vấn đề từ I"]}, ensure_ascii=False),
       "R": "~~~json\n" + json.dumps({"rules": RULES}, ensure_ascii=False) + "\n~~~",
       "A": "Áp dụng luật từ A", "C": "Phán quyết từ C"}


def response(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text, "reasoning": "PRIVATE_REASONING"},
                                                    "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}})


def judge(request):
    body = json.loads(request.content)
    payload = json.loads(body["messages"][1]["content"])
    assert payload["model_answer"] == OUT["C"]
    assert payload["expected_answer"] == "GOLD_OUTCOME"
    assert payload["input"]["issues"] == ["GOLD_ISSUE"]
    assert payload["rubrics"]["criteria"][0]["criterion_id"] == "C1"
    assert body["response_format"]["json_schema"]["name"] == "conclusion_evaluation"
    return response(json.dumps({"criterion_scores": [
        {"criterion_id": "C1", "score": 2, "explanation": "Đạt yêu cầu", "reference_problem": None},
    ]}))


def test_full_cascade_handoffs_and_cmdrs(settings):
    config = load_config({**settings, **endpoints(), "I_MAX_OUTPUT_TOKENS": "512",
                          "I_EXTRA_BODY": '{"reasoning_effort":"low"}'})
    observed = []

    def generate(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        stage = body["model"][-1]
        assert request.url.host == f"endpoint-{stage.lower()}"
        assert request.headers["Authorization"] == f"Bearer private-key-{stage}"
        assert "GOLD_" not in request.content.decode() and "PRIVATE_REASONING" not in request.content.decode()
        content = body["messages"][1]["content"]
        if stage == "I":
            assert json.loads(content) == {"facts_clean": "Tình tiết riêng của vụ việc."}
            assert body["max_tokens"] == 512 and body["reasoning_effort"] == "low"
        elif stage == "R":
            assert json.loads(content) == {"facts_clean": "Tình tiết riêng của vụ việc.", "issues": ["Vấn đề từ I"]}
        elif stage == "A":
            assert "Vấn đề từ I" in content and "Quy phạm từ R" in content and OUT["A"] not in content
        else:
            payload = json.loads(content)
            assert payload["issues"] == ["Vấn đề từ I"] and payload["rules"] == RULES
            assert payload["application"] == OUT["A"]
        observed.append(stage)
        return response(OUT[stage])

    result = asyncio.run(run(config, stage_transports={stage: httpx.MockTransport(generate) for stage in STAGES},
                             judge_transport=httpx.MockTransport(judge)))
    assert observed == list(STAGES)
    assert result["score_complete"] and result["e2e_score"] == 1.0
    assert result["api_calls_by_stage"] == {"generation": 4, "evaluation": 1}
    assert result["irac_models"] == {stage: f"model-{stage}" for stage in STAGES}
    rows, _ = read_hashed_jsonl(config.run_dir / "irac_stages.jsonl")
    assert [row["irac_stage"] for row in rows] == observed
    assert "private-key-" not in (config.run_dir / "config.json").read_text()


def test_generate_resume_after_stage_failure_and_judge_only(settings):
    config = load_config({**settings, **endpoints(), "MODE": "generate-only"})
    attempts = []

    def generate(request):
        body = json.loads(request.content)
        stage = body["model"][-1]
        attempts.append(stage)
        if stage == "R" and attempts.count("R") == 1:
            return response("JSON hỏng")
        if stage == "C":
            return httpx.Response(503)
        return response(OUT[stage])

    def blocked(_):
        pytest.fail("unexpected endpoint request")

    no_calls = httpx.MockTransport(blocked)
    result = asyncio.run(run(config, stage_transports={stage: httpx.MockTransport(generate) for stage in STAGES},
                             judge_transport=no_calls))
    assert attempts == ["I", "R", "R", "A", "C"]
    assert result["status"] == "completed_with_errors"
    assert result["irac_failed_cases"] == {"sample": "C"} and result["irac_stages"]["R"]["api_attempts"] == 2
    assert result["api_calls_by_stage"] == {"generation": 5, "evaluation": 0}

    resumed = asyncio.run(run(replace(config, resume=True), stage_transports={
        **dict.fromkeys(("I", "R", "A"), no_calls), "C": httpx.MockTransport(lambda _: response(OUT["C"])),
    }, judge_transport=no_calls))
    assert resumed["status"] == "completed" and resumed["irac_failed_cases"] == {}
    assert resumed["counts"]["generated"] == 1 and resumed["api_calls_by_stage"]["generation"] == 6

    source = config.run_dir / "generations.jsonl"
    before = source.read_bytes()
    scoring = load_config({**settings, "RUN_ID": "judge", "MODE": "judge-only", "GENERATION_JSONL": str(source)})
    scored = asyncio.run(run(scoring, stage_transports=dict.fromkeys(STAGES, no_calls),
                             judge_transport=httpx.MockTransport(judge)))
    assert scored["e2e_score"] == 1.0 and scored["api_calls_by_stage"] == {"generation": 0, "evaluation": 1}
    assert source.read_bytes() == before
