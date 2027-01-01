from __future__ import annotations

import asyncio
import gzip
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import faiss
import httpx
import numpy as np
import pytest

from e2e_evaluation.irac import CONSULT_TOOL, INSTRUCTIONS, IRACRouting, STAGES, STAGE_TOOLS
from e2e_evaluation.pipeline import run, strategy_prompt
from irac_ablation.config import load_config
from shared.evaluation.storage import atomic_jsonl, read_hashed_jsonl
from shared.legal_harness.context_management import ContextController
from shared.legal_harness.workers import PREFLIGHT_QUERY, RetrievalPreflightError

FACTS = "Tình tiết riêng của vụ việc."
SOURCE = "Điều 7. Quy phạm từ corpus\n" + "Nội dung toàn văn chỉ ở R.\n" * 20
ISSUE = "Vấn đề từ I"
PRELIM_QUESTION = "Kết luận có thể phụ thuộc vào yêu cầu nào?"
PRELIM_ISSUE = "I có thể làm rõ yêu cầu tranh chấp nào không?"
PRELIM_ISSUE_REPLY = "I xác định phạm vi tranh chấp sơ bộ."
PRELIM_REPLY = "C đưa ra kết quả dự kiến có điều kiện."
ISSUE_QUESTION = "Cần làm rõ phạm vi yêu cầu nào?"
ISSUE_CLARIFIED = "Phạm vi yêu cầu được I làm rõ."
TIMING_QUESTION = "Cần xác minh hiệu lực của Điều 7."
TIMING_RULES = "R xác nhận văn bản còn hiệu lực."
RELATIONSHIP_QUESTION = "Văn bản có liên hệ nào làm thay đổi kết luận?"
RELATIONSHIP_ISSUE = "Vấn đề về mốc thời gian phát sinh yêu cầu là gì?"
RELATIONSHIP_CLARIFIED = "I xác định mốc thời gian của yêu cầu."
RELATIONSHIP_RULES = "R xác nhận quan hệ văn bản từ corpus."
RULES = ("Văn bản từ corpus số 07, Document ID 7, Điều 7. "
         "Tóm tắt điều kiện áp dụng. Hiệu lực từ 2020. Chưa thấy ngoại lệ.")
APPLICATION = "Áp dụng luật từ A"
APPLICATION_QUESTION = "Bước đối chiếu điều kiện đã đáp ứng như thế nào?"
APPLICATION_REPLY = "A giải thích lại kết quả đối chiếu."
CONCLUSION = "Phán quyết từ C"


def completion(content, *, tool=None, args=None):
    message = {"content": content, "reasoning": "PRIVATE_REASONING"}
    if tool:
        message["tool_calls"] = [{"id": "call-" + tool, "type": "function",
                                  "function": {"name": tool, "arguments": json.dumps(args)}}]
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if tool else "stop"}]}


def ask(target, question):
    return completion(None, tool=CONSULT_TOOL, args={"target_stage": target, "question": question})


def assert_tool_pairs(messages):
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
            pending = {call["id"] for call in message.get("tool_calls", [])}
    assert not pending


@pytest.fixture
def benchmark(tmp_path):
    root = tmp_path / "corpus"
    (root / "data").mkdir(parents=True)
    with gzip.open(root / "data/train-00000.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"id": "7", "full_content": SOURCE, "ngay_co_hieu_luc": "2020-01-01"}) + "\n")
    atomic_jsonl(root / "id_map.jsonl", [{"id": "7", "title": "Văn bản từ corpus"}])
    index = faiss.IndexFlatIP(2)
    index.add(np.array([[1, 0]], dtype=np.float32))
    faiss.write_index(index, str(root / "index.faiss"))
    (root / "manifest.json").write_text(json.dumps({
        "version": 4, "vector_storage": "faiss_only", "rows": 1, "dimension": 2,
        "embedding_model": "fixture-embedder", "shard_rows": 1,
    }), encoding="utf-8")
    dataset = tmp_path / "e2e.jsonl"
    atomic_jsonl(dataset, [{
        "doc_name": "sample", "category": "Civil",
        "input": {"facts_clean": FACTS, "issues": ["GOLD_ISSUE"],
                  "rules": [{"law_str": "GOLD_LAW", "citation_str": None, "context_text": "GOLD_RULE"}],
                  "application": "GOLD_APPLICATION"},
        "expected_answer": "GOLD_OUTCOME",
        "rubrics": {"criteria": [{"criterion_id": "C1", "description": "GOLD_RUBRIC", "evidence": "GOLD_EVIDENCE"}]},
    }])
    return {"INPUT_JSONL": str(dataset), "OUTPUT_DIR": str(tmp_path / "runs"), "RUN_ID": "cascade",
            "ABLATION_CONTEXT_MODE": "private",
            "CORPUS_DIR": str(root), "EMBEDDING_MODEL": "fixture-embedder", "EXPECTED_COUNT": "1",
            "GENERATOR_CONTEXT_WINDOW": "16384", "JUDGE_CONTEXT_WINDOW": "16384",
            "GENERATOR_MAX_OUTPUT_TOKENS": "2048", "API_MAX_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0"}


@pytest.fixture
def models():
    observed, errors = [], []
    options = {"consult": False, "fail_conclusion": False, "wrong_role": False, "empty_a": 0,
               "truncate_c": False, "embedding_failure": None, "invalid_retrieval": False, "copy_rules": False,
               "rules": RULES, "timing_rules": TIMING_RULES, "relationship_rules": RELATIONSHIP_RULES,
               "shared_models": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                code, payload = self.answer(body)
            except Exception as exc:
                errors.append(exc)
                code, payload = 500, {"error": "mock assertion failed"}
            data = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def answer(self, body):
            if self.path == "/tokenize":
                return 200, {"count": 900, "max_model_len": 16384}
            if self.path == "/v1/embeddings":
                assert body["model"] == "fixture-embedder"
                assert body["input"] in (["query: tìm Điều 7"], [f"query: {PREFLIGHT_QUERY}"])
                kind = "embedding" if body["input"] == ["query: tìm Điều 7"] else "preflight"
                observed.append(kind)
                if options["embedding_failure"] == kind:
                    return 503, {"error": {"message": "Nemotron embedding unavailable"}}
                return 200, {"data": [{"index": 0, "embedding": [1, 0]}]}
            assert self.path == "/v1/chat/completions"
            assert "GOLD_" not in json.dumps(body) and "PRIVATE_REASONING" not in json.dumps(body)
            messages = body["messages"]
            role_prompt = messages[0]["content"]
            assert role_prompt.startswith(strategy_prompt("irac") + "\n\n")
            stage = next(stage for stage in STAGES if f"chỉ thực hiện bước {stage} theo mục 5" in role_prompt)
            if options["shared_models"] is not None:
                result = self.answer_shared(body, stage)
                result["usage"] = {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}
                return 200, result
            instruction, _, packet = messages[1]["content"].partition("\n\nKết quả bàn giao IRAC (dữ liệu JSON):\n")
            handoffs = json.loads(packet) if packet else {}
            assert instruction.startswith(f"{FACTS}\n\n{INSTRUCTIONS[stage]}")
            assert_tool_pairs(messages)
            context = [message["content"] for message in messages if message["role"] == "assistant"]
            replies = [json.loads(message["content"].splitlines()[1])["answer"] for message in messages[2:]
                       if message["role"] == "user" and message["content"].startswith("Kết quả hỏi lại (dữ liệu JSON):")]
            observations = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
            retrieved = [item for item in observations if "forwarded_to" not in item and "error" not in item]
            assert all(tool in STAGE_TOOLS[stage] for tool in body.get("tools", []))
            if stage != "R":
                assert not retrieved
                assert all("Nội dung toàn văn chỉ ở R" not in message.get("content", "") for message in messages)
                assert all(call["function"]["name"] not in {"get_legal_rule", "check_validity", "check_relationship"}
                           for message in messages for call in message.get("tool_calls", []))
                assert all("tìm Điều 7" not in call["function"]["arguments"]
                           for message in messages for call in message.get("tool_calls", []))
            if stage == "I":
                assert body["model"] == "model-I"
                assert handoffs == {}
                assert body["max_tokens"] == 512
                assert body["reasoning_effort"] == "low"
                if PRELIM_ISSUE in instruction:
                    observed.append("I replies C")
                    return 200, completion(PRELIM_ISSUE_REPLY)
                if ISSUE_QUESTION in instruction:
                    assert not observations
                    observed.append("I clarify")
                    return 200, completion(ISSUE_CLARIFIED)
                if RELATIONSHIP_ISSUE in instruction:
                    observed.append("I clarify timing")
                    return 200, completion(RELATIONSHIP_CLARIFIED)
                observed.append("I")
                if options["consult"] and PRELIM_REPLY not in replies:
                    return 200, ask("C", PRELIM_QUESTION)
                return 200, completion(ISSUE)
            if stage == "C" and PRELIM_QUESTION in instruction:
                assert body["model"] == "model-AC"
                assert handoffs == {}
                if PRELIM_ISSUE_REPLY not in replies:
                    observed.append("C asks suspended I")
                    return 200, ask("I", PRELIM_ISSUE)
                observed.append("C replies I")
                return 200, completion(PRELIM_REPLY)
            if stage == "R":
                assert body["model"] == "model-R"
                assert handoffs == {"I": ISSUE}
                assert self.headers["Authorization"] == "Bearer private-key-R"
                if options["consult"] and ISSUE_CLARIFIED not in replies:
                    observed.append("R asks I")
                    return 200, ask("I", ISSUE_QUESTION)
                if TIMING_QUESTION in instruction:
                    assert retrieved[1]["full_content"] == SOURCE
                    if any(item.get("status") == "valid" for item in retrieved):
                        observed.append("R replies A")
                        return 200, completion(options["timing_rules"])
                    observed.append("R checks validity")
                    return 200, completion(None, tool="check_validity",
                                           args={"rule_id": "7", "start": "2024-01-01", "end": "2024-01-01"})
                if RELATIONSHIP_QUESTION in instruction:
                    assert retrieved[1]["full_content"] == SOURCE
                    assert any(item.get("status") == "valid" for item in retrieved)
                    if RELATIONSHIP_CLARIFIED not in replies:
                        observed.append("R asks I again")
                        return 200, ask("I", RELATIONSHIP_ISSUE)
                    if any("relationships" in item for item in retrieved):
                        observed.append("R replies C")
                        return 200, completion(options["relationship_rules"])
                    observed.append("R checks relationship")
                    return 200, completion(None, tool="check_relationship", args={"rule_id": "7"})
                if not retrieved:
                    if options["invalid_retrieval"] and not any("query must be" in item.get("error", "") for item in observations):
                        observed.append("R invalid query")
                        return 200, completion(None, tool="search_legal_rules", args={"query": ""})
                    observed.append("R search")
                    return 200, completion(None, tool="search_legal_rules", args={"query": "tìm Điều 7", "top_k": 1})
                assert retrieved[0]["results"] == [{"id": "7", "title": "Văn bản từ corpus"}]
                if len(retrieved) == 1:
                    if options["invalid_retrieval"] and not any(item.get("error") == "Unknown rule_id" for item in observations):
                        observed.append("R invalid ID")
                        return 200, completion(None, tool="get_legal_rule", args={"rule_id": "missing"})
                    observed.append("R get")
                    return 200, completion(None, tool="get_legal_rule", args={"rule_id": "7"})
                assert retrieved[1]["full_content"] == SOURCE
                observed.append("R rules")
                if options["copy_rules"] and observed.count("R rules") == 1:
                    return 200, completion(SOURCE)
                if options["copy_rules"]:
                    assert "Rút gọn kết quả" in messages[-1]["content"] and SOURCE not in context
                return 200, completion(options["rules"])

            assert body["model"] == "model-AC"
            if stage == "A":
                assert handoffs == {"I": ISSUE, "R": options["rules"]}
                if APPLICATION_QUESTION in instruction:
                    assert not context and not replies
                    observed.append("A replies C")
                    return 200, completion(APPLICATION_REPLY)
                observed.append("A")
                if observed.count("A") <= options["empty_a"]:
                    return 200, completion("  " if observed.count("A") == 2 else None)
                if options["consult"] and options["timing_rules"] not in replies:
                    return 200, ask("R", TIMING_QUESTION)
                assert APPLICATION not in context
                return 200, completion(APPLICATION)
            assert stage == "C"
            assert handoffs == {"I": ISSUE, "R": options["rules"], "A": APPLICATION}
            assert options["timing_rules"] not in replies and PRELIM_REPLY not in context
            observed.append("C")
            if options["wrong_role"] and not any(item.get("error_type") == "tool_not_allowed" for item in observations):
                return 200, completion(None, tool="search_legal_rules", args={"query": "C không tra trực tiếp"})
            if options["truncate_c"] and observed.count("C") == 1:
                return 200, {"choices": [{"finish_reason": "length",
                                          "message": {"content": "DRAFT_NOT_FOR_CONTEXT", "tool_calls": [None]}}],
                             "usage": {"completion_tokens": 2048}}
            if options["truncate_c"]:
                assert "DRAFT_NOT_FOR_CONTEXT" not in json.dumps(messages)
                assert "ngắn gọn hơn" in messages[-1]["content"]
            if options["consult"] and options["relationship_rules"] not in replies:
                return 200, ask("R", RELATIONSHIP_QUESTION)
            if options["consult"] and APPLICATION_REPLY not in replies:
                return 200, ask("A", APPLICATION_QUESTION)
            return (503, {}) if options["fail_conclusion"] else (200, completion(CONCLUSION))

        def answer_shared(self, body, stage):
            messages = body["messages"]
            scope = messages[0]["content"]
            assert body["model"] == options["shared_models"][stage]
            assert messages[1] == {"role": "user", "content": FACTS}
            assert sum(item["content"] == FACTS for item in messages) == 1
            assert "Kết quả bàn giao IRAC (dữ liệu JSON)" not in json.dumps(messages, ensure_ascii=False)
            assert_tool_pairs(messages)
            text = [item["content"] for item in messages if item["role"] == "assistant"]
            observations = [json.loads(item["content"]) for item in messages if item["role"] == "tool"]
            tool_names = {tool["function"]["name"] for tool in body.get("tools", ())}
            assert bool(tool_names & {"search_legal_rules", "get_legal_rule"}) == (stage == "R")
            observed.append(stage)
            if stage == "I":
                if "Trả lời câu hỏi của bước R" in scope:
                    assert ISSUE in text and any(item.get("full_content") == SOURCE for item in observations)
                    return completion(ISSUE_CLARIFIED)
                assert len(messages) == 2
                return completion(ISSUE)
            assert ISSUE in text
            if stage == "R" and RULES not in text:
                if not observations:
                    return completion(None, tool="search_legal_rules", args={"query": "tìm Điều 7", "top_k": 1})
                if options["embedding_failure"]:
                    assert observations[-1]["error"] == "HTTP 503 (Nemotron embedding unavailable)"
                    return completion(RULES)
                search = {"results": [{"id": "7", "title": "Văn bản từ corpus"}]}
                assert observations[0] == search
                if len(observations) == 1:
                    return completion(None, tool="get_legal_rule", args={"rule_id": "7"})
                assert observations[1]["full_content"] == SOURCE
                return completion(RULES)
            if options["embedding_failure"]:
                return completion(APPLICATION if stage == "A" else CONCLUSION)
            assert RULES in text and any(item.get("full_content") == SOURCE for item in observations)
            if stage == "R":
                if "Trả lời câu hỏi của bước C" in scope:
                    if any("relationships" in item for item in observations):
                        return completion(RELATIONSHIP_RULES)
                    return completion(None, tool="check_relationship", args={"rule_id": "7"})
                assert "Trả lời câu hỏi của bước A" in scope
                if ISSUE_CLARIFIED not in text:
                    return ask("I", ISSUE_QUESTION)
                if not any(item.get("status") == "valid" for item in observations):
                    return completion(None, tool="check_validity",
                                      args={"rule_id": "7", "start": "2024-01-01", "end": "2024-01-01"})
                return completion(TIMING_RULES)
            if stage == "A":
                if options["empty_a"]:
                    return completion(None)
                if not any(item.get("path") == "analysis.txt" for item in observations):
                    return completion(None, tool="create_file", args={"path": "analysis.txt", "content": "Ghi chú A"})
                if TIMING_RULES not in text:
                    return ask("R", TIMING_QUESTION)
                return completion(APPLICATION)
            assert APPLICATION in text and TIMING_RULES in text
            assert any(item.get("path") == "analysis.txt" for item in observations)
            assert any(item.get("status") == "valid" for item in observations)
            if RELATIONSHIP_RULES not in text:
                return ask("R", RELATIONSHIP_QUESTION)
            assert any("relationships" in item for item in observations)
            return completion(CONCLUSION)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        env = {f"{stage}_BASE_URL": url for stage in STAGES}
        env.update({"I_MODEL": "model-I", "R_MODEL": "model-R", "A_MODEL": "model-AC", "C_MODEL": "model-AC",
                    "R_API_KEY": "private-key-R", "I_MAX_OUTPUT_TOKENS": "512",
                    "I_EXTRA_BODY": '{"reasoning_effort":"low"}', "EMBEDDING_BASE_URL": url})
        try:
            yield env, observed, options
        finally:
            server.shutdown()
            thread.join()
    assert not errors, errors


def judge(request):
    body = json.loads(request.content)
    payload = json.loads(body["messages"][1]["content"])
    assert payload["model_answer"] == CONCLUSION and payload["expected_answer"] == "GOLD_OUTCOME"
    assert payload["input"]["issues"] == ["GOLD_ISSUE"]
    assert body["response_format"]["json_schema"]["name"] == "conclusion_evaluation"
    content = json.dumps({"criterion_scores": [
        {"criterion_id": "C1", "score": 2, "explanation": "Đạt yêu cầu", "reference_problem": None},
    ]})
    return httpx.Response(200, json=completion(content))


@pytest.mark.parametrize("source,target", [(source, target) for source in STAGES for target in STAGES])
def test_consultation_targets_preserve_roles_and_return_to_caller(source, target):
    agents = {stage: SimpleNamespace(context_window=16384, redaction_keys=()) for stage in STAGES}
    routing = IRACRouting(agents)
    messages = [{"role": "system", "content": strategy_prompt("irac")}, {"role": "user", "content": FACTS}]
    context = ContextController(agents["I"], messages, STAGE_TOOLS["R"], context_window=16384)
    routing.enter(context, initial=True)
    for _ in range(STAGES.index(source)):
        assert not routing.finish(context, f"Hoàn thành {routing.stage}.")
    consult_tool = next(tool for tool in routing.tools(12) if tool["function"]["name"] == CONSULT_TOOL)
    allowed = consult_tool["function"]["parameters"]["properties"]["target_stage"]["enum"]
    assert set(allowed) == set(STAGES) - {source}
    call = ask(target, "Câu hỏi thử.")["choices"][0]["message"]["tool_calls"][0]
    context.append({"role": "assistant", "content": "", "tool_calls": [call]})
    routing.consult(context, [call], step=1)
    if source == target:
        assert not routing.consultations and routing.stage == source
        assert json.loads(context.active[-1]["content"])["allowed_stages"] == allowed
        return
    assert routing.stage == target and context.agent is agents[target]
    assert INSTRUCTIONS[target] in context.active[1]["content"]
    assert "Câu hỏi thử." in context.active[1]["content"]
    assert all(message["role"] != "tool" for message in context.active)
    assert not routing.finish(context, "Phản hồi trực tiếp.")
    assert routing.stage == source and context.agent is agents[source]
    assert_tool_pairs(context.active)
    assert "Phản hồi trực tiếp." in context.active[-1]["content"]


def test_nested_consultation_reenters_r_with_complete_private_tool_pairs():
    agents = {stage: SimpleNamespace(context_window=16384, redaction_keys=()) for stage in STAGES}
    routing = IRACRouting(agents)
    messages = [{"role": "system", "content": strategy_prompt("irac")}, {"role": "user", "content": FACTS}]
    context = ContextController(agents["I"], messages, STAGE_TOOLS["R"], context_window=16384)
    routing.enter(context, initial=True)
    routing.finish(context, ISSUE)

    get = completion(None, tool="get_legal_rule", args={"rule_id": "7"})["choices"][0]["message"]
    context.append({"role": "assistant", **get})
    context.append_tool_result("call-get_legal_rule", {"rule_id": "7", "full_content": SOURCE})

    def consult(target, question, step):
        call = ask(target, question)["choices"][0]["message"]["tool_calls"][0]
        context.append({"role": "assistant", "content": "", "tool_calls": [call]})
        routing.consult(context, [call], step=step)
        assert_tool_pairs(context.active)

    consult("A", "Kiểm tra điều kiện áp dụng.", 3)
    assert all("Nội dung toàn văn chỉ ở R" not in message["content"] for message in context.active)
    consult("R", "Xác nhận điều khoản áp dụng.", 4)
    assert any(json.loads(message["content"]).get("full_content") == SOURCE
               for message in context.active if message["role"] == "tool")

    for answer, caller in [(TIMING_RULES, "A"), (APPLICATION_REPLY, "R")]:
        context.append({"role": "assistant", "content": answer})
        assert not routing.finish(context, answer)
        assert routing.stage == caller and answer in context.active[-1]["content"]
        assert_tool_pairs(context.active)
    assert not routing.finish(context, RULES)
    assert routing.stage == "A" and len(context.active) == 2
    assert RULES in context.active[1]["content"] and APPLICATION_REPLY not in context.active[1]["content"]


@pytest.mark.parametrize("long_r_outputs", [False, True], ids=["standard", "r-outputs-over-6000-characters"])
def test_stage_context_isolation_and_nested_consultations_with_shared_a_c_endpoint(benchmark, models, long_r_outputs):
    env, observed, options = models
    options["consult"] = True
    if long_r_outputs:
        details = "\n".join(
            f"Điều {number}. Đối chiếu điều kiện, ngoại lệ và thời điểm áp dụng của quy định."
            for number in range(1, 100)
        )
        for field in ("rules", "timing_rules", "relationship_rules"):
            options[field] += "\n" + details
            assert len(options[field]) > 6000
        env["R_MAX_OUTPUT_TOKENS"] = "4096"
    config = load_config({**env, **benchmark})
    summary = asyncio.run(run(config, judge_transport=httpx.MockTransport(judge)))
    assert summary["score_complete"] and summary["e2e_score"] == 1.0
    assert observed == ["preflight", "I", "C asks suspended I", "I replies C", "C replies I", "I",
                        "R asks I", "I clarify", "R search", "embedding", "R get", "R rules",
                        "A", "R checks validity", "R replies A", "A", "C", "R asks I again", "I clarify timing",
                        "R checks relationship", "R replies C", "C", "A replies C", "C"]
    assert summary["harness"]["tool_counts"]["check_validity"] == 1
    assert summary["harness"]["tool_counts"]["check_relationship"] == 1
    assert summary["harness"]["repair_calls"] == 0
    assert summary["api_calls_by_stage"] == {"generation": 22, "evaluation": 1}
    assert summary["irac_models"] == {"I": "model-I", "R": "model-R", "A": "model-AC", "C": "model-AC"}
    assert config.stage_endpoints["A"] is not config.stage_endpoints["C"]
    rows, _ = read_hashed_jsonl(config.run_dir / "generations.jsonl")
    trace = json.loads((config.run_dir / rows[0]["metadata"]["conversation"]).read_text())
    assert [call["irac_stage"] for call in trace["calls"]] == [
        "I", "C", "I", "C", "I", "R", "I", "R", "R", "R", "A", "R", "R", "A",
        "C", "R", "I", "R", "R", "C", "A", "C",
    ]
    questions = trace["conversation"]["irac_consultations"]
    assert [(event["from_stage"], event["to_stage"], event["question"]) for event in questions] == [
        ("I", "C", PRELIM_QUESTION), ("C", "I", PRELIM_ISSUE), ("R", "I", ISSUE_QUESTION),
        ("A", "R", TIMING_QUESTION), ("C", "R", RELATIONSHIP_QUESTION), ("R", "I", RELATIONSHIP_ISSUE),
        ("C", "A", APPLICATION_QUESTION),
    ]
    conversation = trace["conversation"]
    assert conversation["irac_handoffs"] == {"I": ISSUE, "R": options["rules"], "A": APPLICATION}
    assert {(event["from_stage"], event["answer"]) for event in questions if event["to_stage"] == "R"} == {
        ("A", options["timing_rules"]), ("C", options["relationship_rules"]),
    }
    private = conversation["private_stage_message_indices"]
    messages = conversation["messages"]
    assert any(SOURCE == json.loads(messages[i]["content"]).get("full_content")
               for i in private["R"] if messages[i]["role"] == "tool")
    assert any(messages[i].get("reasoning_content") == "PRIVATE_REASONING" for i in private["R"])
    assert all("Nội dung toàn văn chỉ ở R" not in messages[i]["content"]
               for stage in ("I", "A", "C") for i in private[stage])
    assert_tool_pairs(messages)
    with gzip.open(config.run_dir / rows[0]["metadata"]["trajectory"], "rt", encoding="utf-8") as stream:
        requests = [json.loads(line) for line in stream]
    assert any("Nội dung toàn văn chỉ ở R" in json.dumps(row["wire_messages"], ensure_ascii=False)
               for row in requests if row["irac_stage"] == "R")
    assert all("Nội dung toàn văn chỉ ở R" not in json.dumps(row["wire_messages"], ensure_ascii=False)
               for row in requests if row["irac_stage"] in {"A", "C"})
    assert rows[0]["raw_response"] == CONCLUSION
    assert "private-key-R" not in (config.run_dir / "config.json").read_text()


@pytest.mark.parametrize("max_steps", ["6", "64"])
def test_role_c_repairs_unauthorized_retrieval(benchmark, models, max_steps):
    env, observed, options = models
    options["wrong_role"] = True
    config = load_config({**env, **benchmark, "MODE": "generate-only", "MAX_STEPS": max_steps})
    summary = asyncio.run(run(config))
    assert observed == ["preflight", "I", "R search", "embedding", "R get", "R rules", "A", "C", "C"]
    assert summary["counts"]["generated"] == 1
    [trace] = read_traces(config)
    error = trace["conversation"]["tool_trace"][-1]["observation"]
    assert error["error_type"] == "tool_not_allowed" and "ask_irac" in error["error"]
    assert trace["calls"][-1].get("repair_reason") == ("tool_budget_exhausted" if max_steps == "6" else None)


def read_traces(config):
    return [json.loads(path.read_text()) for path in (config.run_dir / "conversations").glob("*/*.json")]


def test_r_repairs_full_document_handoff_on_same_model(benchmark, models):
    env, observed, options = models
    options["copy_rules"] = True
    config = load_config({**env, **benchmark, "MODE": "generate-only"})
    assert asyncio.run(run(config))["counts"]["generated"] == 1
    assert observed.count("R rules") == 2 and observed.count("R get") == 1
    [trace] = read_traces(config)
    repair = next(call for call in trace["calls"] if call.get("repair_reason") == "rule_handoff")
    assert repair["irac_stage"] == "R" and trace["conversation"]["irac_handoffs"]["R"] == RULES


@pytest.mark.parametrize("homogeneous", [False, True], ids=["heterogeneous", "homogeneous"])
def test_shared_ablation_replays_grounded_evidence_and_nested_consultations(benchmark, models, homogeneous):
    env, observed, options = models
    if homogeneous:
        env.update({f"{stage}_MODEL": "qwen-control" for stage in STAGES})
    else:
        for stage in ("A", "C"):
            env[f"{stage}_BASE_URL"] = env[f"{stage}_BASE_URL"].replace("127.0.0.1", "localhost")
    options["shared_models"] = {stage: env[f"{stage}_MODEL"] for stage in STAGES}
    settings = {**env, **benchmark}
    del settings["ABLATION_CONTEXT_MODE"]
    config = load_config(settings)
    assert config.ablation_context_mode == "shared"
    result = asyncio.run(run(config, judge_transport=httpx.MockTransport(judge)))
    assert result["score_complete"] and result["e2e_score"] == 1
    assert result["ablation_context_mode"] == "shared"
    assert observed == ["I", "R", "embedding", "R", "R", "A", "A", "R", "I", "R", "R", "A", "C", "R", "R", "C"]
    harness = result["harness"]
    assert harness["llm_steps"] == 15 and harness["tool_calls"] == 5 and harness["consultation_calls"] == 3
    assert harness["agent_token_usage"]["total_tokens"] == 15000
    assert harness["irac_stages"]["R"]["token_usage"]["total_tokens"] == 8000
    [trace] = read_traces(config)
    conversation = trace["conversation"]
    assert_tool_pairs(conversation["messages"])
    assert [(row["from_stage"], row["to_stage"], row["reason"]) for row in conversation["irac_transitions"]] == [
        (None, "I", "start"), ("I", "R", "advance"), ("R", "A", "advance"), ("A", "R", "consult"),
        ("R", "I", "consult"), ("I", "R", "return"), ("R", "A", "return"), ("A", "C", "advance"),
        ("C", "R", "consult"), ("R", "C", "return"),
    ]
    assert all(call["model"] == options["shared_models"][call["irac_stage"]] for call in trace["calls"])
    assert all(call["endpoint"].startswith(env[f"{call['irac_stage']}_BASE_URL"]) for call in trace["calls"])
    snapshot = json.loads((config.run_dir / "config.json").read_text())
    identity = snapshot["identity"]
    assert identity["ablation_context_mode"] == "shared"
    assert all(len(endpoint["prompt_sha256"]) == 64 for endpoint in identity["irac_endpoints"].values())
    with gzip.open(config.run_dir / trace["trajectory"], "rt", encoding="utf-8") as stream:
        requests = [json.loads(line) for line in stream]
    first_c = next(request for request in requests if request["irac_stage"] == "C")
    assert SOURCE.strip() in [json.loads(msg["content"]).get("full_content", "").strip()
                              for msg in first_c["wire_messages"] if msg["role"] == "tool"]
    assert first_c["model"] == options["shared_models"]["C"]
    if homogeneous:
        with pytest.raises(ValueError, match="Resume fingerprint mismatch.*ablation_context_mode"):
            asyncio.run(run(load_config({**settings, "RESUME": "1", "ABLATION_CONTEXT_MODE": "private"}),
                            judge_transport=httpx.MockTransport(judge)))


@pytest.mark.parametrize("case", ["retrieval_failure", "empty_answer"])
def test_shared_ablation_uses_e2e_agent_error_policy(benchmark, models, case):
    env, observed, options = models
    options["shared_models"] = {stage: env[f"{stage}_MODEL"] for stage in STAGES}
    if case == "retrieval_failure":
        options["embedding_failure"] = "embedding"
    else:
        options["empty_a"] = 1
    config = load_config({**env, **benchmark, "ABLATION_CONTEXT_MODE": "shared", "MODE": "generate-only"})
    result = asyncio.run(run(config))
    assert "preflight" not in observed and result["harness"]["repair_calls"] == 0
    if case == "retrieval_failure":
        assert result["counts"]["generated"] == 1 and result["harness"]["retrieval_errors"] == 1
    else:
        assert observed.count("A") == 1 and result["failures"][0]["error_type"] == "empty_answer"


def test_context_mode_rejects_unknown_values(benchmark):
    with pytest.raises(ValueError, match="ABLATION_CONTEXT_MODE must be shared or private"):
        load_config({**benchmark, "MODE": "validate-only", "ABLATION_CONTEXT_MODE": "invalid"})


@pytest.mark.parametrize("failure_at", ["preflight", "embedding"])
def test_embedding_failure_reports_retries_and_stops_without_more_r_calls(benchmark, models, failure_at):
    env, observed, options = models
    options["embedding_failure"] = failure_at
    settings = {**env, **benchmark, "MODE": "generate-only", "API_MAX_RETRIES": "2"}
    config = load_config(settings)
    if failure_at == "preflight":
        with pytest.raises(RetrievalPreflightError, match=r"3 API attempt\(s\).*Nemotron embedding unavailable"):
            asyncio.run(run(config))
        assert observed == ["preflight"] * 3
        summary = json.loads((config.run_dir / "summary.json").read_text())
        assert summary["status"] == "failed" and "Nemotron embedding unavailable" in summary["fatal_error"]
        assert not read_traces(config)
    else:
        summary = asyncio.run(run(config))
        assert observed == ["preflight", "I", "R search", "embedding", "embedding", "embedding"]
        [failure] = summary["failures"]
        assert failure["failure_type"] == "technical" and failure["error_type"] == "retrieval_error"
        assert "Nemotron embedding unavailable" in failure["error"]
        [trace] = read_traces(config)
        observation = trace["conversation"]["tool_trace"][0]["observation"]
        assert [call["status_code"] for call in observation["attempts"]] == [503, 503, 503]
    options["embedding_failure"] = None
    resumed = asyncio.run(run(load_config({**settings, "RESUME": "1"})))
    assert resumed["status"] == "completed" and resumed["counts"]["generated"] == 1


def test_r_can_correct_invalid_retrieval_arguments_and_document_id(benchmark, models):
    env, observed, options = models
    options["invalid_retrieval"] = True
    config = load_config({**env, **benchmark, "MODE": "generate-only"})
    assert asyncio.run(run(config))["counts"]["generated"] == 1
    assert observed == ["preflight", "I", "R invalid query", "R search", "embedding", "R invalid ID",
                        "R get", "R rules", "A", "C"]
    [trace] = read_traces(config)
    errors = [row["observation"] for row in trace["conversation"]["tool_trace"] if "error" in row["observation"]]
    assert [row["error_type"] for row in errors] == ["invalid_tool_arguments"] * 2


@pytest.mark.parametrize("empty_attempts", [2, 3])
def test_stage_repairs_use_same_context_and_are_bounded(benchmark, models, empty_attempts):
    env, observed, options = models
    options.update(empty_a=empty_attempts, truncate_c=True)
    config = load_config({**env, **benchmark, "MODE": "generate-only", "MAX_STEPS": "6"})
    summary = asyncio.run(run(config))
    [trace] = read_traces(config)
    assert observed.count("I") == 1 and observed.count("R search") == 1 and observed.count("A") == 3
    repairs = [call for call in trace["calls"] if "repair_reason" in call]
    a_repairs = [(r["irac_stage"], r["step"], r["repair_reason"]) for r in repairs[:2]]
    assert a_repairs == [("A", 5, "empty_answer")] * 2
    if empty_attempts == 3:
        assert observed.count("C") == 0 and summary["counts"]["generated"] == 0
        assert summary["failures"][0]["error_type"] == "empty_answer"
    else:
        assert observed.count("C") == 2 and summary["counts"]["generated"] == 1
        assert trace["answer"] == CONCLUSION and trace["calls"][-2]["usage"]["completion_tokens"] == 2048
        assert repairs[-1]["repair_reason"] == "truncated_response" and repairs[-1]["irac_stage"] == "C"
        assert summary["harness"]["repair_calls"] == 3


def test_generate_only_resume_and_rejudge_use_standard_e2e_artifacts(benchmark, models, tmp_path):
    env, observed, options = models
    settings = {**env, **benchmark, "MODE": "generate-only"}
    options["fail_conclusion"] = True
    config = load_config(settings)
    attempt = ["preflight", "I", "R search", "embedding", "R get", "R rules", "A", "C"]
    result = asyncio.run(run(config))
    assert result["status"] == "completed_with_errors" and observed == attempt
    options["fail_conclusion"] = False
    result = asyncio.run(run(load_config({**settings, "RESUME": "1"})))
    assert result["status"] == "completed" and observed == attempt * 2
    result = asyncio.run(run(load_config({**settings, "RESUME": "1"})))
    assert result["status"] == "completed" and observed == attempt * 2

    source = config.run_dir / "generations.jsonl"
    scoring = load_config({**benchmark, "MODE": "judge-only", "RUN_ID": "judge", "GENERATION_JSONL": str(source),
                           "CORPUS_DIR": str(tmp_path / "unavailable"), "EMBEDDING_BASE_URL": "unused"})
    result = asyncio.run(run(scoring, judge_transport=httpx.MockTransport(judge)))
    assert result["e2e_score"] == 1.0 and result["api_calls_by_stage"] == {"generation": 0, "evaluation": 1}
    assert result["irac_models"]["C"] == "model-AC" and observed == attempt * 2
