from __future__ import annotations

import asyncio
import gzip
import json
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import faiss
import httpx
import numpy as np
import pytest

from e2e_evaluation import pipeline
from e2e_evaluation.agent import FINALIZATION_INSTRUCTION, run_task
from e2e_evaluation.config import E2EConfig
from legal_conclusion_evaluation.data import read_dataset
from legal_conclusion_evaluation.prompts import judge_protocol
from shared.evaluation.storage import atomic_jsonl, file_hash, read_hashed_jsonl
from shared.legal_harness.chat import CONCLUSION_TOOLS, ChatClient, assistant_message
from shared.legal_harness.corpus import CorpusSnapshot
from shared.legal_harness.embedding import APIEmbedder
from shared.legal_harness.harness import CONCLUSION_TOOL_NAMES, ToolSession
from shared.legal_harness.workers import preflight_tokenizer
from shared.legal_harness.hf_database import HFDocumentDatabase

GOLD = "GOLD_ONLY"
FINAL = "Buộc bên vay thanh toán khoản nợ đến hạn."
HIDDEN = "HIDDEN_REASONING_ONLY"
TOOL_CONTENT = "Điều 1. Quy định của văn bản mẫu."


def task(name):
    return {
        "doc_name": f"record-{name}", "category": "Civil",
        "input": {"facts_clean": f"Tình tiết {name}. Có khoản vay đến hạn.", "issues": [f"{GOLD}_issues"],
                  "rules": [{"law_str": f"{GOLD}_law", "citation_str": None, "context_text": f"{GOLD}_rule"}],
                  "application": f"{GOLD}_application", "nested_metadata": f"{GOLD}_nested"},
        "expected_answer": f"{GOLD}_conclusion",
        "rubrics": {"criteria": [{"criterion_id": "C1", "description": f"{GOLD}_description",
                                  "evidence": f"{GOLD}_evidence"}]},
        "metadata": f"{GOLD}_metadata",
    }


def make_corpus(directory):
    rows = [
        {"id": "10", "title": "Luật mẫu về nghĩa vụ", "full_content": TOOL_CONTENT,
         "ngay_co_hieu_luc": "01/07/2011", "ngay_het_hieu_luc": "01/07/2016",
         "relationships": [{"target_id": "11", "target_title": "Luật khác", "relationship_type": "Sửa đổi"}]},
        {"id": "11", "title": "Luật khác", "full_content": "Điều 2. Nội dung khác.",
         "ngay_co_hieu_luc": "01/01/2017", "ngay_het_hieu_luc": None, "relationships": []},
    ]
    (directory / "data").mkdir(parents=True)
    with gzip.open(directory / "data/train-00000.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    atomic_jsonl(directory / "id_map.jsonl", [{"id": row["id"], "title": row["title"]} for row in rows])
    index = faiss.IndexFlatIP(3)
    index.add(np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
    faiss.write_index(index, str(directory / "index.faiss"))
    manifest = {
        "version": 4, "vector_storage": "faiss_only", "rows": 2, "shard_rows": 2, "dimension": 3,
        "embedding_model": "fixture-embedder", "query_prefix": "query: ",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def completion(content=None, *, finish="stop", calls=None, reasoning=HIDDEN, usage=None):
    message = {"content": content, "reasoning": reasoning}
    if calls is not None:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}}


def call(call_id, action, arguments):
    return {"id": call_id, "type": "function", "function": {"name": action, "arguments": json.dumps(arguments)}}


@contextmanager
def mock_server(respond, *, models=None):
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models" and models is not None:
                self.reply(200, {"data": [{"id": name, "max_model_len": limit} for name, limit in models.items()]})
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = respond(self.path, data)
            except Exception as exc:
                errors.append(exc)
                status, payload = 500, {"error": "mock assertion failed"}
            self.reply(status, payload)

        def reply(self, status, payload):
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()
    assert not errors, errors


def test_shared_faiss_worker_loop_free_irac_and_rejudge(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    make_corpus(corpus)
    original_corpus = {path: file_hash(path) for path in corpus.rglob("*") if path.is_file()}
    records = [task("ok"), task("review"), task("budget")]
    path = tmp_path / "e2e.jsonl"
    atomic_jsonl(path, records)
    original_dataset = path.read_bytes()
    env = {
        "INPUT_JSONL": str(path), "CORPUS_DIR": str(corpus), "OUTPUT_DIR": str(tmp_path / "runs"),
        "RUN_ID": "free", "WORKERS": "4", "GENERATOR_CONCURRENCY": "2", "BATCH_SIZE": "3", "MAX_STEPS": "3",
        "API_MAX_RETRIES": "0", "JUDGE_JSON_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0",
        "EMBEDDING_MODEL": "",
        "GENERATOR_EXTRA_BODY": '{"chat_template_kwargs":{"enable_thinking":true}}',
        "JUDGE_EXTRA_BODY": '{"chat_template_kwargs":{"reasoning_effort":37},"response_format":{"type":"json_object"}}',
    }
    generator_bodies, embedding_bodies, judge_bodies, manager_starts = [], [], [], []
    original_workers = pipeline._start_workers

    def count_starts(stack, config, identity, skill, worker_count):
        manager_starts.append((config.strategy, worker_count))
        return original_workers(stack, config, identity, skill, worker_count)

    monkeypatch.setattr(pipeline, "_start_workers", count_starts)

    def respond(request_path, body):
        if request_path == "/tokenize":
            assert body.get("tools") in (None, CONCLUSION_TOOLS)
            return 200, {"count": 67, "max_model_len": 1048576}
        if request_path == "/v1/embeddings":
            embedding_bodies.append(body)
            assert body == {"model": "fixture-embedder", "input": ["query: Nghĩa vụ trả nợ"], "encoding_format": "float"}
            return 200, {"data": [{"index": 0, "embedding": [3, 1, 0, 8]}]}
        generator_bodies.append(body)
        assert request_path == "/v1/chat/completions"
        assert body["max_tokens"] == 131072
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        encoded = json.dumps(body, ensure_ascii=False)
        assert GOLD not in encoded and HIDDEN not in encoded
        assert all(row["doc_name"] not in encoded for row in records)
        messages = body["messages"]
        assert messages[1]["content"] in [row["input"]["facts_clean"] for row in records]
        assert "submit_rules" not in messages[0]["content"]
        finalization = {"role": "user", "content": FINALIZATION_INSTRUCTION}
        if "tools" in body:
            assert finalization not in messages
        else:
            assert messages[-1] == finalization and messages.count(finalization) == 1
        if "budget" in messages[1]["content"]:
            return 200, completion("Kết luận dang dở", finish="length")
        if len(messages) == 2:
            assert body["tools"] == CONCLUSION_TOOLS and body["tool_choice"] == "auto"
            return 200, completion(finish="tool_calls", calls=[
                call("call-search", "search_legal_rules", {"query": "Nghĩa vụ trả nợ", "top_k": 1}),
                call("call-forbidden", "submit_rules", {"rule_ids": ["invalid"]}),
                call("call-note", "create_file", {"path": "notes.txt", "content": "Ghi chú riêng"}),
            ])
        assert messages[2]["tool_calls"][0]["id"] == "call-search"
        assert messages[3]["tool_call_id"] == "call-search"
        assert json.loads(messages[3]["content"])["results"] == [{"id": "10", "title": "Luật mẫu về nghĩa vụ"}]
        assert json.loads(messages[4]["content"]) == {"error": "ValueError: Unknown tool or invalid arguments"}
        assert messages[5]["tool_call_id"] == "call-note"
        if len(messages) == 6:
            assert body["tools"] == CONCLUSION_TOOLS
            return 200, completion(finish="tool_calls", calls=[call("call-get", "get_legal_rule", {"rule_id": "10"})])
        assert "tools" not in body and "tool_choice" not in body
        assert messages[7]["tool_call_id"] == "call-get"
        assert json.loads(messages[7]["content"])["full_content"] == TOOL_CONTENT
        return 200, completion(FINAL)

    def judge(request):
        if request.method == "GET":
            assert request.url.path == "/v1/models"
            return httpx.Response(200, json={"data": [{"id": "DeepSeek-V4.1-Flash-1017", "max_model_len": 262144}]})
        body = json.loads(request.content)
        judge_bodies.append(body)
        assert body["max_tokens"] == 131072
        assert body["response_format"] == {"type": "json_object"}
        assert body["chat_template_kwargs"] == {"reasoning_effort": 37}
        assert "tools" not in body
        assert "ban đầu chỉ được cung cấp facts_clean" in body["messages"][0]["content"]
        content = body["messages"][1]["content"]
        assert HIDDEN not in content and TOOL_CONTENT not in content
        payload = json.loads(content)
        assert set(payload) == {"input", "expected_answer", "rubrics", "model_answer"}
        assert payload["model_answer"] == FINAL
        assert payload["input"]["rules"][0]["context_text"] == f"{GOLD}_rule"
        is_review = "review" in payload["input"]["facts_clean"]
        value = {"criterion_scores": [{
            "criterion_id": "C1", "score": 1 if is_review else 2, "explanation": "Giải thích theo rubric.",
            "reference_problem": "Tình tiết quyết định không có trong facts_clean." if is_review else None,
        }]}
        return httpx.Response(200, json=completion(json.dumps(value, ensure_ascii=False)))

    with mock_server(respond, models={"Qwen/Qwen3-4B": 1_048_576}) as url:
        env.update(GENERATOR_BASE_URL=url, EMBEDDING_BASE_URL=url)
        config = E2EConfig.from_env(env)
        summary = asyncio.run(pipeline.run(config, judge_transport=httpx.MockTransport(judge)))
        irac = E2EConfig.from_env({**env, "E2E_STRATEGY": "irac", "RUN_ID": "irac"})
        irac_summary = asyncio.run(pipeline.run(irac, judge_transport=httpx.MockTransport(judge)))
        assert manager_starts == [("free", 2), ("irac", 2)] and len(embedding_bodies) == 4
        assert len(generator_bodies) == 14 and len(judge_bodies) == 4
        assert {body["messages"][0]["content"] for body in generator_bodies[:7]} == {pipeline.strategy_prompt("free")}
        assert {body["messages"][0]["content"] for body in generator_bodies[7:]} == {pipeline.strategy_prompt("irac")}
        free_snapshot = json.loads((config.run_dir / "config.json").read_text())["identity"]
        irac_snapshot = json.loads((irac.run_dir / "config.json").read_text())["identity"]
        changed = {key for key in free_snapshot if free_snapshot[key] != irac_snapshot[key]}
        assert changed == {"run_id", "e2e_strategy", "prompt_sha256"}
        assert free_snapshot["agent_resources"]["context_window"] == 1_048_576
        assert free_snapshot["judge"]["context_window"] == 262144
        assert free_snapshot["prompt_sha256"]["judge"] == irac_snapshot["prompt_sha256"]["judge"]
        assert free_snapshot["selected_ids"] == [row["doc_name"] for row in records]
        for view in (summary, irac_summary):
            assert view["e2e_score"] == view["conclusion_score"] == 0.75
            assert view["score_denominator"] == 2 and view["score_coverage"] == 2 / 3
            assert view["failed_count"] == view["needs_review_count"] == 1
            assert view["needs_review_doc_names"] == ["record-review"]
            assert view["unscored_doc_names"] == ["record-budget"]
            assert view["counts"]["evaluated"] == 2 and view["counts"]["pending"] == 0
        assert summary["harness"]["tool_counts"]["search_legal_rules"] == 2
        assert summary["harness"]["tool_counts"]["submit_rules"] == 2  # Rejected requests, never dispatched.
        assert summary["harness"]["output_budget_failures"] == 1
        assert summary["harness"]["agent_errors"] == 1 and summary["harness"]["llm_steps"] == 7
        assert summary["harness"]["llm_requests"] == 7 and summary["harness"]["chunk_scoring_calls"] == 0
        assert summary["harness"]["agent_token_usage"]["total_tokens"] == 700
        sources, _ = read_hashed_jsonl(config.run_dir / "generations.jsonl")
        assert len(sources) == 2 and all(row["raw_response"] == FINAL for row in sources)
        with gzip.open(config.run_dir / sources[0]["metadata"]["trajectory"], "rt", encoding="utf-8") as stream:
            trajectory = [json.loads(line) for line in stream]
        assert {row["id"] for row in trajectory} == {sources[0]["doc_name"]}
        assert trajectory[-1]["tools"] == []
        assert all(row["prompt_tokens"] == 67 and row["token_count_source"] == "vllm_tokenize" for row in trajectory)
        traces = [json.loads(p.read_text()) for p in (config.run_dir / "conversations").glob("*/*.json")]
        assert sorted(trace["status"] for trace in traces) == ["answered", "answered", "output_budget_failure"]
        assert sum((config.run_dir / trace["workspace"] / "notes.txt").is_file() for trace in traces) == 2
        assert any(HIDDEN in json.dumps(trace) for trace in traces)

        bad = E2EConfig.from_env({**env, "E2E_STRATEGY": "irac", "RESUME": "1"})
        with pytest.raises(ValueError, match="fingerprint mismatch.*e2e_strategy"):
            asyncio.run(pipeline.run(bad, judge_transport=httpx.MockTransport(judge)))
        changed_budget = E2EConfig.from_env({**env, "MAX_STEPS": "4", "RESUME": "1"})
        with pytest.raises(ValueError, match="fingerprint mismatch.*agent_resources"):
            asyncio.run(pipeline.run(changed_budget, judge_transport=httpx.MockTransport(judge)))
        manifest_path = corpus / "manifest.json"
        manifest = manifest_path.read_bytes()
        manifest_path.write_bytes(manifest + b"\n")
        try:
            with pytest.raises(ValueError, match="fingerprint mismatch.*corpus"):
                asyncio.run(pipeline.run(E2EConfig.from_env({**env, "RESUME": "1"}),
                                        judge_transport=httpx.MockTransport(judge)))
        finally:
            manifest_path.write_bytes(manifest)

    assert path.read_bytes() == original_dataset
    assert original_corpus == {path: file_hash(path) for path in original_corpus}
    source = config.run_dir / "generations.jsonl"
    source_before = source.read_bytes()
    sealed = config.run_dir / "evaluations.jsonl"
    sealed_before = sealed.read_bytes()
    rejudge = E2EConfig.from_env({
        **env, "MODE": "rejudge", "RUN_ID": "rejudge", "GENERATION_JSONL": str(source),
        "CORPUS_DIR": str(tmp_path / "does-not-exist"), "GENERATOR_BASE_URL": "invalid and unused",
        "EMBEDDING_BASE_URL": "invalid and unused",
    })

    def forbidden(*_, **__):
        pytest.fail("Rejudge cannot instantiate a worker or inspect the corpus")

    monkeypatch.setattr(pipeline, "_start_workers", forbidden)
    monkeypatch.setattr(CorpusSnapshot, "inspect", forbidden)
    result = asyncio.run(pipeline.run(rejudge, judge_transport=httpx.MockTransport(judge)))
    assert result["e2e_score"] == 0.75 and result["api_calls_by_stage"] == {"generation": 0, "evaluation": 2}
    assert result["missing_generation_doc_names"] == ["record-budget"]
    assert source.read_bytes() == source_before and sealed.read_bytes() == sealed_before
    wrong_strategy = replace(rejudge, strategy="irac")
    with pytest.raises(ValueError, match="E2E_STRATEGY"):
        asyncio.run(pipeline.run(wrong_strategy, judge_transport=httpx.MockTransport(judge)))


def test_corpus_tools_and_validation(tmp_path):
    corpus = tmp_path / "corpus"
    manifest = make_corpus(corpus)
    bodies = []

    def respond(path, body):
        bodies.append(body)
        if len(bodies) == 1:
            return 429, {"error": "retry"}
        return 200, {"data": [{"index": 0, "embedding": [3, 0, 0, 100]}]}

    with mock_server(respond) as url:
        db = HFDocumentDatabase(corpus, APIEmbedder(url, "fixture-embedder", max_retries=1, backoff=0))
        assert db.search("tìm luật", 1) == [{"id": "10", "title": "Luật mẫu về nghĩa vụ"}]
        assert bodies[0] == bodies[1] and bodies[1]["input"] == ["query: tìm luật"]
        assert db.get("10")["full_content"] == TOOL_CONTENT
        assert db.check_relationship("10")["relationships"][0]["target_id"] == "11"
        assert db.check_validity("10", "2012-01-01", "2013-01-01")["status"] == "valid"
        assert db.check_validity("10", "2011-01-01", "2013-01-01")["status"] == "partially_valid"
        assert db.check_validity("10", "2016-07-01", "2016-07-02")["status"] == "invalid"
        with pytest.raises(ValueError, match="top_k"):
            db.search("tìm luật", 21)
        with pytest.raises(ValueError, match="4096"):
            db.search("x" * 4097)
    (corpus / "manifest.json").write_text(json.dumps({**manifest, "version": 3}))
    with pytest.raises(ValueError, match="version-4"):
        CorpusSnapshot.inspect(corpus)
    (corpus / "manifest.json").write_text(json.dumps({**manifest, "dimension": 4}))
    with pytest.raises(ValueError, match="do not align"):
        HFDocumentDatabase(corpus, None)


def test_notes_are_private_and_submit_cannot_dispatch(tmp_path):
    session = ToolSession(None, tmp_path, "one", allowed_tools=CONCLUSION_TOOL_NAMES)
    other = ToolSession(None, tmp_path, "two", allowed_tools=CONCLUSION_TOOL_NAMES)
    session.dispatch("create_file", {"path": "notes/x.txt", "content": "one"})
    session.dispatch("append_file", {"path": "notes/x.txt", "content": " two"})
    assert session.dispatch("read_file", {"path": "notes/x.txt"})["content"] == "one two"
    with pytest.raises(ValueError):
        other.dispatch("read_file", {"path": "notes/x.txt"})
    for path in ("../source.jsonl", "C:\\source.jsonl", "/etc/passwd", "notes\\..\\secret"):
        with pytest.raises(ValueError):
            session.dispatch("read_file", {"path": path})
    with pytest.raises(ValueError, match="Unknown tool"):
        session.dispatch("submit_rules", {"rule_ids": ["test"]})
    assert session.submitted is None
    assert session.dispatch("divide", {"a": "0.25", "b": "0.5"}) == {"result": "0.5"}


@pytest.mark.parametrize(("result", "status"), [
    (completion(None), "empty_answer"),
    (completion("Câu trả lời chưa đủ", finish="length"), "output_budget_failure"),
    (completion("Câu trả lời", usage={"total_tokens": 4097}), "context_overflow"),
    (completion(finish="tool_calls", calls=[call("one", "create_file", {"path": "blocked.txt", "content": "x"})]),
     "max_steps"),
])
def test_final_turn_failures_are_not_generations(tmp_path, result, status):
    def respond(request_path, payload):
        if request_path == "/tokenize":
            assert "tools" not in payload
            return 200, {"count": 26, "max_model_len": 4096}
        assert "tools" not in payload
        assert payload["messages"][-1] == {"role": "user", "content": FINALIZATION_INSTRUCTION}
        return 200, result

    with mock_server(respond) as url:
        agent = ChatClient(url, "fixture-model", max_retries=0, max_tokens=512)
        saved = run_task("Một tình tiết.", None, agent, skill="Hướng dẫn", workspace_root=tmp_path / "workspaces",
                         max_steps=1, context_window=4096, save_reasoning=False)
    assert saved["status"] == status and saved["answer"] is None
    assert not list(tmp_path.rglob("blocked.txt"))
    assert HIDDEN not in json.dumps(saved)


def test_strategy_prompt_and_judge_protocol_are_shared():
    free = pipeline.strategy_prompt("free")
    irac = pipeline.strategy_prompt("irac")
    assert "tự quyết định có cần dùng công cụ" in free
    assert "Đầu vào là tình huống thực tế trong `facts_clean`" in free
    assert irac.startswith(free + "\n\n## 5. Quy trình IRAC")
    instructions = irac.removeprefix(free + "\n\n")
    assert all(heading in instructions for heading in ("### I", "### R", "### A", "### C"))
    assert "bắt buộc truy xuất" in instructions
    for system in (free, irac):
        assert "facts_clean" in system and "submit_rules" not in system
    assert judge_protocol(e2e=True).parse is judge_protocol().parse
    assert judge_protocol(e2e=True).schema is judge_protocol().schema


def test_native_chat_refits_output_to_context_and_keeps_tool_payload():
    requests = []

    def respond(_, body):
        requests.append(body)
        if len(requests) == 1:
            return 400, {"error": {"message": "'max_tokens' is too large: 131072. "
                                              "This model's maximum context length is 262144 tokens "
                                              "and your request has 260000 input tokens."}}
        return 200, completion(FINAL)

    with mock_server(respond) as url:
        agent = ChatClient(url, "fixture-model", max_retries=0, max_tokens=131072, context_window=262144)
        snapshots = []
        result, calls = agent.complete(
            [{"role": "user", "content": "Tình tiết cần giải quyết."}], tools=CONCLUSION_TOOLS,
            on_request=lambda payload, call: snapshots.append((dict(payload), call["request_id"])),
        )
    assert result["content"] == FINAL
    assert requests[1] == {**requests[0], "max_tokens": 2144}
    assert calls[0]["retry_max_tokens"] == calls[1]["max_tokens"] == 2144
    assert snapshots == [(request, call["request_id"]) for request, call in zip(requests, calls)]


def test_tokenizer_override_uses_chat_wire_messages_and_rendering_fields():
    requests = {}

    def respond(path, body):
        requests[path] = body
        if path == "/internal/tokenize":
            return 200, {"count": 193, "max_model_len": 10000}
        assert path == "/v1/chat/completions"
        return 200, completion(FINAL)

    messages = [{"role": "user", "content": "Tình tiết."},
                {"role": "assistant", "content": "Nhận định.", "reasoning_content": HIDDEN}]
    render_settings = {"chat_template_kwargs": {"enable_thinking": True}, "add_generation_prompt": False}
    with mock_server(respond) as url:
        agent = ChatClient(url, "fixture", reasoning_field="reasoning", extra_body={**render_settings, "temperature": 0},
                           token_count_url=url.removesuffix("/v1") + "/internal/tokenize")
        assert agent.count_tokens(messages, tools=CONCLUSION_TOOLS) == (193, 10000)
        agent.complete(messages, tools=CONCLUSION_TOOLS)
    chat = requests["/v1/chat/completions"]
    tokenize = requests["/internal/tokenize"]
    assert tokenize == {"messages": chat["messages"], "tools": chat["tools"], "model": chat["model"], **render_settings}
    assert tokenize["messages"][-1]["reasoning"] == HIDDEN


@pytest.mark.parametrize(("status", "response", "error"), [
    (404, {"error": "route unavailable"}, "HTTP 404"),
    (200, {"count": True}, "nonnegative integer count"),
])
def test_tokenizer_preflight_stops_on_unavailable_or_invalid_endpoint(status, response, error):
    def respond(path, _):
        assert path == "/tokenize"
        return status, response

    with mock_server(respond) as url:
        config = E2EConfig.from_env({"GENERATOR_BASE_URL": url, "GENERATOR_CONTEXT_WINDOW": "500000"})
        with pytest.raises(ValueError, match=error + ".*TOKEN_COUNT_URL"):
            asyncio.run(preflight_tokenizer(config, config.run.generator, CONCLUSION_TOOLS, 5))


def test_dataset_schema_is_shared_and_e2e_rejects_rendered_input(tmp_path):
    row = task("structured")
    path = tmp_path / "dataset.jsonl"
    row["input"] = "Tình tiết, luật và lập luận đã render."
    atomic_jsonl(path, [row])
    assert read_dataset(path)[0]["record-structured"].model_input == row["input"]
    with pytest.raises(ValueError, match="facts_clean"):
        read_dataset(path, facts_only=True)


def test_explicit_reasoning_protocol():
    def respond(_, payload):
        messages = payload["messages"]
        assert messages[2]["tool_calls"][0]["id"] == messages[3]["tool_call_id"]
        assert messages[2]["reasoning_content"] == HIDDEN
        return 200, completion(FINAL)

    assistant = assistant_message({"content": None, "reasoning": HIDDEN,
                                   "tool_calls": [call("tool-id", "add", {"a": 1, "b": 2})]})
    messages = [{"role": "system", "content": "Test"}, {"role": "user", "content": "Tình tiết."}, assistant,
                {"role": "tool", "tool_call_id": "tool-id", "content": '{"result":"3"}'}]
    with mock_server(respond) as url:
        answer, _ = ChatClient(url, "fixture", reasoning_field="reasoning_content").complete(messages, tools=[])
    assert answer["content"] == FINAL
