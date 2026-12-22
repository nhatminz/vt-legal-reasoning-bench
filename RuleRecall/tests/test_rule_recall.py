from __future__ import annotations

import asyncio
import gzip
import json
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import faiss
import numpy as np
import pytest

from rule_recall import pipeline
from rule_recall.citation_scoring import score_submission
from rule_recall.config import RecallConfig
from shared.evaluation.config import BENCHMARK_ROOT
from shared.evaluation.storage import atomic_json, atomic_jsonl, file_hash, read_hashed_jsonl
from shared.legal_harness.chat import TOOLS

CITATION = "Điều 114 Luật Tố tụng hành chính 2010"
GOLD_ONLY = "GOLD_ONLY_Điều 114 Luật Tố tụng hành chính 2010"


def record(name, gold=None):
    return {"id": f"private-id-{name}", "category": "private-category", "difficulty": "private-difficulty",
            "input": f"Tìm căn cứ pháp luật cho vụ việc {name}.",
            "expected_answer": [CITATION] if gold is None else gold, "annotation": GOLD_ONLY}


def make_corpus(path):
    (path / "data").mkdir(parents=True)
    title = "Luật Tố tụng hành chính"
    atomic_json(path / "manifest.json", {"version": 4, "vector_storage": "faiss_only", "rows": 1,
                                          "shard_rows": 1, "dimension": 2, "embedding_model": "mock-model"})
    atomic_jsonl(path / "id_map.jsonl", [{"id": "law", "title": title}])
    index = faiss.IndexFlatIP(2)
    index.add(np.array([[1, 0]], dtype=np.float32))
    faiss.write_index(index, str(path / "index.faiss"))
    with gzip.open(path / "data/train-00000.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"id": "law", "title": title, "full_content": "Điều 114. Nội dung mẫu."}))


def completion(*, name=None, arguments=None, text=None):
    message = {"content": text}
    if name is not None:
        message["tool_calls"] = [
            {"type": "function", "id": f"call-{name}", "function": {"name": name, "arguments": json.dumps(arguments)}}
        ]
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if name else "stop"}]}


@contextmanager
def serve(respond):
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            data = b'{"data":[{"id":"mock","max_model_len":1048576}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            try:
                status, body = respond(self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            except Exception as exc:
                errors.append(exc)
                status, body = 500, {"error": "mock assertion failed"}
            encoded = json.dumps(body, ensure_ascii=False).encode()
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


def test_scoring_preserves_article_and_document_matching():
    resolution = "Nghị quyết 326/2016/UBTVQH14"
    first = f"Điều 23 {resolution} 2016"
    second = f"Điều 24 {resolution} 2016"
    score = score_submission([first, second, first.lower(), CITATION],
                             [resolution, CITATION, "Điều 114 2010"])
    assert score["ignored_expected_count"] == 1
    assert score["correct_answers"] == [first, CITATION]
    assert score["incorrect_answers"] == [second]
    assert score["precision"] == 2 / 3 and score["recall"] == 1
    assert score["f1"] == pytest.approx(0.8)
    assert score["document_metrics"]["f1"] == 1.0
    assert score_submission([], ["Điều 114 2010"])["f1"] is None


def test_recall_estimate_mode_runs_without_tokenizer(tmp_path):
    path = tmp_path / "input.jsonl"
    corpus = tmp_path / "corpus"
    make_corpus(corpus)
    atomic_jsonl(path, [record("estimated")])

    def respond(url, body):
        assert url == "/v1/chat/completions"
        assert body["model"] == "mock" and body["tools"] == TOOLS
        return 200, completion(name="submit_rules", arguments={"rule_ids": [CITATION]})

    with serve(respond) as url:
        config = RecallConfig.from_env({
            "INPUT_JSONL": str(path), "CORPUS_DIR": str(corpus), "OUTPUT_DIR": str(tmp_path / "runs"),
            "RUN_ID": "estimate", "GENERATOR_BASE_URL": url, "GENERATOR_MODEL": "mock",
            "EMBEDDING_BASE_URL": url, "EMBEDDING_MODEL": "mock-model", "GENERATOR_CONTEXT_WINDOW": "262144",
            "TOKEN_COUNT_MODE": "estimate", "API_MAX_RETRIES": "0",
        })
        summary = asyncio.run(pipeline.run(config))

    assert summary["score_complete"] and summary["macro_f1"] == 1
    snapshot = json.loads((config.run_dir / "config.json").read_bytes())
    resources = snapshot["identity"]["agent_resources"]
    assert resources["token_count_mode"] == "estimate" and resources["token_count_url"] is None
    [result], _ = read_hashed_jsonl(config.run_dir / pipeline.RESULTS)
    with gzip.open(config.run_dir / result["trajectory"], "rt", encoding="utf-8") as stream:
        [request] = [json.loads(line) for line in stream]
    assert request["token_count_source"] == "estimated_utf8" and request["prompt_tokens"] > 0


def test_recall_shared_workers_submission_resume_and_score_only(tmp_path, monkeypatch):
    rows = [record("ok"), record("retry"), record("early", [GOLD_ONLY]), record("empty", [])]
    corpus = tmp_path / "corpus"
    make_corpus(corpus)
    corpus_before = {path: file_hash(path) for path in corpus.rglob("*") if path.is_file()}
    input_path = tmp_path / "input.jsonl"
    atomic_jsonl(input_path, rows)
    before = input_path.read_bytes()

    requests, embeddings, worker_counts = [], [], []
    recovering = False
    open_workers = pipeline.start_agent_workers

    def track_workers(stack, config, run, model, skill, worker_count, task):
        worker_counts.append(worker_count)
        return open_workers(stack, config, run, model, skill, worker_count, task)

    monkeypatch.setattr(pipeline, "start_agent_workers", track_workers)

    def respond(url, body):
        if url == "/tokenize":
            assert body["model"] == "mock" and body["tools"] == TOOLS
            return 200, {"count": 42, "max_model_len": 524288}
        if url == "/v1/embeddings":
            embeddings.append(body)
            assert body["model"] == "served-embedder"
            assert body["input"] == ["query: Luật Tố tụng hành chính"]
            return 200, {"data": [{"index": 0, "embedding": [1, 0]}]}
        assert url == "/v1/chat/completions"
        assert body["max_tokens"] == 131072
        assert body["tools"] == TOOLS and body["tool_choice"] == "auto"
        messages = body["messages"]
        assert "### 2.1. Các căn cứ thường lệ nằm ngoài phạm vi truy hồi" in messages[0]["content"]
        prompt = messages[1]["content"]
        assert prompt in [row["input"] for row in rows]
        encoded = json.dumps(body, ensure_ascii=False)
        assert all(secret not in encoded for secret in (GOLD_ONLY, "private-id", "private-category",
                                                         "private-difficulty", "expected_answer"))
        requests.append(prompt)
        if recovering:
            assert prompt == rows[1]["input"]
        if "retry" in prompt:
            if not recovering:
                return 503, {"error": "temporarily unavailable"}
            return 200, completion(name="submit_rules", arguments={"rule_ids": [CITATION]})
        if "early" in prompt:
            return 200, completion(text=CITATION)
        if "empty" in prompt:
            return 200, completion(name="submit_rules", arguments={"rule_ids": []})
        if len(messages) == 2:
            return 200, completion(name="search_legal_rules", arguments={"query": "Luật Tố tụng hành chính", "top_k": 1})
        assert messages[3]["tool_call_id"] == "call-search_legal_rules"
        assert json.loads(messages[3]["content"])["results"][0]["id"] == "law"
        if len(messages) == 4:
            return 200, completion(name="get_legal_rule", arguments={"rule_id": "law"})
        assert len(messages) == 6 and messages[5]["tool_call_id"] == "call-get_legal_rule"
        assert json.loads(messages[5]["content"])["full_content"].startswith("Điều 114")
        return 200, completion(name="submit_rules", arguments={"rule_ids": [CITATION, CITATION]})

    with serve(respond) as endpoint:
        config = RecallConfig.from_env({
            "INPUT_JSONL": str(input_path), "CORPUS_DIR": str(corpus), "OUTPUT_DIR": str(tmp_path / "runs"),
            "RUN_ID": "full", "GENERATOR_BASE_URL": endpoint, "EMBEDDING_BASE_URL": endpoint, "GENERATOR_MODEL": "mock",
            "EMBEDDING_MODEL": "served-embedder", "EMBEDDING_INDEX_MODEL": "mock-model", "WORKERS": "128",
            "GENERATOR_CONCURRENCY": "2", "GENERATOR_REQUESTS_PER_MINUTE": "1200", "TOKEN_COUNT_API_KEY": "",
            "BATCH_SIZE": "1", "MAX_STEPS": "3", "API_MAX_RETRIES": "0",
        })
        stats = asyncio.run(pipeline.run(config))
        snapshot = json.loads((config.run_dir / "config.json").read_bytes())
        assert snapshot["identity"]["generator"]["context_window"] == 524288
        assert snapshot["identity"]["agent_resources"]["token_count_url"] == endpoint.removesuffix("/v1") + "/tokenize"
        assert snapshot["runtime"]["generator_requests_per_minute"] == 1200
        assert worker_counts == [2] and len(embeddings) == 1 and len(requests) == 6
        assert stats["statuses"] == {"submitted": 2, "llm_error": 1, "no_tool_calls": 1}
        assert stats["macro_f1"] == pytest.approx(1 / 3)
        assert stats["score_denominator"] == 3 and stats["failed_count"] == stats["needs_review_count"] == 1
        result_path = config.run_dir / pipeline.RESULTS
        saved, _ = read_hashed_jsonl(result_path)
        by_id = {row["id"]: row for row in saved}
        good = by_id[rows[0]["id"]]
        assert good["correct_answers"] == good["submitted_rule_ids"] == [CITATION]
        assert good["document_metrics"]["f1"] == 1
        assert good["metrics"]["tool_call_efficiency"] == 0.5
        with gzip.open(config.run_dir / good["trajectory"], "rt", encoding="utf-8") as stream:
            trajectory = [json.loads(line) for line in stream]
        assert len(trajectory) == good["metrics"]["llm_requests"] == 3
        assert {item["id"] for item in trajectory} == {rows[0]["id"]}
        assert all(item["prompt_tokens"] == 42 and item["token_count_source"] == "vllm_tokenize" for item in trajectory)
        trace = json.loads((config.run_dir / good["conversation"]).read_text(encoding="utf-8"))
        assert trace["messages"][-1]["tool_call_id"] == "call-submit_rules"
        assert by_id[rows[2]["id"]]["metrics"]["f1"] == 0

        recovering = True
        recovered = asyncio.run(pipeline.run(replace(config, resume=True)))
        assert worker_counts == [2, 1] and len(requests) == 7
        assert recovered["failed_count"] == 0 and recovered["rule_recall_score"] == pytest.approx(2 / 3)
        assert len(read_hashed_jsonl(result_path)[0]) == 4
        with pytest.raises(ValueError, match="Resume identity"):
            asyncio.run(pipeline.run(replace(config, resume=True, max_steps=4)))

    assert input_path.read_bytes() == before
    assert corpus_before == {path: file_hash(path) for path in corpus_before}
    original_results = result_path.read_bytes()
    monkeypatch.setattr(pipeline, "start_agent_workers", lambda *args: pytest.fail("Offline scoring started workers"))
    rescore = RecallConfig.from_env({
        "MODE": "score-only", "RESULTS_JSONL": str(result_path), "OUTPUT_DIR": str(tmp_path / "runs"),
        "RUN_ID": "rescore", "CORPUS_DIR": str(tmp_path / "no-corpus"), "GENERATOR_BASE_URL": "invalid",
    })
    assert asyncio.run(pipeline.run(rescore))["macro_f1"] == recovered["macro_f1"]
    assert result_path.read_bytes() == original_results


def test_dispatcher_validates_dataset_and_resolves_server_paths(tmp_path):
    default = RecallConfig.from_env({})
    project = BENCHMARK_ROOT / "RuleRecall"
    assert default.input_path == project / "input/rule_recall_latest.jsonl"
    assert default.corpus_dir == project / "input/vietnamese-legal-corpus"
    assert default.output_dir == project / "outputs"

    input_path = tmp_path / "fixture.jsonl"
    atomic_jsonl(input_path, [record("first")])
    root = Path(__file__).resolve().parents[2]
    env = {"MODE": "validate-only", "LIMIT": "1", "INPUT_JSONL": str(input_path),
           "OUTPUT_DIR": str(tmp_path / "runs"), "PYTHON_BIN": sys.executable, "RUN_ID": "smoke"}
    output = subprocess.check_output(["bash", str(root / "scripts/evaluate.sh"), "recall"],
                                     cwd=tmp_path, text=True, env=env)
    assert "input_validated" in output
    atomic_jsonl(input_path, [record("first"), {**record("second"), "expected_answer": "invalid"}])
    config = RecallConfig.from_env({**env, "RUN_ID": "invalid"})
    with pytest.raises(ValueError, match="fixture.jsonl:2: expected_answer"):
        asyncio.run(pipeline.run(config))
    assert not config.run_dir.exists()
