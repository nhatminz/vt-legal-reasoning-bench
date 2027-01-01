import gzip
import json
import pickle
import stat

import pytest

from e2e_evaluation.agent import FINALIZATION_INSTRUCTION, run_task as conclude
from rule_recall.agent import run_task as recall
from shared.evaluation.api import RequestFailure
from shared.legal_harness.chat import TOOLS, ChatClient, TokenCountError
from shared.legal_harness.context_management import (
    AuxiliaryModelError, ContextBudgetError, ContextController, estimate_tokens, parse_chunk_score, split_overlapping,
)
from shared.legal_harness.harness import ToolSession
from shared.legal_harness.session import conversation_log, dispatch_calls


class ScriptedChat(ChatClient):
    def __init__(self, respond, *, window=8192, key="EMPTY"):
        super().__init__("http://localhost/v1", "fixture", api_key=key, context_window=window,
                         max_tokens=512, reasoning_field="reasoning")
        self.respond = respond
        self.sent = []

    def count_tokens(self, messages, *, tools=()):
        return estimate_tokens({"messages": self.wire_messages(messages), "tools": tools}), self.context_window

    def complete(self, messages, *, tools, max_tokens, on_request):
        payload = {"messages": self.wire_messages(messages), "max_tokens": max_tokens}
        if tools:
            payload["tools"] = tools
        call = {"request_id": str(len(self.sent) + 1), "usage": {"total_tokens": 101},
                "finish_reason": "stop", "status_code": 200}
        on_request(payload, call)
        self.sent.append(payload)
        assistant = self.respond(payload, call)
        if "tool_calls" in assistant:
            call["finish_reason"] = "tool_calls"
        return assistant, [call]


def chat_message(content, *calls):
    message = {"role": "assistant", "content": content, "reasoning_content": "hidden reasoning"}
    if calls:
        message["tool_calls"] = list(calls)
    return message


def tool_call(name, arguments):
    return {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class Corpus:
    text = "Văn bản không trực tiếp liên quan.\n" * 550 + "\nĐiều 7. UNIQUE_RELEVANT_ARTICLE.\n"

    def get(self, rule_id):
        return {"rule_id": rule_id, "full_content": self.text}


def read_trajectory(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def test_chunk_offsets_overlap_and_reconstruct_unicode():
    document = "Điều 1. Quy định pháp luật.\n" * 90
    chunks = list(split_overlapping(document, 160))
    assert chunks[0][0] == 0 and chunks[-1][1] == len(document)
    assert all(chunk == document[start:end] and estimate_tokens(chunk) <= 160 for start, end, chunk in chunks)
    assert all(a[0] < b[0] < a[1] for a, b in zip(chunks, chunks[1:]))
    assert parse_chunk_score('{"score": 8, "reason": "Có căn cứ"}')["score"] == 8


@pytest.mark.parametrize("text", ['{"score":11,"reason":"x"}', '{"score":true,"reason":"x"}',
                                  '{"score":9,"score":2,"reason":"x"}', '{"score":4,"reason":" "}'])
def test_chunk_score_rejects_invalid_values(text):
    with pytest.raises(ValueError):
        parse_chunk_score(text)


@pytest.mark.parametrize(("runner", "expected", "last_step"), [(recall, "submitted", 3), (conclude, "answered", 2)])
def test_agents_use_scored_chunk_with_private_request_trace(tmp_path, runner, expected, last_step):
    trajectory_dir = tmp_path / "trajectories"
    trajectory_dir.mkdir()
    first_score = True
    agent_turns = 0
    selected = {}
    facts = "Tình tiết gốc chứa private-api-key của bài kiểm thử."

    def respond(payload, call):
        nonlocal agent_turns, first_score
        trajectory, = trajectory_dir.glob("*.jsonl.gz")
        # A complete compressed request row is on disk before calling the endpoint.
        assert read_trajectory(trajectory)[-1]["request_id"] == call["request_id"]
        messages = payload["messages"]
        if messages[0]["content"].startswith("Score ONE"):
            assert "tools" not in payload and payload["max_tokens"] == 256
            if first_score:
                first_score = False
                return chat_message("malformed")
            latest = "\n".join(message["content"] for message in messages[1:])
            return chat_message(json.dumps({"score": 10 if "UNIQUE_RELEVANT_ARTICLE" in latest else 1,
                                            "reason": "Điều khoản trong đoạn nguồn"}))
        agent_turns += 1
        assert payload["max_tokens"] == 512 and messages[1]["content"] == facts
        if agent_turns == 1:
            return chat_message("", tool_call("get_legal_rule", {"rule_id": "law"}))
        selected.update(json.loads(messages[3]["content"]))
        assert messages[2]["reasoning"] == "hidden reasoning"
        if runner is conclude:
            assert "tools" not in payload
            assert messages[-1] == {"role": "user", "content": FINALIZATION_INSTRUCTION}
            return chat_message("Kết luận tư pháp.")
        assert "tools" in payload
        return chat_message("", tool_call("submit_rules", {"rule_ids": ["Điều 7 Luật Mẫu 2020"]}))

    agent = ScriptedChat(respond, key="private-api-key")
    result = runner(facts, Corpus(), agent, skill="Legal task", workspace_root=tmp_path / "workspaces",
                    max_steps=last_step, context_window=8192, score_max_tokens=256, compaction_max_tokens=256,
                    trajectory_root=trajectory_dir, sample_id="sample", save_reasoning=False)
    assert result["status"] == expected
    assert selected["partial_document"] and "UNIQUE_RELEVANT_ARTICLE" in selected["full_content"]
    start, end = selected["character_span"]
    assert selected["full_content"] == Corpus.text[start:end]
    assert "Score ONE" not in json.dumps(result["conversation"]["messages"])
    scoring, = result["conversation"]["document_scoring"]
    assert len(scoring["scores"]) > 1 and scoring["selected_chunk"] == selected["selected_chunk"]
    assert scoring["scores"][scoring["selected_chunk"]]["score"] == 10
    assert result["metrics"]["llm_steps"] == 2
    assert result["metrics"]["chunk_scoring_calls"] == len(scoring["scores"]) + 1
    assert result["metrics"]["token_usage"]["total_tokens"] == 101 * result["metrics"]["llm_requests"]
    assert result["metrics"]["llm_requests"] == len(agent.sent)

    path = tmp_path / result["trajectory"]
    rows = read_trajectory(path)
    assert rows[0]["kind"] == rows[-1]["kind"] == "agent"
    assert all(row["token_count_source"] == "vllm_tokenize" and row["prompt_tokens"] > 0 for row in rows)
    assert sum(row["kind"] == "chunk_scoring_retry" for row in rows) == 1
    assert {row["id"] for row in rows} == {"sample"}
    assert len(rows) == len(agent.sent)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    trace_text = json.dumps(rows)
    assert "private-api-key" not in trace_text and "hidden reasoning" not in trace_text
    assert "reasoning" not in rows[-1]["wire_messages"][2]


def test_compaction_keeps_original_transcript_and_preserves_final_instruction():
    def respond(payload, _):
        if payload["messages"][0]["content"].startswith("Summarize"):
            assert "tools" not in payload
            return chat_message("Đã đọc nguồn. Cần hoàn tất kết luận.")
        assert payload["messages"][-1]["content"] == FINALIZATION_INSTRUCTION
        assert payload["messages"][1]["content"] == "Tình tiết gốc"
        assert "Working memory" in payload["messages"][2]["content"]
        assert "tools" not in payload
        return chat_message("Kết luận.")

    agent = ScriptedChat(respond)
    initial = [{"role": "system", "content": "Hướng dẫn"}, {"role": "user", "content": "Tình tiết gốc"}]
    context = ContextController(agent, initial, TOOLS, context_window=8192, compaction_max_tokens=256)
    context.append(chat_message("", tool_call("read_file", {"path": "notes.txt"})))
    observation = {"content": "Thông tin trong hồ sơ.\n" * 1000}
    context.append_tool_result("read_file", observation)
    suffix = {"role": "user", "content": FINALIZATION_INSTRUCTION}
    response, _ = context.agent_call(2, tools=[], suffix=(suffix,))
    assert response["content"] == "Kết luận."
    assert json.loads(context.audit[3]["content"]) == observation
    assert context.audit[-1] == suffix and context.audit.count(suffix) == 1
    assert context.compactions[0]["before_tokens"] > context.compactions[0]["after_tokens"]


@pytest.mark.parametrize("shared", [False, True], ids=["private", "shared"])
def test_r_document_chunk_keeps_source_in_audit_and_uses_only_selected_chunk(tmp_path, shared):
    r_agent = ScriptedChat(lambda *_: chat_message('{"score": 8, "reason": "Có liên quan"}'))
    a_agent = ScriptedChat(lambda *_: pytest.fail("A must not score the document"))
    context = ContextController(r_agent, [{"role": "system", "content": "Hướng dẫn"},
                                {"role": "user", "content": "Vụ việc"}], TOOLS,
                                context_window=8192, score_max_tokens=256)
    context.enter_irac_stage("R", r_agent, "Tìm căn cứ.", context_id=None if shared else "R",
                             handoffs=None if shared else {"I": "Vấn đề"})
    call = tool_call("get_legal_rule", {"rule_id": "law"})
    context.append(chat_message("", call))
    trace = []
    session = ToolSession(Corpus(), tmp_path, "fixture")
    dispatch_calls(session, [call], 2, (), trace, context, allowed_tools={"get_legal_rule"})
    [record] = trace
    assert record["observation"]["partial_document"] and record["source_observation"]["full_content"] == Corpus.text
    r_tool_message = context.active[-1]

    context.enter_irac_stage("A", a_agent, "Áp dụng.", context_id=None if shared else 2,
                             handoffs=None if shared else {"R": "Bản bàn giao"})
    if shared:
        assert context.active[-1] == r_tool_message
        assert json.loads(context.active[-1]["content"])["full_content"] != Corpus.text
    else:
        assert len(context.active) == 2 and "Bản bàn giao" in context.active[1]["content"]
        assert not context.selected_chunk_pending
    context.enter_irac_stage("R", r_agent, "Xác minh thêm.", context_id=None if shared else "R",
                             handoffs=None if shared else {"I": "Vấn đề"})
    assert context.active[-1] == r_tool_message and context.selected_chunk_pending
    audit = conversation_log(context, trace)
    indices = audit["shared_stage_message_indices" if shared else "private_stage_message_indices"]["R"]
    assert audit["messages"][indices[-1]] == r_tool_message
    assert audit["tool_trace"][0]["source_observation"]["full_content"] == Corpus.text


def test_shared_stage_uses_destination_budget_and_filters_cross_model_reasoning():
    def respond(payload, _):
        messages = payload["messages"]
        assert "hidden reasoning" not in json.dumps(messages)
        if messages[0]["content"].startswith("Summarize"):
            assert "verbatim legal passages" in messages[0]["content"]
            return chat_message("Điều 7. Văn bản đang có hiệu lực.")
        assert messages[1]["content"] == "Tình tiết gốc"
        assert "Điều 7. Văn bản đang có hiệu lực." in messages[2]["content"]
        assert payload["max_tokens"] == 768
        return chat_message("Áp dụng quy định.")

    r_agent = ScriptedChat(lambda *_: pytest.fail("R has already finished"), window=16384)
    same_model = ScriptedChat(lambda *_: pytest.fail("this model is used for context switching only"), window=16384)
    a_agent = ScriptedChat(respond, window=4096)
    a_agent.model, a_agent.max_tokens = "application-model", 768
    messages = [{"role": "system", "content": "Hướng dẫn"}, {"role": "user", "content": "Tình tiết gốc"}]
    context = ContextController(r_agent, messages, TOOLS, context_window=16384, compaction_max_tokens=256)
    context.enter_irac_stage("R", r_agent, "Tìm căn cứ.")
    call = tool_call("get_legal_rule", {"rule_id": "7"})
    context.append(chat_message("", call))
    observation = {"rule_id": "7", "full_content": "Điều 7.\n" + "Relevant legal basis.\n" * 450}
    context.append_tool_result("get_legal_rule", observation)
    context.append(chat_message("Đã đọc."))

    context.enter_irac_stage("A", same_model, "Áp dụng.")
    assert "hidden reasoning" in json.dumps(same_model.wire_messages(context.active))
    context.enter_irac_stage("A", a_agent, "Áp dụng.")
    assert json.loads(context.active[3]["content"]) == observation
    assert not context.compactions
    response, request = context.agent_call(3, tools=[])
    assert response["content"] == "Áp dụng quy định." and request["model"] == a_agent.model
    assert context.compactions[0]["irac_stage"] == "A"
    assert context.compactions[0]["before_tokens"] > context.compactions[0]["after_tokens"]
    assert json.loads(context.audit[3]["content"]) == observation
    assert context.audit[2]["reasoning_content"] == "hidden reasoning"


@pytest.mark.parametrize("exhausted", [False, True])
def test_truncated_compaction_gets_one_repair_with_more_output_space(exhausted):
    def respond(payload, call):
        prompt = payload["messages"][0]["content"]
        if prompt.startswith("Summarize"):
            if exhausted or "previous attempt" not in prompt:
                call["finish_reason"] = "length"
                call["usage"] = {"completion_tokens": payload["max_tokens"]}
                return chat_message("")
            return chat_message("Nguồn đã đọc. Còn kết luận.")
        return chat_message("Kết luận.")

    agent = ScriptedChat(respond)
    initial = [{"role": "system", "content": "Hướng dẫn"}, {"role": "user", "content": "Tình tiết gốc"}]
    context = ContextController(agent, initial, TOOLS, context_window=8192, compaction_max_tokens=256)
    context.append(chat_message("Thông tin trong hồ sơ.\n" * 1000))
    if exhausted:
        with pytest.raises(AuxiliaryModelError, match="compaction_repair.*finish_reason=length"):
            context.agent_call(2, tools=[])
        assert len(context.requests) == 2 and not context.compactions
    else:
        response, _ = context.agent_call(2, tools=[])
        assert context.compactions and response["content"] == "Kết luận."
    first, retry = context.requests[:2]
    assert first["usage"] == {"completion_tokens": 256} and first["finish_reason"] == "length"
    assert retry["kind"] == "compaction_repair" and retry["repair_reason"] == "truncated_compaction"
    assert agent.sent[1]["max_tokens"] == 512


def test_request_failure_preserves_details_across_pickle_round_trip():
    failure = RequestFailure("http_error", "HTTP 503 (embedding unavailable)", [{"status_code": 503}],
                             failure_type="model")
    restored = pickle.loads(pickle.dumps(failure))
    assert isinstance(restored, RequestFailure) and str(restored) == str(failure)
    assert (restored.kind, restored.calls, restored.failure_type) == (failure.kind, failure.calls, failure.failure_type)


def test_server_context_rejection_retries_agent_with_compacted_history():
    agent_requests = 0

    def respond(payload, call):
        nonlocal agent_requests
        if payload["messages"][0]["content"].startswith("Summarize"):
            return chat_message("Đã kiểm tra điều kiện pháp lý.")
        agent_requests += 1
        if agent_requests == 1:
            call.update(status_code=400, error_type="context_overflow")
            raise RequestFailure("context_overflow", "server rejected input", [call])
        assert "Working memory" in payload["messages"][2]["content"]
        return chat_message("Kết quả")

    initial = [{"role": "system", "content": "Hướng dẫn"}, {"role": "user", "content": "Vụ việc"}]
    context = ContextController(ScriptedChat(respond), initial, TOOLS, context_window=8192, compaction_max_tokens=256)
    context.append(chat_message("", tool_call("search_legal_rules", {"query": "Luật"})))
    context.append_tool_result("search_legal_rules", {"results": [{"id": "fixture" * 40}]})
    response, _ = context.agent_call(2, tools=TOOLS)
    assert response["content"] == "Kết quả"
    assert [item["kind"] for item in context.requests] == ["agent", "compaction", "agent_retry"]


def test_server_context_rejection_splits_scoring_chunk_and_preserves_offsets():
    rejected = 0

    def respond(payload, call):
        nonlocal rejected
        prompt = payload["messages"][-1]["content"]
        chunk = prompt.split("(document law, chars ", 1)[1].split("\n", 1)[1]
        if len(chunk) > 2600:
            rejected += 1
            call.update(status_code=400, error_type="context_overflow")
            raise RequestFailure("context_overflow", "server rejected chunk", [call])
        return chat_message(json.dumps({"score": 10 if "UNIQUE_RELEVANT_ARTICLE" in chunk else 1, "reason": "Điều 7"}))

    initial = [{"role": "system", "content": "Hướng dẫn"}, {"role": "user", "content": "Vụ việc"}]
    context = ContextController(ScriptedChat(respond), initial, TOOLS, context_window=8192, score_max_tokens=256)
    context.append(chat_message("", tool_call("get_legal_rule", {"rule_id": "law"})))
    result = context.score_large_document(Corpus().get("law"), step=1, call_id="get_legal_rule")
    assert rejected
    start, end = result["character_span"]
    assert result["full_content"] == Corpus.text[start:end] and "UNIQUE_RELEVANT_ARTICLE" in result["full_content"]
    scores = context.document_scoring[0]["scores"]
    assert scores[0]["start"] == 0 and scores[-1]["end"] == len(Corpus.text)
    assert sum("error_type" in item for item in context.requests) == rejected


def test_unavailable_context_uses_server_validation_and_full_document():
    agent = ScriptedChat(lambda *_: pytest.fail("unexpected auxiliary request"), window=None)
    initial = [{"role": "system", "content": "Hướng dẫn"}, {"role": "user", "content": "Vụ việc"}]
    context = ContextController(agent, initial, TOOLS, context_window=None)
    document = Corpus().get("law")
    assert context.score_large_document(document, step=1, call_id="get_legal_rule") is document
    assert context.requests == []


def test_exact_count_and_tokenizer_window_govern_prompt_acceptance():
    class CountingChat(ScriptedChat):
        def count_tokens(self, messages, *, tools=()):
            return 4700, 5000

    initial = [{"role": "system", "content": "Short instructions"}, {"role": "user", "content": "Short case"}]
    agent = CountingChat(lambda *_: pytest.fail("prompt cannot fit"))
    context = ContextController(agent, initial, TOOLS, context_window=8192)
    with pytest.raises(ContextBudgetError, match="exceeds the context budget"):
        context.agent_call(1, tools=TOOLS)
    assert context.window == 5000


def test_tokenizer_rejections_can_trigger_splitting_or_sample_failure(tmp_path):
    class CountingChat(ScriptedChat):
        def count_tokens(self, messages, *, tools=()):
            if any("UNIQUE_RELEVANT_ARTICLE" in message["content"] and len(message["content"]) > 10000
                   for message in messages):
                raise TokenCountError("HTTP 413", overflow=True)
            return super().count_tokens(messages, tools=tools)

    def respond(payload, _):
        chunk = payload["messages"][-1]["content"]
        return chat_message(json.dumps({"score": 9 if "UNIQUE_RELEVANT_ARTICLE" in chunk else 1, "reason": "Điều 7"}))

    initial = [{"role": "system", "content": "Hướng dẫn"}, {"role": "user", "content": "Vụ việc"}]
    context = ContextController(CountingChat(respond), initial, TOOLS, context_window=8192, score_max_tokens=256)
    context.append(chat_message("", tool_call("get_legal_rule", {"rule_id": "law"})))
    selected = context.score_large_document(Corpus().get("law"), step=1, call_id="get_legal_rule")
    assert selected["partial_document"] and "UNIQUE_RELEVANT_ARTICLE" in selected["full_content"]

    class Unavailable(ScriptedChat):
        def count_tokens(self, messages, *, tools=()):
            raise TokenCountError("HTTP 503")

    agent = Unavailable(lambda *_: pytest.fail("missing token count"))
    result = recall("Vụ việc", Corpus(), agent, skill="Hướng dẫn", workspace_root=tmp_path / "workspaces",
                    max_steps=3, context_window=8192)
    assert (result["status"], result["failure_type"], result["calls"]) == ("token_count_error", "technical", [])


def test_auxiliary_failure_records_a_complete_tool_exchange(tmp_path):
    def respond(payload, _):
        if payload["messages"][0]["content"].startswith("Score ONE"):
            return chat_message("invalid")
        return chat_message("", tool_call("get_legal_rule", {"rule_id": "law"}),
                            tool_call("create_file", {"path": "skipped.txt", "content": "skip"}))

    result = recall("Vụ việc", Corpus(), ScriptedChat(respond), skill="Hướng dẫn",
                    workspace_root=tmp_path / "workspaces", max_steps=3, context_window=8192,
                    score_max_tokens=256)
    assert result["status"] == "auxiliary_error" and result["failure_type"] == "technical"
    assert result["metrics"]["llm_steps"] == 1 and result["metrics"]["chunk_scoring_calls"] == 2
    assert [message["tool_call_id"] for message in result["conversation"]["messages"][-2:]] == [
        "get_legal_rule", "create_file",
    ]
    assert not list(tmp_path.rglob("skipped.txt"))
    assert "trajectory" not in result
