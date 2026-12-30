import json

import pytest

from mcq_issue.data import read_dataset
from mcq_issue.parsing import parse_answer
from mcq_issue.scoring import aggregate, evaluate


@pytest.mark.parametrize(("content", "strategy", "answers"), [
    ('{"answer": [" c ", "a"], "other": 1}', "json_object", ("A", "C")),
    ('```JSON\n{\n"answer": ["C", "A"]\n}\n```', "markdown_json", ("A", "C")),
    ('~~~\n["C", "A"]\n~~~', "markdown_json", ("A", "C")),
    ('["c", "A"]', "json_array", ("A", "C")), (" b ", "single_label", ("B",)),
    ("A, c ; E", "delimited_labels", ("A", "C", "E")),
    ("Đáp án: A, C", "conclusion_marker", ("A", "C")),
    ('Lập luận xem xét B.\nAnswer: ["C", "A"]', "conclusion_marker", ("A", "C")),
    ("Answer: A, C\nĐáp án cuối cùng: C, A", "conclusion_marker", ("A", "C")),
    ("<think>Answer: B\n<analysis>Answer: E</analysis></think>\nAnswer: A", "conclusion_marker", ("A",)),
    ("```text\nAnswer: B\n```\nAnswer: A", "conclusion_marker", ("A",)),
    ('Phương án B chưa đủ căn cứ.\n{"answer": ["A", "C"]}', "json_object", ("A", "C")),
    ('Phân tích xong. {"answer": ["A", "C"]}', "json_object", ("A", "C")),
    ('Phân tích A và C.\n{\n  "answer": [\n    "C",\n    "A"\n  ],\n  "note": "Dấu ngoặc } và [ trong chuỗi"\n}',
     "json_object", ("A", "C")),
    ('Phân tích A và C.\n```json\n{\n  "answer": ["A", "C"]\n}\n```\n', "markdown_json", ("A", "C")),
    ('Phân tích A và C.\n~~~\n["C", "A"]\n~~~', "markdown_json", ("A", "C")),
    ('Phân tích A và C.\nĐáp án:\n```json\n{"answer": ["A", "C"]}\n```', "markdown_json", ("A", "C")),
    ('Đáp án cuối cùng: {\n"answer": ["A", "C"]\n}', "conclusion_marker", ("A", "C")),
    ('<think>\n{"answer": ["B"]}\n</think>\n{"answer": ["A", "C"]}', "json_object", ("A", "C")),
    ('Bản nháp.\n{"answer": ["B"]}\n</think>\nGiải thích.\n{"answer": ["A", "C"]}', "json_object", ("A", "C")),
    ('Lập luận.</THINK>\nGiải thích.\n```json\n{\n"answer": ["C", "A"]\n}\n```', "markdown_json", ("A", "C")),
    ("</think>Answer: A", "conclusion_marker", ("A",)),
    ('Answer: C, A\n{\n"answer": ["A", "C"]\n}', "conclusion_marker", ("A", "C")),
])
def test_supported_formats(content, strategy, answers):
    result = parse_answer(content, "ABCDE")
    assert result.parse_status == "parsed" and result.parsing_strategy == strategy
    assert result.predicted_answers == answers


@pytest.mark.parametrize("content", [
    None, "  ", "A is probably correct and B may be considered", "The choices were A and B.",
    '{"answer": ["A", "H"]}', "A, H", '["A", 3]', '{"answer": "A"}', '{"result": ["A"]}',
    '{"answer": ["A"], "answer": ["C"]}', '{"answer": ["A"]',
    "Answer: A\nAnswer: C", 'Answer: A\n{"answer": ["C"]}',
    '```json\n["C"]\n```\nAnswer: A', 'Answer: A\nAnswer: C or E',
    'A\nC', 'Answer: A\nStill considering whether C is correct.',
    '<think>Answer: A</think>', '<think>Answer: A', 'Nháp.</think></think>Answer: A',
    '</analysis>Answer: A', '<analysis>Nháp.</think>Answer: A', 'Answer: A</think>',
    'Nháp.</think>\nAnswer: B\n{"answer": ["A"]}',
    'Nháp.</think>\n{"answer":["Z"]}', 'Nháp.</think>\n{"answer":["A"]',
    'Nháp.</think>\n{"answer":["A"], "answer":["C"]}',
    '```text\nAnswer: A\n```', '```json\n{"answer": ["A"]}',
    'Lập luận\n{"answer": ["A", "C"]}\nVẫn đang xem xét B.',
    'Ví dụ về định dạng: {"answer": ["A", "C"]}',
    'Lập luận\n{"answer": ["A"]}\n```json\n{"answer": ["C"]}\n```',
    'Lập luận\n```json\n{"answer": ["A"]}\n```\n{\n"answer": ["C"]\n}',
    'Lập luận\n{"answer": ["A"], "answer": ["C"]}',
    'Lập luận\n{"answer": ["A", "Z"]}',
    'Lập luận\n{\n  "answer": ["A", "C"]',
    'Lập luận\n{"draft":\n{"answer": ["A", "C"]}',
    'Lập luận\n```json\n{"answer": ["A", "C"]}\n',
    'Lập luận\n<analysis>\n{"answer": ["A", "C"]}\n</analysis>',
    'Lập luận\n```text\n{"answer": ["A", "C"]}\n```',
])
def test_rejects_invalid_or_ambiguous_outputs(content):
    result = parse_answer(content, "ABCDE")
    assert result.parse_status == "parse_error" and result.parse_error
    assert not result.predicted_answers


def test_duplicate_empty_and_budget_statuses():
    parsed = parse_answer('{"answer":["c", "A", "a", "C"]}', "ABC")
    assert parsed.predicted_answers == ("A", "C") and parsed.duplicate_labels == ("A", "C")
    invalid = parse_answer('{"answer":["A", "a", "Z"]}', "ABC")
    assert invalid.parse_status == "parse_error" and invalid.duplicate_labels == ("A",)
    for content in ('{"answer":[]}', '[]', 'Answer: []'):
        assert parse_answer(content, "ABC").parse_status == "empty_prediction"
    truncated = parse_answer('{"answer":["A"]}', "ABC", "length")
    assert truncated.parse_status == "output_budget_failure" and truncated.predicted_answers == ()


@pytest.mark.parametrize("prefix", ["", "Đây là reasoning.\n</think>\n"])
def test_terminal_json_applies_label_validation_and_finish_status(prefix):
    content = prefix + 'Phân tích.\n{"answer": ["c", "A", "a"]}'
    result = parse_answer(content, "ABC", "stop")
    assert result.predicted_answers == ("A", "C") and result.duplicate_labels == ("A",)
    invalid = parse_answer(content, "AB", "stop")
    assert invalid.parse_status == "parse_error" and invalid.duplicate_labels == ("A",)
    assert parse_answer('Phân tích.\n{"answer": []}', "ABC").parse_status == "empty_prediction"
    for finish in ("length", "max_tokens", "max_output_tokens"):
        truncated = parse_answer(content, "ABC", finish)
        assert truncated.parse_status == "output_budget_failure" and truncated.predicted_answers == ()


@pytest.mark.parametrize(("content", "expected"), [
    ('["A", "C"]', (2, 0, 0, 1, 1, 1, 1)),
    ('["a", "A", "C"]', (2, 0, 0, 1, 1, 1, 1)),
    ('A', (1, 0, 1, 1, 0.5, 2 / 3, 0)),
    ('A, C, E', (2, 1, 0, 2 / 3, 1, 0.8, 0)),
    ('B', (0, 1, 2, 0, 0, 0, 0)),
    ('[]', (0, 0, 2, 0, 0, 0, 0)),
    ('A, H', (0, 0, 2, 0, 0, 0, 0)),
])
def test_set_metrics(content, expected, tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text(json.dumps({
        "id": "case", "category": "Civil", "muc_do": "de", "question": "Q",
        "options": {label: label for label in "ABCDE"}, "answer": ["C", "A"], "num_correct": 2,
    }), encoding="utf-8")
    samples, _ = read_dataset(path, 1)
    result = evaluate(samples["case"], {
        "raw_final_response": content, "finish_reason": "stop", "model": "mock", "generation_sha256": "hash",
        "request_id": "r1", "retry_count": 0, "latency_seconds": 1, "usage": {},
    })
    assert tuple(result[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1", "exact_match")) == expected


def test_aggregate_with_zero_coverage():
    metrics = aggregate([], 3)
    assert metrics["issue_score"] is None and metrics["macro_f1"] is None
    assert metrics["score_denominator"] == 0 and metrics["score_coverage"] == 0 and not metrics["score_complete"]
