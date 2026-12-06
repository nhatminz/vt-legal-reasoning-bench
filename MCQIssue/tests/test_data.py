import json
import re

import pytest

from mcq_issue.data import read_dataset


def record(**fields):
    return {
        "id": "case-1", "category": "Civil", "muc_do": "de", "question": " Tình tiết? ",
        "options": {"D": " D nguyên văn ", "A": "A nguyên văn"}, "answer": ["D"], "num_correct": 1,
        **fields,
    }


def test_variable_option_and_answer_counts(tmp_path):
    path = tmp_path / "input.jsonl"
    rows = []
    for count in range(1, 7):
        labels = list("ABCDEFGH")[:count + 2]
        rows.append(record(id=f"case-{count}", options={label: f"Lựa chọn {label}" for label in labels},
                           answer=labels[:count], num_correct=count))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    samples, digest = read_dataset(path, 6)
    assert len(samples) == 6 and len(digest) == 64
    assert [len(sample.options) for sample in samples.values()] == list(range(3, 9))
    assert [sample.num_correct for sample in samples.values()] == list(range(1, 7))


def test_validation_preserves_payload_and_ignores_extra_metadata(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(record(extra="gold"), ensure_ascii=False), encoding="utf-8")
    original = path.read_bytes()
    samples, _ = read_dataset(path, 1)
    sample = samples["case-1"]
    payload = json.loads(sample.user_payload)
    assert list(payload) == ["question", "options"] and list(payload["options"]) == ["D", "A"]
    assert payload == {"question": " Tình tiết? ", "options": {"D": " D nguyên văn ", "A": "A nguyên văn"}}
    assert path.read_bytes() == original


@pytest.mark.parametrize(("value", "error"), [
    (record(id=3), "id must be"), (record(category=""), "category must be"),
    (record(muc_do=[]), "muc_do must be"), (record(question=" \t"), "question must be"),
    (record(options=[]), "options must be"), (record(options={"A": " "}), "options.A must be"),
    (record(options={"a": "Text"}), "invalid option label"),
    (record(answer=[]), "answer must be"), (record(answer="D"), "answer must be"),
    (record(answer=["Z"]), "labels present"), (record(answer=[{}]), "labels present"),
    (record(answer=["D", "D"], num_correct=2), "duplicate labels"),
    (record(num_correct=True), "num_correct"), (record(num_correct=1.0), "num_correct"),
    (record(num_correct=2), "num_correct"), ({"id": "missing"}, "missing fields"),
])
def test_invalid_fields_have_line_and_id(tmp_path, value, error):
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"input\.jsonl:1 \(id=.*\): .*{re.escape(error)}"):
        read_dataset(path, 1)


@pytest.mark.parametrize(("raw", "error"), [
    (b'{broken}\n', "Expecting property name"), (b'\n', "Expecting value"), (b'[]\n', "expected a JSON object"),
    (b'{"id": "x", "id": "y"}\n', "duplicate JSON key 'id'"),
    (b'{"options": {"A": "x", "A": "y"}}\n', "duplicate JSON key 'A'"),
    (b'{"num_correct": NaN}\n', "invalid JSON constant"), (b'\xff\n', "utf-8"),
])
def test_invalid_json_is_reported_without_rewriting(tmp_path, raw, error):
    path = tmp_path / "input.jsonl"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=fr"input.jsonl:1: .*{error}"):
        read_dataset(path, 1)
    assert path.read_bytes() == raw


def test_duplicate_id_and_expected_count(tmp_path):
    path = tmp_path / "input.jsonl"
    line = json.dumps(record()) + "\n"
    path.write_text(line * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="input.jsonl:2 .*duplicate sample ID"):
        read_dataset(path, 2)
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="found 1 records; EXPECTED_COUNT=2"):
        read_dataset(path, 2)
    assert len(read_dataset(path, 1)[0]) == 1
