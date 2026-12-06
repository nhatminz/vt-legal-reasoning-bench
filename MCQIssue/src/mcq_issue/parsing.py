from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass

from shared.evaluation.storage import strict_json

PARSER_VERSION = "1"
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})
NON_ANSWER_FINISH_REASONS = frozenset({"content_filter", "tool_calls", "function_call"})

_LABEL = re.compile(r"[A-Za-z]")
_LABEL_LIST = re.compile(r"[A-Za-z](?:\s*[,;|/]\s*[A-Za-z])*")
_MARKER = re.compile(r"(?:Final answer|Answer|Đáp án cuối cùng|Đáp án)[ \t]*:[ \t]*(.*)", re.IGNORECASE)
_TRACE = re.compile(r"<(/?)(think|analysis|reasoning)>", re.IGNORECASE)
_FENCE = re.compile(r"(`{3,}|~{3,})(.*)")


@dataclass(frozen=True)
class ParseResult:
    parse_status: str
    parsing_strategy: str | None = None
    predicted_answers: tuple[str, ...] = ()
    duplicate_labels: tuple[str, ...] = ()
    parse_error: str | None = None


def _result(labels, strategy: str, valid_labels: Collection[str]) -> ParseResult:
    if not isinstance(labels, list):
        return _error("answer must be an array of labels", strategy)
    seen, duplicates = set(), set()
    invalid = None
    for label in labels:
        if not isinstance(label, str) or not _LABEL.fullmatch(label.strip()):
            invalid = invalid or "answer contains a value that is not a single letter label"
            continue
        label = label.strip().upper()
        if label not in valid_labels:
            invalid = invalid or f"option label {label!r} does not exist for this sample"
        if label in seen:
            duplicates.add(label)
        seen.add(label)
    if invalid:
        return ParseResult("parse_error", strategy, duplicate_labels=tuple(sorted(duplicates)), parse_error=invalid)
    status = "parsed" if seen else "empty_prediction"
    return ParseResult(status, strategy, tuple(sorted(seen)), tuple(sorted(duplicates)))


def _error(message: str, strategy: str | None = None) -> ParseResult:
    return ParseResult("parse_error", strategy, parse_error=message)


def _candidate(text: str, valid_labels: Collection[str], strategy: str | None = None) -> ParseResult | None:
    text = text.strip()
    if text.startswith(("{", "[")):
        strategy = strategy or ("json_object" if text.startswith("{") else "json_array")
        try:
            value = strict_json(text)
        except (ValueError, RecursionError):
            return _error("invalid JSON answer", strategy)
        if isinstance(value, dict):
            if "answer" not in value:
                return _error("JSON object has no answer field", strategy)
            value = value["answer"]
        return _result(value, strategy, valid_labels)
    if _LABEL_LIST.fullmatch(text):
        labels = re.split(r"[,;|/]", text)
        return _result(labels, strategy or ("single_label" if len(labels) == 1 else "delimited_labels"), valid_labels)
    return None


def _without_reasoning(text: str) -> str:
    parts, stack = [], []
    end = 0
    for tag in _TRACE.finditer(text):
        if not stack:
            parts.append(text[end:tag.start()])
        name = tag[2].lower()
        if not tag[1]:
            stack.append(name)
        elif not stack or stack.pop() != name:
            raise ValueError("unbalanced reasoning tags")
        if not stack:
            parts.append("\n")
        end = tag.end()
    if stack:
        raise ValueError("unclosed reasoning block")
    return "".join(parts) + text[end:]


def _blocks(text: str):
    """Yield prose lines and fenced blocks without exposing their inner lines as prose."""
    lines = iter(text.splitlines())
    for line in lines:
        opening = _FENCE.fullmatch(line.strip())
        if not opening:
            if line.strip():
                yield "line", line.strip()
            continue
        delimiter, language = opening.groups()
        content = []
        for inner in lines:
            if re.fullmatch(re.escape(delimiter[0]) + "{" + str(len(delimiter)) + ",}", inner.strip()):
                kind = "json_fence" if language.strip().lower() in {"", "json"} else "other_fence"
                yield kind, "\n".join(content).strip()
                break
            content.append(inner)
        else:
            raise ValueError("unclosed Markdown code fence")


def parse_answer(content: str | None, valid_labels: Collection[str], finish_reason: str | None = None) -> ParseResult:
    if finish_reason in TRUNCATED_FINISH_REASONS:
        return ParseResult("output_budget_failure", parse_error="completion reached the output token budget")
    if finish_reason in NON_ANSWER_FINISH_REASONS:
        return _error(f"completion ended with {finish_reason} without a final answer")
    if content is None or not content.strip():
        return _error("missing final message.content")

    direct = _candidate(content, valid_labels)
    if direct is not None and direct.parse_status != "parse_error":
        return direct
    try:
        text = _without_reasoning(content)
        blocks = list(_blocks(text))
    except ValueError as exc:
        return _error(str(exc))

    direct = _candidate(text, valid_labels)
    if direct is not None and (direct.parse_status != "parse_error" or len(blocks) <= 1):
        return direct
    if len(blocks) == 1 and blocks[0][0] == "json_fence":
        body = blocks[0][1]
        if not body.startswith(("{", "[")):
            return _error("Markdown code fence must contain a JSON answer", "markdown_json")
        return _candidate(body, valid_labels, "markdown_json")

    candidates = []
    for index, (kind, body) in enumerate(blocks):
        marker = _MARKER.fullmatch(body) if kind == "line" else None
        if marker:
            result = _candidate(marker[1], valid_labels, "conclusion_marker")
            candidates.append((index, result or _error("invalid conclusion marker value", "conclusion_marker")))
        elif kind == "line" or (kind == "json_fence" and body.startswith(("{", "["))):
            result = _candidate(body, valid_labels)
            if result is not None:
                candidates.append((index, result))

    markers = [result for _, result in candidates if result.parsing_strategy == "conclusion_marker"]
    if markers and candidates[-1][0] == len(blocks) - 1:
        if any(result.parse_status == "parse_error" for _, result in candidates):
            if len(candidates) == 1:
                return markers[0]
            return _error("response contains an invalid or ambiguous final answer", "conclusion_marker")
        prediction = markers[0].predicted_answers
        if any(result.predicted_answers != prediction for _, result in candidates):
            return _error("response contains conflicting final answers", "conclusion_marker")
        duplicates = {label for _, result in candidates for label in result.duplicate_labels}
        return ParseResult(markers[0].parse_status, "conclusion_marker", prediction, tuple(sorted(duplicates)))
    return direct or _error("no unique final answer in a supported format")
