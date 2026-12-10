"""Deterministic, lossless indexing of passages in a generator answer."""

from __future__ import annotations

import re
from dataclasses import dataclass

_MARKDOWN_LINE = re.compile(r"^\s*(?:[#>|]|[-*+]\s|\d+[.)]\s)")
_SENTENCE_END = re.compile(r"""[.!?…]+["'”’)\]]*(?:[ \t]+|$)""")
_MAX_CHARS = 1200


@dataclass(frozen=True)
class Passage:
    start: int
    end: int
    text: str


def _sentence_ends(line: str):
    for match in _SENTENCE_END.finditer(line):
        if match.end() == len(line):
            continue
        # Keep common abbreviations and initials attached to their next word.
        prefix = line[max(0, match.start() - 8):match.start()]
        if match.group().startswith(".") and re.search(r"(?:^|\W)(?:[A-ZĐ]|TP|TS|ThS|PGS|BS|Mr|Ms)$", prefix):
            continue
        yield match.end()


def _limit_span(answer: str, start: int, end: int):
    while end - start > _MAX_CHARS:
        limit = start + _MAX_CHARS
        cut = next((i + 1 for i in range(limit - 1, start + _MAX_CHARS // 2 - 1, -1)
                    if answer[i].isspace()), limit)
        yield start, cut
        start = cut
    yield start, end


def index_evidence(answer: str) -> dict[str, Passage]:
    """Index consecutive character ranges, preserving every character of the answer."""
    ranges = []
    position = 0
    pending = 0
    for line in answer.splitlines(keepends=True):
        start = position
        position += len(line)
        if not line.strip():
            continue
        body = line.rstrip("\r\n")
        boundaries = () if _MARKDOWN_LINE.match(body) or "|" in body else _sentence_ends(body)
        for end in (*boundaries, len(line)):
            stop = start + end
            if answer[pending:stop].strip():
                ranges.extend(_limit_span(answer, pending, stop))
                pending = stop
    if pending < len(answer):
        if ranges:
            ranges[-1] = (ranges[-1][0], len(answer))
        else:
            ranges.append((0, len(answer)))
    return {f"E{number}": Passage(start, end, answer[start:end])
            for number, (start, end) in enumerate(ranges, 1)}
