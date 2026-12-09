"""Match Judge evidence to a continuous span in the original model answer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from unicodedata import combining, normalize

_DOUBLE_QUOTES = str.maketrans({char: '"' for char in "“”„‟«»＂"})
# Omit only balanced inline formatting. Keep list markers, links, escapes and punctuation.
_INLINE_MARKDOWN = re.compile(
    r"(?<![\w\\*_`])(?:`(?P<code>[^\s`][^`\r\n]*?)`|"
    r"(?P<marker>\*\*|__|\*|_)(?P<emphasis>[^\s*_`][^*_`\r\n]*?)(?P=marker))(?![\w*_`])"
)


def _nfc_with_offsets(source: str) -> tuple[str, list[tuple[int, int]]]:
    nfc = normalize("NFC", source)
    if nfc == source:
        return nfc, [(i, i + 1) for i in range(len(source))]

    # A starter plus its combining marks shares an offset when NFC changes the cluster.
    # Also keep adjacent starters together when NFC composes them (e.g. Hangul jamo).
    starts = [0]
    for i, char in enumerate(source[1:], 1):
        if not combining(char):
            preceding = source[starts[-1]:i]
            if normalize("NFC", preceding + char) == normalize("NFC", preceding) + normalize("NFC", char):
                starts.append(i)
    offsets = []
    parts = []
    for start, end in zip(starts, [*starts[1:], len(source)]):
        segment = source[start:end]
        normalized = normalize("NFC", segment)
        parts.append(normalized)
        if normalized == segment:
            offsets.extend((i, i + 1) for i in range(start, end))
        else:
            offsets.extend([(start, end)] * len(normalized))
    # If a composition crosses the inferred boundaries, keep only the safe whole-span mapping.
    if "".join(parts) != nfc:
        return nfc, [(0, len(source))] * len(nfc)
    return nfc, offsets


@dataclass(frozen=True)
class _ExcerptView:
    text: str
    offsets: list[tuple[int, int]]
    wrappers: list[tuple[int, int, int, int]]

    def excerpt(self, needle: str, source: str) -> str | None:
        if not needle:
            return None
        pos = self.text.find(needle)
        while pos != -1:
            end = pos + len(needle)
            starts_at_boundary = pos == 0 or self.offsets[pos - 1] != self.offsets[pos]
            ends_at_boundary = end == len(self.text) or self.offsets[end - 1] != self.offsets[end]
            if starts_at_boundary and ends_at_boundary:
                first, last = self.offsets[pos][0], self.offsets[end - 1][1]
                start, stop = first, last
                for open_at, body_start, body_end, close_at in self.wrappers:
                    if first == body_start and last >= body_end:
                        start = open_at
                    if last == body_end and first <= body_start:
                        stop = close_at
                return source[start:stop]
            pos = self.text.find(needle, pos + 1)
        return None


def _excerpt_view(source: str, *, formatting: bool = False) -> _ExcerptView:
    text, offsets = _nfc_with_offsets(source)
    omit = set()
    wrappers = []
    if formatting:
        for match in _INLINE_MARKDOWN.finditer(text):
            start, end = match.span("code" if match["code"] is not None else "emphasis")
            if text[end - 1].isspace() or text[end - 1] == "\\":
                continue
            omit.update(range(match.start(), start))
            omit.update(range(end, match.end()))
            wrappers.append((offsets[match.start()][0], offsets[start][0], offsets[end - 1][1], offsets[match.end() - 1][1]))
        text = text.translate(_DOUBLE_QUOTES)

    characters = []
    spans = []
    for index, (char, (start, end)) in enumerate(zip(text, offsets)):
        if index in omit:
            continue
        if char.isspace():
            if not characters:
                continue
            if characters[-1] == " ":
                spans[-1] = (spans[-1][0], end)
                continue
            char = " "
        characters.append(char)
        spans.append((start, end))
    if characters and characters[-1] == " ":
        characters.pop()
        spans.pop()
    return _ExcerptView("".join(characters), spans, wrappers)


class EvidenceMatcher:
    def __init__(self, answer: str):
        self.answer = answer

    @cached_property
    def _plain(self) -> _ExcerptView:
        return _excerpt_view(self.answer)

    @cached_property
    def _formatted(self) -> _ExcerptView:
        return _excerpt_view(self.answer, formatting=True)

    def match(self, quote: str) -> str | None:
        if not quote.strip():
            return None
        if quote in self.answer:
            return quote
        plain = " ".join(normalize("NFC", quote).split())
        if excerpt := self._plain.excerpt(plain, self.answer):
            return excerpt
        return self._formatted.excerpt(_excerpt_view(quote, formatting=True).text, self.answer)
