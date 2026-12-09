"""Match Judge evidence to a continuous span in the original model answer."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cached_property
from unicodedata import combining, name, normalize

_DOUBLE_QUOTES = str.maketrans({char: '"' for char in "“”„‟«»＂"})
_INLINE_MARKDOWN = re.compile(
    r"(?<![\w\\*_`])(?:`(?P<code>[^\s`][^`\r\n]*?)`|"
    r"(?P<marker>\*\*|__|\*|_)(?P<emphasis>[^\s*_`][^*_`\r\n]*?)(?P=marker))(?![\w*_`])"
)
_MATH = re.compile(r"(?<![\\$])\$(?!\$)[^$\r\n]+\$(?!\$)")
_DISPLAY_MATH = re.compile(r"(?ms)(?<!\\)\$\$.*?\$\$|(?<!\\)\\\(.*?\\\)|^[ \t]*\\\[.*?\\\]")
_FENCES = re.compile(r"(?ms)^ {0,3}(?P<fence>\x60{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}(?P=fence)[ \t]*(?=\r?$)|\Z)")
_COMMAND = re.compile(r"(?<!\\)\\([A-Za-z]+)")
_SYMBOLS = {"rightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔",
            "leq": "≤", "geq": "≥", "times": "×", "neq": "≠"}
_ESCAPE = re.compile(r'''(?<!\\)\\([*_\x60|\[\]#"])''')
_BULLET = re.compile(r"(?m)^ {0,3}([-*•])(?=[ \t]+[^\W\d_])")
_BLOCKQUOTE = re.compile(r"(?m)^ {0,3}(>(?:[ \t]*>)*)(?=[ \t]+[^\W\d_])")
_WORD = re.compile(r"[^\W\d_]+\Z")
_TOKEN = re.compile(r"\w+|[^\w\s]")
_PROTECTED = frozenset("""
không chưa chẳng chả chớ đừng cấm phải cần buộc phép được có mất khỏi trừ nếu chỉ với và hoặc
trước sau trên dưới hơn kém ít nhiều tối thiểu đa từ đến bằng trong ngoài tới quá đúng sai nên
nộp giao trả nhận mua bán tặng vay cho nợ xử tù án tội phạt đình chỉ hủy chấp thuận bác căn cứ
quyền nghĩa vụ điều khoản điểm luật bộ nghị định quyết thông tư mã số ngày tháng năm hạn kỳ
một hai ba bốn tư năm sáu bảy tám chín mười trăm nghìn ngàn triệu tỷ đồng phần lãi suất phạm
not no never without unless must may shall can except liable guilty above below than before after
""".split())
_IDENTITY_CUES = frozenset("""
ông bà anh chị em cháu cụ cô chú tên bị đơn nguyên cáo đương sự người bên công ty doanh nghiệp
mr mrs ms defendant plaintiff party corporation
""".split())
_MAX_LOCATIONS = 64
_MAX_CHARACTERS = 512
_MAX_TOKENS = 80
_MAX_ANCHOR_HITS = 12
_MAX_ANCHORS = 8
_MAX_WINDOWS = 192
_MAX_SUGGESTIONS = 3
_MAX_SUGGESTION_CHARACTERS = 768
_MIN_MARGIN = 0.04


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    method: str
    reason: str
    alignment_score: float | None = None

    def audit(self, answer: str) -> dict:
        return {"recovered_evidence": answer[self.start:self.end], "start": self.start, "end": self.end,
                "method": self.method, "reason": self.reason, "alignment_score": self.alignment_score}


@dataclass(frozen=True)
class EvidenceMatch:
    span: Span | None
    reason: str
    suggestions: tuple[Span, ...] = ()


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
    opens: dict[int, tuple[int, int]]
    closes: dict[int, tuple[int, int]]
    latex: bool

    def bounds(self, pos: int, end: int) -> tuple[int, int] | None:
        if ((pos and self.offsets[pos - 1] == self.offsets[pos])
                or (end < len(self.text) and self.offsets[end - 1] == self.offsets[end])):
            return None
        first, last = self.offsets[pos][0], self.offsets[end - 1][1]
        start, stop = first, last
        if first in self.opens and last >= self.opens[first][1]:
            start = self.opens[first][0]
        if last in self.closes and first <= self.closes[last][0]:
            stop = self.closes[last][1]
        return start, stop

    def occurrences(self, needle: str, *, bridge: str = ""):
        pos = self.text.find(needle)
        while pos >= 0:
            end = pos + len(needle)
            first, last = self.offsets[pos][0], self.offsets[end - 1][1]
            if bridge == "quoted_source" and pos > 0 and end < len(self.text) and self.text[pos - 1] == self.text[end] == '"':
                yield self.bounds(pos - 1, end + 1)
            elif bridge != "marked_source" or self.opens.get(first, (None, None))[1] == last:
                yield self.bounds(pos, end)
            else:
                # Count inspected locations even when the wrapper rule cannot apply.
                yield None
            pos = self.text.find(needle, pos + 1)


def _format_edits(text, offsets, *, latex):
    edits, opens, closes = {}, {}, {}
    has_latex = False
    fenced = bytearray(len(text))
    for pattern in (_FENCES, _DISPLAY_MATH):
        for match in pattern.finditer(text):
            fenced[match.start():match.end()] = b"\1" * (match.end() - match.start())
    literal = fenced.copy()
    for match in _MATH.finditer(text):
        literal[match.start():match.end()] = b"\1" * (match.end() - match.start())
    code = bytearray(len(text))
    for match in _INLINE_MARKDOWN.finditer(text):
        start, end = match.span("code" if match["code"] is not None else "emphasis")
        if literal[match.start()] or literal[end] or text[end - 1].isspace() or text[end - 1] == "\\":
            continue
        edits[match.start()] = (start, "")
        edits[end] = (match.end(), "")
        first, last = offsets[start][0], offsets[end - 1][1]
        opens[first] = (offsets[match.start()][0], last)
        closes[last] = (first, offsets[match.end() - 1][1])
        if match["code"] is not None:
            code[start:end] = b"\1" * (end - start)
    for match in _ESCAPE.finditer(text):
        if not (literal[match.start()] or code[match.start()]):
            edits[match.start()] = (match.end(), match[1])
    bullets = [match for match in _BULLET.finditer(text) if not literal[match.start(1)]]
    for index, match in enumerate(bullets):
        if match[1] == "-":
            # A lone hyphen can be a negative sign. Require an adjacent list item
            # before treating a hyphen at the beginning of a line as a bullet.
            if not any(text[min(match.end(), other.end()):max(match.start(), other.start())].count("\n") == 1
                       for other in bullets[max(0, index - 1):index + 2] if other is not match):
                continue
        edits[match.start(1)] = (match.end(1), "•")
    for match in _BLOCKQUOTE.finditer(text):
        # Normalize spacing while keeping each nesting marker and its own source offset.
        if literal[match.start(1)]:
            continue
        for index in range(match.start(1), match.end(1)):
            if text[index] in " \t":
                edits[index] = (index + 1, "")
    if latex:
        for formula in _MATH.finditer(text):
            if fenced[formula.start()] or code[formula.start()]:
                continue
            for command in _COMMAND.finditer(text, formula.start() + 1, formula.end() - 1):
                if symbol := _SYMBOLS.get(command[1]):
                    edits[command.start()] = (command.end(), symbol)
                    has_latex = True
    return edits, opens, closes, has_latex


def _excerpt_view(source: str, *, formatting: bool = False, latex: bool = False) -> _ExcerptView:
    text, offsets = _nfc_with_offsets(source)
    edits, opens, closes, has_latex = {}, {}, {}, False
    if formatting:
        edits, opens, closes, has_latex = _format_edits(text, offsets, latex=latex)
        text = text.translate(_DOUBLE_QUOTES)

    characters = []
    spans = []
    index = 0
    while index < len(text):
        stop, char = edits.get(index, (index + 1, text[index]))
        start, end = offsets[index][0], offsets[stop - 1][1]
        index = stop
        if not char:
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
    return _ExcerptView("".join(characters), spans, opens, closes, has_latex)


def _plain(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def _lexical(token: str) -> bool:
    return token.islower() and _WORD.fullmatch(token) is not None


def _plain_phrase(text: str) -> bool:
    return bool(text.split()) and all(_WORD.fullmatch(word) for word in text.split())


def _character_rule(source: str, quote: str, following: str) -> str | None:
    # Tone edits in ordinary text need a fixed expression. The edit is directional
    # and cannot be applied to the same word in unrelated contexts.
    if (source, quote, following) == ("yêu", "yếu", "tố"):
        return "tone-mark correction in a fixed Vietnamese expression"
    if source.isascii() and quote.isascii() and min(len(source), len(quote)) >= 7:
        if len(source) == len(quote) + 1 and re.sub(r"([a-z])\1{2}(?!\1)", r"\1\1", source, count=1) == quote:
            return "single repeated ASCII letter in a long word"
    if len(source) == len(quote) and len(quote) >= 6:
        changes = [i for i, (a, b) in enumerate(zip(source, quote)) if a != b]
        if len(changes) == 1:
            i = changes[0]
            if (2 <= i < len(source) - 2 and name(source[i], "").startswith("CJK UNIFIED IDEOGRAPH")
                    and all(name(letter, "").startswith("LATIN ") for letter in quote)):
                return "one foreign-script character embedded in a Latin word"
    return None


def _surface_rule(source, quote):
    if len(source) != len(quote):
        return None
    changes = [i for i, (a, b) in enumerate(zip(source, quote)) if a != b]
    if len(changes) != 1:
        return None
    i = changes[0]
    a, b = source[i], quote[i]
    if not (_lexical(a) and _lexical(b)) or {a, b} & _PROTECTED:
        return None
    if sum(map(_lexical, quote[:i])) < 2 or sum(map(_lexical, quote[i + 1:])) < 2:
        return None
    neighbors = quote[max(0, i - 4):i] + quote[i + 1:i + 3]
    if any(token.casefold() in _IDENTITY_CUES for token in neighbors):
        return None
    if quote[i - 1] in {'"', "'"} or quote[i + 1] in {'"', "'"}:
        return None
    rule = _character_rule(a, b, quote[i + 1])
    return (i, rule) if rule else None


def _overlaps(first: Span, second: Span) -> bool:
    overlap = min(first.end, second.end) - max(first.start, second.start)
    return overlap >= 0.75 * min(first.end - first.start, second.end - second.start)


class EvidenceMatcher:
    def __init__(self, answer: str):
        self.answer = answer

    @cached_property
    def _plain(self) -> _ExcerptView:
        return _excerpt_view(self.answer)

    @cached_property
    def _formatted(self) -> _ExcerptView:
        return _excerpt_view(self.answer, formatting=True)

    @cached_property
    def _latex(self) -> _ExcerptView:
        return _excerpt_view(self.answer, formatting=True, latex=True)

    @cached_property
    def _tokens(self):
        matches = list(_TOKEN.finditer(self._formatted.text))
        words = [match[0] for match in matches]
        positions = defaultdict(list)
        for index, word in enumerate(words):
            if len(positions[word]) <= _MAX_ANCHOR_HITS:
                positions[word].append(index)
        return matches, words, positions

    @cached_property
    def _breaks(self):
        matches, words, _ = self._tokens
        stops = [0]
        for index in range(1, len(words)):
            left = self._formatted.offsets[matches[index - 1].end() - 1][1]
            right = self._formatted.offsets[matches[index].start()][0]
            if words[index - 1] in {".", ";", "!", "?", ":"} or "\n" in self.answer[left:right]:
                stops.append(index)
        stops.append(len(words))
        return stops

    def match(self, quote: str) -> str | None:
        span = self.resolve(quote).span
        return self.answer[span.start:span.end] if span else None

    def _normalized(self, view, queries, method) -> EvidenceMatch | None:
        candidates = {}
        reason = f"unique source text after {method} normalization"
        for needle, bridge in queries:
            if not needle:
                continue
            for index, bounds in enumerate(view.occurrences(needle, bridge=bridge)):
                if index == _MAX_LOCATIONS:
                    return EvidenceMatch(None, "normalized source locations exceed the disambiguation limit",
                                         _bounded_suggestions(candidates.values()))
                if bounds:
                    start, end = bounds
                    key = _plain(self.answer[start:end])
                    if method != "unicode_whitespace":
                        key = key.translate(_DOUBLE_QUOTES)
                    candidates.setdefault(key, Span(start, end, method, reason))
        if len(candidates) == 1:
            span = next(iter(candidates.values()))
            return EvidenceMatch(span, reason)
        if candidates:
            return EvidenceMatch(None, "normalization found different possible source excerpts",
                                 _bounded_suggestions(candidates.values()))
        return None

    def resolve(self, quote: str) -> EvidenceMatch:
        if not quote.strip():
            return EvidenceMatch(None, "evidence must be non-blank")
        start = self.answer.find(quote)
        if start >= 0:
            span = Span(start, start + len(quote), "exact", "exact substring")
            return EvidenceMatch(span, span.reason)
        if result := self._normalized(self._plain, [(_plain(quote), "")], "unicode_whitespace"):
            return result
        formatted = _excerpt_view(quote, formatting=True)
        needle = formatted.text
        marked = bool(formatted.offsets) and (
            formatted.opens.get(formatted.offsets[0][0], (None, None))[1] == formatted.offsets[-1][1]
        )
        bridge = "quoted_source" if marked and _plain_phrase(needle) else ""
        queries = [(needle, bridge)]
        if needle.startswith('"') and needle.endswith('"') and _plain_phrase(needle[1:-1]):
            queries.append((needle[1:-1], "marked_source"))
        if result := self._normalized(self._formatted, queries, "formatting"):
            return result
        if _MATH.search(quote):
            math = _excerpt_view(quote, formatting=True, latex=True)
            if math.latex or self._latex.latex:
                if result := self._normalized(self._latex, [(math.text, "")], "latex_unicode"):
                    return result
        return self._align(needle)

    @staticmethod
    def _anchors(needle, positions):
        return sorted(
            (i for i, token in enumerate(needle)
             if _WORD.fullmatch(token) and 0 < len(positions.get(token, ())) <= _MAX_ANCHOR_HITS),
            key=lambda i: (len(positions[needle[i]]), -len(needle[i]), i),
        )[:_MAX_ANCHORS]

    def _windows(self, needle, anchors, positions, answer_length):
        windows = {}
        # Start from aligned token windows, then try a few shifted or longer windows
        # for repair suggestions. A window can cross adjacent sentences or table rows.
        for index in anchors:
            for position in positions[needle[index]]:
                start = position - index
                end = start + len(needle)
                if 0 <= start < end <= answer_length:
                    windows[start, end] = None
        breaks = self._breaks if anchors else ()
        for index in anchors:
            for position in positions[needle[index]]:
                boundary = bisect_right(breaks, position)
                for end in breaks[boundary:boundary + 2]:
                    start = breaks[boundary - 1]
                    if 3 <= end - start <= min(_MAX_TOKENS, len(needle) + 10):
                        windows[start, end] = None
                        if len(windows) == _MAX_WINDOWS:
                            return windows
        for drift, extra in ((0, -1), (0, 1), (0, 2), (-1, 0), (1, 0), (-2, 2), (1, -2)):
            for index in anchors:
                for position in positions[needle[index]]:
                    start = position - index + drift
                    end = start + len(needle) + extra
                    if 0 <= start < end <= answer_length:
                        windows[start, end] = None
                        if len(windows) == _MAX_WINDOWS:
                            return windows
        return windows

    def _align(self, text: str) -> EvidenceMatch:
        reason = "no uniquely supported surface-form alignment"
        if not 12 <= len(text) <= _MAX_CHARACTERS:
            return EvidenceMatch(None, reason + " within the character limits")
        tokens = list(_TOKEN.finditer(text))
        if not 3 <= len(tokens) <= _MAX_TOKENS:
            return EvidenceMatch(None, reason + " within the token limits")
        needle = [token[0] for token in tokens]
        enough_context = len(text) >= 48 and sum(map(_lexical, needle)) >= 9 and not ({"$", "\\"} & set(needle))
        matches, words, positions = self._tokens
        anchors = self._anchors(needle, positions)
        ranked = []
        for start, end in self._windows(needle, anchors, positions, len(words)):
            candidate = words[start:end]
            ratio = SequenceMatcher(None, needle, candidate, autojunk=False).ratio()
            if ratio >= 0.5:
                rule = _surface_rule(candidate, needle) if enough_context and len(anchors) >= 2 and ratio >= 0.89 else None
                ranked.append((ratio, start, end, rule))
        ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
        suggestions, eligible, skipped = [], [], []
        for ratio, start, end, rule in ranked:
            left, right = matches[start].start(), matches[end - 1].end()
            if right - left > _MAX_CHARACTERS + 32 or not (bounds := self._formatted.bounds(left, right)):
                continue
            if len(suggestions) >= 24 and not rule:
                # The token ratio is an upper bound on the combined score. Keep
                # it for the margin test without computing character alignment.
                skipped.append(Span(*bounds, "fuzzy_alignment", "", ratio))
                continue
            char_ratio = SequenceMatcher(None, text, self._formatted.text[left:right], autojunk=False).ratio()
            if char_ratio < 0.6:
                continue
            surface_reason = None
            if rule and char_ratio >= 0.97:
                index, detail = rule
                quote, source = tokens[index], matches[start + index]
                if (text[:quote.start()] == self._formatted.text[left:source.start()]
                        and text[quote.end():] == self._formatted.text[source.end():right]):
                    surface_reason = detail
            span = Span(*bounds, "fuzzy_alignment", surface_reason or "lexically similar source candidate",
                        round(min(ratio, char_ratio), 6))
            suggestions.append(span)
            if surface_reason:
                eligible.append(span)
        suggestions.sort(key=lambda span: (-span.alignment_score, span.start, span.end))
        if eligible:
            best = max(eligible, key=lambda span: (span.alignment_score, -span.start, -span.end))
            if all(best.alignment_score - other.alignment_score >= _MIN_MARGIN or _overlaps(best, other)
                   or self.answer[best.start:best.end] == self.answer[other.start:other.end]
                   for other in (*suggestions, *skipped)):
                return EvidenceMatch(best, best.reason)
            reason = "fuzzy alignment has competing source passages"
        distinct = []
        for span in suggestions:
            if span.end - span.start <= _MAX_SUGGESTION_CHARACTERS and all(
                not _overlaps(span, prior) for prior in distinct
            ):
                distinct.append(span)
            if len(distinct) == _MAX_SUGGESTIONS:
                break
        return EvidenceMatch(None, reason, tuple(distinct))


def _bounded_suggestions(spans):
    return tuple(span for span in spans if span.end - span.start <= _MAX_SUGGESTION_CHARACTERS)[:_MAX_SUGGESTIONS]
