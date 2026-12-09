from unicodedata import normalize

import pytest

from legal_application.evidence import EvidenceMatcher


_CONTEXT = "Khi xem xét từng {} trong hồ sơ, hội đồng phân tích đầy đủ tình tiết đã nêu."


@pytest.mark.parametrize(("excerpt", "quote", "method"), [
    ("một đoạn chính xác", "một đoạn chính xác", "exact"),
    (normalize("NFD", "nhiều \n dòng"), "nhiều dòng", "unicode_whitespace"),
    ('"tàng trữ"', "**tàng trữ**", "formatting"),
    ('“mua bán trái phép chất ma túy”', "`mua bán trái phép chất ma túy`", "formatting"),
    ("_cấp dưỡng_", '"cấp dưỡng"', "formatting"),
    ("“trích dẫn”", '"trích dẫn"', "formatting"),
    (r"$\rightarrow$", "$→$", "latex_unicode"),
    ("$a → b$", r"$a \rightarrow b$", "latex_unicode"),
    ("**căn cứ** và `mức phạt`", "_căn cứ_ và mức phạt", "formatting"),
    ("* Nội dung\n* Chi tiết", "• Nội dung\n• Chi tiết", "formatting"),
    ("> > Nội dung", ">> Nội dung", "formatting"),
    (r"Khoản \[bổ sung\] trong văn bản", "Khoản [bổ sung] trong văn bản", "formatting"),
    (_CONTEXT.format("yêu tố"), _CONTEXT.format("yếu tố"), "fuzzy_alignment"),
    (_CONTEXT.format("committtee"), _CONTEXT.format("committee"), "fuzzy_alignment"),
    (_CONTEXT.format("reco願ery"), _CONTEXT.format("recovery"), "fuzzy_alignment"),
    ("| A | " + _CONTEXT.format("yêu tố") + " |", "| A | " + _CONTEXT.format("yếu tố") + " |", "fuzzy_alignment"),
    (_CONTEXT.format("yêu tố") + "\nNội dung trên cần xem xét.", _CONTEXT.format("yếu tố") +
     " Nội dung trên cần xem xét.", "fuzzy_alignment"),
])
def test_recovered_spans_preserve_character_offsets(excerpt, quote, method):
    answer = "Mở đầu.\n" + excerpt + "\nKết thúc."
    result = EvidenceMatcher(answer).resolve(quote)
    span = result.span
    assert span is not None, result
    assert span.method == method
    assert answer[span.start:span.end] == excerpt
    assert span.audit(answer)["recovered_evidence"] == excerpt
    assert excerpt in answer


@pytest.mark.parametrize(("original", "changed"), [
    ("có nghĩa vụ thanh toán", "không có nghĩa vụ thanh toán"),
    ("chưa đủ điều kiện chịu trách nhiệm", "đủ điều kiện chịu trách nhiệm"),
    ("chẳng có căn cứ", "có căn cứ"),
    ("không phải trả nợ", "phải trả nợ"),
    ("không chấp nhận yêu cầu", "chấp nhận yêu cầu"),
    ("trả 20.000 đồng", "trả 200.000 đồng"),
    ("trả ba đồng", "trả hai đồng"),
    ("đúng hạn ngày 10/12/2025", "đúng hạn ngày 12/12/2025"),
    ("lãi suất 10%", "lãi suất 11%"),
    ("đo được 21 cm", "đo được 12 cm"),
    ("Điều 12", "Điều 13"),
    ("khoản 1", "khoản 2"),
    ("điểm a", "điểm b"),
    ("ông A", "ông B"),
    ("điều kiện về tên individdual", "điều kiện về tên individual"),
    ("ông individdual", "ông individual"),
    ("có tội", "vô tội"),
    ("bị cấm thực hiện", "được phép thực hiện"),
    ("có thể phải thực hiện", "bắt buộc thực hiện"),
    ("được hưởng trừ trường hợp miễn trách nhiệm", "được hưởng trường hợp miễn trách nhiệm"),
    ("02 đến 07 năm tù", "02 đến 05 năm tù"),
    ("$a > b$", "$a < b$"),
    (r"$a \| b$", "$a | b$"),
    (r"$a \rightarrow b$", "$a ← b$"),
    ("trả lại khoản vay trước hạn", "trả khoản vay trước hạn"),
    ("nội dung không phù hợp yêu cầu", "văn bản thỏa mãn quy định"),
    ("lập biên bản về hành vi mua bán", "lập biên bản về hành vi mua bàn"),
])
def test_no_approximate_legal_rewrites(original, changed):
    answer = _CONTEXT.format(original)
    result = EvidenceMatcher(answer).resolve(_CONTEXT.format(changed))
    assert result.span is None
    for candidate in result.suggestions:
        assert candidate.audit(answer)["recovered_evidence"] == answer[candidate.start:candidate.end]


@pytest.mark.parametrize(("answer", "quote"), [
    ("Chỉ có yêu tố.", "yếu tố"),
    (_CONTEXT.format("yêu tố"), _CONTEXT.format("yếu tố").replace("hồ sơ", "hồ so")),
    ("Tòa công nhận hợp đồng. B bị xử phạt. Tòa yêu cầu thực hiện nghĩa vụ.",
     "Tòa công nhận hợp đồng. Tòa yêu cầu thực hiện nghĩa vụ."),
    ("Không có câu này.", "Kết luận hoàn toàn bịa đặt."),
    ("Kết luận tham chiếu ở nơi khác.", "Tòa phải đối chiếu bị đơn với B."),
    ("- thu nhập\nTổng chi phí", "+ thu nhập\nTổng chi phí"),
    (r"Giá trị `\[x\]` được giữ nguyên trong bảng.", "Giá trị [x] được giữ nguyên trong bảng."),
])
def test_short_discontinuous_or_unrelated_quotes_stay_unresolved(answer, quote):
    assert EvidenceMatcher(answer).resolve(quote).span is None


def test_multiple_recovery_locations_with_different_source_text_are_rejected():
    result = EvidenceMatcher('Trong biên bản: "tàng trữ". Trong đơn: tàng trữ.').resolve("**tàng trữ**")
    assert result.span is None and len(result.suggestions) == 2
    answer = _CONTEXT.format("committtee") + "\n" + _CONTEXT.format("committeee")
    result = EvidenceMatcher(answer).resolve(_CONTEXT.format("committee"))
    assert result.span is None and "competing" in result.reason


@pytest.mark.parametrize(("excerpt", "quote"), [
    ('hai bên "không có giá trị pháp lý"', "hai bên đã được hiểu là không có giá trị pháp lý"),
    ('không có nghĩa vụ "cấp dưỡng"', "không có nghĩa vụ được đặt trong dấu ngoặc kép: cấp dưỡng"),
    ("Hội đồng phân tích thành kh願 khai báo trong tài liệu đã cung cấp",
     "Hội đồng phân tích thành khuyện khai báo trong tài liệu đã cung cấp"),
    (_CONTEXT.format("existencia"), _CONTEXT.format("existence")),
])
def test_historical_paraphrase_patterns_get_verbatim_repair_suggestions(excerpt, quote):
    answer = "Mở đầu.\n" + excerpt
    result = EvidenceMatcher(answer).resolve(quote)
    assert result.span is None
    assert any(answer[span.start:span.end] == excerpt for span in result.suggestions)
