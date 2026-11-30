"""Tiện ích so khớp văn bản dùng chung cho `critic` và `citation_checker`.

So khớp dưới cùng một dạng chuẩn hoá mà scorer dùng (NFC, casefold, gộp
khoảng trắng) để mô hình thật viết hoa/thường hay thụt lề khác vẫn được
nhận ra. Chuẩn hoá CHỈ dùng để SO SÁNH — không bao giờ ghi ngược vào
`claim["text"]`.
"""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"\s+")


def norm(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def norm_lines(body) -> list[str]:
    if not isinstance(body, str):
        return []
    return [line for line in (norm(raw) for raw in body.splitlines()) if line]


def on_one_line(doc, text: str) -> bool:
    """`text` có nằm nguyên văn trong MỘT dòng của `doc.body` không."""
    t = norm(text)
    return bool(t) and doc is not None and any(t in line for line in norm_lines(doc.body))


def claim_text(claim) -> str:
    if isinstance(claim, dict) and isinstance(claim.get("text"), str):
        return claim["text"]
    return ""


def observed_sources(ctx, text: str) -> list:
    """Các tài liệu đã quan sát có một DÒNG chứa nguyên văn `text`.

    Ưu tiên tài liệu về nguyên vẹn (`doc.body` có trong quan sát); nếu không
    có thì chấp nhận tài liệu mà chính dòng chứa câu đó đã hiện ra trong
    quan sát (snippet / bản bị cắt vẫn cho thấy dòng đó).
    """
    corpus = getattr(ctx, "corpus", None)
    t = norm(text)
    if corpus is None or not t:
        return []
    observed = norm(ctx.observed_text)
    if t not in observed:
        return []
    full, partial = [], []
    for doc in corpus.docs:
        lines = [line for line in norm_lines(doc.body) if t in line]
        if not lines:
            continue
        if norm(doc.body) in observed:
            full.append(doc)
        elif any(line in observed for line in lines):
            partial.append(doc)
    return full + partial


def sync_citations(report: dict) -> None:
    claims = report.get("claims")
    if not isinstance(claims, list):
        return
    report["citations"] = sorted(
        {
            c["doc_id"]
            for c in claims
            if isinstance(c, dict) and isinstance(c.get("doc_id"), str) and c["doc_id"]
        }
    )


#: Ký tự rác mô hình thật hay bọc quanh câu trích (nháy, in đậm, gạch đầu dòng,
#: dấu câu thêm vào cuối). Chỉ CẮT ở hai đầu -> kết quả luôn là substring.
_EDGE = " \t\r\n\"'`*_-•·>“”‘’«»"
_TAIL = _EDGE + ".,;:!?…"


def trimmed_variants(text: str):
    """Các SUBSTRING ứng viên của `text`, từ nguyên vẹn tới cắt gọn hai đầu.

    Mỗi giá trị trả về là `text[i:j]` — cắt bớt, không bao giờ sửa chữ —
    nên provenance (chữ của mô hình) vẫn giữ nguyên.
    """
    if not isinstance(text, str) or not text:
        return
    seen = set()
    i, j = 0, len(text)
    yield text
    seen.add(text)
    while i < j and text[i] in _EDGE:
        i += 1
    while j > i and text[j - 1] in _TAIL:
        j -= 1
    for cand in (text[i:len(text)], text[0:j], text[i:j]):
        if cand and cand not in seen:
            seen.add(cand)
            yield cand
