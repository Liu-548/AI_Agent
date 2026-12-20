"""Đối chiếu trang đầu PDF với kỷ yếu hoặc các chỉ mục học thuật."""

from __future__ import annotations

import re
from html import unescape

from app import tien_ich_ai
from app.core.paper_contracts import FigureFindings

from .paper_identity import candidate, identify, normalized
from .sources.base import PaperRecord


def _pmlr(text: str) -> PaperRecord | None:
    """Chỉ lấy đường dẫn được mục lục chính thức công bố cho đúng tiêu đề và tác giả."""
    imprint = re.search(r"\bPMLR\s+(\d{1,4})\s*,\s*((?:19|20)\d{2})\b", text, re.I)
    if not imprint:
        return None
    volume, year = imprint.groups()
    base = f"https://proceedings.mlr.press/v{volume}/"
    try:
        _, mime, data = tien_ich_ai.tai_url(base, timeout=6)
    except Exception:
        return None
    if "html" not in mime:
        return None
    header = normalized(text[:1100])
    matches = []
    for block in data.decode("utf-8", "replace").split('<div class="paper">')[1:]:
        block = block.partition("</div>")[0]

        def field(name):
            m = re.search(rf'<(?:span|p) class="{name}">(.*?)</(?:span|p)>', block, re.S)
            return " ".join(unescape(re.sub(r"<[^>]*>", "", m[1])).split()) if m else ""

        title = field("title")
        _, found, after = header.partition(normalized(title)) if normalized(title) else ("", "", "")
        if not found:
            continue
        byline = set(re.sub(r"(?<=[^\W\d])\d+\b", "", after.partition("abstract")[0][:400]).split())
        authors = [a.strip() for a in field("authors").split(",") if a.strip()]
        if not authors or not any(len(normalized(a).split()) >= 2 and
                                  set(normalized(a).split()) <= byline for a in authors):
            continue
        link = re.search(rf'href="(?:https?://proceedings\.mlr\.press)?/v{volume}/([\w.-]+\.html)"', block)
        if link:
            matches.append(PaperRecord(title=title, authors=authors, year=int(year), venue=field("info"),
                                       url=base + link[1], found_in=["pmlr"], publication_type="conference"))
    return matches[0] if len(matches) == 1 else None


def identify_document(title: str, text: str, lookup, parse_id, *, pdf: bool) -> tuple[PaperRecord | None, dict]:
    if pdf:
        record = _pmlr(text)
        if record:
            clues = ["trùng tiêu đề", "khớp tác giả", "đúng tập kỷ yếu PMLR ghi trên PDF"]
            return record, dict(status="proceedings", candidates=[candidate(record, clues)])

    # Không gửi cả PDF tới dịch vụ tìm kiếm. Bỏ metadata kiểu tên tệp hoặc tiêu đề mẫu.
    parts = re.split(r"(?i)\b(?:abstract|tóm tắt)\b", text[:3000], maxsplit=1)
    front, abstract = parts if len(parts) == 2 else (text[:1000], "")
    lines = [line.strip() for line in front.splitlines() if line.strip()]
    if not title or (pdf and normalized(title) not in normalized(front)):
        title = next((line for line in lines if len(line.split()) >= 4 and not re.search(
            r"(?i)https?://|doi:|arxiv:|^proceedings of", line)), "")
    if not title:
        return None, dict(status="insufficient", candidates=[])
    # Dùng dòng tác giả ngay sau tiêu đề để kiểm chứng, không suy ra tác giả từ thân bài.
    _, sep, after = normalized(front).partition(normalized(title))
    authors = ()
    if sep and abstract and 2 <= len(after.split()) <= 30:
        names = re.sub(r"(?<=[^\W\d])\d+\b", "", after)
        authors = (names,)
    excerpt = " ".join(abstract.split()[:20])
    clues = FigureFindings(kind="paper_page", paper_title=title[:350], authors=authors, abstract_excerpt=excerpt)
    return identify(clues, lookup, parse_id)
