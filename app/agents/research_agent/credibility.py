"""Đánh giá các bằng chứng có thể kiểm tra, độc lập với điểm liên quan."""

from __future__ import annotations

import re

from .sources.base import PaperRecord, _arxiv_khong_version

SOURCE_NAMES = {"pmlr": "PMLR", "arxiv": "arXiv", "openalex": "OpenAlex", "semantic_scholar": "Semantic Scholar",
                "europepmc": "Europe PMC", "pubmed": "PubMed", "crossref": "Crossref"}


# Gợi ý đọc toàn văn theo thuật ngữ xuất hiện trong bài, không suy diễn chất lượng từ từ khóa.
_CHECKS = (
    (r"\b(?:systematic review|meta[- ]analysis)\b",
     "Kiểm tra tiêu chí chọn bài, độ khác biệt giữa các nghiên cứu và thiên lệch công bố."),
    (r"\brandomi[sz]ed (?:controlled |clinical )?trial\b",
     "Kiểm tra cách chia nhóm, số người bỏ cuộc và tiêu chí đánh giá đã đăng ký."),
    (r"\b(?:observational|retrospective|cohort|cross[- ]sectional)\b",
     "Kiểm tra cách chọn mẫu và kiểm soát yếu tố gây nhiễu trước khi suy luận nhân quả."),
    (r"\b(?:training set|test set|benchmark|neural network|machine learning|deep learning)\b",
     "Kiểm tra rò rỉ dữ liệu giữa tập huấn luyện và tập kiểm tra, mô hình đối chứng và kết quả trên dữ liệu độc lập."),
    (r"\b(?:simulation|numerical model|simulated)\b",
     "Kiểm tra giả định, độ nhạy của tham số và đối chiếu với dữ liệu thực nghiệm."),
)


def assess(record: PaperRecord) -> dict:
    rows = record.source_evidence()
    sources = [SOURCE_NAMES.get(s, s) for s in dict.fromkeys(record.found_in)]
    alerts = list(record.alerts)
    checks = []
    shared = []
    for key, label in (("doi", "DOI"), ("pmid", "PMID"), ("arxiv", "arXiv")):
        identifiers = {}
        for row in rows:
            code = row["ids"].get(key, "").lower()
            if code:
                code = _arxiv_khong_version(code) if key == "arxiv" else code
                identifiers.setdefault(code, set()).add(row["source"])
        if len(identifiers) > 1:
            alerts.append(f"Có nhiều mã {label} khác nhau. Cần kiểm tra phiên bản.")
        elif identifiers and len(next(iter(identifiers.values())) - {""}) >= 2:
            shared.append(label)
    if sources:
        checks.append("Nguồn tra cứu gồm " + ", ".join(sources) + ".")
    if shared:
        checks.append("Ít nhất hai nguồn trùng mã " + ", ".join(shared) + ".")
    elif len(sources) > 1:
        checks.append("Các bản ghi được ghép theo tiêu đề, chưa xác nhận bằng mã chung.")
    else:
        checks.append("Chưa có nguồn thứ hai xác nhận mã bài.")
    years = {r["year"] for r in rows if r["year"]}
    if years and max(years) - min(years) > 1:
        alerts.append("Năm đăng giữa các phiên bản lệch hơn một năm.")
    types = {r["publication_type"] for r in rows}
    journal = bool({"journal", "journal-article"} & types)
    conference = bool({"conference", "proceedings-article"} & types)
    preprint = "preprint" in types or "arxiv" in record.ids or record.venue == "arXiv"
    if journal or conference:
        checks.append("Có bản ghi " + ("tạp chí." if journal else "hội nghị."))
    if preprint:
        checks.append("Có bản thảo công bố trước (preprint). Cần kiểm tra phiên bản được trích dẫn.")
    if not (journal or conference or preprint):
        checks.append("Chưa rõ loại ấn phẩm.")
    screened = sorted({SOURCE_NAMES.get(r["source"], r["source"]) for r in rows if r["checked"] and r["source"]})
    if record.publisher_status == "unavailable":
        checks.append("Chưa đối chiếu được tiêu đề trên trang nhà xuất bản.")
    elif record.publisher_status == "matched":
        checks.append("Tiêu đề khớp với trang đích của DOI.")
    if record.retracted:
        alerts.insert(0, "Đã có thông báo rút bài. Không dùng làm bằng chứng.")
    elif screened:
        checks.append("Chưa thấy cờ rút bài trong bản ghi " + ", ".join(screened) + ".")
    else:
        checks.append("Chưa kiểm tra được tình trạng rút bài.")
    counts = {SOURCE_NAMES.get(r["source"], r["source"]): r["citations"] for r in rows
              if r["citations"] is not None and r["source"]}
    if counts:
        checks.append("Lượt trích dẫn theo nguồn gồm " + ", ".join(f"{s} ({v})" for s, v in counts.items()) + ".")
    missing = [k for k, v in (("tác giả", record.authors), ("năm", record.year), ("nơi đăng", record.venue),
                              ("tóm tắt", record.abstract)) if not v]
    if missing:
        checks.append("Thiếu " + ", ".join(missing) + ".")
    if record.retracted:
        level, label = "retracted", "Đã bị rút"
    elif alerts:
        level, label = "warning", "Cần kiểm tra cảnh báo"
    elif preprint and not (journal or conference):
        level, label = "preprint", "Bản thảo cần xác minh"
    elif shared and screened and not missing and (journal or conference):
        level, label = "corroborated", "Đã đối chiếu thông tin xuất bản"
    else:
        level, label = "limited", "Bằng chứng còn hạn chế"
    text = f"{record.title} {record.abstract or ''}"
    follow_up = next((hint for pattern, hint in _CHECKS if re.search(pattern, text, re.I)), "")
    return dict(level=level, label=label, sources=sources, shared_ids=shared, retraction_sources=screened,
                follow_up=follow_up,
                citations_by_source=counts, checks=checks, alerts=alerts, peer_review="unknown")


def add_method_evidence(assessment: dict, summary: dict, abstract: str) -> None:
    """Chỉ giữ trích đoạn liên tục thực sự có trong abstract của đúng bài."""
    text = " ".join(abstract.split())
    for field in ("validation", "limitation"):
        raw = summary.get(field)
        if isinstance(raw, str):
            quote = " ".join(raw.split())
            if 15 <= len(quote) <= 240 and len(quote.split()) <= 25 and quote in text:
                assessment[field] = quote
