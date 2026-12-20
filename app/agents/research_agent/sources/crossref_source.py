"""Nguồn Crossref — tra DOI hoặc tìm ứng viên theo thông tin thư mục trên ảnh."""

from __future__ import annotations

import re
from typing import Optional

from app.agents.research_agent.sources.base import PaperRecord, SourceError, http_get

NGUON = "crossref"
URL = "https://api.crossref.org/works/"
_THE_XML_RE = re.compile(r"<[^>]+>")


def _dau_tien(gia_tri) -> Optional[str]:
    return gia_tri[0] if isinstance(gia_tri, list) and gia_tri else None


def parse_message(m: dict) -> PaperRecord:
    moc = ((m.get("issued") or {}).get("date-parts") or [[None]])[0]
    nam = moc[0] if moc else None
    ngay = None
    if len(moc) == 3 and all(moc):
        ngay = f"{moc[0]:04d}-{moc[1]:02d}-{moc[2]:02d}"
    doi = (m.get("DOI") or "").lower()
    tac_gia = [
        " ".join(p for p in (a.get("given"), a.get("family")) if p)
        for a in (m.get("author") or [])
    ]
    # Abstract của Crossref là JATS XML (<jats:p>...) -> bỏ thẻ, giữ chữ.
    abstract = " ".join(_THE_XML_RE.sub(" ", m.get("abstract") or "").split())
    return PaperRecord(
        title=" ".join((_dau_tien(m.get("title")) or "").split()),
        year=nam,
        published=ngay,
        authors=[t for t in tac_gia if t],
        venue=_dau_tien(m.get("container-title")),
        abstract=abstract or None,
        citations=m.get("is-referenced-by-count"),
        ids={"doi": doi} if doi else {},
        url=m.get("URL") or (f"https://doi.org/{doi}" if doi else None),
        found_in=[NGUON],
        publication_type=m.get("type") or "",
    )


def search(query: str, limit: int) -> list[PaperRecord]:
    data = http_get(NGUON, URL.rstrip("/"), params={"query.bibliographic": query, "rows": limit}, timeout=7)
    items = (data.get("message") or {}).get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise SourceError("CROSSREF_BAD_RESPONSE", "thiếu trường items")
    records = []
    for i, item in enumerate(items[:limit]):
        if isinstance(item, dict):
            record = parse_message(item)
            record.rank = i
            records.append(record)
    return records


def lookup(doi: str) -> PaperRecord:
    from app.core import config

    email = config.settings.openalex_mailto
    try:
        data = http_get(NGUON, URL + doi, params={"mailto": email} if email else None)
    except SourceError as exc:
        if exc.status == 404:
            raise SourceError("DOI_NOT_FOUND", f"Crossref không có DOI {doi}") from None
        raise
    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
        raise SourceError("CROSSREF_BAD_RESPONSE", "thiếu trường 'message'")
    return parse_message(data["message"])
