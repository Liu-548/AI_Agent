"""Đối chiếu manh mối in trên ảnh. Điểm xếp ứng viên không phải xác suất."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from app.core.paper_contracts import FigureFindings

from .credibility import SOURCE_NAMES, assess
from .paper_tools import search_identity_sources
from .sources import crossref_source, europepmc_source, openalex_source, semantic_scholar_source
from .sources.base import PaperRecord, _arxiv_khong_version, _gop


def normalized(text: str) -> str:
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def heading(f: FigureFindings) -> str:
    return f.paper_title or (f.title if f.kind == "paper_page" else "")


def caption_text(f: FigureFindings) -> str:
    return re.sub(r"^\s*(?:fig(?:ure)?|hình)\.?\s*\d+[a-z]?\s*[:.\-–]?\s*", "", f.caption, flags=re.I)


def _author_match(printed, indexed) -> bool:
    # Có cả dạng "Nguyen T" và "Thi Nguyen". Tên đầy đủ cần khớp ít nhất hai phần.
    for a in printed:
        words = normalized(a).split()
        for b in indexed:
            other = normalized(b).split()
            if not words or not other:
                continue
            common = {w for w in words if len(w) > 1} & set(other)
            if not common:
                continue
            if len(common) >= 2 or min(len(words), len(other)) == 1:
                return True
            if any(x[0] == y[0] and min(len(x), len(y)) == 1
                   for x in words if x not in common for y in other if y not in common):
                return True
    return False


def _ids(ids: dict) -> dict:
    return {k: _arxiv_khong_version(v) if k == "arxiv" else v.lower()
            for k, v in ids.items() if v}


def _groups(records):
    """Chỉ gộp ứng viên cùng mã, tránh gộp nhầm hai bài trùng tên."""
    groups = []
    for r in records:
        ids = _ids(r.ids)
        for known, group in groups:
            keys = ids.keys() & known.keys()
            if keys and all(ids[k] == known[k] for k in keys):
                known.update(ids)
                group.append(r)
                break
        else:
            groups.append((ids, [r]))
    for _, group in groups:
        record = _gop(group)
        record.matched_caption = max((r.matched_caption for r in group), key=len)
        yield record


def _compare(f, record):
    a, b = normalized(heading(f)), normalized(record.title)
    ratio = SequenceMatcher(None, a, b, autojunk=False).ratio() if a else 0
    author = _author_match(f.authors, record.authors)
    year = bool(f.year and f.year == record.year)
    excerpt = normalized(f.abstract_excerpt)
    quote = len(excerpt.split()) >= 8 and excerpt in normalized(record.abstract or "")
    caption = normalized(caption_text(f))
    same_caption = len(caption.split()) >= 8 and caption in normalized(record.matched_caption)
    reasons, conflicts = [], []
    if a and a == b:
        reasons.append("trùng tiêu đề")
    elif ratio >= .83:
        reasons.append("tiêu đề gần giống")
    elif a:
        conflicts.append("khác tiêu đề")
    if a and re.findall(r"\d+", a) != re.findall(r"\d+", b):
        conflicts.append("khác số trong tiêu đề")
    if author:
        reasons.append("khớp tác giả")
    elif f.authors and record.authors:
        conflicts.append("không khớp tác giả")
    if year:
        reasons.append("khớp năm")
    elif f.year and record.year and abs(f.year - record.year) > 1:
        conflicts.append("khác năm")
    if quote:
        reasons.append("trùng đoạn tóm tắt")
    if same_caption:
        reasons.append("trùng chú thích trong toàn văn")
    ids = _ids(record.ids)
    for key, value in _ids({"arxiv": f.arxiv_id, "pmid": f.pmid, "doi": f.doi}).items():
        if key in ids and ids[key] != value:
            conflicts.append("khác mã " + key.upper())
    shared = bool(assess(record)["shared_ids"])
    strong = (
        (a == b and len(a.split()) >= 4 and (author or quote or (shared and len(a.split()) >= 8)))
        or (ratio >= .92 and author and (year or quote) and len(a.split()) >= 5)
        or (same_caption and len(caption.split()) >= 14 and len(set(caption.split())) >= 10)
        or (quote and len(excerpt.split()) >= 16 and (author or year or shared))
    )
    score = ratio + .18 * author + .07 * year + .35 * quote + .6 * same_caption - .5 * len(conflicts)
    return score, bool(strong and not conflicts), reasons, conflicts


def candidate(record, reasons, conflicts=()):
    return dict(title=record.title, year=record.year, authors=record.authors[:4], ids=record.ids, venue=record.venue,
                url=record.url if re.match(r"^https?://[^\s]+$", record.url or "") else "",
                reasons=reasons, conflicts=list(conflicts), credibility=assess(record))


def identify(f: FigureFindings, lookup, parse_id) -> tuple[PaperRecord | None, dict]:
    ids = [parse_id(f.doi), ("arxiv", _arxiv_khong_version(f.arxiv_id)) if f.arxiv_id else None,
           ("pubmed", f.pmid) if f.pmid else None]
    unresolved = False
    for pair in ids:
        if not pair:
            continue
        kind, code = pair
        record = lookup(kind, code)
        key = "pmid" if kind == "pubmed" else kind
        if record and _ids(record.ids).get(key) == code.lower():
            _, _, reasons, conflicts = _compare(f, record)
            if not conflicts:
                reasons.insert(0, "khớp mã " + key.upper() + " in trên ảnh")
                return record, dict(status="identifier", candidates=[candidate(record, reasons)])
        unresolved = True

    title = " ".join(heading(f).split())[:350]
    caption = caption_text(f)
    excerpt = f.abstract_excerpt
    phrase = excerpt if len(excerpt.split()) >= 8 else caption
    by_title = len(normalized(title).split()) >= 3 or len(title) >= 20
    query = title if by_title else " ".join(phrase.split()[:16])
    jobs = []
    if by_title or len(normalized(query).split()) >= 8:
        jobs.extend([("openalex", openalex_source, query), ("semantic_scholar", semantic_scholar_source, query)])
    if by_title:
        jobs.append(("crossref", crossref_source, " ".join([title, *f.authors[:1]]).strip()))
    if len(normalized(caption).split()) >= 8:
        jobs.append(("europepmc", europepmc_source, caption[:600]))
    if not jobs:
        return None, dict(status="insufficient", candidates=[], unresolved_id=unresolved)
    rows, failed = search_identity_sources(jobs)
    ranked = []
    for r in _groups(rows):
        score, strong, reasons, conflicts = _compare(f, r)
        if reasons and (score >= .72 or "trùng đoạn tóm tắt" in reasons or "trùng chú thích trong toàn văn" in reasons):
            ranked.append((score, strong, r, reasons, conflicts))
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    match = bool(ranked and ranked[0][1] and not unresolved and not any(row[1] for row in ranked[1:])
                 and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= .12))
    status = "likely" if match else ("ambiguous" if ranked else "unconfirmed")
    return (ranked[0][2] if match else None), dict(
        status=status, unresolved_id=unresolved, unavailable=[SOURCE_NAMES.get(s, s) for s in failed],
        candidates=[candidate(r, evidence, conflicts)
                    for _, _, r, evidence, conflicts in ranked[:1 if match else 3]],
    )
