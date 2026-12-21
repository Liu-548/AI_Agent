"""Tìm chú thích trong toàn văn mở của Europe PMC, xác minh trực tiếp trong thẻ fig."""

from __future__ import annotations

import re

from .base import PaperRecord, SourceError, http_get

URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NGUON = "europepmc"


def search(query: str, limit: int) -> list[PaperRecord]:
    words = re.findall(r"\w+", query)
    if len(words) < 8:
        return []
    phrase = " ".join(words[:8])
    params = {"query": f'"{phrase}" AND OPEN_ACCESS:Y', "format": "json", "pageSize": min(limit, 3)}
    data = http_get(NGUON, URL + "/search", params=params, timeout=4)
    items = (data.get("resultList") or {}).get("result")
    if not isinstance(items, list):
        raise SourceError("EUROPEPMC_BAD_RESPONSE", "thiếu resultList")
    results = []
    for item in items[:3]:
        pmc = item.get("pmcid") or ""
        if not re.fullmatch(r"PMC\d+", pmc):
            continue
        try:
            root = http_get(NGUON, f"{URL}/{pmc}/fullTextXML", expect="xml", timeout=4)
        except SourceError:
            root = None
        # Chỉ mục chỉ chọn ứng viên. XML lỗi thì cần so ảnh PDF độc lập.
        normalized = ""
        for caption in root.findall(".//fig/caption") if root is not None else []:
            text = " ".join(caption.itertext())
            fragment = " ".join(re.findall(r"\w+", text.casefold()))
            if phrase.casefold() in fragment:
                normalized = fragment
                break
        ids = {"pmc": pmc}
        if item.get("doi"):
            ids["doi"] = item["doi"].lower()
        if item.get("pmid"):
            ids["pmid"] = str(item["pmid"])
        year = str(item.get("pubYear") or "")
        results.append(PaperRecord(
            title=item.get("title") or "", ids=ids, year=int(year) if year.isdigit() else None,
            authors=[s.strip() for s in (item.get("authorString") or "").split(",") if s.strip()],
            venue=item.get("journalTitle"), citations=item.get("citedByCount"),
            url=f"https://europepmc.org/articles/{pmc}", found_in=[NGUON],
            matched_caption=normalized[:3000], rank=len(results),
        ))
    return results
