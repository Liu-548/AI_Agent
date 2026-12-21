"""Compact context from a previous paper review."""

from __future__ import annotations

from collections.abc import Mapping

MAX_PAPERS = 20
MAX_LINE_CHARS = 250
MAX_RESULT_CHARS = 120


def _text(value) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _field(item, name: str):
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def _keywords_text(keywords) -> str:
    if isinstance(keywords, str):
        return _text(keywords)
    if isinstance(keywords, (list, tuple)):
        return "; ".join(value for value in (_text(k) for k in keywords) if value)
    return ""


def previous_report_context(extras: dict) -> str:
    """Format a compact paper list; return an empty string when no papers exist."""
    if not isinstance(extras, Mapping):
        return ""
    papers = extras.get("papers")
    if not isinstance(papers, (list, tuple)) or not papers:
        return ""

    header = "[PREVIOUS REPORT]"
    keywords = _keywords_text(extras.get("keywords"))
    if keywords:
        header += f" keywords: {keywords}"
    lines = [_truncate(header, MAX_LINE_CHARS)]

    for index, item in enumerate(papers[:MAX_PAPERS], start=1):
        title = _text(_field(item, "title"))
        year = _text(_field(item, "year"))
        doi = _text(_field(item, "doi"))
        label = _text(_field(item, "label"))
        result = _truncate(_text(_field(item, "result")), MAX_RESULT_CHARS)

        details = []
        if title:
            details.append(title)
        if year:
            details.append(f"({year})")
        if doi:
            details.append(f"doi: {doi}")
        elif label:
            details.append(label)
        if details or result:
            line = f"[{index}]"
            if details:
                line += f" {' '.join(details)}"
            if result:
                line += f" | result: {result}"
            lines.append(_truncate(line, MAX_LINE_CHARS))

    if len(lines) == 1:
        return ""
    lines.append("[END PREVIOUS REPORT]")
    return "\n".join(lines)
