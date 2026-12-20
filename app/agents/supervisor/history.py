"""Ngữ cảnh ngắn cho câu hỏi sau báo cáo, không đưa cả file Markdown vào model."""

import json


def previous_report_context(extras: dict) -> str:
    try:
        papers = [
            {k: str(p.get(k) or "")[:350] for k in
             ("number", "title", "year", "result", "relation", "url")}
            for p in extras.get("papers", [])[:20] if isinstance(p, dict)
        ]
        if not papers:
            return ""
        return "[PREVIOUS REPORT]\n" + json.dumps(
            {"keywords": extras.get("keywords", []), "papers": papers}, ensure_ascii=False
        )
    except (TypeError, ValueError, AttributeError):
        return ""
