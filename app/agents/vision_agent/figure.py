"""Đọc một hình cho Research. Không phụ thuộc API, YOLO hay vòng ReAct."""

from __future__ import annotations

import json
from dataclasses import replace
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.contracts import tool_error
from app.core.model_pool import phan_loai_loi
from app.core.paper_contracts import FIGURE_KINDS, FigureFindings
from app.core.pretty import message_text

from .chart import UNCHECKED_TICKS, cell, chart_table, check_hourly_curves, detail_views
from .image_utils import encode_image
from .prompts import FIGURE_PROMPT
from .validation import axes_summary, table_checks, column_checks

log = logging.getLogger(__name__)


def _object(text: str) -> dict | None:
    # raw_decode chấp nhận cả JSON trong khối Markdown và dấu ngoặc trong caption.
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) and isinstance(obj.get("kind"), str) else None


def _table(value) -> str:
    """Chấp nhận một chuỗi Markdown hoặc danh sách các dòng do model trả."""
    if isinstance(value, list):
        value = "\n".join(row for row in value if isinstance(row, str))
    if not isinstance(value, str):
        return ""
    lines = []
    for row in value.strip().splitlines():
        row = row.strip()
        if "|" in row:
            cells = [cell(part) for part in row.removeprefix("|").removesuffix("|").split("|")]
            if len(cells) >= 2:
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _pages(table: str) -> tuple[str, tuple[str, ...]]:
    """Mỗi phần có tối đa 40 dòng và lặp tiêu đề để Markdown vẫn đọc được."""
    lines = table.splitlines()
    if len(lines) <= 40:
        return table, ()
    header = lines[:2] if re.fullmatch(r"[\s|:-]+", lines[1]) else []
    size = 40 - len(header)
    pages = ["\n".join(header + lines[i:i + size]) for i in range(len(header), len(lines), size)]
    return pages[0], tuple(pages[1:])


def _printed_bars(pairs) -> tuple[str, tuple]:
    labels = {}
    for pair in pairs if isinstance(pairs, list) else []:
        if isinstance(pair, dict):
            pair = [pair.get("x"), pair.get("label", pair.get("value"))]
        if not isinstance(pair, list) or len(pair) < 2:
            continue
        x, label = map(cell, pair[:2])
        if not x:
            continue
        if not re.fullmatch(r"[+−-]?\d+(?:[., ]\d+)*%?", label):
            label = "?"
        labels[x] = label if x not in labels or labels[x] == label else "?"
    if not labels:
        return "", ()
    lines = ["| Mốc X | Số in trên đỉnh cột |", "|---|---|"]
    lines.extend(f"| {x} | {value} |" for x, value in labels.items())
    highlights = [f"Nhãn tại {x} là {v}." for x, v in labels.items() if v != "?"]
    return "\n".join(lines), tuple(highlights[:4])


def _keywords(question, phrases, concepts):
    requested = re.search(r"\b(\d+)\s+(?:cụm\s+)?(?:từ\s*khóa|từ\s*khoá|keywords?|search phrases?)", question, re.I)
    limit = min(int(requested[1]), 5) if requested else 5
    unique = {}
    for phrase in phrases:
        unique.setdefault(phrase.casefold(), phrase)
    if requested and len(unique) < limit:
        for term in concepts:
            pair = bilingual(term)
            if pair and 2 <= len(pair[1].split()) <= 6:
                unique.setdefault(pair[1].casefold(), pair[1])
    return tuple(unique.values())[:limit]


def bilingual(term):
    match = re.fullmatch(r"(.+?)\s*\(([^()]*)\)", term.strip())
    if not match or not all(v.strip() for v in match.groups()):
        return None
    a, b = (cell(s) for s in match.groups())
    if a.isascii() and not b.isascii():
        a, b = b, a
    return a, b


def _observation_table(points: tuple[str, ...]) -> str:
    """Giữ nguyên nhận xét có số liệu nếu không tách an toàn được cặp x/y."""
    rows = []
    for point in points:
        if len(re.findall(r"\d+(?:[.,]\d+)?", point)) >= 2:
            rows.append(f"| {len(rows)+1} | ~ {cell(point).lstrip('~ ')} |")
    return "\n".join(["| # | Quan sát ước lượng từ hình |", "|---|---|", *rows]) if rows else ""


def _clean(obj: dict, question: str = "", image_data: str = "") -> FigureFindings | str:
    def field(key: str) -> str:
        value = obj.get(key)
        return value.strip() if isinstance(value, str) else ""

    def items(key: str, count: int, limit: int) -> tuple[str, ...]:
        values = obj.get(key)
        if not isinstance(values, list):
            return ()
        clean = (v.strip() for v in values if isinstance(v, str) and v.strip())
        if key == "keywords_en":
            clean = (" ".join(v.split()[:6]) for v in clean)
        clean = (v[:limit] for v in clean)
        return tuple(dict.fromkeys(clean))[:count]

    kind = field("kind")
    if kind not in FIGURE_KINDS or kind == "not_scientific":
        return FigureFindings(kind="not_scientific")
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", field("doi"), flags=re.I)
    series = obj.get("series")
    if isinstance(series, dict):
        series = [series]
    series = series if isinstance(series, list) else []
    is_pie = field("plot_type") == "pie" or bool(re.search(r"pie chart|hình tròn|biểu đồ tròn", question, re.I))
    table, points = _printed_bars(obj.get("bar_labels"))
    notes, comparisons = (), ()
    if table:
        notes = ("Các nhãn in trên cột được chép riêng. Không dùng chúng để suy ra chiều cao hoặc số liệu từng vùng màu.",)
    else:
        checked = check_hourly_curves(series, image_data) if image_data else ()
        table, points, notes, comparisons = chart_table(series, question)
        if checked:
            if len(checked) == len(series):
                notes = tuple(n for n in notes if n != UNCHECKED_TICKS)
            notes += ("Đã đo lại theo vị trí đường màu từng giờ trên ảnh (" + ", ".join(checked) + ").",)
    if is_pie and table and _table(obj.get("data_table")):
        # Không làm mất bảng tỷ lệ khi ô bên cạnh cũng có chuỗi đo được.
        pie_table = _table(obj["data_table"])
        if "%" in pie_table:
            table = pie_table
            points = items("highlights", 4, 150)
            comparisons = ()
    if not table:
        points = items("highlights", 4, 150)
        table = _table(obj.get("data_table"))
        if not table and (kind == "chart" or (kind == "paper_figure" and (obj.get("axes") or series))):
            table = _observation_table(points)
            if table:
                notes += ("Chỉ đọc được các nhận xét định lượng, chưa tách được mỗi giá trị theo trục.",)
    axes = field("axes")
    if isinstance(obj.get("axes"), dict):
        axes = " · ".join(f"{cell(k)}: {cell(v)}" for k, v in obj["axes"].items() if cell(v))
    elif isinstance(obj.get("axes"), list):
        axes = " · ".join(cell(v) for v in obj["axes"] if cell(v))
    axes = re.sub(r"\b([xy])[_ ]axis\s*:\s*", lambda m: "Trục " + m[1].upper() + " · ", axes, flags=re.I)
    year = str(obj.get("year", ""))
    arxiv = re.sub(r"^arxiv:\s*", "", field("arxiv_id"), flags=re.I)
    pmid = re.sub(r"^pmid:\s*", "", str(obj.get("pmid", "")).strip(), flags=re.I)
    panels = obj.get("plot_axes")
    panels = panels if isinstance(panels, list) and panels else series
    checks = table_checks(table, is_pie) + column_checks(table, panels)
    if is_pie and not panels and not axes and re.search(r"trục|axes|axis", question, re.I):
        notes += ("Chưa đọc đủ trục của ô còn lại. Hãy gửi riêng ô đó để đối chiếu.",)
    table, extra = _pages(table)
    concepts = items("concepts", 3, 150)
    keywords = _keywords(question, items("keywords_en", 5, 60), concepts)
    result = FigureFindings(
        kind=kind, title=field("title"), caption=field("caption"), axes=axes,
        axis_details=axes_summary(panels), checks=checks,
        data_table=table, highlights=points,
        chart_notes=notes, concepts=concepts, extra_tables=extra, comparisons=comparisons,
        legend=items("legend", 64, 100),
        paper_title=field("paper_title")[:400], authors=items("authors", 8, 100),
        year=int(year) if re.fullmatch(r"(?:1[6-9]|20)\d{2}", year) else None,
        arxiv_id=arxiv if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv) else "",
        pmid=pmid if re.fullmatch(r"[1-9]\d{0,8}", pmid) else "",
        abstract_excerpt=" ".join(field("abstract_excerpt").split()[:25])[:300],
        keywords_en=keywords,
        doi=doi if re.fullmatch(r"10\.\d{4,9}/[^\s<>\"']+", doi) else "",
    )
    # Một chú thích không chứng minh danh tính bài. Chỉ nhận dòng thư mục
    # trên trang bài báo. Mã suy đoán chỉ dùng lấy PDF để kiểm tra ảnh.
    ref = " ".join(field("printed_reference").split())[:500]
    if kind != "paper_page":
        result = replace(result, paper_title="", authors=(), year=None, abstract_excerpt="",
                         arxiv_id="", pmid="", id_hint=result.doi)
        if "printed_reference" in obj or field("paper_title") or len(result.caption.split()) >= 8:
            result = replace(result, doi="")
    else:
        def in_line(code):
            return code and re.search(r"(?<!\w)" + re.escape(code) + r"(?!\w)", ref, re.I)
        if re.search(r"\.[gt]\d{3}$", result.doi, re.I):
            result = replace(result, doi="", id_hint=result.doi.rsplit(".", 1)[0])
        result = replace(result, reference_line=ref,
                         doi=result.doi if in_line(result.doi) or "printed_reference" not in obj else "",
                         id_hint=result.id_hint or ("" if in_line(result.doi) else result.doi),
                         pmid=result.pmid if in_line(result.pmid) else "",
                         arxiv_id=result.arxiv_id if in_line(result.arxiv_id) else "")
    if result.axis_details:
        result = replace(result, axes=" / ".join(filter(None, [result.axes, *result.axis_details])))
    if not (result.title or result.caption or result.concepts or result.keywords_en
            or result.axes or result.legend or (table and points)
            or result.paper_title or result.doi or result.pmid or result.arxiv_id
            or result.abstract_excerpt):
        return tool_error("FIGURE_NO_CLUES", "Chưa đọc được chủ đề. Hãy gửi hình rõ hơn hoặc thêm từ khóa.")
    return result


def read_figure(image_ref: str, question: str, vision_llm=None) -> FigureFindings | str:
    """Một lần đọc, chỉ thử lại một lần nếu không lấy được đối tượng JSON."""
    try:
        data, mime = encode_image(image_ref, get_mime_type=True)
        if not data or not mime:
            return tool_error("IMAGE_UNREADABLE", "Không đọc được ảnh. Hãy gửi lại ảnh rõ hơn.")
        if vision_llm is None:
            from app.core.llm import get_llm

            vision_llm = get_llm("describe")
        user = HumanMessage(content=[
            {"type": "text", "text": question or "Read this scientific figure."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
            *detail_views(data),
        ])
        for suffix in ("", "\nPrevious output was invalid. Return valid JSON with kind, no fences."):
            reply = vision_llm.invoke([SystemMessage(content=FIGURE_PROMPT + suffix), user])
            obj = _object(message_text(getattr(reply, "content", reply)))
            if obj is not None:
                f = _clean(obj, question, data)
                if isinstance(f, FigureFindings) and f.kind != "not_scientific":
                    return replace(f, image_path=str(image_ref) if not str(image_ref).startswith("http") else "")
                return f
        return tool_error("FIGURE_INVALID_JSON", "Không đọc được kết quả phân tích hình. Hãy thử lại.")
    except Exception as exc:
        _, _, reason = phan_loai_loi(exc)
        log.warning("Vision: %s (%s)", type(exc).__name__, reason or "không rõ nguyên nhân")
        if reason == "mất kết nối":
            return tool_error("VISION_CONNECTION", "Máy chủ không kết nối được với dịch vụ AI đọc ảnh. "
                              "Hãy kiểm tra kết nối Internet của máy chạy ứng dụng rồi gửi lại ảnh.")
        if reason == "quá thời gian chờ":
            return tool_error("VISION_TIMEOUT", "Dịch vụ đọc ảnh phản hồi quá chậm. Hãy thử lại sau.")
        if reason.startswith("hết hạn mức"):
            return tool_error("VISION_QUOTA", "Dịch vụ đọc ảnh đã hết hạn mức. Hãy thử lại khi hạn mức được cấp lại.")
        if reason == "key bị từ chối":
            return tool_error("VISION_AUTH", "Dịch vụ đọc ảnh từ chối xác thực. Hãy kiểm tra API key của mô hình Vision.")
        return tool_error("VISION_LLM_FAILED", "Chưa phân tích được hình. Vui lòng thử lại sau.")
