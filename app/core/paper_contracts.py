"""Hợp đồng dữ liệu giữa Supervisor, Research, Vision và API (APP_SCOPE=papers)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Loại hình mà Vision được phép trả về.
FIGURE_KINDS = ("chart", "table", "diagram", "paper_figure", "paper_page", "not_scientific")


@dataclass(frozen=True)
class FigureFindings:
    """Vision đọc được gì từ MỘT hình. Trường không đọc được thì để rỗng, không đoán."""

    kind: str
    title: str = ""
    caption: str = ""                   # chú thích in trong hình, chép nguyên văn
    axes: str = ""                      # tên trục và đơn vị
    data_table: str = ""                # bảng Markdown; "~" = ước lượng, "?" = không đọc được
    highlights: Tuple[str, ...] = ()    # 2-4 điểm nổi bật, tiếng Việt, kèm giá trị và thời điểm
    concepts: Tuple[str, ...] = ()      # "lạm phát (inflation)"
    keywords_en: Tuple[str, ...] = ()   # cụm từ tiếng Anh dùng để tìm
    doi: str = ""                       # chỉ điền khi DOI in rõ trong hình
    paper_title: str = ""
    authors: Tuple[str, ...] = ()
    year: Optional[int] = None
    arxiv_id: str = ""
    pmid: str = ""
    abstract_excerpt: str = ""
    chart_notes: Tuple[str, ...] = ()
    extra_tables: Tuple[str, ...] = ()
    legend: Tuple[str, ...] = ()
    comparisons: Tuple[str, ...] = ()
    image_path: str = field(default="", repr=False, compare=False)  # nội bộ, không đưa vào báo cáo
    reference_line: str = ""
    id_hint: str = ""  # mã do mô hình đề xuất, không phải bằng chứng
    checks: Tuple[str, ...] = ()
    axis_details: Tuple[str, ...] = ()


@dataclass
class ReviewPaper:
    """Một bài báo được giữ lại trong báo cáo."""

    number: int                         # số [n] dùng để trích dẫn, do code đánh
    title: str
    year: Optional[int]
    venue: str
    authors: List[str]
    citations: Optional[int]            # None = không rõ, khác với 0
    url: str
    label: str                          # vd "doi: 10.1/abc", "http://arxiv.org/abs/2104.09864v5"
    relevance: int                      # 2 hoặc 3
    relevance_reason: str               # một câu tiếng Việt
    has_abstract: bool
    goal: str = ""
    method: str = ""
    result: str = ""
    relation: str = ""
    credibility: dict = field(default_factory=dict)


@dataclass
class PaperReview:
    """Kết quả của Research. API đọc object này để dựng câu trả lời."""

    status: str                         # "ok" | "no_data" | "need_input" | "error"
    message: str = ""                   # câu tiếng Việt cho người dùng khi status khác "ok"
    mode: str = "standard"
    keywords: List[str] = field(default_factory=list)
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    papers: List[ReviewPaper] = field(default_factory=list)
    report_md: str = ""                 # bản hiện trên web
    markdown: str = ""                  # nội dung file .md đầy đủ
    filename: str = ""
    sources_failed: Dict[str, str] = field(default_factory=dict)   # tên nguồn -> mã lỗi
    removed_sentences: int = 0
    notes: List[str] = field(default_factory=list)                 # cảnh báo cần hiện
    origin: dict = field(default_factory=dict)
    visual_only: bool = False
