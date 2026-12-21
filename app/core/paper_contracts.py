"""Typed data contracts shared by the paper supervisor, research, and vision agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

FIGURE_KINDS = ("chart", "table", "diagram", "paper_figure", "paper_page", "not_scientific")


class ReviewStatus(str, Enum):
    OK = "ok"
    NO_DATA = "no_data"
    NEED_INPUT = "need_input"
    ERROR = "error"


class FigureKind(str, Enum):
    CHART = "chart"
    TABLE = "table"
    DIAGRAM = "diagram"
    PAPER_FIGURE = "paper_figure"
    PAPER_PAGE = "paper_page"
    NOT_SCIENTIFIC = "not_scientific"


@dataclass(frozen=True)
class FigureFindings:
    """Vision findings from one figure; unreadable fields remain empty."""

    kind: str
    title: str = ""
    caption: str = ""
    axes: str = ""
    data_table: str = ""
    highlights: Tuple[str, ...] = ()
    concepts: Tuple[str, ...] = ()
    keywords_en: Tuple[str, ...] = ()
    doi: str = ""
    description: str = ""
    search_clues: List[str] = field(default_factory=list)

    @property
    def is_scientific(self) -> bool:
        return self.kind != FigureKind.NOT_SCIENTIFIC


@dataclass
class ReviewPaper:
    """A paper retained in a review report."""

    number: int
    title: str
    year: Optional[int]
    venue: str
    authors: List[str]
    citations: Optional[int]
    url: str
    label: str
    relevance: int
    relevance_reason: str
    has_abstract: bool
    goal: str = ""
    method: str = ""
    result: str = ""
    relation: str = ""


@dataclass
class PaperReview:
    """Complete result returned by the research paper-review service."""

    status: str
    message: str = ""
    mode: str = "standard"
    keywords: List[str] = field(default_factory=list)
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    papers: List[ReviewPaper] = field(default_factory=list)
    report_md: str = ""
    markdown: str = ""
    filename: str = ""
    sources_failed: Dict[str, str] = field(default_factory=dict)
    removed_sentences: int = 0
    notes: List[str] = field(default_factory=list)


@dataclass
class PaperItem:
    """Legacy paper item retained for callers using the original contract."""

    title: str
    year: Optional[int] = None
    authors: List[str] = field(default_factory=list)
    venue: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    abstract: Optional[str] = None
    result: Optional[str] = None


@dataclass
class PaperReviewResult:
    """Legacy review result retained for callers using the original contract."""

    query: str
    mode: str
    status: ReviewStatus
    summary: str
    keywords: List[str] = field(default_factory=list)
    papers: List[PaperItem] = field(default_factory=list)
    message: Optional[str] = None
