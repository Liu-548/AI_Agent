from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from app.core.paper_contracts import (
    FIGURE_KINDS,
    FigureFindings,
    FigureKind,
    PaperItem,
    PaperReview,
    PaperReviewResult,
    ReviewPaper,
    ReviewStatus,
)


def test_contract_v2_models_and_legacy_names_are_available():
    assert FIGURE_KINDS == (
        "chart",
        "table",
        "diagram",
        "paper_figure",
        "paper_page",
        "not_scientific",
    )
    assert FigureKind.PAPER_FIGURE.value in FIGURE_KINDS

    figure = FigureFindings(
        kind=FigureKind.PAPER_FIGURE,
        caption="Caption",
        axes="x / y",
        data_table="| x | y |",
        highlights=("peak",),
        concepts=("inflation",),
        keywords_en=("inflation rate",),
        doi="10.1/example",
        description="Legacy description",
        search_clues=["Legacy clue"],
    )
    assert figure.is_scientific
    assert figure.description == "Legacy description"
    assert figure.search_clues == ["Legacy clue"]
    with pytest.raises(FrozenInstanceError):
        figure.title = "changed"

    paper = ReviewPaper(
        number=1,
        title="Paper",
        year=2024,
        venue="Journal",
        authors=["A"],
        citations=3,
        url="https://example.test/paper",
        label="doi: 10.1/example",
        relevance=3,
        relevance_reason="Directly relevant",
        has_abstract=True,
        goal="Goal",
        method="Method",
        result="Result",
        relation="Related",
    )
    review = PaperReview(status="ok", papers=[paper], report_md="Report")
    assert review.papers[0].number == 1


def test_legacy_paper_contract_constructors_remain_compatible():
    paper = PaperItem(title="Legacy paper", year=2021, doi="10.1/legacy")
    review = PaperReviewResult(
        query="legacy query",
        mode="standard",
        status=ReviewStatus.OK,
        summary="legacy summary",
        papers=[paper],
    )

    assert review.papers[0].doi == "10.1/legacy"
    assert review.summary == "legacy summary"
