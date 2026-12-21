from __future__ import annotations

from types import ModuleType

from app.agents.supervisor import paper_tools
from app.core.paper_contracts import (
    FigureFindings,
    FigureKind,
    PaperItem,
    PaperReview,
    PaperReviewResult,
    ReviewPaper,
    ReviewStatus,
)


def _bypass_budget(monkeypatch):
    monkeypatch.setattr(paper_tools, "_giu_ngan_sach", lambda *_args: None)


def test_paper_tools_keep_contract_names():
    assert [tool.name for tool in paper_tools.PAPER_TOOLS] == [
        "vision_agent_tool",
        "research_agent_tool",
    ]


def test_read_figure_uses_contract_module_signature(monkeypatch):
    module = ModuleType("figure")
    calls = []

    def reader(image_ref, question, vision_llm=None):
        calls.append((image_ref, question, vision_llm))
        return "read"

    module.read_figure = reader
    monkeypatch.setattr(paper_tools, "import_module", lambda _name: module)

    result = paper_tools.read_figure("chart.png", "explain peak", vision_llm="vision")

    assert result == "read"
    assert calls == [("chart.png", "explain peak", "vision")]


def test_read_figure_falls_back_to_legacy_module_and_signature(monkeypatch):
    module = ModuleType("figure_reader")
    calls = []

    def legacy_reader(image_ref):
        calls.append(image_ref)
        return "legacy read"

    module.read_figure = legacy_reader

    def load_module(name):
        if name == "app.agents.vision_agent.figure":
            raise ModuleNotFoundError(name)
        assert name == "app.agents.vision_agent.figure_reader"
        return module

    monkeypatch.setattr(paper_tools, "import_module", load_module)

    result = paper_tools.read_figure("chart.png", "question")

    assert result == "legacy read"
    assert calls == ["chart.png"]


def test_figure_tool_resolves_image_id_and_records_findings(monkeypatch):
    _bypass_budget(monkeypatch)
    paths = []
    monkeypatch.setattr(paper_tools, "read_figure", lambda path: (
        paths.append(path) or FigureFindings(kind=FigureKind.CHART, title="Sales")
    ))
    findings = []
    config = {
        "configurable": {
            "image_resolver": lambda image_id: f"image-{image_id}.png",
            "figure_findings": findings,
        }
    }

    result = paper_tools.figure_tool.invoke({"query": "IMG2"}, config=config)

    assert result.startswith("FIGURE_OK: 1 figure read (chart: Sales).")
    assert paths == ["image-2.png"]
    assert len(findings) == 1 and findings[0].is_scientific


def test_figure_tool_adds_sentinel_and_returns_first_read_error(monkeypatch):
    _bypass_budget(monkeypatch)
    monkeypatch.setattr(paper_tools, "read_figure", lambda _path: "ERROR: READ_FAILED | bad image")
    findings = []
    config = {"configurable": {"image_paths": ["image.png"], "figure_findings": findings}}

    result = paper_tools.figure_tool.invoke({"query": "read image"}, config=config)

    assert result == "ERROR: READ_FAILED | bad image"
    assert len(findings) == 1
    assert findings[0].kind == FigureKind.NOT_SCIENTIFIC


def test_paper_review_preserves_question_filters_figures_and_returns_review(monkeypatch):
    _bypass_budget(monkeypatch)
    review = PaperReviewResult(
        query="full question",
        mode="standard",
        status=ReviewStatus.OK,
        summary="summary",
        keywords=["alpha"],
        papers=[PaperItem(title="Paper A")],
    )
    calls = []

    def fake_review(question, mode, figures, pdf_path):
        calls.append((question, mode, figures, pdf_path))
        return review

    monkeypatch.setattr(paper_tools, "run_paper_review", fake_review)
    chart = FigureFindings(kind=FigureKind.CHART, title="Chart")
    findings = [FigureFindings(kind=FigureKind.NOT_SCIENTIFIC), chart]
    config = {
        "configurable": {
            "user_question": "full original question",
            "research_mode": "standard",
            "pdf_path": "paper.pdf",
            "image_paths": ["chart.png"],
            "figure_findings": findings,
        }
    }

    result, artifact = paper_tools.paper_review_tool.func("short query", config=config)

    assert result.startswith("OK: 1 papers.")
    assert artifact == {"paper_review": review}
    question, mode, figures, pdf_path = calls[0]
    assert "short query" in question and "full original question" in question
    assert mode == "standard"
    assert figures == [chart]
    assert pdf_path == "paper.pdf"


def test_paper_review_tool_accepts_new_paper_review_contract(monkeypatch):
    _bypass_budget(monkeypatch)
    review = PaperReview(
        status="ok",
        keywords=["rotary position embedding"],
        papers=[
            ReviewPaper(
                number=1,
                title="RoFormer",
                year=2021,
                venue="arXiv",
                authors=["A"],
                citations=None,
                url="https://arxiv.org/abs/2104.09864",
                label="http://arxiv.org/abs/2104.09864",
                relevance=3,
                relevance_reason="Directly relevant.",
                has_abstract=True,
                result="Introduces rotary position embedding.",
            )
        ],
    )
    monkeypatch.setattr(paper_tools, "run_paper_review", lambda *_args: review)

    result, artifact = paper_tools.paper_review_tool.func(
        "rotary position embedding",
        config={"configurable": {"figure_findings": [], "research_mode": "standard"}},
    )

    assert result.startswith("OK: 1 papers.")
    assert artifact == {"paper_review": review}


def test_paper_review_requires_vision_for_attached_images(monkeypatch):
    _bypass_budget(monkeypatch)
    config = {"configurable": {"image_paths": ["chart.png"], "figure_findings": []}}

    result = paper_tools.paper_review_tool.invoke({"query": "review"}, config=config)

    assert result == "ERROR: FIGURE_NOT_READ | call vision_agent_tool first"
