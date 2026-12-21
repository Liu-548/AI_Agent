from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agents.supervisor import agent as supervisor_agent
from app.agents.supervisor import paper_tools
from app.agents.supervisor.history import previous_report_context
from app.agents.supervisor.prompts import (
    PAPERS_SUPERVISOR_PROMPT,
    SUPERVISOR_PROMPT_TEMPLATE,
)
from app.agents.supervisor.tools import SUPERVISOR_TOOLS
from app.core.config import Settings
from app.core.paper_contracts import (
    FigureFindings,
    FigureKind,
    PaperReview,
    PaperReviewResult,
    ReviewPaper,
    ReviewStatus,
)
from tests.fakes import FakeToolCallingModel, tool_call


def _set_scope(monkeypatch, scope: str) -> None:
    import app.core.config as config_module

    monkeypatch.setattr(config_module, "settings", Settings(app_scope=scope))


def _capture_supervisor_defaults(monkeypatch, scope: str):
    _set_scope(monkeypatch, scope)
    captured = {}
    model = FakeToolCallingModel(responses=[AIMessage(content="done")])
    monkeypatch.setattr(supervisor_agent, "kem_ngay", lambda prompt: prompt)

    def fake_create_react_agent(model, tools, prompt):
        model.bind_tools(tools)
        captured.update(tools=tools, prompt=prompt)
        return object()

    monkeypatch.setattr(supervisor_agent, "create_react_agent", fake_create_react_agent)
    supervisor_agent.build_supervisor(model=model)
    return captured, model


def _messages_with_tool_content(result) -> list[str]:
    return [
        str(message.content)
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]


def _review_result(status=ReviewStatus.OK, message=""):
    return PaperReviewResult(
        query="research topic",
        mode="standard",
        status=status,
        summary="review",
        keywords=["research topic"],
        papers=[],
        message=message,
    )


def test_papers_scope_loads_exact_tools_and_new_prompt(monkeypatch):
    from app.agents.supervisor.paper_tools import PAPER_TOOLS

    captured, model = _capture_supervisor_defaults(monkeypatch, "papers")

    assert captured["tools"] == PAPER_TOOLS
    assert model.bound_tool_names == ["vision_agent_tool", "research_agent_tool"]
    assert captured["prompt"] == PAPERS_SUPERVISOR_PROMPT


def test_all_scope_keeps_existing_tools_and_prompt(monkeypatch):
    captured, model = _capture_supervisor_defaults(monkeypatch, "all")

    assert captured["tools"] == SUPERVISOR_TOOLS
    assert set(model.bound_tool_names) == {tool.name for tool in SUPERVISOR_TOOLS}
    assert captured["prompt"] == SUPERVISOR_PROMPT_TEMPLATE.format(
        agent_catalog=supervisor_agent.agent_catalog()
    )


def test_invalid_app_scope_raises_runtime_error(monkeypatch):
    _set_scope(monkeypatch, "abc")

    with pytest.raises(RuntimeError, match="APP_SCOPE='abc'"):
        supervisor_agent.build_supervisor(
            model=FakeToolCallingModel(responses=[AIMessage(content="unused")])
        )


def test_vision_then_research_passes_figure_findings(monkeypatch):
    _set_scope(monkeypatch, "papers")
    events = []
    figure = FigureFindings(
        kind=FigureKind.CHART,
        title="Annual trend",
        search_clues=["trend in 2008"],
    )
    monkeypatch.setattr(paper_tools, "read_figure", lambda _path: events.append("vision") or figure)

    def fake_review(question, mode, figures, pdf_path):
        events.append("research")
        assert question == "explain the 2008 peak"
        assert mode == "standard"
        assert figures == [figure]
        assert pdf_path is None
        return _review_result()

    monkeypatch.setattr(paper_tools, "run_paper_review", fake_review)
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[tool_call("vision_agent_tool", {"query": "read the chart"}, "vision")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(
                        "research_agent_tool",
                        {"query": "explain the 2008 peak"},
                        "research",
                    )
                ],
            ),
            AIMessage(content="Review complete."),
        ]
    )
    graph = supervisor_agent.build_supervisor(model=model)
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "explain the 2008 peak"}]},
        config={
            "configurable": {
                "image_paths": ["chart.png"],
                "figure_findings": [],
                "research_mode": "standard",
            }
        },
    )

    assert events == ["vision", "research"]
    assert _messages_with_tool_content(result)[0].startswith("FIGURE_OK:")


def test_research_before_vision_is_blocked_for_attached_image(monkeypatch):
    _set_scope(monkeypatch, "papers")
    review_calls = []
    monkeypatch.setattr(
        paper_tools,
        "run_paper_review",
        lambda *args: review_calls.append(args) or _review_result(),
    )
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("research_agent_tool", {"query": "review this image"}, "research")
                ],
            ),
            AIMessage(content="Please read the image first."),
        ]
    )
    graph = supervisor_agent.build_supervisor(model=model)
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "review this image"}]},
        config={"configurable": {"image_paths": ["chart.png"], "figure_findings": []}},
    )

    assert any("ERROR: FIGURE_NOT_READ" in text for text in _messages_with_tool_content(result))
    assert review_calls == []


def test_non_scientific_figure_is_not_passed_to_research(monkeypatch):
    _set_scope(monkeypatch, "papers")
    monkeypatch.setattr(
        paper_tools,
        "read_figure",
        lambda _path: FigureFindings(kind=FigureKind.NOT_SCIENTIFIC),
    )
    research_figures = []

    def fake_review(_question, _mode, figures, _pdf_path):
        research_figures.extend(figures)
        return _review_result(ReviewStatus.NEED_INPUT, "What topic should I search?")

    monkeypatch.setattr(paper_tools, "run_paper_review", fake_review)
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[tool_call("vision_agent_tool", {"query": "read image"}, "vision")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("research_agent_tool", {"query": "find related papers"}, "research")
                ],
            ),
            AIMessage(content="What research topic would you like?"),
        ]
    )
    graph = supervisor_agent.build_supervisor(model=model)
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "find related papers"}]},
        config={
            "configurable": {
                "image_paths": ["photo.png"],
                "figure_findings": [],
                "research_mode": "standard",
            }
        },
    )

    contents = _messages_with_tool_content(result)
    assert any("FIGURE_NOT_SCIENTIFIC" in text for text in contents)
    assert research_figures == []


def test_long_original_outline_is_forwarded_after_shortened_query(monkeypatch):
    _set_scope(monkeypatch, "papers")
    original = ("Full paper outline: " + ("methods and results " * 100)).strip()
    received = []
    monkeypatch.setattr(
        paper_tools,
        "run_paper_review",
        lambda question, *_args: received.append(question) or _review_result(),
    )
    config = {
        "configurable": {
            "user_question": original,
            "research_mode": "standard",
            "figure_findings": [],
        }
    }

    paper_tools.paper_review_tool.invoke({"query": "Shortened topic"}, config=config)

    assert received == [f"Shortened topic\n\nOriginal user message:\n{original}"]


def test_review_exception_returns_error_without_breaking_graph(monkeypatch):
    _set_scope(monkeypatch, "papers")

    def failing_review(*_args):
        raise RuntimeError("review backend unavailable")

    monkeypatch.setattr(paper_tools, "run_paper_review", failing_review)
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[tool_call("research_agent_tool", {"query": "find papers"}, "research")],
            ),
            AIMessage(content="The review failed."),
        ]
    )
    graph = supervisor_agent.build_supervisor(model=model)

    result = graph.invoke({"messages": [{"role": "user", "content": "find papers"}]})

    assert _messages_with_tool_content(result)[0].startswith("ERROR:")
    assert result["messages"][-1].content == "The review failed."


def test_third_research_call_is_rejected_in_papers_scope(monkeypatch):
    _set_scope(monkeypatch, "papers")
    review_calls = []
    monkeypatch.setattr(
        paper_tools,
        "run_paper_review",
        lambda *args: review_calls.append(args) or _review_result(),
    )
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[tool_call("research_agent_tool", {"query": "search 1"}, "r1")],
            ),
            AIMessage(
                content="",
                tool_calls=[tool_call("research_agent_tool", {"query": "search 2"}, "r2")],
            ),
            AIMessage(
                content="",
                tool_calls=[tool_call("research_agent_tool", {"query": "search 3"}, "r3")],
            ),
            AIMessage(content="I have enough information."),
        ]
    )
    graph = supervisor_agent.build_supervisor(model=model)

    result = graph.invoke({"messages": [{"role": "user", "content": "research"}]})

    assert len(review_calls) == 2
    assert any(
        "ERROR: CALL_BUDGET_AGENT_LIMIT" in text
        for text in _messages_with_tool_content(result)
    )


def test_previous_report_context_with_sample_fixture():
    fixture_path = Path(__file__).parent / "fixtures" / "paper_review_sample.json"
    extras = json.loads(fixture_path.read_text(encoding="utf-8"))

    context = previous_report_context(extras)

    assert context.startswith("[PREVIOUS REPORT] keywords: rotary position embedding;")
    assert "[1] RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)" in context
    assert "[2] RoFormer: Enhanced Transformer with Rotary Position Embedding (2023)" in context
    assert " | result: Introduces rotary position embedding" in context
    assert "doi: 10.1016/j.neucom.2023.127063 | result: Reports the journal publication" in context
    assert context.endswith("[END PREVIOUS REPORT]")


def test_paper_review_fixture_parses_as_new_contract():
    fixture_path = Path(__file__).parent / "fixtures" / "paper_review_sample.json"
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    papers = [ReviewPaper(**paper) for paper in payload["papers"]]

    review = PaperReview(**{**payload, "papers": papers})

    assert review.status == "ok"
    assert len(review.papers) == 2
    assert review.papers[1].label == "doi: 10.1016/j.neucom.2023.127063"
    assert "rotary position encoding" in review.report_md


def test_previous_report_context_without_papers_is_empty():
    assert previous_report_context({}) == ""


def test_previous_report_context_ignores_missing_fields():
    context = previous_report_context(
        {"papers": [{"title": "Partial paper"}, {"year": 2021, "doi": "10.1/example"}]}
    )

    assert "[1] Partial paper" in context
    assert "[2] (2021) doi: 10.1/example" in context
    assert context.endswith("[END PREVIOUS REPORT]")
