"""Supervisor tools for reviewing scientific papers and reading figures."""

from __future__ import annotations

import inspect
from importlib import import_module
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.agents.supervisor.tools import (
    _giu_ngan_sach,
    _loi_agent,
    cac_bi_danh,
    giai_bi_danh_anh,
)
from app.core.paper_contracts import FigureFindings, FigureKind, ReviewStatus

MAX_FIGURES = 3


def _ctx(config) -> dict:
    return (config or {}).get("configurable") or {}


def _invoke_figure_reader(reader, image_ref: str, question: str, vision_llm=None):
    try:
        parameters = inspect.signature(reader).parameters
    except (TypeError, ValueError):
        return reader(image_ref, question, vision_llm=vision_llm)

    positional = [
        parameter
        for parameter in parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_varargs = any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL
        for parameter in parameters.values()
    )
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if "question" not in parameters and len(positional) < 2 and not accepts_varargs:
        return reader(image_ref)
    if "vision_llm" in parameters or accepts_kwargs:
        return reader(image_ref, question, vision_llm=vision_llm)
    return reader(image_ref, question)


def read_figure(image_ref: str, question: str = "", vision_llm=None):
    """Load the current figure reader, falling back to the legacy module if needed."""
    try:
        reader = import_module("app.agents.vision_agent.figure").read_figure
    except (ImportError, AttributeError):
        reader = import_module("app.agents.vision_agent.figure_reader").read_figure
    return _invoke_figure_reader(reader, image_ref, question, vision_llm)


def run_paper_review(question: str, mode: str, figures: list, pdf_path: Optional[str]):
    """Load the paper-review implementation when the research integration is available."""
    from app.agents.research_agent.paper_review import run_paper_review as reviewer

    return reviewer(question, mode, figures, pdf_path)


def _append_not_scientific(findings: list) -> None:
    findings.append(FigureFindings(kind=FigureKind.NOT_SCIENTIFIC))


def _figure_paths(query: str, image_path: Optional[str], config, context: dict):
    image_ids = cac_bi_danh(query, image_path)
    if image_ids:
        paths = []
        for image_id in image_ids:
            path, error = giai_bi_danh_anh(query, f"IMG{image_id}", config)
            if error:
                return [], error
            if path:
                paths.append(path)
        return paths, None

    paths = context.get("image_paths") or []
    if isinstance(paths, str):
        paths = [paths]
    if image_path and image_path not in paths:
        paths = [image_path, *paths]
    return paths, None


@tool("vision_agent_tool", response_format="content_and_artifact")
def figure_tool(query: str, image_path: Optional[str] = None, config: RunnableConfig = None):
    """Read scientific figures attached to this message or remembered as IMG<n>.
    Call before research_agent_tool whenever the user attached an image."""
    try:
        loi = _giu_ngan_sach("vision_agent", config)
        if loi:
            return loi, {}

        context = _ctx(config)
        findings = context.setdefault("figure_findings", [])
        if not isinstance(findings, list):
            raise TypeError("configurable.figure_findings must be a list")

        paths, path_error = _figure_paths(query, image_path, config, context)
        if path_error:
            _append_not_scientific(findings)
            return path_error, {}
        if not paths:
            return "ERROR: NO_IMAGE | No image was attached or found in image memory.", {}

        scientific = []
        errors = []
        non_scientific_count = 0
        figure_question = context.get("user_question") or query
        for path in paths[:MAX_FIGURES]:
            try:
                result = _invoke_figure_reader(read_figure, path, figure_question)
                if isinstance(result, str) and result.startswith("ERROR:"):
                    errors.append(result)
                elif result.is_scientific:
                    findings.append(result)
                    scientific.append(result)
                else:
                    non_scientific_count += 1
            except Exception as exc:
                errors.append(
                    _loi_agent(
                        "FIGURE_READ_FAILED",
                        "vision_agent",
                        f"{type(exc).__name__}: {exc}"[:500],
                    )
                )

        if scientific:
            first = scientific[0]
            kind = getattr(first.kind, "value", first.kind)
            title = first.title or "untitled"
            count = len(scientific)
            noun = "figure" if count == 1 else "figures"
            return (
                f"FIGURE_OK: {count} {noun} read ({kind}: {title}). "
                "Now call research_agent_tool.",
                {},
            )

        _append_not_scientific(findings)
        if errors and not non_scientific_count and len(errors) == len(paths[:MAX_FIGURES]):
            return errors[0], {}
        return (
            "FIGURE_NOT_SCIENTIFIC: the image is not a scientific figure. "
            "Ask which research topic the user wants.",
            {},
        )
    except Exception as exc:
        return (
            _loi_agent("FIGURE_READ_FAILED", "vision_agent", f"{type(exc).__name__}: {exc}"[:500]),
            {},
        )


@tool("research_agent_tool", response_format="content_and_artifact")
def paper_review_tool(query: str, config: RunnableConfig = None):
    """Find scientific papers and write a cited review. Accepts keywords, a question,
    DOI, paper link, abstract or outline; figures and PDFs are picked up automatically."""
    try:
        loi = _giu_ngan_sach("research_agent", config)
        if loi:
            return loi, {}

        context = _ctx(config)
        user_question = (context.get("user_question") or "").strip()
        question = query if not user_question or user_question in query else (
            f"{query}\n\nOriginal user message:\n{user_question}"
        )

        figure_findings = context.get("figure_findings") or []
        if context.get("image_paths") and not figure_findings:
            return "ERROR: FIGURE_NOT_READ | call vision_agent_tool first", {}
        figures = [finding for finding in figure_findings if finding.is_scientific]

        from app.core import config as app_config

        mode = context.get("research_mode") or app_config.settings.research_mode_hop_le()
        review = run_paper_review(question, mode, figures, context.get("pdf_path"))
        artifact = {"paper_review": review}

        status = getattr(review.status, "value", review.status)
        message = getattr(review, "message", "") or ""
        if status == ReviewStatus.OK.value:
            paper_count = len(review.papers)
            keywords = "; ".join(review.keywords)
            text = (
                f"OK: {paper_count} papers. "
                "The full report is shown to the user automatically."
            )
            if keywords:
                text += f" Keywords: {keywords}."
            return text, artifact
        if status == ReviewStatus.NO_DATA.value:
            return f"NO_DATA: {message}", artifact
        if status == ReviewStatus.NEED_INPUT.value:
            return f"NEED_INPUT: {message}", artifact
        if status == ReviewStatus.ERROR.value:
            return f"ERROR: PAPER_REVIEW_FAILED | {message}", artifact
        return (
            _loi_agent(
                "PAPER_REVIEW_FAILED",
                "research_agent",
                f"Unknown review status: {status!r}",
            ),
            artifact,
        )
    except Exception as exc:
        return (
            _loi_agent(
                "PAPER_REVIEW_FAILED",
                "research_agent",
                f"{type(exc).__name__}: {exc}"[:500],
            ),
            {},
        )


PAPER_TOOLS = [figure_tool, paper_review_tool]
