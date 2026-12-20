"""Cùng tệp đính kèm, trả nguồn gốc hay tài liệu cùng chủ đề tùy câu hỏi."""

import pytest

from app.agents.research_agent import paper_input as pi, paper_review as pr
from app.agents.research_agent.sources.base import PaperRecord
from app.core.paper_contracts import FigureFindings
from tests.test_paper_review import AIGia, bai


@pytest.mark.parametrize("q,expected", [
    ("bạn tìm nguồn bài báo này", "origin"),
    ("Tìm nguồn bài báo trong PDF này.", "origin"),
    ("tim nguon bai nay", "origin"),
    ("Tìm nguồn gốc của hình này", "origin"),
    ("Tìm bài báo gốc và giải thích cách đối chiếu", "origin"),
    ("Tìm DOI bài báo này", "origin"),
    ("Tìm nguồn bài báo này, không cần tìm các bài liên quan", "origin"),
    ("Tìm bài báo gốc và những nghiên cứu tương tự", "both"),
    ("Tìm nguồn của bài báo này và tìm thêm các bài liên quan", "both"),
    ("Không cần bài gốc, tìm những nghiên cứu cùng chủ đề", "related"),
    ("Tìm nguồn học thuật uy tín về CNN", "related"),
    ("Tìm các bài liên quan và cung cấp nguồn của từng bài", "related"),
    ("Tìm các bài báo liên quan đến PDF này.", "related"),
    ("", "related"),
])
def test_search_intent(q, expected):
    assert pi.search_intent(q) == expected


def test_related_and_combined_modes(monkeypatch):
    source = bai(55)
    monkeypatch.setattr(pi, "tra_ma", lambda *a: source)
    monkeypatch.setattr(pr, "search_papers", lambda *a, **kw: ([source, bai(7)], {}))
    monkeypatch.setattr("app.agents.research_agent.paper_tools.publisher_status", lambda *a: "matched")
    for q, both in [("Tìm bài tương tự", False), ("Tìm nguồn bài báo này và các bài liên quan", True)]:
        review = pr.run_paper_review(q + " 10.1000/p55", "eco", model=AIGia())
        assert review.status == "ok" and [paper.title for paper in review.papers] == ["Paper number 7"]
        assert bool(review.origin) == both
        assert ("Nguồn bài báo" in review.report_md) == both


def test_unverified_pdf_stays_in_source_mode(monkeypatch):
    item = pi.PaperInput(title="Study of Reliable Learning Methods", text="Study of Reliable Learning Methods\n"
                         "Lan Nguyen\nAbstract\nA paper about methods.", tu_pdf=True)
    monkeypatch.setattr(pr, "doc_dau_vao", lambda *a: item)
    monkeypatch.setattr("app.agents.research_agent.paper_identity.search_identity_sources", lambda jobs: ([], []))
    ai = AIGia()
    r = pr.run_paper_review("Tìm nguồn bài báo này", "eco", model=ai, pdf_path="doc.pdf")
    assert r.status == "need_input" and r.origin["status"] == "unconfirmed"
    assert not r.papers and not any(ai.prompts.values())
    assert "Chưa tìm được" in r.report_md and "ảnh" not in r.report_md


def test_pdf_title_and_authors_without_doi(monkeypatch):
    title = "Experiments with Reliable Machine Learning"
    item = pi.PaperInput(title=title, text=f"{title}\nLan Nguyen1\nAbstract\nWe propose new testing.", tu_pdf=True)
    record = PaperRecord(title, authors=["Lan Nguyen"], ids={"doi": "10.1234/study"})
    monkeypatch.setattr("app.agents.research_agent.paper_identity.search_identity_sources",
                        lambda jobs: ([record], []))
    pi.resolve_origin(item)
    assert item.record.title == title and item.origin["status"] == "likely"


def test_photo_source_and_pdf_doi(monkeypatch):
    record = bai(1)
    monkeypatch.setattr(pi, "tra_ma", lambda *a: record)
    pdf = pi._tu_chu_pdf("", "Article\ndoi:10.1000/p1\nAbstract\nSome text.")
    pi.resolve_origin(pdf)
    assert pdf.origin["input"] == "pdf" and pdf.origin["status"] == "identifier"
    r = pr.run_paper_review("Tìm nguồn bài báo này", "eco", figures=[FigureFindings("paper_page", doi="10.1000/p1")])
    assert r.status == "ok" and "bài gốc từ ảnh" in r.report_md and not r.papers


def test_pdf_reference_is_not_article_id(monkeypatch):
    monkeypatch.setattr(pi, "tra_ma", lambda *a: pytest.fail("reference DOI"))
    item = pi._tu_chu_pdf("", "Efﬁcient models for small datasets\nReferences\n10.1000/p1")
    assert item.la_bai_goc(PaperRecord("Efficient models for small datasets"))
