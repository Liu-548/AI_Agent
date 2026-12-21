"""API thật + Supervisor thật, thay hai dịch vụ cần mạng. Chỉ ghi vào thư mục tạm."""

import io
import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import api
from app.agents.supervisor import papers
from app.core.paper_contracts import FigureFindings, PaperReview, ReviewPaper
from app.papers_web import MAX_PDF_BYTES, report_response

REPORT = "# CPI\n\nNghiên cứu [1]\n\n[1] CPI (2022).\n"
PAPER = ReviewPaper(1, "CPI", 2022, "Journal", ["A"], 0, "https://example.org",
                    "doi:10.1234/cpi", 3, "Đúng chủ đề", True)


def review():
    return PaperReview("ok", papers=[PAPER], report_md=REPORT, markdown="File\n" + REPORT,
                       filename="report.md", sources_failed={"openalex": "OPENALEX_NOT_CONFIGURED"})


@pytest.fixture
def client(monkeypatch, tmp_path):
    from sqlalchemy import create_engine
    from app import store

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    store.metadata.create_all(engine)
    monkeypatch.setattr(store, "get_engine", lambda: engine)
    monkeypatch.setattr(api, "settings", replace(api.settings, app_scope="papers"))
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api, "_danh_tinh_tuy_chon", lambda auth, uid: uid)
    monkeypatch.setattr(api, "_paper_graph", None)
    monkeypatch.setattr(api.image_memory, "tao_ho_so", lambda *a: pytest.fail("utility"))
    monkeypatch.setattr(api, "_bo_sung_khung_yolo", lambda *a: pytest.fail("YOLO"))
    monkeypatch.setattr(papers, "run_paper_review", lambda *a, **kw: pytest.fail("unexpected search"))
    monkeypatch.setattr(papers, "read_figure", lambda *a: FigureFindings("chart", title="CPI", data_table="| CPI |"))
    yield TestClient(api.app)
    engine.dispose()


def image():
    buf = io.BytesIO()
    Image.new("RGB", (15, 15)).save(buf, "PNG")
    return "chart.png", buf.getvalue(), "image/png"


@pytest.mark.parametrize("url", ["/api/ask", "/api/ask_stream"])
def test_image_and_pdf(client, monkeypatch, tmp_path, url):
    def search(query, mode, figures, pdf_path):
        assert Path(pdf_path).read_bytes() == b"%PDF-1.7"
        assert figures == [FigureFindings("chart", title="CPI", data_table="| CPI |")]
        assert "bao nhiêu" in query and mode == "standard"
        return review()

    monkeypatch.setattr(papers, "run_paper_review", search)
    r = client.post(url, data={"question": "CPI bao nhiêu?", "agent": "vision_agent",
                               "research_mode": "standard", "user_id": "alice"},
                    files={"pdf": ("test.pdf", b"%PDF-1.7"), "file": image()})
    assert r.status_code == 200, r.text
    data = r.json() if url == "/api/ask" else json.loads(r.text.split("data: ")[-1])["data"]
    assert data["answer"].endswith(REPORT) and "agent_answers" not in data
    assert data["agents_used"] == ["vision_agent", "research_agent"]
    assert "OpenAlex" in data["warnings"][0]
    assert not list(tmp_path.glob("*.pdf"))
    cid = data["conversation_id"]
    saved = api.store.lay_tin_nhan(cid)[-1]["extras"]
    assert saved["papers"][0]["title"] == "CPI"
    assert saved["filename"] == "report.md" and saved["markdown"] == "File\n" + REPORT
    assert api.store.danh_sach_anh(cid)[0]["profile"]["subject"] == "CPI"
    assert "[PREVIOUS REPORT]" in api._lich_su_cho_graph(cid)[-1]["content"]


def test_invalid_files(client, tmp_path):
    for files, status in [
        ({"pdf": ("a.pdf", b"not PDF")}, 400),
        ({"pdf": ("a.pdf", b"%PDF-" + b"0" * MAX_PDF_BYTES)}, 413),
        ([("pdf", ("a.pdf", b"%PDF-"))] * 2, 400),
        ([("files", image())] * 4, 400),
        ({"video_frames": image()}, 400),
    ]:
        assert client.post("/api/ask", files=files).status_code == status
        assert not list(tmp_path.glob("*.pdf"))


def test_cleanup_on_error(client, monkeypatch, tmp_path):
    def fail(*a, **kw):
        assert Path(kw["pdf_path"]).is_file()
        raise RuntimeError("failure")

    monkeypatch.setattr(papers, "run_paper_review", fail)
    assert client.post("/api/ask", files={"pdf": ("a.pdf", b"%PDF-")}).status_code == 502
    assert not list(tmp_path.glob("*.pdf"))


def test_non_scientific(client, monkeypatch):
    monkeypatch.setattr(papers, "read_figure", lambda *a: FigureFindings("not_scientific"))
    assert client.get("/api/config").json()["app_scope"] == "papers"
    r = client.post("/api/ask", files={"file": image()})
    assert "không phải hình khoa học" in r.json()["answer"]
    assert "conversation_id" not in r.json()


@pytest.mark.parametrize("intro", ["x"*301, "Nguồn [1]", "Xem https://example.org"])
def test_report_preserved(intro):
    messages = [("", "", {"paper_review": review()}), ("", "", {"paper_review": PaperReview("error")})]
    assert report_response(messages, intro, "standard")["answer"] == REPORT


def test_chart_to_real_review_graph(client, monkeypatch):
    from unittest.mock import Mock

    from langchain_core.messages import AIMessage

    from app.agents.research_agent import paper_review
    from app.agents.vision_agent.figure import read_figure
    from tests.test_paper_review import AIGia, bai

    point = "CPI tăng 3% năm 2022"
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=json.dumps({
        "kind": "chart", "title": "CPI", "highlights": [point, "CPI giảm 2% năm 2023"],
        "data_table": "| Năm | CPI |\n|---|---|\n| 2022 | ~3% |",
        "keywords_en": ["consumer price index"],
    }))

    class Research(AIGia):
        def invoke(self, prompt):
            if prompt.startswith("Which numbered figure"):
                return AIMessage(content='{"matches":[1,99]}')
            return super().invoke(prompt)

    research = Research()
    monkeypatch.setattr(papers, "read_figure", read_figure)
    monkeypatch.setattr("app.core.llm.get_llm", lambda role: llm if role == "describe" else research)
    monkeypatch.setattr(papers, "run_paper_review", paper_review.run_paper_review)
    monkeypatch.setattr("app.agents.research_agent.paper_tools.publisher_status", lambda *a: "matched")
    monkeypatch.setattr(paper_review, "search_papers", lambda *a, **kw: ([bai(1)], {}))
    r = client.post("/api/ask", data={"research_mode": "eco"}, files={"file": image()})
    assert r.status_code == 200 and r.json()["review_status"] == "ok"
    assert llm.invoke.call_count == 1
    assert point in research.prompts["plan"][0]
    report = r.json()["markdown"]
    assert "| 2022 | ~3% |" in report and "Xem nghiên cứu [1]" in report
    assert "chưa tìm thấy bài giải thích điểm này" in report and "[99]" not in report


def test_find_pdf_source_without_related_search(client, monkeypatch):
    from app.agents.research_agent import paper_review
    from app import tien_ich_ai

    title = "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"
    text = "EfﬁcientNet: Rethinking Model Scaling for Convolutional Neural Networks\n" \
           "Mingxing Tan1 Quoc V . Le1\nAbstract\nExample. PMLR 97, 2019."
    index = f"""<div class="paper"><p class="title">{title}</p>
       <span class="authors">Mingxing Tan,&nbsp;Quoc Le</span>
       <span class="info">PMLR 97:6105-6114</span>
       <a href="https://proceedings.mlr.press/v97/tan19a.html">abs</a></div>"""
    monkeypatch.setattr(papers, "run_paper_review", paper_review.run_paper_review)
    monkeypatch.setattr(tien_ich_ai, "chu_tu_pdf", lambda data: ("", text, 10))
    monkeypatch.setattr(tien_ich_ai, "tai_url", lambda url, **kw: (url, "text/html", index.encode()))
    monkeypatch.setattr("app.core.llm.get_llm", lambda role: pytest.fail("unexpected LLM"))
    monkeypatch.setattr(paper_review, "search_papers", lambda *a, **kw: pytest.fail("related search"))
    res = client.post("/api/ask_stream", data={"question": "bạn tìm nguồn bài báo này"},
                      files={"pdf": ("test.pdf", b"%PDF-1.7", "application/pdf")})
    d = json.loads(res.text.split("data: ")[-1])["data"]
    assert d["review_status"] == "ok" and d["origin"]["status"] == "proceedings"
    assert d["papers"] == [] and not d.get("warnings")
    assert title in d["answer"] and "https://proceedings.mlr.press/v97/tan19a.html" in d["markdown"]
    assert "bài báo phù hợp" not in d["answer"] and "trên ảnh" not in d["answer"]


@pytest.mark.parametrize("url", ["/api/ask", "/api/ask_stream"])
def test_analyze_image_without_search(client, monkeypatch, url):
    monkeypatch.setattr(papers, "read_figure", lambda *a: FigureFindings(
        "chart", title="Load", chart_notes=("Số đọc ước lượng.",), data_table="| X | MW |\n|---|---|\n| 8 | ~4 |", highlights=("~4 MW tại 8, 14.",)))
    response = client.post(url, data={"question": "Phân tích biểu đồ và đọc các đỉnh", "user_id": "test"},
                           files={"file": image()})
    d = response.json() if url.endswith("/ask") else json.loads(response.text.split("data: ")[-1])["data"]
    assert d["visual_only"] and d["review_status"] == "ok" and d["agents_used"] == ["vision_agent"]
    assert d["papers"] == [] and not d.get("warnings")
    assert d["answer"].count("Số đọc ước lượng.") == 1
    assert "8, 14" in d["answer"] and "| 8 | ~4 |" in d["markdown"]
    assert "0 bài" not in d["answer"] and d["filename"].endswith(".md")
    saved = api.store.lay_tin_nhan(d["conversation_id"])[-1]["extras"]
    assert saved["markdown"] == d["markdown"] and saved["visual_only"]


def test_chuyen_sau_chay_tim_bai_bao_ho_so_deep(client, monkeypatch):
    from app.agents.research_agent import deep_research, paper_review

    goi = []
    monkeypatch.setattr(paper_review, "run_paper_review", lambda q, mode: goi.append((q, mode)) or review())
    monkeypatch.setattr(deep_research, "run_deep_research", lambda *a: pytest.fail("agent chủ đề cũ"))
    r = client.post("/api/deep_research", data={"question": "PM2.5 và phổi trẻ em", "user_id": "bob"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert goi == [("PM2.5 và phổi trẻ em", "deep")] and data["deep"] and data["answer"] == REPORT
    assert data["filename"] == "report.md" and data["papers"][0]["title"] == "CPI"
    saved = api.store.lay_tin_nhan(data["conversation_id"])[-1]["extras"]
    assert saved["papers"][0]["title"] == "CPI" and saved["markdown"] == "File\n" + REPORT


@pytest.mark.parametrize("route", ["SEARCH", "SEARCH: ứng dụng AI trong chẩn đoán y tế"])
def test_hoi_lam_ro_roi_tim_bang_cau_goc_ghep_cau_tra_loi(client, monkeypatch, route):
    from unittest.mock import Mock

    from langchain_core.messages import AIMessage

    goi, routes = [], iter(["SEARCH", route])
    llm = Mock()
    llm.invoke.side_effect = lambda msgs: AIMessage(content=next(routes))

    def search(q, mode=None, figures=(), pdf_path=None, **kw):
        goi.append((q, kw))
        if len(goi) == 1:
            return PaperReview("need_input", message="Bạn quan tâm hướng nào: y tế, giáo dục hay tài chính?")
        return review()

    monkeypatch.setattr("app.core.llm.get_llm", lambda role: llm)
    monkeypatch.setattr(papers, "run_paper_review", search)
    r1 = client.post("/api/ask", data={"question": "AI", "user_id": "carol"}).json()
    assert r1["review_status"] == "need_input" and "hướng nào" in r1["answer"]
    cid = r1["conversation_id"]
    assert api._lich_su_cho_graph(cid)[-1]["content"].startswith("[CLARIFY] Bạn quan tâm")
    r2 = client.post("/api/ask", data={"question": "y tế", "user_id": "carol", "conversation_id": cid}).json()
    assert r2["review_status"] == "ok"
    q, kw = goi[1]
    assert kw == {"allow_clarify": False}
    assert q == ("AI. y tế" if route == "SEARCH" else "ứng dụng AI trong chẩn đoán y tế")
    assert goi[0][1] == {}  # lượt đầu vẫn được hỏi làm rõ


def test_khong_hoi_lai_lan_hai(monkeypatch):
    from app.agents.research_agent import paper_review as pr
    from tests.test_paper_review import AIGia

    monkeypatch.setattr(pr, "search_papers", lambda *a, **kw: ([], {}))
    ai = AIGia(clarify="Bạn quan tâm hướng nào?")
    assert pr.run_paper_review("AI", "eco", model=ai).status == "need_input"
    assert pr.run_paper_review("AI. y tế", "eco", model=ai, allow_clarify=False).status == "no_data"
