"""Chứng cứ nhận diện, phép tính và tìm kiếm đa lĩnh vực. Không gọi dịch vụ ngoài."""
import base64
import io
from dataclasses import replace

import pytest
import numpy as np
from PIL import Image, ImageDraw

from app.agents.research_agent import paper_identity as identity
from app.agents.research_agent.paper_input import nhan_ma, search_intent
from app.agents.research_agent.paper_review import _render_origin, _figure_match, visual_report
from app.agents.research_agent.sources.base import PaperRecord
from app.agents.research_agent.visual_match import compare_pdf, open_pdf
from app.agents.vision_agent.figure import _clean
from app.agents.vision_agent.validation import table_checks
from app.core.paper_contracts import FigureFindings


def test_figure_hallucinated_metadata_is_not_evidence(monkeypatch):
    caption = "Fig 2. Model comparison in different study sites during the observation period."
    f = _clean(dict(kind="paper_figure", caption=caption, authors=["A. Author"],
                    paper_title="A very plausible paper title", doi="10.1371/journal.pone.1234567",
                    printed_reference="DOI 10.1371/journal.pone.1234567", year=2015))
    assert not (f.doi or f.paper_title or f.authors or f.year)
    f = replace(f, image_path="image.png")
    monkeypatch.setattr(identity, "search_identity_sources", lambda j: ([], []))
    record = PaperRecord("A very plausible paper title", ids={"doi": f.id_hint})
    monkeypatch.setattr(identity, "verify_image", lambda *a: {"status": "not_found", "checked": 2})
    r, origin = identity.identify(f, lambda *a: record, nhan_ma, check_pdf=True)
    assert r is None and origin["observed"] == {"caption": caption}
    assert not origin["candidates"]
    monkeypatch.setattr(identity, "verify_image", lambda *a: {"status": "matched", "page": 5, "figure": "2"})
    r, origin = identity.identify(f, lambda *a: record, nhan_ma, check_pdf=True)
    identity.label_origin(origin)
    md = "\n".join(_render_origin(origin))
    assert r and origin["status"] == "visual" and "Trang 5 · Hình 2" in md
    assert "khớp mã DOI in trên ảnh" not in md and "khớp tác giả" not in md
    assert "PDF" in origin["confidence"] and "Chưa có bằng chứng về DOI" in md


def test_caption_alone_cannot_confirm_pixels(monkeypatch):
    caption = "A sufficiently detailed local description of the figure with fifteen different words for academic search"
    f = FigureFindings("paper_figure", caption=caption, image_path="test")
    r = PaperRecord("Article", ids={"doi": "10.1371/journal.pone.1234567"}, matched_caption=caption)
    monkeypatch.setattr(identity, "search_identity_sources", lambda j: ([r], []))
    monkeypatch.setattr(identity, "verify_image", lambda *a: {"status":"unavailable"})
    _, o = identity.identify(f, lambda *a: None, nhan_ma, check_pdf=True)
    identity.label_origin(o)
    assert o["status"] == "likely" and "PDF" not in o["confidence"]
    assert "Chưa đối chiếu được" in "\n".join(_render_origin(o))


def test_two_pdfs_share_an_image(monkeypatch):
    f = FigureFindings("chart", keywords_en=("rainfall variation",), image_path="in.png")
    candidates = [PaperRecord(str(i), ids={"doi": f"10.1371/journal.pone.12345{i}"}) for i in (1, 2)]
    monkeypatch.setattr(identity, "search_identity_sources", lambda j: (candidates, []))
    monkeypatch.setattr(identity, "verify_image", lambda *a: {"status": "matched", "page": 2})
    r, o = identity.identify(f, lambda *a: None, nhan_ma, check_pdf=True)
    assert r is None and o["status"] == "ambiguous" and len(o["candidates"]) == 2


def test_page_id_needs_a_transcribed_line():
    obj = dict(kind="paper_page", title="A study of health and climate", doi="10.1234/abc")
    assert not _clean(dict(obj, printed_reference="Other DOI 10.1234/abcd")).doi
    assert _clean(dict(obj, printed_reference="DOI 10.1234/abc")).doi == "10.1234/abc"


def test_visual_match_original_and_unrelated(tmp_path):
    def plot(seed):
        import random
        rng = random.Random(seed)
        im = Image.new("RGB", (700, 460), "white")
        draw = ImageDraw.Draw(im)
        for _ in range(100):
            x, y = rng.randrange(650), rng.randrange(400)
            draw.rectangle((x, y, x+20, y+20), outline="black", width=3)
        return im
    page = Image.new("RGB", (900, 1100), "white")
    page.paste(plot(1), (90, 120))
    # Dấu màu chỉ nằm trong tài liệu, để phát hiện trường hợp sao chép ảnh đầu vào.
    ImageDraw.Draw(page).rectangle((110, 140, 150, 180), fill="blue")
    buf = io.BytesIO()
    page.save(buf, format="PDF", resolution=110)
    path = tmp_path / "chart.png"
    plot(1).resize((560, 368)).save(path)
    result = compare_pdf(path, buf.getvalue())
    assert result["status"] == "matched" and result["page"] == 1
    proof = result["proof"]
    assert all(len(s) <= 120000 for s in proof.values())
    images = {k: Image.open(io.BytesIO(base64.b64decode(s, validate=True))) for k, s in proof.items()}
    def blue(image):
        r, g, b = np.asarray(image, dtype=int).T
        return np.count_nonzero((b > r + 100) & (b > g + 100))
    assert not blue(images["input"]) and blue(images["crop"]) > 50
    r, g, b = np.asarray(images["page"], dtype=int).T
    assert np.count_nonzero((r > g + 80) & (r > b + 80)) > 200
    assert abs(images["crop"].width / images["crop"].height - 700/460) < .04
    plot(2).save(path)
    miss = compare_pdf(path, buf.getvalue())
    assert miss["status"] == "not_found" and "proof" not in miss
    assert compare_pdf(path, b"not a PDF")["status"] == "unavailable"
    assert not open_pdf(PaperRecord("Title", open_pdf_url="https://example.com/x.pdf"))


@pytest.mark.parametrize("q, expected", [
    ("Hình ảnh này nằm trong bài báo nào?", "origin"),
    ("Tìm bài báo bằng hình ảnh này", "origin"),
    ("Bài báo nào chứa biểu đồ này?", "origin"),
    ("Bài báo nào có hình này?", "origin"),
    ("Tìm nguồn hình ảnh này và bài báo liên quan", "both"),
    ("Tìm các bài báo liên quan dựa trên hình ảnh này", "related"),
])
def test_proof_intent(q, expected):
    assert search_intent(q) == expected


def test_numeric_checks_keep_discrepancies_and_skip_missing_values():
    table = "| Group | Share |\n|---|---|\n| A | 50% |\n| B | 51% |\n| Total | 101% |"
    assert "101%" in table_checks(table)[0]
    assert not table_checks(table.replace("50%", "?"))
    assert not table_checks(table.replace("50%", "~50%"))
    raw = "| Name | Peak MW | Low MW | Peak to Low |\n|---|---|---|---|\n| SMA | 3.66 | 1.4 | 2.46 |"
    f = _clean({"kind":"table", "title":"Load", "data_table":raw})
    md = visual_report("Đọc bảng", [f], "eco").markdown
    assert "2.26 MW" in md and "2.46 |" in md and "lệch 0.20" in md
    assert "khác đơn vị" in table_checks(raw.replace("Low MW", "Low kW"))[0]


def test_distinct_y_axes_and_comparison():
    details = [dict(panel=panel, x_axis="Algorithm", axis="Power", unit="MW", scale="linear",
                    lower_edge_label=0, upper_edge_label=end, y_ticks=[0,.5,1,1.5])
               for panel, end in [("A",4.5),("B",3.5)]]
    f = _clean({"kind":"chart", "plot_axes":details, "data_table":"| Name | Power (MW) |\n|---|---|\n| X | 2 |"})
    assert "4.5 MW" in f.axes and "3.5 MW" in f.axes and "bước chia 0.5 MW" in f.axes
    f2 = replace(f, data_table=f.data_table.replace("2", "3"))
    assert "Hình 1 và 2" in visual_report("So sánh", [f,f2], "eco").report_md


@pytest.mark.parametrize("phrase,english,title", [
    ("kinh tế", "Vietnam inflation monetary policy", "Inflation in Vietnam and monetary policy"),
    ("môi trường", "urban particulate air pollution", "Urban air pollution and particulate exposure"),
    ("y tế", "pediatric asthma hospital admission", "Hospital admission in pediatric asthma"),
    ("sinh thái", "mammal decline illegal hunting", "Illegal hunting and mammal decline"),
    ("năng lượng", "residential electricity load demand", "Residential load and electricity demand"),
])
def test_discipline_filter(phrase, english, title):
    f = FigureFindings("chart", title=phrase, keywords_en=(english,))
    assert _figure_match([f], PaperRecord(title))
    assert not _figure_match([f], PaperRecord("Machine learning model comparison"))


def test_series_only_reports_outliers_and_bounds_without_changing_values():
    raw = "| X | Demand (MW) |\n|---|---|\n" + "\n".join(
        f"| t{i} | ~{v} |" for i, v in enumerate([1, 2, 2, 3, 2, 1, 3, 88]))
    f = _clean(dict(kind="chart", title="Test", data_table=raw,
                    plot_axes=[dict(panel="Demand", axis="Power", unit="MW",
                                    lower_edge_label=0, upper_edge_label=5)]))
    assert "~88" in f.data_table
    assert any("ngoài biên" in s for s in f.checks)
    assert any("IQR" in s for s in f.checks)


def test_figure_numbers_are_not_chart_measurements():
    f = _clean(dict(kind="paper_figure", caption="Fig 2. Architecture of an image classifier",
                    highlights=["7 nút trong 3 lớp."]))
    assert not f.data_table and not f.chart_notes


def test_pie_with_second_panel_keeps_labels_and_axis():
    f = _clean(dict(kind="chart", plot_type="pie", title="Two panels",
                    plot_axes=[dict(panel="Hourly", x_axis="Hour", axis="Load", unit="MW", legend=["EV", "IT"])],
                    data_table="| Group | Share |\n|---|---|\n| A | 40% |\n| B | 61% |"))
    assert "101%" in f.checks[0] and "EV, IT" in f.axes and "Hour" in f.axes


def test_find_image_in_scanned_pdf_without_search(monkeypatch, tmp_path):
    from app.agents.research_agent import paper_review as pr, visual_match
    pdf = tmp_path / "scanned.pdf"
    pdf.write_bytes(b"%PDF-example")
    monkeypatch.setattr(pr, "doc_dau_vao", lambda *a: pytest.fail("unexpected metadata search"))
    monkeypatch.setattr(visual_match, "compare_pdf",
                        lambda *a: {"status":"matched", "page":3} if a[0]=="first" else {"status":"not_found", "checked":8})
    images = [FigureFindings("diagram", image_path=p) for p in ("first","second")]
    review = pr.run_paper_review("Đối chiếu ảnh với PDF đính kèm, chỉ rõ trang chứa hình nếu tìm thấy.",
                                 "standard", images, str(pdf))
    assert review.visual_only and review.origin["confidence"] == "Khớp 1/2 ảnh trong PDF"
    assert "Trang 3" in review.markdown and "8 trang" in review.markdown
    assert not pr._local_comparison("Tìm bài liên quan đến hình trong PDF", images, pdf, "eco")


def test_scanned_document_finds_unlabelled_crop_after_page_twelve(tmp_path):
    import random
    rng = random.Random(42)
    source = Image.new("RGB", (610, 370), "white")
    pen = ImageDraw.Draw(source)
    for i in range(72):
        x, y = rng.randrange(540), rng.randrange(300)
        pen.ellipse((x, y, x+24, y+24), outline="black", width=3)
        pen.text((x+2, y+3), str(i), fill="black")
    dest = tmp_path / "unlabelled.png"
    source.save(dest)
    blank = Image.new("RGB", (750, 880), "white")
    last = blank.copy()
    last.paste(source, (60, 390))
    buf = io.BytesIO()
    blank.save(buf, format="PDF", save_all=True, append_images=[blank.copy() for _ in range(11)]+[last])
    result = compare_pdf(dest, buf.getvalue())
    assert result["status"] == "matched" and result["page"] == 13 and result["checked"] == 1
