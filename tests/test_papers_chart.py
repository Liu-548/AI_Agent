"""Kiểm thử hồi quy đọc biểu đồ và liên kết từng quan sát với bài đã kiểm chứng."""

from app.agents.research_agent.paper_review import _figure_comparison
from app.agents.vision_agent.figure import _clean


def curve(points, **fields):
    return dict({"name": "Accuracy", "axis": "Left", "unit": "%", "scale": "linear",
                 "min": 0, "max": 100, "points": points}, **fields)


def chart(*series, **fields):
    return _clean({"kind": "chart", "title": "Experiment", "series": list(series), **fields})


def test_late_extrema_and_requested_position():
    values = [50, 53, 49, 58, 15, 90, 62]
    s = curve([[i, v, "estimated"] for i, v in enumerate(values)], x_axis="Epoch")
    f = _clean({"kind": "chart", "title": "Test", "series": [s]}, "Tại epoch 2")
    assert "Epoch" in f.axes and "Left" in f.axes
    assert "~49%" in f.highlights[0]
    assert any("~90%" in h for h in f.highlights)
    assert any("~15%" in h for h in f.highlights)
    assert len(f.highlights) <= 4


def test_panels_log_and_unknown_values():
    f = chart(curve([[5, "95%", "printed"], [6, 125, "estimated"]], panel="a"),
              curve([[5, 10, "estimated", 100, 1, 0.5], [6, 0, "estimated"],
                     [7, 10, "estimated", 1, 100, 0.9]], panel="b", name="Loss",
                    scale="log", min=1, max=100, unit="", axis="Right"))
    assert "| 5 | 95 |" in f.data_table and "| 5 | ~10 |" in f.data_table
    assert f.data_table.count("| ? |") == 3
    assert not any("125" in h for h in f.highlights)
    assert len(f.highlights) == 2 and f.chart_notes


def test_missing_series_and_quantitative_observation():
    f = chart(axes={"x": "Epochs", "y": "Accuracy"},
              highlights=["Validation đạt khoảng 81% tại epoch 300.", "Không thể đọc các điểm khác."])
    assert "Epochs" in f.axes and "Accuracy" in f.axes
    assert "~ Validation" in f.data_table and "81%" in f.data_table
    assert f.chart_notes and not chart(highlights=["Một xu hướng tăng"]).data_table


def test_unknown_points_do_not_turn_into_numeric_claims():
    f = chart(curve([[1, 90, "printed"], [1, 70, "printed"], [2, "?", "unclear"]]),
              highlights=["Tại 1 đạt 90%."])
    assert f.data_table.count("| ? |") == 2
    assert not f.highlights
    assert _clean({"kind": "chart", "data_table": "| 1998 | 72 |"}).startswith("ERROR: FIGURE_NO_CLUES")


def test_observations_have_individual_checked_references():
    out = _figure_comparison(["A", "B", "C", "D"], "P1: [1][3][11]\nP2: -\nP3: [2]", {1, 3})
    assert "[1][3]" in out and "[11]" not in out and "[2]" not in out
    assert out.count("chưa tìm thấy bài giải thích điểm này") == 3


def test_publisher_warning_must_match_article_heading(monkeypatch):
    from app.agents.research_agent.paper_tools import publisher_status

    def check(heading):
        page = f"<title>{heading}</title><p>Retracted: a different study</p>".encode()
        monkeypatch.setattr("app.tien_ich_ai.tai_url", lambda *a, **kw: ("", "text/html", page))
        return publisher_status("10.1000/sample", "Example paper")

    assert check("RETRACTED: Example paper | Journal") == "retracted"
    assert check("[Withdrawn] Example paper") == "retracted"
    assert check("Example paper | Journal") == "matched"
    assert check("Retracted: Other paper") == "unavailable"
    assert check("Access denied") == "unavailable"


def test_log_ticks_are_not_frame_bounds():
    series = curve([["Oct", 100, "estimated"], ["Nov", 1150, "estimated"]], scale="log",
                   unit="USD", y_ticks=[1, 10, 100, 1000], lower_edge_label=1, upper_edge_label=None)
    f = chart(series, axes="X vs Y")
    assert "~1150 USD" in f.highlights[0]
    assert "X vs Y" in f.axes and "log" in f.axes and "1000" in f.axes
    assert "| ? |" in chart(dict(series, upper_edge_label=1000)).data_table


def test_long_chart_has_all_samples_and_panel_coverage():
    series = [curve([[j, i+j, "estimated"] for j in range(50)], name=f"line-{i}",
                    panel="abc"[i//3], color="blue", style="solid") for i in range(9)]
    f = chart(*series)
    tables = (f.data_table, *f.extra_tables)
    assert all(len(t.splitlines()) <= 40 for t in tables)
    assert sum(len(t.splitlines()) - 2 for t in tables) == 450
    assert "| line-8 | 49 | ~57 |" in tables[-1]
    assert all(any(h.startswith(k + " · ") for h in f.highlights) for k in "abc")


def test_paired_strokes_and_tied_peaks():
    f = chart(curve([[8, 4, "estimated"], [11, 2, "estimated"], [14, 4.0, "estimated"]],
                    color="đỏ", style="nét liền", other_style="nét đứt", other_points=[[8, 1, "printed"]]))
    assert "| đỏ | nét liền |" in f.data_table and "| đỏ | nét đứt |" in f.data_table
    assert "8, 14" in " ".join(f.highlights)
    assert "| 8 | 1 |" in f.data_table and "| 8 | ~4 |" in f.data_table


def test_stacked_labels_do_not_become_guessed_totals():
    f = chart(legend=["Survey", "Counts"], bar_labels=[["A", 81], ["B", "?"]],
              data_table="| X | Total |\n|---|---|\n| A | 13.5 |", highlights=["13.5 studies in A"])
    assert "| A | 81 |" in f.data_table and "| B | ? |" in f.data_table
    assert f.legend == ("Survey", "Counts")
    assert "13.5" not in f.data_table and "13.5" not in " ".join(f.highlights)
    bare = _clean({"kind": "chart", "bar_labels": [["1980", 4], ["1990", 12]]})
    assert "| 1980 | 4 |" in bare.data_table


def test_differentiate_visual_request():
    from app.agents.research_agent.paper_review import analyze_only
    for q in ["Xác định tên trục X, trục Y và so sánh hai đường biểu diễn.",
              "Trích xuất số liệu từ biểu đồ này thành bảng Markdown. Liệt kê từng thập niên.",
              "Đọc hình, không cần tìm bài", "Tìm đỉnh và đáy", "Trích xuất 5 từ khóa để tìm bài báo"]:
        assert analyze_only(q), q
    for q in ["", "Tìm bài báo gốc từ hình này", "Tìm bài báo về biểu đồ này",
              "Phân tích sơ đồ và tìm những bài báo khoa học uy tín liên quan.",
              "Phân tích biểu đồ này. Tìm các nghiên cứu khoa học liên quan."]:
        assert not analyze_only(q), q


def test_concepts_and_search_phrases_render_even_if_no_papers():
    from app.agents.research_agent.paper_review import visual_report
    q = "Trích xuất 5 cụm từ khóa tiếng Anh"
    f = _clean(dict(kind="diagram", concepts=["Phân loại ảnh (Image classification)", "Neural network (Mạng nơ-ron)"],
                    keywords_en=["visual classifier", "image recognition", "deep learning"]), q)
    r = visual_report(q, [f], "standard")
    assert "| Phân loại ảnh | Image classification |" in r.markdown
    assert "| Mạng nơ-ron | Neural network |" in r.markdown
    assert len(r.keywords) == 5 and all(kw in r.report_md for kw in r.keywords)
    assert "abstract" not in r.markdown


def test_filter_rejects_generic_paper_matches_and_unverified_numbers():
    from app.agents.research_agent.paper_review import _figure_match, _paper_only
    from app.agents.research_agent.sources.base import PaperRecord
    f = chart(keywords_en=["residential electricity demand", "residential load profiles",
                           "power consumption", "load curve statistical analysis"])
    assert _figure_match([f], PaperRecord("Electricity load profiles of residential customers"))
    assert not _figure_match([f], PaperRecord("Statistical analysis of fMRI data"))
    assert not _figure_match([f], PaperRecord("Dynamic load balancing for data centers"))
    assert "3 MW" not in _paper_only("Tải là 3 MW [1].", {1: "A study."})
    assert "3 MW" in _paper_only("Tải là 3 MW [1].", {1: "Peak exceeds 3 MW."})


def test_hourly_reading_requires_consistent_frame_grid_and_unique_color():
    import base64
    import io
    from PIL import Image, ImageDraw
    from app.agents.vision_agent.chart import check_hourly_curves

    def encoded(grid=True, frame=True):
        img = Image.new("RGB", (360, 260), "white")
        draw = ImageDraw.Draw(img)
        if grid:
            for x in (120, 220):
                draw.line((x, 20, x, 220), "#dddddd", 2)
        if frame:
            draw.rectangle((20, 20, 320, 220), outline="black", width=2)
        draw.line([(20+50*x, 220-20*y) for x, y in enumerate([1, 1, 2, 4, 3, 4, 2])], "red", 3)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue())

    s = curve([[x, y, "estimated"] for x, y in [(0, 1), (2, 1.5), (3, 4), (5, 4), (6, 2)]],
              x_axis="Time (Hours)", style="solid", color="red", name="Load", unit="MW",
              y_ticks=list(range(11)), lower_edge_label=0, upper_edge_label=10)
    assert not check_hourly_curves([s], encoded(grid=False))
    assert not check_hourly_curves([s], encoded(frame=False))
    assert not check_hourly_curves([s, dict(s)], encoded())
    assert not check_hourly_curves([dict(s, scale="log")], encoded())
    assert len(s["points"]) == 5
    f = _clean({"kind": "chart", "series": [s]}, image_data=encoded())
    assert "| Load | 2 | ~2 |" in f.data_table
    assert "0h, 1h" in " ".join(f.highlights)
    assert "3h, 5h" in " ".join(f.highlights)
    assert len(f.data_table.splitlines()) == 9


def test_possible_clipping_at_the_top_tick_keeps_printed_points():
    lines = [curve([[0, 20, "estimated"], [1, 20, "estimated"], [2, v, "estimated"]],
                   name=str(v), y_ticks=[0, 10, 20], upper_edge_label=None) for v in [5, 8, 11]]
    f = chart(*lines, curve([[0, 20, "printed"]], name="control"))
    assert f.data_table.count("| ? | % |") == 6 and "| control | 0 | 20 |" in f.data_table
    assert all("~20%" not in t for t in f.highlights)
    assert "| 0 | ~20 |" in chart(lines[0]).data_table
