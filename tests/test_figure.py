"""Kiểm tra việc đọc hình mà không cần mạng hay API key."""

import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from PIL import Image

from app.agents.vision_agent.figure import read_figure
from app.core.paper_contracts import FigureFindings


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "figure.png"
    Image.new("RGB", (20, 20)).save(path)
    return str(path)


def model(*outputs):
    llm = Mock()
    llm.invoke.side_effect = [AIMessage(content=s) for s in outputs]
    return llm


@pytest.mark.parametrize("kind", ["chart", "table", "diagram", "paper_figure", "paper_page"])
def test_read(image, kind):
    obj = {"kind": kind, "caption": "Fig 1. {CO2}", "doi": "10.1234/Ab.1",
           "data_table": "| ~20 | ? |", "keywords_en": ["CO2 emissions"]}
    llm = model(json.dumps(obj))
    f = read_figure(image, "Tìm bài", llm)
    assert f.kind == kind and f.caption == obj["caption"] and f.doi == obj["doi"]
    assert f.data_table == obj["data_table"] and f.keywords_en == ("CO2 emissions",)
    assert llm.invoke.call_count == 1


def test_retry_once(image):
    llm = model("broken", '~~~json\n{"kind":"chart","title":"CPI"}\n~~~')
    assert read_figure(image, "", llm).title == "CPI"
    assert llm.invoke.call_count == 2
    llm = model("{", "{")
    assert read_figure(image, "", llm).startswith("ERROR: FIGURE_INVALID_JSON")
    assert llm.invoke.call_count == 2


def test_clean(image):
    for kind in ("not_scientific", "dog"):
        llm = model(json.dumps({"kind": kind, "title": "Không giữ", "doi": "10.1234/test"}))
        assert read_figure(image, "", llm) == FigureFindings("not_scientific")
    values = [str(i) + "a"*200 for i in range(8)]
    llm = model(json.dumps({"kind": "table", "doi": "10.123/abc", "highlights": values,
                            "keywords_en": values, "concepts": values, "data_table": ["| row | ? |"]*50}))
    f = read_figure(image, "", llm)
    assert f.doi == "" and len(f.data_table.splitlines()) == 40
    assert len(f.highlights) == 4 and len(f.highlights[0]) == 150
    assert len(f.concepts) == 3 and len(f.keywords_en) == 5 and len(f.keywords_en[0]) == 60


def test_no_clues_or_bad_image(image, tmp_path):
    llm = model('{"kind":"chart","highlights":[]}')
    assert read_figure(image, "", llm).startswith("ERROR: FIGURE_NO_CLUES")
    path = tmp_path / "bad.png"
    path.write_bytes(b"bad")
    assert read_figure(str(path), "", llm).startswith("ERROR: IMAGE_UNREADABLE")
    assert llm.invoke.call_count == 1
