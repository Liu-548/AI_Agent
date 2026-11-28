"""Prompt có ngày hôm nay: chống model tự chèn năm cũ vào truy vấn tin tức."""

from __future__ import annotations

from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core import ngay_hien_tai as nh
from tests.fakes import FakeToolCallingModel


def test_dong_ngay_co_ngay_dung_dinh_dang():
    assert "2026-11-28" in nh.dong_ngay(date(2026, 11, 28))


def test_prompt_tinh_ngay_luc_goi_khong_phai_luc_dung(monkeypatch):
    p = nh.kem_ngay("You are X.")
    monkeypatch.setattr(nh, "dong_ngay", lambda: "Today's date is 2030-01-02.")
    msgs = p({"messages": [HumanMessage(content="hi")]})
    assert isinstance(msgs[0], SystemMessage)
    assert msgs[0].content.startswith("You are X.") and "2030-01-02" in msgs[0].content
    assert msgs[1].content == "hi"


def test_supervisor_va_news_agent_gui_ngay_cho_model():
    from app.agents.research_agent.topics.news_agent.agent import build_news_agent
    from app.agents.supervisor.agent import build_supervisor

    for build in (lambda m: build_supervisor(model=m), lambda m: build_news_agent(model=m, tools=[])):
        model = FakeToolCallingModel(responses=[AIMessage(content="ok")])
        thay = []
        goc = model._generate
        object.__setattr__(model, "_generate", lambda messages, **kw: (thay.append(messages), goc(messages, **kw))[1])
        build(model).invoke({"messages": [("user", "tin mới nhất?")]})
        assert "Today's date is" in thay[0][0].content
