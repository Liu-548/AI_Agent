"""Test cho các lỗi trong bảng "vấn đề còn tồn tại" của báo cáo đã sửa. OFFLINE."""

from __future__ import annotations

import copy
import logging
import threading
import time

import pytest

from app.agents.research_agent import paper_tools
from app.agents.research_agent.profiles import PROFILES
from app.agents.research_agent.tools import SearchBudget


# ---------------------------------------------------------------- SearchBudget
def test_search_budget_khong_vuot_tran_khi_goi_song_song():
    budget = SearchBudget(max_calls=5)
    cho_phep = []

    def goi(i):
        if budget.xin_luot("paper_search", f"q{i}") is None:
            cho_phep.append(i)

    luong = [threading.Thread(target=goi, args=(i,)) for i in range(50)]
    for t in luong:
        t.start()
    for t in luong:
        t.join()
    assert len(cho_phep) == 5
    assert budget.tong_luot == 5


def test_search_budget_deepcopy_duoc():
    budget = SearchBudget(max_calls=3)
    budget.xin_luot("paper_search", "a")
    ban_sao = copy.deepcopy(budget)
    assert ban_sao.tong_luot == 1 and ban_sao.max_calls == 3
    ban_sao.xin_luot("paper_search", "b")
    assert budget.tong_luot == 1  # không dùng chung trạng thái


# ---------------------------------------------------------------- paper_search có trần thời gian
def test_paper_search_bo_qua_nguon_treo(monkeypatch):
    from tests.test_research_paper_tools import ROFORMER_OA

    monkeypatch.setattr(paper_tools, "TRAN_GIAY_MOT_NGUON", 0.3)

    def treo(q, limit):
        time.sleep(2)
        return []

    monkeypatch.setattr(paper_tools.NGUON_PAPER["arxiv"], "search", treo)
    monkeypatch.setattr(paper_tools.NGUON_PAPER["openalex"], "search", lambda q, limit: [ROFORMER_OA])
    monkeypatch.setattr(paper_tools.NGUON_PAPER["semantic_scholar"], "search", lambda q, limit: [])

    p = PROFILES["standard"]
    tool = {t.name: t for t in paper_tools.make_paper_tools(SearchBudget(p.max_searches_per_topic), p)}
    bat_dau = time.monotonic()
    kq = tool["paper_search"].invoke({"text": "rope"})
    assert time.monotonic() - bat_dau < 1.5
    assert "ARXIV_TIMEOUT" in kq
    assert "RoFormer" in kq


# ---------------------------------------------------------------- config báo biến sai định dạng
def test_config_canh_bao_bien_so_sai(monkeypatch, caplog):
    from app.core import config

    monkeypatch.setenv("HISTORY_MAX_TURNS", "sau")
    with caplog.at_level(logging.WARNING):
        assert config._env_int("HISTORY_MAX_TURNS", 6) == 6
    assert "HISTORY_MAX_TURNS" in caplog.text


# ---------------------------------------------------------------- agent_display
def test_agent_display_agent_la_khong_keyerror():
    from app.core.agent_display import agent_model_details
    from app.core.config import Settings

    kq = agent_model_details("agent_moi_them", [], Settings())
    assert kq and kq[0][0] == "agent_moi_them"


# ---------------------------------------------------------------- auth: không lộ chi tiết lỗi
def test_auth_khong_tra_chi_tiet_loi_google(monkeypatch):
    pytest.importorskip("google.oauth2.id_token")
    from google.oauth2 import id_token as google_id_token

    import dataclasses

    from app import auth

    monkeypatch.setattr(auth, "settings", dataclasses.replace(auth.settings, google_client_id="abc.apps.googleusercontent.com"))

    def hong(*a, **k):
        raise ValueError("Token has wrong audience 123-secret")

    monkeypatch.setattr(google_id_token, "verify_oauth2_token", hong)
    with pytest.raises(auth.LoiDangNhap) as loi:
        auth.xac_minh_google("x.y.z")
    assert "audience" not in str(loi.value) and "secret" not in str(loi.value)


# ---------------------------------------------------------------- web cảnh báo nguồn bị rút
def test_web_canh_bao_nguon_bi_rut():
    from app.api import kiem_tra_nguon_rut
    from tests.test_authenticity import TOOL_OPENALEX_DA_RUT

    tra_loi = "Theo nghiên cứu (https://openalex.org/W1234567890) thì ..."
    assert kiem_tra_nguon_rut(tra_loi, {"research_agent_tool": TOOL_OPENALEX_DA_RUT})
    assert kiem_tra_nguon_rut("Không trích gì.", {"research_agent_tool": TOOL_OPENALEX_DA_RUT}) == []


def test_web_canh_bao_lay_ca_bang_chung_agent_chu_de():
    from langchain_core.messages import ToolMessage

    from app.api import kiem_tra_nguon_rut
    from tests.test_authenticity import TOOL_OPENALEX_DA_RUT

    result = {"messages": [ToolMessage(content="tom tat", tool_call_id="1", name="research_agent_tool",
                                       artifact={"evidence": TOOL_OPENALEX_DA_RUT})]}
    tra_loi = "Xem https://openalex.org/W1234567890."
    assert kiem_tra_nguon_rut(tra_loi, {"research_agent_tool": "tom tat"}, result)


# ---------------------------------------------------------------- CORS cấu hình được
def test_cors_doc_tu_bien_moi_truong(monkeypatch):
    from app.core.config import Settings

    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")
    assert Settings().cors_origins == "https://a.example, https://b.example"
    monkeypatch.delenv("CORS_ORIGINS")
    assert Settings().cors_origins == "*"
