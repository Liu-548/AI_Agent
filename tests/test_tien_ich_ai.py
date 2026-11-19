"""Tiện ích AI nhỏ (mục 8 KE_HOACH_NANG_CAP): gợi ý câu hỏi, đọc URL/PDF, so sánh bài báo,
literature review. OFFLINE: LLM giả, mạng giả - không tốn lượt API nào."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import tien_ich_ai


class _LLMGia:
    def __init__(self, tra_ve: str):
        self.tra_ve = tra_ve
        self.goi = []

    def invoke(self, messages):
        self.goi.append(messages)
        return AIMessage(content=self.tra_ve)


def _client_voi_llm(monkeypatch, tra_ve: str):
    from app import api
    from app.core import llm

    gia = _LLMGia(tra_ve)
    monkeypatch.setattr(llm, "get_llm", lambda role: gia)
    return TestClient(api.app), gia


# --- gợi ý câu hỏi ---------------------------------------------------------- #
def test_tach_goi_y_bo_so_thu_tu_dau_dong_trung_va_dong_tieu_de():
    text = (
        "Gợi ý:\n1. Transformer khác RNN ở điểm nào?\n2) **Attention hoạt động ra sao?**\n"
        "- transformer khác RNN ở điểm nào\n• \"Ứng dụng của BERT là gì?\"\n* Câu thứ tư thừa?"
    )
    assert tien_ich_ai.tach_goi_y(text) == [
        "Transformer khác RNN ở điểm nào?",
        "Attention hoạt động ra sao?",
        "Ứng dụng của BERT là gì?",
    ]


def test_tach_goi_y_bo_cau_qua_dai_va_rong():
    assert tien_ich_ai.tach_goi_y("\n\n" + "x" * 300 + "\nok?") == []
    assert tien_ich_ai.tach_goi_y("") == []


def test_api_suggest_mot_luot_llm_va_kiem_tra_dau_vao(monkeypatch):
    client, gia = _client_voi_llm(monkeypatch, "A hỏi gì tiếp?\nB hỏi gì tiếp?")
    r = client.post("/api/suggest", data={"question": "Transformer là gì", "answer": "Là kiến trúc [1]."})
    assert r.status_code == 200
    assert r.json()["suggestions"] == ["A hỏi gì tiếp?", "B hỏi gì tiếp?"]
    assert len(gia.goi) == 1 and "follow-up" in gia.goi[0][0][1]
    assert "Transformer là gì" in gia.goi[0][1][1]
    assert client.post("/api/suggest", data={"answer": "  "}).status_code == 400


def test_api_suggest_loi_model_thanh_502(monkeypatch):
    from app import api
    from app.core import llm

    class _Hong:
        def invoke(self, messages):
            raise RuntimeError("503 overloaded")

    monkeypatch.setattr(llm, "get_llm", lambda role: _Hong())
    r = TestClient(api.app).post("/api/suggest", data={"answer": "abc"})
    assert r.status_code == 502
