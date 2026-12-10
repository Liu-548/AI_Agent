"""Lớp model dự phòng (app/core/fallback.py): hết hạn mức thì tự đổi model."""

from __future__ import annotations

import importlib

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.core import fallback as fb


class RateLimitError(Exception):
    pass


class BadRequestError(Exception):
    pass


class _ModelLoi(GenericFakeChatModel):
    """Model giả luôn ném lỗi `loi`."""

    loi: Exception = RateLimitError("Error code: 429 - rate limit reached")

    def _generate(self, *args, **kwargs):
        raise self.loi


def _fake(text: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=text)] * 5))


@pytest.fixture(autouse=True)
def _sach():
    fb.xoa_trang_thai_nghi()
    yield
    fb.xoa_trang_thai_nghi()


def test_model_chinh_het_luot_thi_dung_model_du_phong():
    m = fb.FallbackChatModel(role="research_topic", specs=["groq:a", "groq:b"],
                             models=[_ModelLoi(messages=iter([])), _fake("tra loi tu b")])
    kq = m.invoke([HumanMessage(content="hi")])
    assert kq.content == "tra loi tu b"
    assert kq.response_metadata["fallback_model"] == "groq:b"


def test_model_chinh_ok_thi_khong_dung_du_phong():
    m = fb.FallbackChatModel(role="research", specs=["groq:a", "groq:b"],
                             models=[_fake("tu a"), _fake("tu b")])
    assert m.invoke("hi").content == "tu a"


def test_loi_do_yeu_cau_thi_bao_ngay_khong_doi_model():
    m = fb.FallbackChatModel(
        role="research", specs=["groq:a", "groq:b"],
        models=[_ModelLoi(messages=iter([]), loi=BadRequestError("Error code: 400 - context too long")),
                _fake("khong duoc goi")])
    with pytest.raises(BadRequestError):
        m.invoke("hi")


def test_tat_ca_het_luot_thi_bao_loi_cuoi():
    m = fb.FallbackChatModel(role="research", specs=["groq:a", "groq:b"],
                             models=[_ModelLoi(messages=iter([])), _ModelLoi(messages=iter([]))])
    with pytest.raises(RateLimitError):
        m.invoke("hi")


def test_model_vua_het_luot_bi_cho_nghi_va_xep_cuoi():
    m = fb.FallbackChatModel(role="research", specs=["groq:a", "groq:b"],
                             models=[_ModelLoi(messages=iter([])), _fake("tu b")])
    m.invoke("hi")
    assert m._thu_tu() == [1, 0]


def test_nhan_dien_loi():
    assert fb.la_loi_doi_model(RateLimitError("x"))
    assert fb.la_loi_doi_model(Exception("Error code: 404 - model_not_found"))
    assert fb.la_loi_doi_model(Exception("429 RESOURCE_EXHAUSTED quota"))
    assert not fb.la_loi_doi_model(BadRequestError("Error code: 400 - Tool call validation failed"))


def _reload(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import app.core.config as cfg
    import app.core.llm as llm_mod

    importlib.reload(cfg)
    importlib.reload(llm_mod)
    return llm_mod


def test_get_llm_auto_muon_model_cung_loai(monkeypatch):
    llm_mod = _reload(
        monkeypatch, MODEL_FALLBACK="auto", GROQ_API_KEY="gsk_" + "x" * 52,
        GEMINI_API_KEY="AQ." + "y" * 40,
        MODEL_SUPERVISOR="groq:openai/gpt-oss-120b", MODEL_RESEARCH="groq:openai/gpt-oss-20b",
        MODEL_RESEARCH_TOPIC="groq:qwen/qwen3.8-27b", MODEL_VISION="google:gemini-3.5-flash",
        MODEL_DESCRIBE="google:gemini-3.5-flash-lite", MODEL_UTILITY="google:gemini-3.1-flash-lite",
    )
    m = llm_mod.get_llm("research_topic")
    assert type(m).__name__ == "FallbackChatModel"
    assert m.specs == ["groq:qwen/qwen3.8-27b", "groq:openai/gpt-oss-120b",
                       "groq:openai/gpt-oss-20b", "google:gemini-3.5-flash"]
    # Vai trò ảnh chỉ mượn model ảnh.
    assert llm_mod.get_llm("describe").specs == [
        "google:gemini-3.5-flash-lite", "google:gemini-3.5-flash", "google:gemini-3.1-flash-lite"]
    # bind_tools giữ nguyên lớp dự phòng (create_react_agent cần điều này).
    from langchain_core.tools import tool

    @tool
    def cong(a: int, b: int) -> int:
        """Cộng hai số."""
        return a + b

    assert type(m.bind_tools([cong])).__name__ == "FallbackChatModel"


def test_get_llm_danh_sach_rieng_cho_mot_vai_tro(monkeypatch):
    llm_mod = _reload(
        monkeypatch, MODEL_FALLBACK="auto", GROQ_API_KEY="gsk_" + "x" * 52,
        MODEL_RESEARCH_TOPIC="groq:qwen/qwen3.8-27b",
        MODEL_RESEARCH_TOPIC_FALLBACKS="groq:openai/gpt-oss-20b",
    )
    assert llm_mod.get_llm("research_topic").specs == ["groq:qwen/qwen3.8-27b", "groq:openai/gpt-oss-20b"]


def test_get_llm_off_tra_ve_client_goc(monkeypatch):
    llm_mod = _reload(monkeypatch, MODEL_FALLBACK="off", GROQ_API_KEY="gsk_" + "x" * 52,
                      MODEL_RESEARCH="groq:openai/gpt-oss-20b")
    assert type(llm_mod.get_llm("research")).__name__ == "ChatOpenAI"
