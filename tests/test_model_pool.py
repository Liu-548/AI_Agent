"""Model pool: xếp model theo bảng đánh giá + tự chuyển model khi hết token.

Không gọi mạng: lỗi của nhà cung cấp được giả lập bằng model giả ném đúng loại lỗi thật
(429 của Groq, RESOURCE_EXHAUSTED của Gemini, 503, 404...).
"""

from __future__ import annotations

import importlib
from typing import Any, List, Optional

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import BaseModel, Field, PrivateAttr

from app.core import model_pool as mp
from tests.fakes import FakeToolCallingModel

KEY_GEMINI = "AQ." + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
KEY_GROQ = "gsk_" + "abcdefghijklmnopqrstuvwxyz0123456789"

LOI_GROQ_TPD = (
    "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` "
    "in organization org_x service tier on_demand on tokens per day (TPD): Limit 200000, Used 199800, "
    "Requested 1500. Please try again in 7m12s.', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
)
LOI_GROQ_TPM = "Error code: 429 - Rate limit reached on tokens per minute (TPM): Limit 8000. Please try again in 2.5s."
LOI_GEMINI_NGAY = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric generate_content_free_tier_requests, "
    "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier. retryDelay': '20s'"
)


class LoiGia(Exception):
    """Ném kèm status_code như lỗi SDK thật."""

    def __init__(self, msg: str, status_code: Optional[int] = None):
        super().__init__(msg)
        if status_code is not None:
            self.status_code = status_code


class ModelLoi(BaseChatModel):
    """Lần nào gọi cũng ném `loi` (None = trả lời `tra_loi`). Đếm số lần bị gọi."""

    loi: Any = None
    tra_loi: str = "ok"
    _so_lan: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "model-loi"

    @property
    def so_lan(self) -> int:
        return self._so_lan

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._so_lan += 1
        if self.loi is not None:
            raise self.loi
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.tra_loi))])


@pytest.fixture(autouse=True)
def _so_nghi_sach(monkeypatch):
    monkeypatch.setattr(mp.time, "sleep", lambda giay: None)   # không ngồi chờ thật trong test
    mp.xoa_so_nghi()
    mp.xoa_cache_catalog()
    yield
    mp.xoa_so_nghi()
    mp.xoa_cache_catalog()


CATALOG = {
    "loai_viec": {
        "dieu_phoi": {"can": ["tool"]},
        "thi_giac": {"can": ["tool", "anh"]},
    },
    "vai_tro": {"supervisor": "dieu_phoi", "vision": "thi_giac"},
    "models": [
        {"id": "groq:a", "tool": True, "anh": False, "diem": {"dieu_phoi": 7}},
        {"id": "groq:b", "tool": True, "anh": True, "diem": {"dieu_phoi": 9, "thi_giac": 5}},
        {"id": "google:c", "tool": True, "anh": True, "diem": {"dieu_phoi": 7, "thi_giac": 9}},
        {"id": "google:tat", "tool": True, "anh": True, "bat": False, "diem": {"dieu_phoi": 10}},
        {"id": "google:khong-tool", "tool": False, "anh": True, "diem": {"dieu_phoi": 10}},
        {"id": "openrouter:d", "tool": True, "anh": True, "diem": {"dieu_phoi": 8}, "diem_do": {"dieu_phoi": 1}},
    ],
}


def _reload(monkeypatch, **env):
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY", "MISTRAL_API_KEY",
              "LLM_API_KEY", "LLM_PROVIDER", "MODEL_SUPERVISOR", "MODEL_RESEARCH", "MODEL_FALLBACK"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import app.core.config as cfg
    import app.core.llm as llm_mod

    importlib.reload(cfg)
    importlib.reload(llm_mod)
    return cfg.settings, llm_mod


# --------------------------- xếp theo bảng đánh giá ------------------------ #
def test_xep_theo_diem_loc_nang_luc_va_giu_thu_tu_khi_bang_diem():
    ds = [m for m, _ in mp.xep_theo_diem("supervisor", CATALOG)]
    # b (9) > a (7) = c (7, đứng sau a trong file) > d (điểm ĐO ĐƯỢC 1 đè điểm tay 8)
    assert ds == ["groq:b", "groq:a", "google:c", "openrouter:d"]
    assert "google:tat" not in ds and "google:khong-tool" not in ds


def test_viec_can_doc_anh_chi_lay_model_doc_duoc_anh():
    ds = [m for m, _ in mp.xep_theo_diem("vision", CATALOG)]
    assert ds == ["google:c", "groq:b"]


def test_ghim_len_dau_va_bo_model_chua_co_key(monkeypatch):
    _reload(monkeypatch, GROQ_API_KEY=KEY_GROQ)   # chỉ có key Groq
    assert mp.ung_vien_cho("supervisor", "", CATALOG) == ["groq:b", "groq:a"]
    assert mp.ung_vien_cho("supervisor", "groq:a", CATALOG) == ["groq:a", "groq:b"]
    # Ghim model không có trong danh mục vẫn đứng đầu.
    assert mp.ung_vien_cho("supervisor", "groq:x", CATALOG)[0] == "groq:x"


def test_danh_muc_that_hop_le_moi_vai_tro_deu_co_ung_vien():
    cat = mp.doc_catalog()
    for vai_tro, loai in cat["vai_tro"].items():
        assert loai in cat["loai_viec"], vai_tro
        assert mp.xep_theo_diem(vai_tro, cat), f"vai trò {vai_tro} không có model nào"
    ids = [m["id"] for m in cat["models"]]
    assert len(ids) == len(set(ids)), "trùng id model trong danh mục"
    for m in cat["models"]:
        assert ":" in m["id"]
        for loai, diem in m.get("diem", {}).items():
            assert loai in cat["loai_viec"] and 0 <= diem <= 10


def test_danh_muc_that_viec_anh_khong_lay_model_chi_doc_chu():
    cat = mp.doc_catalog()
    chi_chu = {m["id"] for m in cat["models"] if not m.get("anh")}
    for vai_tro in ("vision", "describe", "utility"):
        assert not chi_chu & {m for m, _ in mp.xep_theo_diem(vai_tro, cat)}


# --------------------------- phân loại lỗi --------------------------------- #
@pytest.mark.parametrize(
    "loi, chuyen, giay_min, giay_max",
    [
        (LoiGia(LOI_GROQ_TPD, 429), True, 432, 432),            # tin con số Groq đưa
        (LoiGia(LOI_GROQ_TPM, 429), True, 2.5, 2.5),
        (LoiGia(LOI_GEMINI_NGAY), True, mp.NGHI_NGAY, mp.NGHI_NGAY),  # 20s của Gemini không đáng tin
        (LoiGia("Request too large for model on tokens per minute (TPM): Limit 8000", 413), True, 0, 0),
        (LoiGia("This model is currently experiencing high demand", 503), True, mp.NGHI_QUA_TAI, mp.NGHI_QUA_TAI),
        (LoiGia("The model `llama-3.3-70b` has been decommissioned", 400), True, mp.NGHI_MODEL_BI_GO, mp.NGHI_MODEL_BI_GO),
        (LoiGia("models/gemini-2.5-flash is no longer available to new users", 404), True, mp.NGHI_MODEL_BI_GO, mp.NGHI_MODEL_BI_GO),
        (TimeoutError("timed out"), True, mp.NGHI_TREO, mp.NGHI_TREO),
        (LoiGia("504 DEADLINE_EXCEEDED. Deadline expired before operation could complete.", 504), True, mp.NGHI_TREO, mp.NGHI_TREO),
        (LoiGia("tool_use_failed: Failed to call a function", 400), True, 0, 0),
        (ValueError("bug trong code của mình"), False, 0, 0),
        (KeyError("messages"), False, 0, 0),
    ],
)
def test_phan_loai_loi(loi, chuyen, giay_min, giay_max):
    c, giay, ly_do = mp.phan_loai_loi(loi)
    assert c is chuyen
    assert giay_min <= giay <= giay_max
    assert bool(ly_do) is chuyen


# --------------------------- tự chuyển model ------------------------------- #
def _pool(*cap):
    return mp.FallbackChatModel(vai_tro="supervisor", ung_vien=list(cap))


def test_het_token_thi_chuyen_model_ke_tiep_va_cat_model_cu():
    a = ModelLoi(loi=LoiGia(LOI_GROQ_TPD, 429))
    b = ModelLoi(tra_loi="từ b")
    pool = _pool(("groq:a", a), ("groq:b", b))

    msg = pool.invoke([HumanMessage(content="hi")])
    assert msg.content == "từ b"
    assert msg.response_metadata[mp.KHOA_METADATA] == "groq:b"
    assert mp.dang_nghi("groq:a") and not mp.dang_nghi("groq:b")

    # Lượt sau bỏ qua a luôn, không đốt thêm một request vào model đã cạn.
    pool.invoke([HumanMessage(content="hi")])
    assert a.so_lan == 1 and b.so_lan == 2


class ModelLoiMotLan(ModelLoi):
    """Ném `loi` ở lần gọi đầu, các lần sau trả lời bình thường (vd trần token/phút của Groq)."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._so_lan += 1
        if self._so_lan == 1:
            raise self.loi
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.tra_loi))])


def test_tran_token_phut_cho_vai_giay_roi_goi_lai_chinh_model_do():
    a = ModelLoiMotLan(loi=LoiGia(LOI_GROQ_TPM, 429), tra_loi="từ a")
    b = ModelLoi(tra_loi="từ b")
    msg = _pool(("groq:a", a), ("google:c", b)).invoke("hi")
    assert msg.content == "từ a" and a.so_lan == 2 and b.so_lan == 0


def test_het_han_muc_ngay_thi_khong_cho_ma_chuyen_luon():
    a = ModelLoi(loi=LoiGia(LOI_GROQ_TPD, 429))
    _pool(("groq:a", a), ("google:c", ModelLoi())).invoke("hi")
    assert a.so_lan == 1


def test_so_nghi_dung_chung_giua_cac_vai_tro():
    a1 = ModelLoi(loi=LoiGia(LOI_GROQ_TPD, 429))
    _pool(("groq:a", a1), ("groq:b", ModelLoi())).invoke("hi")
    a2 = ModelLoi()
    pool_khac = mp.FallbackChatModel(vai_tro="research_topic", ung_vien=[("groq:a", a2), ("google:c", ModelLoi())])
    pool_khac.invoke("hi")
    assert a2.so_lan == 0


def test_loi_khong_phai_do_model_thi_nem_ngay_khong_doi_model():
    a = ModelLoi(loi=ValueError("bug"))
    b = ModelLoi()
    with pytest.raises(ValueError):
        _pool(("groq:a", a), ("groq:b", b)).invoke("hi")
    assert b.so_lan == 0 and not mp.dang_nghi("groq:a")


def test_tat_ca_deu_loi_thi_nem_loi_cuoi_kem_danh_sach_da_thu():
    pool = _pool(("groq:a", ModelLoi(loi=LoiGia(LOI_GROQ_TPM, 429))),
                 ("google:c", ModelLoi(loi=LoiGia(LOI_GEMINI_NGAY))))
    with pytest.raises(LoiGia) as exc:
        pool.invoke("hi")
    assert "RESOURCE_EXHAUSTED" in str(exc.value)   # tầng API vẫn nhận ra để giải thích cho người dùng
    assert any("groq:a" in n for n in getattr(exc.value, "__notes__", []))


def test_tat_ca_dang_nghi_thi_thu_model_sap_het_nghi():
    mp.danh_dau_nghi("groq:a", 10, "x")
    mp.danh_dau_nghi("groq:b", 5000, "x")
    a, b = ModelLoi(tra_loi="a"), ModelLoi(tra_loi="b")
    assert _pool(("groq:a", a), ("groq:b", b)).invoke("hi").content == "a"


def test_yeu_cau_qua_lon_chi_bo_qua_luot_nay_khong_cat_model():
    a = ModelLoi(loi=LoiGia("Request too large for model (TPM): Limit 8000", 413))
    _pool(("groq:a", a), ("google:c", ModelLoi())).invoke("hi")
    assert not mp.dang_nghi("groq:a")


def test_stream_chuyen_model_truoc_khi_ra_chu():
    a = ModelLoi(loi=LoiGia(LOI_GROQ_TPD, 429))
    b = GenericFakeChatModel(messages=iter([AIMessage(content="xin chào bạn")]))
    pool = _pool(("groq:a", a), ("google:c", b))
    manh = list(pool.stream("hi"))
    assert "".join(m.content for m in manh) == "xin chào bạn"
    assert manh[0].response_metadata[mp.KHOA_METADATA] == "google:c"


def test_structured_output_cung_tu_chuyen():
    class Ket(BaseModel):
        x: int

    class ModelCauTruc(ModelLoi):
        def with_structured_output(self, schema, **kwargs):
            from langchain_core.runnables import RunnableLambda

            loi = self.loi
            def chay(_):
                if loi is not None:
                    raise loi
                return schema(x=7)
            return RunnableLambda(chay)

    pool = _pool(("google:c", ModelCauTruc(loi=LoiGia(LOI_GEMINI_NGAY))), ("google:d", ModelCauTruc()))
    assert pool.with_structured_output(Ket).invoke("hi") == Ket(x=7)


def test_agent_langgraph_that_van_chay_khi_model_dau_het_token():
    """Đường thật của supervisor: create_react_agent + bind_tools + model pool."""
    from langgraph.prebuilt import create_react_agent

    @tool
    def cong(a: int, b: int) -> int:
        """Cộng hai số."""
        return a + b

    du_phong = FakeToolCallingModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "cong", "args": {"a": 2, "b": 3}, "id": "t1"}]),
        AIMessage(content="Kết quả là 5"),
    ])
    pool = _pool(("groq:a", ModelLoi(loi=LoiGia(LOI_GROQ_TPD, 429))), ("google:c", du_phong))
    agent = create_react_agent(model=pool, tools=[cong], prompt="x")
    kq = agent.invoke({"messages": [("user", "2+3?")]})
    assert kq["messages"][-1].content == "Kết quả là 5"
    assert "cong" in du_phong.bound_tool_names


# --------------------------- get_llm dùng pool ----------------------------- #
def test_get_llm_tra_pool_theo_thu_tu_ghim_roi_bang_danh_gia(monkeypatch):
    _, llm_mod = _reload(monkeypatch, GROQ_API_KEY=KEY_GROQ, GEMINI_API_KEY=KEY_GEMINI,
                         MODEL_SUPERVISOR="groq:openai/gpt-oss-20b")
    llm = llm_mod.get_llm("supervisor")
    assert isinstance(llm, mp.FallbackChatModel)
    ds = llm.danh_sach_spec
    assert ds[0] == "groq:openai/gpt-oss-20b"             # ghim
    assert ds[1] == "groq:openai/gpt-oss-120b"            # điểm điều phối cao nhất
    assert not any(s.startswith(("openrouter:", "mistral:")) for s in ds)   # chưa có key
    # Client trong pool tắt retry của SDK để 429 chuyển model ngay.
    assert mp.model_chinh(llm).max_retries == 0


def test_vai_tro_doc_anh_khong_bao_gio_roi_vao_model_chi_doc_chu(monkeypatch):
    _, llm_mod = _reload(monkeypatch, GROQ_API_KEY=KEY_GROQ, GEMINI_API_KEY=KEY_GEMINI)
    ds = llm_mod.danh_sach_model("vision")
    assert "groq:openai/gpt-oss-120b" not in ds and "groq:openai/gpt-oss-20b" not in ds
    assert ds[0].startswith("google:")


def test_tat_tu_chuyen_thi_chi_mot_client(monkeypatch):
    _, llm_mod = _reload(monkeypatch, GROQ_API_KEY=KEY_GROQ, GEMINI_API_KEY=KEY_GEMINI, MODEL_FALLBACK="false")
    assert type(llm_mod.get_llm("supervisor")).__name__ == "ChatOpenAI"


def test_khong_co_key_nao_bao_loi_ro_rang(monkeypatch):
    _, llm_mod = _reload(monkeypatch)
    with pytest.raises(RuntimeError, match="API key"):
        llm_mod.get_llm("research_topic")
