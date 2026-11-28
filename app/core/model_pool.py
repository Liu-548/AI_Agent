"""Model pool: gom mọi model dùng được, xếp theo bảng đánh giá, hết token thì tự nhảy model khác.

Ba phần, đều không gọi mạng:

1. DANH MỤC + BẢNG ĐÁNH GIÁ (`model_catalog.json`): mỗi model có năng lực (gọi tool, đọc ảnh)
   và điểm 0-10 cho từng loại việc. Mỗi vai trò của get_llm() ứng với một loại việc.
2. XẾP ỨNG VIÊN (`ung_vien_cho`): lọc model đủ năng lực bắt buộc, có API key, điểm > 0; xếp điểm
   cao -> thấp. MODEL_<VAI_TRÒ> trong .env (nếu đặt) được GHIM lên đầu.
3. TỰ CHUYỂN MODEL (`FallbackChatModel`): một chat model "ảo" bọc danh sách ứng viên. Gọi model
   đầu; gặp lỗi hết hạn mức / quá tải / model bị gỡ thì đánh dấu model đó NGHỈ một thời gian và
   thử model kế tiếp. Trạng thái nghỉ dùng CHUNG cho mọi vai trò (supervisor làm cạn
   gpt-oss-120b thì agent chủ đề cũng bỏ qua nó) và an toàn khi nhiều luồng cùng gọi.

Lỗi không phải do model (lỗi code, tham số sai của mình) KHÔNG chuyển model mà ném ra ngay,
để không che bug bằng cách đốt hạn mức của cả danh sách.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import ConfigDict

_LOG = logging.getLogger(__name__)

CATALOG_MAC_DINH = Path(__file__).with_name("model_catalog.json")
KHOA_METADATA = "model_pool"   # AIMessage.response_metadata[KHOA_METADATA] = model đã trả lời


# --------------------------------------------------------------------------- #
# 1. Danh mục
# --------------------------------------------------------------------------- #
_catalog_cache: Dict[str, dict] = {}


def doc_catalog(duong_dan: Optional[str] = None) -> dict:
    """Đọc (và cache) danh mục. Lỗi định dạng -> raise ngay, kèm tên file."""
    from app.core.config import settings

    path = Path(duong_dan or settings.model_catalog or CATALOG_MAC_DINH)
    khoa = str(path)
    if khoa not in _catalog_cache:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Không đọc được danh mục model {path}: {exc}") from exc
        for khoa_bat_buoc in ("loai_viec", "vai_tro", "models"):
            if khoa_bat_buoc not in data:
                raise RuntimeError(f"Danh mục model {path} thiếu khoá {khoa_bat_buoc!r}.")
        _catalog_cache[khoa] = data
    return _catalog_cache[khoa]


def xoa_cache_catalog() -> None:
    _catalog_cache.clear()


def diem_cua(model: dict, loai_viec: str) -> float:
    """Điểm dùng để xếp: ưu tiên điểm ĐO ĐƯỢC (eval/models/run_eval.py --ghi), không có thì điểm chấm tay."""
    do = (model.get("diem_do") or {}).get(loai_viec)
    if isinstance(do, (int, float)):
        return float(do)
    return float((model.get("diem") or {}).get(loai_viec, 0) or 0)


def chuan_hoa_spec(spec: str) -> str:
    """'gpt-oss-120b' -> 'groq:gpt-oss-120b' (theo LLM_PROVIDER) để so được với id trong danh mục."""
    from app.core.config import settings

    provider, model = settings.split_model(spec)
    return f"{provider}:{model}"


# --------------------------------------------------------------------------- #
# 2. Xếp ứng viên
# --------------------------------------------------------------------------- #
def xep_theo_diem(vai_tro: str, catalog: Optional[dict] = None) -> List[Tuple[str, float]]:
    """[(id, điểm)] của mọi model ĐỦ NĂNG LỰC cho vai trò, điểm cao trước. Chưa lọc theo key."""
    catalog = catalog or doc_catalog()
    loai = catalog["vai_tro"].get(vai_tro)
    if not loai:
        raise ValueError(f"Danh mục model chưa gán loại việc cho vai trò {vai_tro!r}.")
    can = (catalog["loai_viec"].get(loai) or {}).get("can", [])
    ket_qua = []
    for m in catalog["models"]:
        if m.get("bat", True) is False:
            continue
        if not all(m.get(nang_luc) for nang_luc in can):
            continue
        diem = diem_cua(m, loai)
        if diem > 0:
            ket_qua.append((m["id"], diem))
    # sorted() ổn định: bằng điểm thì giữ thứ tự trong file.
    return sorted(ket_qua, key=lambda x: -x[1])


def ung_vien_cho(vai_tro: str, ghim: str = "", catalog: Optional[dict] = None) -> List[str]:
    """Danh sách model (provider:model) sẽ thử cho vai trò, theo đúng thứ tự thử.

    `ghim` = MODEL_<VAI_TRÒ> trong .env: đứng đầu dù không có trong danh mục. Model của
    nhà cung cấp chưa có API key bị bỏ (không có key thì gọi chắc chắn lỗi).
    """
    from app.core.config import settings

    ds = [mid for mid, _ in xep_theo_diem(vai_tro, catalog)]
    if ghim:
        g = chuan_hoa_spec(ghim)
        ds = [g] + [m for m in ds if m != g]
    return [m for m in ds if settings.co_key(settings.split_model(m)[0])]


# --------------------------------------------------------------------------- #
# 3a. Sổ nghỉ: model nào đang tạm cất, tới bao giờ
# --------------------------------------------------------------------------- #
_khoa_so = threading.Lock()
_so_nghi: Dict[str, Tuple[float, str]] = {}   # spec -> (hết nghỉ lúc, lý do)


def danh_dau_nghi(spec: str, giay: float, ly_do: str) -> None:
    if giay <= 0:
        return
    het = time.time() + giay
    with _khoa_so:
        cu = _so_nghi.get(spec)
        if not cu or cu[0] < het:
            _so_nghi[spec] = (het, ly_do)


def dang_nghi(spec: str) -> bool:
    with _khoa_so:
        muc = _so_nghi.get(spec)
        if muc and muc[0] <= time.time():
            del _so_nghi[spec]
            return False
        return bool(muc)


def het_nghi_luc(spec: str) -> float:
    with _khoa_so:
        return (_so_nghi.get(spec) or (0.0, ""))[0]


def trang_thai_nghi() -> Dict[str, dict]:
    """Ảnh chụp sổ nghỉ (để hiển thị / gỡ lỗi): spec -> {con_giay, ly_do}."""
    bay_gio = time.time()
    with _khoa_so:
        return {
            s: {"con_giay": round(het - bay_gio), "ly_do": ly_do}
            for s, (het, ly_do) in _so_nghi.items()
            if het > bay_gio
        }


def xoa_so_nghi() -> None:
    with _khoa_so:
        _so_nghi.clear()


# --------------------------------------------------------------------------- #
# 3b. Phân loại lỗi: có nên chuyển model không, cất model này bao lâu
# --------------------------------------------------------------------------- #
NGHI_PHUT = 60.0
# Quá tải (503) thường kéo dài vài phút; treo / 504 DEADLINE_EXCEEDED thì một lượt đã mất gần
# 1 phút (đo thật 28/11/2026: gemini-3.8-flash trả 504 sau 58.8 s) -> cất lâu hơn để không
# lượt sau nào cũng mất thêm 1 phút chờ đúng model đó.
NGHI_QUA_TAI = 120.0
NGHI_TREO = 600.0
NGHI_NGAY = 3600.0        # hết hạn mức NGÀY: cất 1 giờ rồi thử lại (Groq tính TPD cuốn chiếu)
NGHI_MODEL_BI_GO = 86400.0

_MA_HTTP_RE = re.compile(r"(?<![\d.])(400|401|403|404|413|429|500|502|503|504)(?![\d.])")
_CHO_RE = re.compile(r"(?:try again in|retry in|retry after)\s*((?:\d+(?:\.\d+)?\s*[hms]\s*)+)", re.I)
_RETRY_DELAY_RE = re.compile(r"retry_?delay\W{0,6}(\d+(?:\.\d+)?)s", re.I)
_DAU_HIEU_NGAY = ("per day", "perday", "tokens per day", "requests per day", "(tpd)", "(rpd)", "daily")
_TEN_LOI_TIMEOUT = {"TimeoutError", "ReadTimeout", "ConnectTimeout", "APITimeoutError", "DeadlineExceeded", "Timeout"}
_TEN_LOI_KET_NOI = {"ConnectionError", "ConnectionResetError", "APIConnectionError", "RemoteProtocolError", "ConnectError"}


def _doc_thoi_gian_cho(msg: str) -> Optional[float]:
    m = _RETRY_DELAY_RE.search(msg)
    if m:
        return float(m.group(1))
    m = _CHO_RE.search(msg)
    if not m:
        return None
    tong = 0.0
    for so, don_vi in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", m.group(1)):
        tong += float(so) * {"h": 3600, "m": 60, "s": 1}[don_vi]
    return tong or None


def _ma_http(exc: BaseException) -> Optional[int]:
    for nguon in (exc, getattr(exc, "response", None)):
        for thuoc_tinh in ("status_code", "code", "status"):
            v = getattr(nguon, thuoc_tinh, None)
            if isinstance(v, int) and 100 <= v < 600:
                return v
    m = _MA_HTTP_RE.search(str(exc))
    return int(m.group(1)) if m else None


def phan_loai_loi(exc: BaseException) -> Tuple[bool, float, str]:
    """-> (có chuyển model không, số giây cất model này, lý do ngắn)."""
    ten = type(exc).__name__
    msg = str(exc)
    thap = msg.lower()
    ma = _ma_http(exc)

    if ten in _TEN_LOI_TIMEOUT or "timed out" in thap or "deadline" in thap or ma == 504:
        return True, NGHI_TREO, "quá thời gian chờ"
    if ma == 413 or "request too large" in thap or "context_length" in thap or "maximum context" in thap:
        # Yêu cầu NÀY quá lớn với model này (vd trần 8K TPM của Groq) — model vẫn dùng được cho
        # yêu cầu nhỏ hơn, nên chỉ bỏ qua cho lượt này, không cất.
        return True, 0.0, "yêu cầu quá lớn"
    if (
        ma == 429 or "ratelimit" in ten.lower() or "resourceexhausted" in ten.lower()
        or "resource_exhausted" in thap or "rate limit" in thap or "quota" in thap
    ):
        cho = _doc_thoi_gian_cho(msg)
        if any(d in thap for d in _DAU_HIEU_NGAY):
            # Groq báo "try again in 7m12s" (TPD cuốn chiếu) -> tin con số đó. Gemini báo vài giây
            # dù hết hạn mức NGÀY -> con số dưới 1 phút là không đáng tin, cất 1 giờ.
            giay = cho if cho and cho >= NGHI_PHUT else NGHI_NGAY
            return True, min(giay, NGHI_MODEL_BI_GO), "hết hạn mức ngày"
        return True, min(cho or NGHI_PHUT, NGHI_MODEL_BI_GO), "hết hạn mức"
    if ma in (500, 502, 503) or "unavailable" in thap or "overloaded" in thap or "high demand" in thap:
        return True, NGHI_QUA_TAI, "nhà cung cấp quá tải"
    if (
        ma == 404 or "decommissioned" in thap or "no longer available" in thap
        or "model_not_found" in thap or ("model" in thap and ("not found" in thap or "does not exist" in thap))
    ):
        return True, NGHI_MODEL_BI_GO, "model không còn"
    if ma in (401, 403) or "authentication" in ten.lower() or "permissiondenied" in ten.lower() or "api key" in thap:
        return True, NGHI_NGAY, "key bị từ chối"
    if ten in _TEN_LOI_KET_NOI:
        return True, NGHI_QUA_TAI, "mất kết nối"
    if ma == 400 or ten == "BadRequestError" or "tool_use_failed" in thap or "output_parse_failed" in thap:
        # Model từ chối / sinh tool call hỏng: model khác có thể làm được, không cần cất.
        return True, 0.0, "model từ chối yêu cầu"
    return False, 0.0, ""


# --------------------------------------------------------------------------- #
# 3c. Chạy lần lượt các ứng viên
# --------------------------------------------------------------------------- #
UngVien = Tuple[str, Any]   # (spec, runnable: chat model / bản đã bind_tools / structured output)


def thu_tu_thu(ung_vien: Sequence[UngVien]) -> List[UngVien]:
    """Model không nghỉ, giữ thứ tự. Tất cả đang nghỉ -> thử cái sắp hết nghỉ nhất (có khi đã hồi)."""
    san = [uv for uv in ung_vien if not dang_nghi(uv[0])]
    if san or not ung_vien:
        return san
    return [min(ung_vien, key=lambda uv: het_nghi_luc(uv[0]))]


# Trần TOKEN/PHÚT (vd 8K TPM của Groq) thường chỉ bắt chờ vài giây. Chờ ngần ấy rồi gọi lại
# CHÍNH model đó rẻ hơn nhiều so với nhảy sang model sau (Gemini Flash: 15-40 s/lượt và chỉ
# vài chục lượt/ngày). Phát hiện khi chạy câu hỏi thật 28/11/2026: Groq báo 429 rồi vài giây
# sau lại dùng được, trong khi pool đã đốt lượt Gemini.
CHO_NGAN_TOI_DA = 8.0


def _goi_co_cho_ngan(goi: Callable[[Any], Any], model: Any) -> Any:
    try:
        return goi(model)
    except Exception as exc:  # noqa: BLE001
        chuyen, giay, ly_do = phan_loai_loi(exc)
        if not (chuyen and ly_do == "hết hạn mức" and 0 < giay <= CHO_NGAN_TOI_DA):
            raise
        time.sleep(giay + 0.2)
        return goi(model)


def chay_lan_luot(vai_tro: str, ung_vien: Sequence[UngVien], goi: Callable[[Any], Any]) -> Tuple[str, Any]:
    """Gọi `goi(model)` với từng ứng viên tới khi được. -> (spec đã trả lời, kết quả)."""
    loi_cuoi: Optional[BaseException] = None
    bo_qua: List[str] = []
    for spec, model in thu_tu_thu(ung_vien):
        try:
            kq = _goi_co_cho_ngan(goi, model)
        except Exception as exc:  # noqa: BLE001 - phân loại ngay bên dưới
            chuyen, giay, ly_do = phan_loai_loi(exc)
            if not chuyen:
                raise
            danh_dau_nghi(spec, giay, ly_do)
            if giay:
                ly_do = f"{ly_do}, cất {giay:.0f}s"
            _LOG.warning("model_pool[%s]: %s lỗi (%s: %s) -> thử model kế tiếp",
                         vai_tro, spec, ly_do, type(exc).__name__)
            bo_qua.append(f"{spec} ({ly_do})")
            loi_cuoi = exc
            continue
        if bo_qua:
            _LOG.warning("model_pool[%s]: dùng %s sau khi bỏ qua %s", vai_tro, spec, ", ".join(bo_qua))
        return spec, kq
    if loi_cuoi is None:
        raise RuntimeError(f"model_pool[{vai_tro}]: không có model nào để gọi.")
    # Ném lại CHÍNH lỗi cuối để tầng trên (giải thích lỗi cho người dùng) vẫn nhận ra 429/RESOURCE_EXHAUSTED.
    if hasattr(loi_cuoi, "add_note"):
        loi_cuoi.add_note(f"model_pool[{vai_tro}] đã thử hết: {', '.join(bo_qua)}")
    raise loi_cuoi


def _gan_nhan(msg: Any, spec: str) -> Any:
    meta = getattr(msg, "response_metadata", None)
    if isinstance(meta, dict):
        meta[KHOA_METADATA] = spec
    return msg


class FallbackChatModel(BaseChatModel):
    """Chat model bọc danh sách ứng viên; LangGraph/agent dùng như một model bình thường."""

    vai_tro: str
    ung_vien: List[Any]   # List[UngVien]

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "model-pool"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"vai_tro": self.vai_tro, "ung_vien": self.danh_sach_spec}

    @property
    def danh_sach_spec(self) -> List[str]:
        return [s for s, _ in self.ung_vien]

    # ----- gọi một lần ----- #
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        spec, msg = chay_lan_luot(self.vai_tro, self.ung_vien, lambda m: m.invoke(messages, stop=stop, **kwargs))
        if not isinstance(msg, BaseMessage):
            msg = AIMessage(content=str(msg))
        return ChatResult(generations=[ChatGeneration(message=_gan_nhan(msg, spec))])

    # ----- stream: chỉ được chuyển model TRƯỚC khi mẩu đầu tiên ra khỏi đây ----- #
    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        def mo_stream(model):
            it = iter(model.stream(messages, stop=stop, **kwargs))
            try:
                dau = next(it)
            except StopIteration:
                dau = None
            return it, dau

        spec, (it, dau) = chay_lan_luot(self.vai_tro, self.ung_vien, mo_stream)

        def phat(chunk: Any, dau_tien: bool) -> ChatGenerationChunk:
            if not isinstance(chunk, AIMessageChunk):
                chunk = AIMessageChunk(content=getattr(chunk, "content", str(chunk)))
            if dau_tien:
                _gan_nhan(chunk, spec)   # chỉ mẩu đầu: metadata chuỗi bị nối khi cộng các mẩu
            gc = ChatGenerationChunk(message=chunk)
            if run_manager:
                run_manager.on_llm_new_token(gc.text, chunk=gc)
            return gc

        if dau is not None:
            yield phat(dau, True)
        for chunk in it:
            yield phat(chunk, False)

    # ----- gắn tool / structured output: áp cho TỪNG ứng viên ----- #
    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Optional[str] = None, **kwargs: Any):
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        moi = []
        for spec, m in self.ung_vien:
            try:
                moi.append((spec, m.bind_tools(tools, **kwargs)))
            except Exception as exc:  # noqa: BLE001 - model không hỗ trợ tool: bỏ khỏi danh sách
                _LOG.warning("model_pool[%s]: %s không bind_tools được (%s), bỏ qua", self.vai_tro, spec, exc)
        if not moi:
            raise RuntimeError(f"model_pool[{self.vai_tro}]: không model nào hỗ trợ gọi tool.")
        return FallbackChatModel(vai_tro=self.vai_tro, ung_vien=moi)

    def with_structured_output(self, schema: Any, **kwargs: Any):
        moi = []
        for spec, m in self.ung_vien:
            try:
                moi.append((spec, m.with_structured_output(schema, **kwargs)))
            except Exception as exc:  # noqa: BLE001
                _LOG.warning("model_pool[%s]: %s không có structured output (%s), bỏ qua", self.vai_tro, spec, exc)
        if not moi:
            raise RuntimeError(f"model_pool[{self.vai_tro}]: không model nào hỗ trợ structured output.")
        vai_tro = self.vai_tro
        return RunnableLambda(lambda inp: chay_lan_luot(vai_tro, moi, lambda r: r.invoke(inp))[1])


def model_chinh(llm: Any) -> Any:
    """Client thật đứng đầu (để đọc thuộc tính như reasoning_effort). Không phải pool -> chính nó."""
    if isinstance(llm, FallbackChatModel):
        return llm.ung_vien[0][1]
    return llm
