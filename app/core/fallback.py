"""Tự đổi sang model dự phòng khi model chính hết hạn mức / quá tải / bị gỡ.

Vì sao cần: gói miễn phí của Groq/Gemini đếm hạn mức THEO TỪNG MODEL. Một model
cạn (429) thì cả vai trò đó đứng im, dù các model khác cùng key vẫn còn lượt.
Lớp này bọc danh sách model [chính, dự phòng 1, dự phòng 2, ...] thành MỘT chat
model: gọi lần lượt, model nào lỗi "hết lượt" thì chuyển sang model kế tiếp.

Chỉ chuyển model với các lỗi mà đổi model có thể chữa được (hết hạn mức, quá tải,
model không tồn tại / đã khai tử). Lỗi do chính yêu cầu (400 sai tham số, hội thoại
quá dài...) thì báo ra ngay, vì model khác cũng sẽ lỗi y như vậy.

Model vừa hết lượt được "cho nghỉ" một lúc (COOLDOWN) để các lượt sau không phí
thời gian gọi lại nó: 60 giây nếu là giới hạn theo phút, 15 phút nếu là hạn mức
theo ngày. Hết giờ nghỉ thì thử lại model chính trước như bình thường.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field

logger = logging.getLogger(__name__)

COOLDOWN_PHUT = 60.0          # giới hạn theo phút (RPM/TPM)
COOLDOWN_NGAY = 15 * 60.0     # hạn mức theo ngày (RPD/TPD) - thử lại sau 15 phút

# Tên lớp lỗi (so theo tên để không phải import SDK của từng nhà cung cấp).
_TEN_LOI_DOI_MODEL = frozenset({
    "RateLimitError", "ResourceExhausted", "TooManyRequests",
    "ServiceUnavailable", "InternalServerError", "APITimeoutError", "APIConnectionError",
    "NotFoundError", "NotFound", "PermissionDeniedError", "AuthenticationError",
    "ChatGoogleGenerativeAIError",
})
# Dấu hiệu trong thông điệp lỗi.
_DAU_HIEU_DOI_MODEL = (
    "429", "rate limit", "rate_limit", "quota", "resource_exhausted", "resource exhausted",
    "too many requests", "overloaded", "503", "unavailable",
    "model_not_found", "model_decommissioned", "does not exist", "decommissioned",
    "not found for api version", "is not supported", "invalid api key", "401",
)
_DAU_HIEU_THEO_NGAY = ("per day", "requests per day", "tokens per day", "rpd", "tpd", "daily")

# spec ("groq:qwen/x") -> thời điểm được dùng lại. Dùng chung cho mọi vai trò:
# model đã cạn thì vai trò nào gọi cũng cạn.
_nghi_den: Dict[str, float] = {}
_khoa = threading.Lock()


def la_loi_doi_model(exc: BaseException) -> bool:
    """True nếu đổi sang model khác có khả năng chữa được lỗi này."""
    if any(lop.__name__ in _TEN_LOI_DOI_MODEL for lop in type(exc).__mro__):
        # ChatGoogleGenerativeAIError bọc MỌI lỗi của Gemini, kể cả 400 do yêu cầu
        # -> chỉ tính khi thông điệp có dấu hiệu hết lượt / không có model.
        if type(exc).__name__ != "ChatGoogleGenerativeAIError":
            return True
    thong_diep = str(exc).lower()
    return any(d in thong_diep for d in _DAU_HIEU_DOI_MODEL)


def _cho_nghi(spec: str, exc: BaseException) -> None:
    thong_diep = str(exc).lower()
    lau = COOLDOWN_NGAY if any(d in thong_diep for d in _DAU_HIEU_THEO_NGAY) else COOLDOWN_PHUT
    with _khoa:
        _nghi_den[spec] = time.monotonic() + lau


def _dang_nghi(spec: str) -> bool:
    with _khoa:
        han = _nghi_den.get(spec)
        if han is None:
            return False
        if time.monotonic() >= han:
            _nghi_den.pop(spec, None)
            return False
        return True


def xoa_trang_thai_nghi() -> None:
    """Cho test: quên hết model đang bị cho nghỉ."""
    with _khoa:
        _nghi_den.clear()


class FallbackChatModel(BaseChatModel):
    """Một chat model "ảo" chạy lần lượt [model chính, dự phòng...].

    `models` là các chat model GỐC (để bind_tools lại được), `runnables` là thứ
    thực sự được gọi (bằng `models`, hoặc bản đã bind_tools).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    role: str
    specs: List[str]
    models: List[Any]
    runnables: List[Any] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:  # noqa: D401
        if not self.runnables:
            self.runnables = list(self.models)

    @property
    def _llm_type(self) -> str:
        return "fallback-chat-model"

    @property
    def primary(self) -> Any:
        return self.models[0]

    # create_react_agent gọi bind_tools trên model -> bind cho TỪNG model con.
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FallbackChatModel":
        specs, models, runnables = [], [], []
        for spec, m in zip(self.specs, self.models):
            try:
                r = m.bind_tools(tools, **kwargs)
            except NotImplementedError:
                continue  # model không gọi được tool -> bỏ khỏi danh sách dự phòng
            specs.append(spec)
            models.append(m)
            runnables.append(r)
        return FallbackChatModel(role=self.role, specs=specs, models=models, runnables=runnables)

    def _thu_tu(self) -> List[int]:
        """Model đang nghỉ xếp xuống cuối (vẫn thử nếu mọi model khác cũng lỗi)."""
        ranh = [i for i, s in enumerate(self.specs) if not _dang_nghi(s)]
        nghi = [i for i, s in enumerate(self.specs) if _dang_nghi(s)]
        return ranh + nghi

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        loi_cuoi: Optional[BaseException] = None
        for i in self._thu_tu():
            spec, runnable = self.specs[i], self.runnables[i]
            config = None  # callbacks cua luot cha da bao quanh lop nay
            try:
                msg = runnable.invoke(messages, config=config, stop=stop, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if not la_loi_doi_model(exc):
                    raise
                _cho_nghi(spec, exc)
                logger.warning("[fallback] vai trò %s: %s lỗi (%s) -> thử model kế tiếp",
                               self.role, spec, type(exc).__name__)
                loi_cuoi = exc
                continue
            if i != 0:
                logger.info("[fallback] vai trò %s đã trả lời bằng model dự phòng %s", self.role, spec)
            if not isinstance(msg, AIMessage):
                msg = AIMessage(content=getattr(msg, "content", str(msg)))
            msg.response_metadata = {**(msg.response_metadata or {}), "fallback_model": spec}
            return ChatResult(generations=[ChatGeneration(message=msg)])
        assert loi_cuoi is not None
        raise loi_cuoi
