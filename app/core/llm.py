"""Điểm khởi tạo LLM duy nhất của hệ thống.

Quy tắc: KHÔNG gọi ChatOpenAI(...)/ChatGoogleGenerativeAI(...) trực tiếp trong
agent hay tool. Luôn dùng get_llm(role).

Mỗi vai trò có model riêng, và model đó có thể nằm ở nhà cung cấp riêng nhờ cú
pháp `provider:model` trong .env (xem app/core/config.py). Nhờ vậy hệ thống chạy
LAI được: phần suy luận + gọi tool trên Groq (hạn mức miễn phí lớn), phần đọc ảnh
trên Gemini (model đa phương thức). Agent và tool không biết điều này.

Từ 11/2026 mỗi vai trò có một DANH SÁCH model (model pool, xem model_pool.py):
xếp theo bảng đánh giá trong model_catalog.json, MODEL_<VAI_TRÒ> trong .env (nếu
đặt) ghim lên đầu; model đang dùng hết token / quá tải thì tự chuyển model kế tiếp.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Literal

from app.core.config import PROVIDER_GOOGLE, PROVIDER_OPENROUTER, PROVIDERS, settings

# Sáu vai trò; mỗi vai trò ứng với một "loại việc" trong model_catalog.json.
#   supervisor : bộ điều phối
#   research   : vòng ReAct của Research Agent
#   vision     : vòng ReAct của Vision Agent
#   describe   : model đa phương thức bên trong tool image_describer
#   utility    : tác vụ phụ (trích đường dẫn ảnh khi regex trượt)
#   research_topic : các agent chủ đề bên trong research lead (RESEARCH_ARCH=topics)
Role = Literal["supervisor", "research", "vision", "describe", "utility", "research_topic"]

_MODEL_SPEC_BY_ROLE = {
    "supervisor": lambda: settings.model_supervisor,
    "research": lambda: settings.model_research,
    "vision": lambda: settings.model_vision,
    "describe": lambda: settings.model_describe,
    "utility": lambda: settings.model_utility,
    "research_topic": lambda: settings.model_research_topic,
}


def tao_client(spec: str, role: str = "", max_retries: int = 2):
    """Dựng client LangChain cho MỘT model `provider:model` (không qua pool)."""
    provider, model = settings.split_model(spec)
    if provider not in PROVIDERS:
        raise ValueError(
            f"Nhà cung cấp {provider!r} (vai trò {role!r}) không hợp lệ. Chọn trong {list(PROVIDERS)}."
        )
    if not model:
        raise ValueError(f"Chưa khai báo tên model cho vai trò {role!r} trong .env.")

    api_key = settings.api_key_for(provider)

    if provider == PROVIDER_GOOGLE:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            temperature=settings.temperature,
            google_api_key=api_key,
            timeout=settings.llm_timeout,
            max_retries=max_retries,
        )

    # groq, openai, openrouter, mistral đều nói giao thức OpenAI -> cùng một client.
    from langchain_openai import ChatOpenAI

    kwargs = {
        "model": model,
        "temperature": settings.temperature,
        "api_key": api_key,
        "timeout": settings.llm_timeout,
        "max_retries": max_retries,
    }
    base_url = settings.base_url_for(provider)
    if base_url:
        kwargs["base_url"] = base_url
    if provider == PROVIDER_OPENROUTER:
        kwargs["default_headers"] = {"X-Title": "visual-agentic-ai"}

    # Vai trò research + model gpt-oss (Groq): xem giải thích ở config.py,
    # research_reasoning_effort -- không set thì model đốt hết ngân sách token
    # vào suy nghĩ ẩn và trả lời bị cắt ngang giữa chừng.
    if role in ("research", "research_topic") and "gpt-oss" in model.lower() and settings.research_reasoning_effort:
        kwargs["reasoning_effort"] = settings.research_reasoning_effort

    return ChatOpenAI(**kwargs)


def danh_sach_model(role: Role) -> List[str]:
    """Thứ tự model sẽ thử cho vai trò (đã lọc theo key). MODEL_<VAI_TRÒ> (nếu đặt) đứng đầu."""
    from app.core.model_pool import ung_vien_cho

    if role not in _MODEL_SPEC_BY_ROLE:
        raise ValueError(
            f"role không hợp lệ: {role!r}. Chọn trong {list(_MODEL_SPEC_BY_ROLE)}"
        )
    ds = ung_vien_cho(role, _MODEL_SPEC_BY_ROLE[role]())
    return ds if settings.model_fallback else ds[:1]


def model_dang_chon(role: Role) -> str:
    """Model đứng đầu danh sách của vai trò ('' nếu không có model nào có key). Dùng để hiển thị."""
    try:
        ds = danh_sach_model(role)
    except Exception:  # noqa: BLE001 - chỉ để hiển thị
        return _MODEL_SPEC_BY_ROLE.get(role, lambda: "")() or ""
    return ds[0] if ds else (_MODEL_SPEC_BY_ROLE[role]() or "")


@lru_cache(maxsize=None)
def get_llm(role: Role):
    """Chat model cho một vai trò.

    Nhiều ứng viên -> FallbackChatModel (hết token / quá tải thì tự chuyển model kế tiếp theo
    bảng đánh giá). Chỉ một ứng viên (hoặc MODEL_FALLBACK=false) -> client thật như trước.
    """
    # Không có giá trị mặc định: bắt buộc gọi kèm vai trò.
    if role not in _MODEL_SPEC_BY_ROLE:
        raise ValueError(
            f"role không hợp lệ: {role!r}. Chọn trong {list(_MODEL_SPEC_BY_ROLE)}"
        )

    ghim = _MODEL_SPEC_BY_ROLE[role]()
    if ghim:
        # Ghim sai cú pháp / thiếu key thì báo NGAY, đúng như trước khi có pool.
        provider, _ = settings.split_model(ghim)
        if provider not in PROVIDERS:
            raise ValueError(
                f"Nhà cung cấp {provider!r} (vai trò {role!r}) không hợp lệ. Chọn trong {list(PROVIDERS)}."
            )

    ds = danh_sach_model(role)
    if not ds:
        if ghim:
            settings.api_key_for(settings.split_model(ghim)[0])   # raise kèm hướng dẫn lấy key
        raise RuntimeError(
            f"Không có model nào dùng được cho vai trò {role!r}: chưa có API key của nhà cung cấp "
            "nào trong danh mục (app/core/model_catalog.json). Điền GROQ_API_KEY hoặc GEMINI_API_KEY "
            "vào .env rồi kiểm tra: python -m app.main --config"
        )

    if len(ds) == 1:
        return tao_client(ds[0], role)

    from app.core.model_pool import FallbackChatModel

    # max_retries=0: gặp 429 thì để pool chuyển model ngay, không ngồi chờ retry-after của SDK.
    ung_vien = []
    for spec in ds:
        try:
            ung_vien.append((spec, tao_client(spec, role, max_retries=0)))
        except Exception as exc:  # noqa: BLE001 - một model dựng lỗi không được làm hỏng cả vai trò
            if spec == ds[0] and ghim:
                raise
            import logging

            logging.getLogger(__name__).warning("model_pool[%s]: bỏ %s (%s)", role, spec, exc)
    return FallbackChatModel(vai_tro=role, ung_vien=ung_vien)


# --------------------------------------------------------------------------- #
# Liệt kê model — để không phải đoán tên model mỗi lần nhà cung cấp đổi
# --------------------------------------------------------------------------- #
def list_models(provider: str) -> list[str]:
    """Hỏi thẳng nhà cung cấp xem key của bạn dùng được những model nào.

    Tài liệu của nhà cung cấp hay lạc hậu hơn thực tế (Groq khai tử
    llama-3.3-70b-versatile cho free tier ngày 16/08/2026 mà trang models vẫn
    còn liệt kê). Endpoint này là nguồn đáng tin duy nhất.
    """
    import requests


    key = settings.api_key_for(provider)

    if provider == PROVIDER_GOOGLE:
        url = "https://generativelanguage.googleapis.com/v1beta/models"
        resp = requests.get(url, headers={"x-goog-api-key": key}, timeout=20)
        resp.raise_for_status()
        ten = []
        for m in resp.json().get("models", []):
            if "generateContent" in (m.get("supportedGenerationMethods") or []):
                ten.append(m.get("name", "").removeprefix("models/"))
        return sorted(t for t in ten if t)

    # Mọi provider giao thức OpenAI (groq, openrouter, mistral, openai) đều có /models.
    base = settings.base_url_for(provider) or "https://api.openai.com/v1"
    resp = requests.get(
        base.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {key}"},
        timeout=20,
    )
    resp.raise_for_status()
    return sorted(m.get("id", "") for m in resp.json().get("data", []) if m.get("id"))
