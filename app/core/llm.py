"""Điểm khởi tạo LLM duy nhất của hệ thống.

Quy tắc: KHÔNG gọi ChatOpenAI(...)/ChatGoogleGenerativeAI(...) trực tiếp trong
agent hay tool. Luôn dùng get_llm(role).

Mỗi vai trò có model riêng, và model đó có thể nằm ở nhà cung cấp riêng nhờ cú
pháp `provider:model` trong .env (xem app/core/config.py). Nhờ vậy hệ thống chạy
LAI được: phần suy luận + gọi tool trên Groq (hạn mức miễn phí lớn), phần đọc ảnh
trên Gemini (model đa phương thức). Agent và tool không biết điều này.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from app.core.config import PROVIDER_GOOGLE, PROVIDERS, settings

# Sáu vai trò = sáu sổ hạn mức riêng. Xem config.py.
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


# Nhóm vai trò để chọn model dự phòng tự động (MODEL_FALLBACK=auto):
#   chữ : mượn model của các vai trò chữ khác, cuối cùng mới tới model ảnh (Gemini
#         cũng trả lời chữ + gọi tool được, nhưng hạn mức miễn phí nhỏ).
#   ảnh : CHỈ mượn model đa phương thức của các vai trò ảnh khác.
_VAI_TRO_CHU = ("supervisor", "research", "research_topic")
_VAI_TRO_ANH = ("vision", "describe", "utility")


def fallback_specs(role: Role) -> list[str]:
    """Danh sách model dự phòng (không gồm model chính) cho một vai trò."""
    import os

    che_do = (settings.model_fallback or "auto").strip()
    if che_do.lower() in ("off", "false", "0", "none", "tat"):
        return []
    chinh = (_MODEL_SPEC_BY_ROLE[role]() or "").strip()

    rieng = os.getenv(f"MODEL_{role.upper()}_FALLBACKS", "").strip()
    if rieng:
        ung_vien = [x.strip() for x in rieng.split(",")]
    elif che_do.lower() != "auto":
        ung_vien = [x.strip() for x in che_do.split(",")]
    elif role in _VAI_TRO_ANH:
        ung_vien = [_MODEL_SPEC_BY_ROLE[r]() for r in _VAI_TRO_ANH]
    else:
        ung_vien = [_MODEL_SPEC_BY_ROLE[r]() for r in _VAI_TRO_CHU] + [settings.model_vision]

    ket_qua: list[str] = []
    for spec in ung_vien:
        spec = (spec or "").strip()
        if spec and spec != chinh and spec not in ket_qua:
            ket_qua.append(spec)
    return ket_qua


def _tao_model(role: Role, spec: str):
    """Dựng MỘT chat model từ "provider:model" (không có lớp dự phòng)."""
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
        )

    # groq và openai đều nói giao thức OpenAI -> cùng một client.
    from langchain_openai import ChatOpenAI

    kwargs = {"model": model, "temperature": settings.temperature, "api_key": api_key}
    base_url = settings.base_url_for(provider)
    if base_url:
        kwargs["base_url"] = base_url

    # Vai trò research + model gpt-oss (Groq): xem giải thích ở config.py,
    # research_reasoning_effort -- không set thì model đốt hết ngân sách token
    # vào suy nghĩ ẩn và trả lời bị cắt ngang giữa chừng.
    if role in ("research", "research_topic") and "gpt-oss" in model.lower() and settings.research_reasoning_effort:
        kwargs["reasoning_effort"] = settings.research_reasoning_effort

    return ChatOpenAI(**kwargs)


@lru_cache(maxsize=None)
def get_llm(role: Role):
    # Không có giá trị mặc định: bắt buộc gọi kèm vai trò, để không ai vô tình
    # dồn hai thành phần vào chung một model và đốt chung một sổ hạn mức.
    if role not in _MODEL_SPEC_BY_ROLE:
        raise ValueError(
            f"role không hợp lệ: {role!r}. Chọn trong {list(_MODEL_SPEC_BY_ROLE)}"
        )

    spec_chinh = _MODEL_SPEC_BY_ROLE[role]()
    chinh = _tao_model(role, spec_chinh)  # model chính lỗi cấu hình -> báo ngay như cũ

    specs, models = [spec_chinh], [chinh]
    for spec in fallback_specs(role):
        try:
            models.append(_tao_model(role, spec))
            specs.append(spec)
        except Exception:  # noqa: BLE001 - dự phòng thiếu key/sai tên thì bỏ qua
            continue
    if len(models) == 1:
        return chinh

    from app.core.fallback import FallbackChatModel

    return FallbackChatModel(role=role, specs=specs, models=models)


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

    from app.core.config import PROVIDER_GOOGLE, PROVIDER_GROQ, PROVIDER_OPENAI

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

    if provider == PROVIDER_GROQ:
        base = settings.base_url_for(PROVIDER_GROQ)
    else:
        base = settings.base_url_for(PROVIDER_OPENAI) or "https://api.openai.com/v1"
    resp = requests.get(
        base.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {key}"},
        timeout=20,
    )
    resp.raise_for_status()
    return sorted(m.get("id", "") for m in resp.json().get("data", []) if m.get("id"))
