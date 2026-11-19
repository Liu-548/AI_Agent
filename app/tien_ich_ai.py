"""Tiện ích AI nhỏ cho web UI (mục 8 KE_HOACH_NANG_CAP).

Mỗi tiện ích = MỘT lượt model vai trò "utility" (model nhẹ, tiết kiệm hạn mức Gemini),
không qua supervisor, không lưu DB. File này chỉ giữ phần "thuần" (dựng prompt, tách kết
quả) để test offline bằng LLM giả; endpoint HTTP mỏng nằm ở app/api.py.

Prompt gửi model viết bằng tiếng Anh (DT-02), câu trả lời theo ngôn ngữ người dùng.
"""

from __future__ import annotations

import re
from typing import List

from app.core.pretty import message_text

# --------------------------------------------------------------------------- #
# Gợi ý câu hỏi tiếp theo
# --------------------------------------------------------------------------- #
SO_GOI_Y = 3
MAX_KY_TU_GOI_Y = 140          # một câu gợi ý dài hơn thế thì không còn là "nút bấm"
MAX_KY_TU_NGU_CANH = 4000      # chỉ cần phần đầu câu trả lời để biết đang nói về gì

GOI_Y_PROMPT = (
    "You suggest follow-up questions for a research assistant chat. Read the user's question "
    "and the assistant's answer, then write exactly {n} short follow-up questions the USER "
    "would most likely ask next. Rules: each question is self-contained (repeat the subject, "
    "never 'it' or 'this'), at most 15 words, goes one step deeper or sideways from the answer, "
    "and does not repeat the original question. Write in the SAME language as the user's "
    "question (Vietnamese WITH full diacritics if the user wrote Vietnamese, even without "
    "accents). Output only the questions, one per line, no numbering, no preamble."
)

# Đầu dòng model hay tự thêm dù đã dặn: "1.", "2)", "-", "*", "•", "Q1:"...
_DAU_DONG_RE = re.compile(r"^\s*(?:[-*•]+|\d+\s*[.)]|q\d+\s*:)\s*", re.IGNORECASE)


def tach_goi_y(text: str, n: int = SO_GOI_Y) -> List[str]:
    """Văn bản model trả -> tối đa n câu hỏi sạch, không trùng (bỏ số thứ tự, ngoặc kép)."""
    ket_qua: List[str] = []
    da_co = set()
    for dong in (text or "").splitlines():
        cau = _DAU_DONG_RE.sub("", dong).strip().strip('"“”\'`*').strip()
        if len(cau) < 4 or len(cau) > MAX_KY_TU_GOI_Y:
            continue
        if cau.endswith(":"):          # dòng tiêu đề kiểu "Gợi ý:" lọt qua
            continue
        khoa = cau.lower().rstrip("?").strip()
        if khoa in da_co:
            continue
        da_co.add(khoa)
        ket_qua.append(cau)
        if len(ket_qua) >= n:
            break
    return ket_qua


def goi_y_cau_hoi(llm, question: str, answer: str, n: int = SO_GOI_Y) -> List[str]:
    """Một lượt LLM -> danh sách câu hỏi gợi ý (có thể rỗng nếu model trả linh tinh)."""
    noi_dung = (
        f"USER QUESTION:\n{(question or '').strip()[:1000]}\n\n"
        f"ASSISTANT ANSWER:\n{(answer or '').strip()[:MAX_KY_TU_NGU_CANH]}"
    )
    ket = llm.invoke([("system", GOI_Y_PROMPT.format(n=n)), ("user", noi_dung)])
    return tach_goi_y(message_text(ket.content), n)
