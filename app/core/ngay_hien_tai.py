"""Cho model biết hôm nay là ngày nào.

Model chỉ biết thế giới tới ngày cắt dữ liệu huấn luyện. Không được nhắc ngày, nó tự chèn năm
cũ vào truy vấn tìm kiếm: chạy câu hỏi thật 28/11/2026 ("tình hình Nvidia sau khi CEO nhận lại
chức"), research lead viết câu hỏi con "latest news about Nvidia ... in 2024 2025" nên news_agent
kéo về tin cũ và câu trả lời đóng khung sai thành "giai đoạn 2024-2025".

Prompt là HÀM (create_react_agent chấp nhận), nên ngày được tính lúc gọi, không phải lúc dựng
agent: agent được cache nhiều ngày liền vẫn đúng ngày.
"""

from __future__ import annotations

from datetime import date
from typing import Callable, List

from langchain_core.messages import BaseMessage, SystemMessage

DONG_NGAY = (
    "Today's date is {ngay}. For anything about recent or current events, use this year "
    "in search queries and do not assume an older year."
)


def dong_ngay(hom_nay: date | None = None) -> str:
    return DONG_NGAY.format(ngay=f"{(hom_nay or date.today()):%Y-%m-%d}")


def kem_ngay(prompt: str) -> Callable[[dict], List[BaseMessage]]:
    """System prompt cố định + dòng ngày hôm nay, đặt trước lịch sử tin nhắn của graph."""

    def _prompt(state) -> List[BaseMessage]:
        messages = state["messages"] if isinstance(state, dict) else state.messages
        return [SystemMessage(content=f"{prompt}\n\n{dong_ngay()}")] + list(messages)

    _prompt.prompt_goc = prompt   # để test / gỡ lỗi đọc lại prompt gốc
    return _prompt
