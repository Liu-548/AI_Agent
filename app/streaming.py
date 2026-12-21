"""Streaming câu trả lời qua SSE (mục 8.6 KE_HOACH_NANG_CAP).

Ý tưởng: KHÔNG viết lại /api/ask. Endpoint /api/ask_stream chạy chính ask_supervisor()
trong một luồng phụ, chỉ khác là đặt một "nơi nhận token" (TOKEN_SINK, contextvar) trước khi
chạy. Ở chỗ gọi graph, chay_graph() thấy có nơi nhận thì chạy graph.stream() thay cho
graph.invoke(): kết quả cuối y hệt invoke, nhưng trong lúc chạy thì chữ supervisor đang viết
được đẩy ra trình duyệt từng mẩu. Xong thì gửi nguyên response của /api/ask (đã chuẩn hoá
trích dẫn, đã lưu DB) để UI vẽ lại bản chính thức đè lên bản nháp.

Chỉ stream chữ của tầng NGOÀI CÙNG (supervisor, hoặc agent được chọn trực tiếp). Chữ của
agent con nằm DƯỚI một tool call -> bỏ, nếu không trình duyệt sẽ thấy câu trả lời nháp của
research_agent lẫn vào. Phân biệt bằng cây run của LangChain (run_id -> parent_run_id): một
lượt LLM có tổ tiên là tool run thì là của agent con.
"""

from __future__ import annotations

import contextvars
import json
import queue
import threading
from typing import Any, Callable, Dict, Iterator, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

Su_kien = Dict[str, Any]

# None = chạy như cũ (graph.invoke). /api/ask_stream đặt một hàm nhận sự kiện vào đây.
TOKEN_SINK: contextvars.ContextVar[Optional[Callable[[Su_kien], None]]] = contextvars.ContextVar(
    "token_sink", default=None
)

_GIAY_GIU_KET_NOI = 15     # proxy (Render) cắt kết nối im lặng quá lâu -> gửi dòng ping


def _chu_cua(token: Any, chunk: Any) -> str:
    """Phần CHỮ của một mẩu token (bỏ khối suy nghĩ / tool call của model)."""
    if isinstance(token, str):
        return token
    noi_dung = getattr(getattr(chunk, "message", None), "content", "")
    if isinstance(noi_dung, str):
        return noi_dung
    return "".join(
        p.get("text", "") if isinstance(p, dict) and p.get("type") == "text" else (p if isinstance(p, str) else "")
        for p in noi_dung or []
    )


class BoDayToken(BaseCallbackHandler):
    """Đẩy token của LLM tầng ngoài cùng ra sink; báo khi tầng ngoài gọi tool.

    Sự kiện: {"type": "token", "text": ...} và {"type": "tool", "name": ...}. "tool" cũng là
    tín hiệu cho UI xoá bản nháp: chữ supervisor lỡ viết trước khi quyết định gọi tool
    không phải câu trả lời cuối.
    """

    raise_error = False   # lỗi trong handler không được làm hỏng lượt trả lời

    def __init__(self, sink: Callable[[Su_kien], None]):
        self.sink = sink
        self._cha: Dict[UUID, Optional[UUID]] = {}
        self._tool: set = set()
        self._khoa = threading.Lock()   # ToolNode chạy tool song song trên nhiều luồng

    def _ghi(self, run_id: UUID, parent_run_id: Optional[UUID]) -> None:
        with self._khoa:
            self._cha[run_id] = parent_run_id

    def duoi_tool(self, run_id: Optional[UUID]) -> bool:
        with self._khoa:
            for _ in range(500):            # chặn vòng lặp nếu cây hỏng
                if run_id is None:
                    return False
                if run_id in self._tool:
                    return True
                run_id = self._cha.get(run_id)
        return False

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        self._ghi(run_id, parent_run_id)

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        self._ghi(run_id, parent_run_id)

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kwargs):
        self._ghi(run_id, parent_run_id)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kwargs):
        ngoai_cung = not self.duoi_tool(parent_run_id)
        self._ghi(run_id, parent_run_id)
        with self._khoa:
            self._tool.add(run_id)
        if ngoai_cung:
            ten = (serialized or {}).get("name") or kwargs.get("name") or ""
            self.sink({"type": "tool", "name": ten})

    def on_llm_new_token(self, token, *, chunk=None, run_id, parent_run_id=None, **kwargs):
        if self.duoi_tool(run_id):
            return
        chu = _chu_cua(token, chunk)
        if chu:
            self.sink({"type": "token", "text": chu})


def chay_graph(graph: Any, inputs: Any, config: Optional[dict]) -> Any:
    """graph.invoke() như cũ; có TOKEN_SINK thì stream token mà vẫn trả đúng state cuối.

    stream_mode "messages" làm LangGraph bật chế độ stream của model (nếu không, model vẫn
    sinh cả câu một lần và on_llm_new_token không bao giờ được gọi); "values" cho state cuối,
    giống hệt cái invoke() trả về.
    """
    sink = TOKEN_SINK.get()
    if sink is None or not callable(getattr(graph, "stream", None)):
        return graph.invoke(inputs, config=config)   # graph giả chỉ có invoke: vẫn chạy, chỉ không stream
    cfg = dict(config or {})
    cu = cfg.get("callbacks")
    cfg["callbacks"] = (list(cu) if isinstance(cu, list) else ([cu] if cu else [])) + [BoDayToken(sink)]
    cuoi = None
    for che_do, du_lieu in graph.stream(inputs, config=cfg, stream_mode=["messages", "values"]):
        if che_do == "values":
            cuoi = du_lieu
    return cuoi


def _dong_sse(su_kien: Su_kien) -> str:
    return "data: " + json.dumps(su_kien, ensure_ascii=False, default=str) + "\n\n"


def chay_va_day(ham: Callable[[], dict]) -> Iterator[str]:
    """Chạy ham() (vd ask_supervisor) ở luồng phụ, sinh các dòng SSE.

    Kết thúc bằng đúng MỘT sự kiện {"type": "done", "data": response} hoặc
    {"type": "error", "status": ..., "detail": ...} - cùng nội dung /api/ask trả về.
    """
    from fastapi import HTTPException

    hang_doi: "queue.Queue[Optional[Su_kien]]" = queue.Queue()

    def _chay() -> None:
        TOKEN_SINK.set(hang_doi.put)
        try:
            hang_doi.put({"type": "done", "data": ham()})
        except HTTPException as exc:
            hang_doi.put({"type": "error", "status": exc.status_code, "detail": exc.detail})
        except Exception as exc:  # noqa: BLE001 - phải luôn đóng luồng SSE gọn gàng
            hang_doi.put({"type": "error", "status": 500, "detail": f"Lỗi máy chủ ({type(exc).__name__})."})
        finally:
            hang_doi.put(None)

    threading.Thread(target=_chay, name="ask-stream", daemon=True).start()
    yield ": mo\n\n"   # đẩy header ra ngay để trình duyệt biết kết nối đã mở
    while True:
        try:
            su_kien = hang_doi.get(timeout=_GIAY_GIU_KET_NOI)
        except queue.Empty:
            yield ": ping\n\n"
            continue
        if su_kien is None:
            return
        if su_kien.get("type") == "token":
            # Gộp các mẩu token đang chờ thành một sự kiện: đỡ hàng trăm dòng SSE nhỏ xíu.
            gop = [su_kien["text"]]
            ket_thuc = False
            while True:
                try:
                    tiep = hang_doi.get_nowait()
                except queue.Empty:
                    break
                if tiep is not None and tiep.get("type") == "token":
                    gop.append(tiep["text"])
                    continue
                yield _dong_sse({"type": "token", "text": "".join(gop)})
                gop = []
                if tiep is None:
                    ket_thuc = True
                else:
                    yield _dong_sse(tiep)
                break
            if gop:
                yield _dong_sse({"type": "token", "text": "".join(gop)})
            if ket_thuc:
                return
            continue
        yield _dong_sse(su_kien)
