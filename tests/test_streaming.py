"""Streaming SSE (mục 8.6): chỉ chữ của tầng ngoài cùng được đẩy ra, kết quả cuối giống
hệt graph.invoke(), /api/ask_stream kết thúc bằng đúng một sự kiện done/error.
OFFLINE: model giả có stream, không tốn lượt API nào."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from app import streaming
from app.agents.research_agent import build_research_agent
from app.agents.supervisor import build_supervisor
from tests.fakes import FakeToolCallingModel, tool_call


class FakeStreamingModel(FakeToolCallingModel):
    """Như FakeToolCallingModel nhưng phát từng chữ qua _stream (để on_llm_new_token chạy)."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self._generate(messages).generations[0].message
        for i, tu in enumerate(str(msg.content).split(" ")):
            chu = tu if i == 0 else " " + tu
            if not chu:
                continue
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=chu))
            if run_manager:
                run_manager.on_llm_new_token(chu, chunk=chunk)
            yield chunk
        if msg.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                {"name": tc["name"], "args": json.dumps(tc["args"]), "id": tc["id"], "index": i}
                for i, tc in enumerate(msg.tool_calls)
            ]))


def _graph():
    research = build_research_agent(
        model=FakeStreamingModel(responses=[AIMessage(content="SUB nháp của agent con")]), tools=[]
    )
    return build_supervisor(
        model=FakeStreamingModel(responses=[
            AIMessage(content="Để mình tra cứu.", tool_calls=[tool_call("transfer_to_research_agent", {"query": "RoPE"})]),
            AIMessage(content="Đây là kết quả cuối [1]."),
        ]),
        agents=[research],
    )


def _cuoi(state):
    return state["messages"][-1].content


def test_chay_graph_khong_co_sink_la_invoke_nhu_cu():
    out = streaming.chay_graph(_graph(), {"messages": [("user", "RoPE?")]}, {"recursion_limit": 20})
    assert _cuoi(out) == "Đây là kết quả cuối [1]."


def test_chay_graph_chi_day_chu_tang_ngoai_va_ket_qua_giong_invoke():
    su_kien = []
    token = streaming.TOKEN_SINK.set(su_kien.append)
    try:
        out = streaming.chay_graph(_graph(), {"messages": [("user", "RoPE?")]}, {"recursion_limit": 20})
    finally:
        streaming.TOKEN_SINK.reset(token)
    assert _cuoi(out) == _cuoi(_graph().invoke({"messages": [("user", "RoPE?")]}))
    chu = "".join(e["text"] for e in su_kien if e["type"] == "token")
    assert "SUB" not in chu  # chu cua agent con nam duoi tool call -> khong day ra
    vi_tri_tool = [i for i, e in enumerate(su_kien) if e["type"] == "tool"]
    assert [su_kien[i]["name"] for i in vi_tri_tool] == ["transfer_to_research_agent"]
    truoc = "".join(e["text"] for e in su_kien[: vi_tri_tool[0]] if e["type"] == "token")
    sau = "".join(e["text"] for e in su_kien[vi_tri_tool[0]:] if e["type"] == "token")
    assert truoc == "Để mình tra cứu." and sau == "Đây là kết quả cuối [1]."


def _doc_sse(text):
    return [json.loads(d[6:]) for khoi in text.split("\n\n") for d in khoi.split("\n") if d.startswith("data: ")]


def test_chay_va_day_gop_token_va_ket_thuc_bang_done():
    def _ham():
        sink = streaming.TOKEN_SINK.get()
        for t in ("Xin", " chào", " bạn"):
            sink({"type": "token", "text": t})
        sink({"type": "tool", "name": "x"})
        sink({"type": "token", "text": "!"})
        return {"answer": "Xin chào bạn!"}

    su_kien = _doc_sse("".join(streaming.chay_va_day(_ham)))
    assert "".join(e.get("text", "") for e in su_kien if e["type"] == "token") == "Xin chào bạn!"
    assert su_kien[-1] == {"type": "done", "data": {"answer": "Xin chào bạn!"}}
    assert [e["type"] for e in su_kien].count("done") == 1


def test_chay_va_day_loi_http_thanh_su_kien_error():
    from fastapi import HTTPException

    def _ham():
        raise HTTPException(status_code=422, detail="Agent không hợp lệ.")

    assert _doc_sse("".join(streaming.chay_va_day(_ham)))[-1] == {
        "type": "error", "status": 422, "detail": "Agent không hợp lệ."}


def test_api_ask_stream_cung_truong_form_va_luu_lich_su(monkeypatch, tmp_path):
    from tests.test_api_khach import A, _bearer, _nap

    api_mod, auth_mod, store_mod = _nap(monkeypatch, tmp_path)
    monkeypatch.setattr(api_mod, "_get_supervisor_graph", _graph)
    client = TestClient(api_mod.app)
    r = client.post("/api/ask_stream", data={"question": "RoPE?", "agent": "supervisor"},
                    headers=_bearer(auth_mod, A))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    su_kien = _doc_sse(r.text)
    assert "".join(e["text"] for e in su_kien if e["type"] == "token").endswith("Đây là kết quả cuối [1].")
    xong = su_kien[-1]
    assert xong["type"] == "done" and xong["data"]["selected_agent"] == "supervisor"
    cid = xong["data"]["conversation_id"]
    assert [m["role"] for m in store_mod.lay_tin_nhan(cid)] == ["user", "assistant"]

    r = client.post("/api/ask_stream", data={"question": "x", "agent": "khong_co"})
    assert _doc_sse(r.text)[-1]["status"] == 422
    assert client.post("/api/ask_stream", data={}).status_code == 422


def test_api_ask_stream_nhan_anh_upload(monkeypatch, tmp_path):
    """File upload được chép vào bộ nhớ trước khi luồng phụ đọc -> /api/ask vẫn thấy ảnh."""
    import io

    from PIL import Image
    from tests.test_api_khach import _nap

    api_mod, _, _ = _nap(monkeypatch, tmp_path, bat_dang_nhap=False)
    da_nhan = []

    class _G:
        @staticmethod
        def invoke(state, config=None):
            da_nhan.append(state["messages"][-1]["content"])
            return {"messages": []}

    monkeypatch.setattr(api_mod, "_get_supervisor_graph", lambda: _G)
    anh = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(anh, format="PNG")
    r = TestClient(api_mod.app).post(
        "/api/ask_stream", data={"question": "ảnh gì?"}, files={"file": ("a.png", anh.getvalue(), "image/png")}
    )
    assert _doc_sse(r.text)[-1]["type"] == "done"
    assert "Image:" in da_nhan[0]
