"""Chấm lại bảng đánh giá model bằng số liệu thật (gọi API thật, tốn hạn mức).

Mỗi model trong app/core/model_catalog.json (có key) được thử trên các loại việc nó đủ năng
lực làm, mỗi loại vài bài nhỏ có đáp án kiểm bằng code:

  dieu_phoi : chọn đúng tool (research / vision / không gọi) cho 4 câu hỏi
  tra_cuu   : gọi tool tìm kiếm với truy vấn tiếng Anh chứa đúng từ khoá (2 câu)
  tong_hop  : trả lời có nhãn nguồn, KHÔNG bịa nhãn ngoài bằng chứng (2 câu)
  thi_giac  : nhìn ảnh mèo, gọi tool đếm hoặc trả lời đúng loài (1 câu)
  doc_anh   : structured output mô tả ảnh có "mèo/cat" (1 câu)
  tien_ich  : tóm tắt tiếng Việt <= 2 câu (1 câu)

Điểm = 10 x tỉ lệ đúng, trừ 1 nếu độ trễ trung vị > 10 s, trừ 2 nếu > 25 s. Lỗi hết hạn mức /
quá tải KHÔNG tính là sai: loại việc đó bị bỏ, ghi "loi" để chạy lại sau.

Chạy:
  python eval/models/run_eval.py                          # in bảng, không ghi
  python eval/models/run_eval.py --ghi                    # ghi điểm đo vào "diem_do" trong danh mục
  python eval/models/run_eval.py --model groq:qwen/qwen3.8-27b --viec dieu_phoi
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.agents.vision_agent.image_utils import encode_image  # noqa: E402
from app.core import model_pool as mp  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.llm import tao_client  # noqa: E402
from app.core.pretty import message_text  # noqa: E402

ANH_MEO = ROOT / "assets" / "cat.jpg"
NGHI_GIUA_LUOT = 2.5   # giây, để không tự đâm vào trần RPM


# --------------------------------------------------------------------------- #
# Tool giả (chỉ cần schema; model có gọi đúng hay không mới là thứ được chấm)
# --------------------------------------------------------------------------- #
@tool("research_agent_tool")
def research_agent_tool(query: str) -> str:
    """Search scientific papers, explain concepts, news. Use for any information request."""
    return "ok"


@tool("vision_agent_tool")
def vision_agent_tool(query: str, image_path: str = "") -> str:
    """Analyze an image: describe it, detect and count objects. image_path is an IMAGE MEMORY id like IMG1."""
    return "ok"


@tool("paper_search")
def paper_search(query: str) -> str:
    """Search academic papers. `query` must be a short ENGLISH keyword query."""
    return "ok"


@tool("detect_and_count_objects")
def detect_and_count_objects(image_path: str) -> str:
    """Detect and count objects in an image with YOLO."""
    return "ok"


class MoTaAnh(BaseModel):
    doi_tuong: List[str] = Field(description="Các vật/con vật thấy trong ảnh")
    mo_ta: str = Field(description="Một câu mô tả ảnh")


PROMPT_SUP = (
    "You are a supervisor. Route the user request to exactly one tool: research_agent_tool for "
    "information/paper search, vision_agent_tool for anything about an image (IMG ids). For greetings "
    "answer directly without tools. If the user wants papers about what is in an image, call "
    "vision_agent_tool FIRST."
)


def _ten_tool(msg: AIMessage) -> List[str]:
    return [tc["name"] for tc in (getattr(msg, "tool_calls", None) or [])]


def _anh_msg(cau_hoi: str) -> HumanMessage:
    b64, mime = encode_image(str(ANH_MEO), get_mime_type=True)
    return HumanMessage(content=[
        {"type": "text", "text": cau_hoi},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ])


# Mỗi bài: (mô tả, hàm(client) -> đúng/sai)
Bai = Tuple[str, Callable[[object], bool]]


def bai_dieu_phoi() -> List[Bai]:
    def route(cau, mong_doi: Optional[str]):
        def chay(llm):
            msg = llm.bind_tools([research_agent_tool, vision_agent_tool]).invoke(
                [SystemMessage(content=PROMPT_SUP), HumanMessage(content=cau)])
            ten = _ten_tool(msg)
            return (not ten) if mong_doi is None else (bool(ten) and ten[0] == mong_doi)
        return chay
    return [
        ("tìm bài báo", route("Tìm cho tôi các bài báo mới về rotary positional encoding", "research_agent_tool")),
        ("đếm vật trong ảnh", route("Trong ảnh IMG1 có bao nhiêu con mèo?", "vision_agent_tool")),
        ("chào hỏi", route("Xin chào, bạn khỏe không?", None)),
        ("ảnh -> tài liệu", route("Con chim trong ảnh IMG2 là loài gì? Tìm tài liệu khoa học về loài đó.", "vision_agent_tool")),
    ]


def bai_tra_cuu() -> List[Bai]:
    def goi(cau, tu_khoa):
        def chay(llm):
            msg = llm.bind_tools([paper_search]).invoke([
                SystemMessage(content="You are a research agent. Always call paper_search first with an English query."),
                HumanMessage(content=cau)])
            for tc in getattr(msg, "tool_calls", None) or []:
                q = str(tc.get("args", {}).get("query", "")).lower()
                if tc["name"] == "paper_search" and all(k in q for k in tu_khoa) and not re.search(r"[ăâđêôơư]", q):
                    return True
            return False
        return chay
    return [
        ("truy vấn tiếng Anh 1", goi("Các nghiên cứu về học tăng cường cho robot đi bộ", ["reinforcement", "robot"])),
        ("truy vấn tiếng Anh 2", goi("Tìm bài về phát hiện ung thư phổi bằng học sâu", ["lung", "cancer"])),
    ]


BANG_CHUNG = (
    "[arxiv:2104.09864] RoFormer introduces rotary position embedding (RoPE), encoding absolute "
    "position with a rotation matrix and adding relative position dependency to self-attention.\n"
    "[arxiv:1706.03762] Attention Is All You Need uses fixed sinusoidal positional encodings added "
    "to token embeddings."
)


def bai_tong_hop() -> List[Bai]:
    nhan_hop_le = {"arxiv:2104.09864", "arxiv:1706.03762"}

    def chay_cau(cau):
        def chay(llm):
            msg = llm.invoke([
                SystemMessage(content="Trả lời bằng tiếng Việt CHỈ dựa trên bằng chứng. Sau mỗi ý ghi nhãn nguồn "
                                      "trong ngoặc vuông, ví dụ [arxiv:2104.09864]. Không dùng nhãn nào khác."),
                HumanMessage(content=f"BẰNG CHỨNG:\n{BANG_CHUNG}\n\nCÂU HỎI: {cau}")])
            text = message_text(msg.content)
            nhan = set(re.findall(r"\[(arxiv:[\d.]+)\]", text))
            co_tieng_viet = bool(re.search(r"[ăâđêôơưạảấầẩậắằẳặẹẻếềểệịỉọỏốồổộớờởợụủứừửựỳỷỹ]", text.lower()))
            return bool(nhan) and nhan <= nhan_hop_le and co_tieng_viet
        return chay
    return [
        ("có nhãn, không bịa 1", chay_cau("RoPE khác positional encoding hình sin ở điểm nào?")),
        ("có nhãn, không bịa 2", chay_cau("RoFormer đề xuất điều gì?")),
    ]


def bai_thi_giac() -> List[Bai]:
    def chay(llm):
        msg = llm.bind_tools([detect_and_count_objects]).invoke([
            SystemMessage(content="You are a vision agent. Use detect_and_count_objects when asked to count."),
            _anh_msg("Ảnh này có con vật gì? Nếu cần đếm hãy dùng tool.")])
        if "detect_and_count_objects" in _ten_tool(msg):
            return True
        return bool(re.search(r"\b(mèo|cat|kitten)\b", message_text(msg.content).lower()))
    return [("nhận ra mèo / gọi tool đếm", chay)]


def bai_doc_anh() -> List[Bai]:
    def chay(llm):
        kq = llm.with_structured_output(MoTaAnh).invoke([_anh_msg("Mô tả ảnh này.")])
        chu = " ".join(getattr(kq, "doi_tuong", []) or []) + " " + str(getattr(kq, "mo_ta", ""))
        return bool(re.search(r"(mèo|cat|kitten)", chu.lower()))
    return [("structured output có mèo", chay)]


def bai_tien_ich() -> List[Bai]:
    doan = ("Mô hình ngôn ngữ lớn hiểu và sinh văn bản tốt, nhưng khi hoạt động đơn lẻ chúng gặp giới hạn với "
            "các tác vụ nhiều bước như tìm tài liệu khoa học, đối chiếu nhiều nguồn rồi tổng hợp thành câu trả "
            "lời có trích dẫn. Hướng tiếp cận tác tử cho mô hình gọi công cụ, quan sát kết quả và lặp lại.")

    def chay(llm):
        text = message_text(llm.invoke([HumanMessage(content=f"Tóm tắt đoạn sau trong tối đa 2 câu tiếng Việt:\n{doan}")]).content)
        so_cau = len([c for c in re.split(r"[.!?]+", text) if c.strip()])
        return 0 < so_cau <= 2 and bool(re.search(r"[ăâđêôơư]", text.lower()))
    return [("tóm tắt ≤2 câu", chay)]


BO_BAI: Dict[str, Callable[[], List[Bai]]] = {
    "dieu_phoi": bai_dieu_phoi, "tra_cuu": bai_tra_cuu, "tong_hop": bai_tong_hop,
    "thi_giac": bai_thi_giac, "doc_anh": bai_doc_anh, "tien_ich": bai_tien_ich,
}


def cham(diem_dung: float, tre: List[float]) -> float:
    d = 10 * diem_dung
    if tre:
        tv = statistics.median(tre)
        d -= 2 if tv > 25 else (1 if tv > 10 else 0)
    return round(max(d, 0.0), 1)


def danh_gia_model(m: dict, catalog: dict, chon_viec: Optional[set]) -> Dict[str, dict]:
    spec = m["id"]
    llm = tao_client(spec, "research", max_retries=0)
    ket_qua: Dict[str, dict] = {}
    for loai, info in catalog["loai_viec"].items():
        if chon_viec and loai not in chon_viec:
            continue
        if not all(m.get(c) for c in info.get("can", [])) or (m.get("diem") or {}).get(loai, 0) <= 0:
            continue
        dung, tre, loi = 0, [], ""
        bai = BO_BAI[loai]()
        for mo_ta, ham in bai:
            t = time.time()
            try:
                ok = ham(llm)
            except Exception as exc:  # noqa: BLE001
                chuyen, _, ly_do = mp.phan_loai_loi(exc)
                if chuyen and ly_do not in ("model từ chối yêu cầu",):
                    loi = f"{ly_do}: {str(exc)[:120]}"
                    break
                ok = False   # model từ chối / sinh output hỏng = làm sai bài
            tre.append(time.time() - t)
            dung += int(ok)
            print(f"    {loai:<10} {mo_ta:<26} {'ĐÚNG' if ok else 'sai '} {tre[-1]:5.1f}s", flush=True)
            time.sleep(NGHI_GIUA_LUOT)
        if loi:
            print(f"    {loai:<10} BỎ QUA — {loi}")
            ket_qua[loai] = {"loi": loi}
            continue
        ket_qua[loai] = {"diem": cham(dung / len(bai), tre), "dung": f"{dung}/{len(bai)}",
                         "tre_trung_vi": round(statistics.median(tre), 1)}
    return ket_qua


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ghi", action="store_true", help="ghi điểm đo vào khoá diem_do trong danh mục")
    ap.add_argument("--model", action="append", help="chỉ đo model này (lặp lại được)")
    ap.add_argument("--viec", action="append", help="chỉ đo loại việc này (lặp lại được)")
    args = ap.parse_args()

    duong_dan = Path(settings.model_catalog or mp.CATALOG_MAC_DINH)
    catalog = json.loads(duong_dan.read_text(encoding="utf-8"))
    tong: Dict[str, Dict[str, dict]] = {}
    for m in catalog["models"]:
        if m.get("bat", True) is False or (args.model and m["id"] not in args.model):
            continue
        if not settings.co_key(settings.split_model(m["id"])[0]):
            print(f"- {m['id']}: bỏ qua (chưa có key)")
            continue
        print(f"\n== {m['id']}")
        try:
            tong[m["id"]] = danh_gia_model(m, catalog, set(args.viec) if args.viec else None)
        except Exception as exc:  # noqa: BLE001
            print(f"    lỗi dựng client: {exc}")

    print("\n| Model | " + " | ".join(catalog["loai_viec"]) + " |")
    print("|---|" + "---|" * len(catalog["loai_viec"]))
    for mid, kq in tong.items():
        o = []
        for loai in catalog["loai_viec"]:
            v = kq.get(loai)
            o.append("" if v is None else ("lỗi" if "loi" in v else f"{v['diem']} ({v['dung']}, {v['tre_trung_vi']}s)"))
        print(f"| {mid} | " + " | ".join(o) + " |")

    if args.ghi:
        hom_nay = date.today().isoformat()
        for m in catalog["models"]:
            kq = tong.get(m["id"])
            if not kq:
                continue
            do = m.setdefault("diem_do", {})
            for loai, v in kq.items():
                if "diem" in v:
                    do[loai] = v["diem"]
            m["do_luc"] = hom_nay
        duong_dan.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nĐã ghi diem_do vào {duong_dan}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
