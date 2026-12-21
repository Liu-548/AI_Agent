"""Chạy bộ câu hỏi THẬT qua đúng đường của giao diện web (/api/ask, /api/deep_research).

Gọi API thật (Groq, Gemini, Google News, arXiv...), tốn hạn mức. Dùng CSDL sqlite tạm nên
không lẫn vào lịch sử hội thoại thật. Mỗi lượt ghi một dòng vào <thư mục ra>/ket_qua.jsonl:
câu hỏi, mức, thời gian, từng lượt gọi model (vai trò, model đã trả lời, số giây) và toàn bộ
response của API. Log chuyển model nằm ở <thư mục ra>/pool.log.

Chạy (từ thư mục gốc repo):
  python eval/cau_hoi_thuc/run.py                     # cả bộ, ghi vào eval/cau_hoi_thuc/ket_qua/
  python eval/cau_hoi_thuc/run.py Q1-eco Q4-deep      # chỉ vài câu
Kết quả lần chạy 28/11/2026: eval/cau_hoi_thuc/KET_QUA.md
"""

import json
import logging
import os
import sys
import threading
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("CAU_HOI_THUC_OUT", REPO / "eval" / "cau_hoi_thuc" / "ket_qua"))
CHI = sys.argv[1:]
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(REPO)
sys.path.insert(0, str(REPO))
os.environ["DATABASE_URL"] = "sqlite:///" + str(OUT / "test.db")
logging.basicConfig(filename=OUT / "pool.log", level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")

from app.core import model_pool as mp  # noqa: E402

GOI, _khoa = [], threading.Lock()
_goc = mp.chay_lan_luot


def _ghi_lai(vai_tro, ung_vien, goi):
    t = time.time()
    try:
        spec, kq = _goc(vai_tro, ung_vien, goi)
    except Exception as exc:
        with _khoa:
            GOI.append({"vai_tro": vai_tro, "model": None, "giay": round(time.time() - t, 1), "loi": type(exc).__name__})
        raise
    with _khoa:
        GOI.append({"vai_tro": vai_tro, "model": spec, "giay": round(time.time() - t, 1)})
    return spec, kq


mp.chay_lan_luot = _ghi_lai

from fastapi.testclient import TestClient  # noqa: E402

from app.api import app  # noqa: E402

CAUS = json.loads((Path(__file__).with_name("cau_hoi.json")).read_text(encoding="utf-8"))
with TestClient(app) as c:
    for item in CAUS:
        if CHI and item["id"] not in CHI:
            continue
        GOI.clear()
        t = time.time()
        data = {"question": item["q"], "user_id": "test-cau-hoi-thuc", "research_mode": item.get("mode", "")}
        files = {"file": ("anh.jpg", open(item["anh"], "rb"), "image/jpeg")} if item.get("anh") else None
        try:
            r = c.post(item.get("endpoint", "/api/ask"), data=data, files=files)
            st = r.status_code
            body = r.json() if "json" in r.headers.get("content-type", "") else {"raw": r.text[:800]}
        except Exception as exc:  # noqa: BLE001
            st, body = -1, {"error": repr(exc)}
        rec = {**item, "status": st, "giay": round(time.time() - t, 1), "goi_llm": list(GOI), "data": body}
        with open(OUT / "ket_qua.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(item["id"], st, rec["giay"], "s,", len(GOI), "lượt LLM", flush=True)
