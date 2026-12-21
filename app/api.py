"""HTTP API cho web UI - boc quanh cac agent con bang FastAPI.

Khong dong gi trong app/agents/** hay app/core/**: endpoint chi goi lai dung
nhung ham CLI (app/main.py) da dung - build_vision_agent(), graph.invoke(),
final_text(), tool_error contract, ...  Neu QUY_TAC_THIET_KE.md doi cach cac
ham do hoat dong thi file nay cung phai doi theo, khong tu y sua logic agent.

LUU TRU HOI THOAI (tang nay tu quan ly, agent khong biet gi ve no):
mot cau hoi khong con dung mot minh. /api/ask nhan them conversation_id, doc
lai vai luot gan nhat tu database (app/store.py) roi gui kem cho graph -> nguoi
dung bam vao hoi thoai cu hoi tiep thi agent van hieu "con ben trai" hay "bai
bao do" dang noi ve cai gi.

Chay thu (tu goc repo, sau khi da kich hoat .venv):

    pip install -r requirements.txt
    uvicorn app.api:app --reload --port 8000

Mo http://127.0.0.1:8000 de dung web UI, hoac /docs de test bang Swagger UI.
"""

from __future__ import annotations

import base64
import io
import json
import re
import tempfile
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from app import auth, image_memory, store, streaming
from app.papers_web import MAX_PDF_BYTES, report_response, save_pdf
from app.agents.supervisor.history import previous_report_context
from app.core.config import RESEARCH_MODES, settings
from app.agents.vision_agent.image_utils import chuan_hoa_huong_anh, mo_anh_dung_huong
from app.agents.vision_agent.labels import dung_cau_hoi, loc_theo_lop, lop_tu_cau_hoi, nhan_viet
from app.core.pretty import message_text

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Mo ket noi database + tao bang ngay luc khoi dong.

    Lam o day thay vi doi request dau tien: neu chuoi DATABASE_URL sai thi log
    bao ngay luc deploy, khong phai doi den luc nguoi dung bam gui roi moi thay
    loi 500 kho hieu. Loi khong lam sap app - cac endpoint khong dung lich su
    (vd /api/vision) van chay duoc.
    """
    try:
        store.get_engine()
        print(f"[store] san sang: {settings.mo_ta_database()}")
    except Exception as exc:  # noqa: BLE001
        print(f"[store] KHONG ket noi duoc database: {exc}")
    yield


app = FastAPI(title="Visual Agentic AI - API", version="0.2.0", lifespan=lifespan)

# Web UI duoc chinh FastAPI phuc vu (xem endpoint "/" o cuoi file) nen thuc te
# la cung origin, khong can CORS. CORS_ORIGINS mac dinh "*" cho may dev (mo file
# HTML truc tiep van goi duoc); khi trien khai dat dung ten mien (render.yaml).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8MB - tu choi truoc khi ton luot goi LLM
UPLOAD_DIR = Path(tempfile.gettempdir()) / "visual_agentic_ai_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Anh upload KHONG bi xoa ngay sau request nua: nguoi dung con hoi tiep ve dung
# buc anh do o luot sau. Doi lai phai tu don, neu khong o dia server day dan.
GIU_ANH_GIAY = 24 * 3600
# Anh thu nho luu kem tin nhan de mo lai hoi thoai cu van thay anh da gui.
THUMBNAIL_MAX_PX = 360

# Build agent DUNG MOT LAN cho ca tien trinh uvicorn, khong build lai moi
# request - YOLO/LLM client se duoc tai su dung giua cac request thay vi nap
# lai tu dau (dieu khong the co duoc voi CLI vi CLI thoat sau moi lan chay).
_vision_graph = None
_research_graph = None
_supervisor_graph = None
_paper_graph = None


# Chon agent truc tiep tren UI (port tu nhanh 14/10): moi agent -> vai tro model trong
# config, de UI hien dung "model nao dang chay" ma khong lo API key.
_AGENT_MODEL_ROLES = {
    "supervisor": "supervisor",
    "research_agent": "research",
    "vision_agent": "vision",
}


def _model_spec_for_agent(agent: str) -> str:
    # Model đứng đầu danh sách của vai trò (xem app/core/model_pool.py).
    from app.core.llm import model_dang_chon

    return model_dang_chon(_AGENT_MODEL_ROLES[agent])


def _get_vision_graph():
    global _vision_graph
    if _vision_graph is None:
        from app.agents.vision_agent import build_vision_agent

        _vision_graph = build_vision_agent()
    return _vision_graph


def _get_research_graph():
    global _research_graph
    if _research_graph is None:
        from app.agents.research_agent import build_research_agent

        _research_graph = build_research_agent()
    return _research_graph


def _get_supervisor_graph():
    """Mỗi phạm vi có graph riêng. Ngữ cảnh đính kèm chỉ tồn tại trong một lượt."""
    global _supervisor_graph, _paper_graph
    if settings.app_scope_hop_le() == "papers":
        if _paper_graph is None:
            from app.agents.supervisor.papers import build_paper_supervisor

            _paper_graph = build_paper_supervisor()
        return _paper_graph
    if _supervisor_graph is None:
        from app.agents.supervisor import build_supervisor

        _supervisor_graph = build_supervisor()
    return _supervisor_graph


# --------------------------------------------------------------------------- #
# Anh upload
# --------------------------------------------------------------------------- #
def _don_anh_cu() -> None:
    """Xoa anh qua han. Goi moi lan co upload moi - du de o dia khong phinh."""
    han = time.time() - GIU_ANH_GIAY
    for f in UPLOAD_DIR.glob("*"):
        try:
            if f.is_file() and f.stat().st_mtime < han:
                f.unlink(missing_ok=True)
        except OSError:
            pass  # file dang bi tien trinh khac giu - bo qua, lan sau don tiep


def _save_upload(file: UploadFile) -> Path:
    """Luu file upload vao thu muc tam, kiem tra duoi va dung luong truoc."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Dinh dang {ext or '(khong ro)'} khong duoc ho tro. "
            f"Chi nhan: {sorted(ALLOWED_EXTS)}",
        )

    _don_anh_cu()
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    size = 0
    with dest.open("wb") as out:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Anh vuot qua {MAX_UPLOAD_BYTES // (1024 * 1024)}MB.",
                )
            out.write(chunk)
    # Anh doc chup tu dien thoai luu pixel nam ngang + co EXIF "xoay khi hien thi".
    # Xoay that su mot lan o day de YOLO, Gemini, anh thu nho va khung ve len anh
    # cung thay MOT anh dung chieu (xem image_utils.chuan_hoa_huong_anh).
    chuan_hoa_huong_anh(dest)
    return dest


def _thumbnail_base64(path: Path) -> str:
    """Anh thu nho dang base64 de luu kem tin nhan.

    Khong luu anh goc: mot anh dien thoai 4MB nhan doi thanh ~5.5MB base64,
    vai chuc cau hoi la day database mien phi. Ban thu nho ~20-40KB.
    """
    try:
        im = mo_anh_dung_huong(path)
        im.thumbnail((THUMBNAIL_MAX_PX, THUMBNAIL_MAX_PX))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=72)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001 - thieu anh xem truoc khong dang lam hong request
        return ""


# --------------------------------------------------------------------------- #
# Doc ket qua graph
# --------------------------------------------------------------------------- #
def _final_answer(result: dict) -> str:
    """Cau tra loi cuoi cung tu ket qua graph.invoke().

    KHONG dung duoc app.core.pretty.final_text() o day: ham do doc chunk cua
    .stream() (dict {ten_node: {...}}), con .invoke() tra thang {"messages":
    [...]}} - dung nham se luon ra chuoi rong (da phat hien bang test tay
    truoc khi giao file nay).
    """
    messages = result.get("messages") if isinstance(result, dict) else None
    if not messages:
        return ""
    last = messages[-1]
    content = last.get("content") if isinstance(last, dict) else getattr(last, "content", None)
    return chuan_trich_dan(message_text(content))


def chuan_trich_dan(text: str) -> str:
    """gpt-oss hay viet trich dan kieu 【1】 thay vi [1] -> UI khong noi duoc toi NGUON.
    No con hay viet ma tin "gn‑e770246a" bang gach noi KHONG phai ASCII (U+2011, gap khi test
    cau hoi that 28/11/2026) -> link_map khong khop, UI khong mo duoc bai bao."""
    text = re.sub(r"【(\d{1,3})】", r"[\1]", text or "")
    return re.sub(r"\bgn[\u2010-\u2015\u2212]([0-9a-f]{8})\b", r"gn-\1", text)


CANH_BAO_NGUON_RUT = (
    "**Lưu ý:** {n} nguồn được trích ở trên đã bị rút bài (retracted/withdrawn) theo OpenAlex/arXiv, "
    "không nên dùng làm căn cứ."
)
_SO_TRICH_RE = re.compile(r"\[(\d{1,3})\]")
_DONG_NGUON_RE = re.compile(r"^\W*(NGUỒN|NGUON|Nguồn|SOURCES?)\b.*$", re.MULTILINE)


def bu_danh_sach_nguon(answer: str, result: dict) -> str:
    """Supervisor viết lại câu trả lời có [1] [2] nhưng làm RƠI mục NGUỒN -> người đọc không mở
    được nguồn nào. Gặp thật khi test câu hỏi thực 28/11/2026 ("Nhân viên Anthropic đã nhận xét
    gì về AI gần đây?", chế độ standard). Khi đó chép lại mục NGUỒN từ câu trả lời của
    research_agent_tool gần nhất (code chép, không nhờ model chép lại)."""
    if not answer or not _SO_TRICH_RE.search(answer) or _DONG_NGUON_RE.search(answer):
        return answer
    for ten, noi_dung, _artifact in reversed(_tool_messages(result)):
        if ten != "research_agent_tool":
            continue
        m = None
        for m in _DONG_NGUON_RE.finditer(noi_dung or ""):
            pass
        if m is None:
            continue
        muc = noi_dung[m.start():].strip()
        so_trong_muc = set(_SO_TRICH_RE.findall(muc))
        if so_trong_muc & set(_SO_TRICH_RE.findall(answer)):
            return chuan_trich_dan(answer.rstrip() + "\n\n" + muc)
    return answer


def kiem_tra_nguon_rut(answer: str, tool_outputs: Dict[str, str], result: Optional[dict] = None) -> List[str]:
    """Nguồn đã bị rút (Retracted/Withdrawn) mà câu trả lời vẫn trích. Trước đây kiểm tra này chỉ
    chạy ở CLI và Streamlit; web thêm một dòng cảnh báo vào câu trả lời để người dùng thấy."""
    from app.core.authenticity import kiem_tra_xac_thuc

    if not answer:
        return []
    texts = list(tool_outputs.values())
    for _ten, _nd, artifact in _tool_messages(result or {}):   # bằng chứng của agent chủ đề
        if isinstance(artifact, dict) and artifact.get("evidence"):
            texts.append(artifact["evidence"])
    try:
        return kiem_tra_xac_thuc(answer, texts)
    except Exception:  # noqa: BLE001 - kiểm tra phụ, không được làm hỏng câu trả lời
        return []


def _collect_tool_outputs(result: dict) -> Dict[str, str]:
    """Gom noi dung ToolMessage theo ten tool - cung logic voi _gom_ket_qua_tool
    trong app/main.py, chi khac la lam viec tren ket qua .invoke() (dict) thay
    vi tung chunk cua .stream().

    Supervisor-as-tool: tool BEN TRONG agent con (vd detect_and_count_objects)
    khong nam trong state cua supervisor, ma nam trong artifact["tool_outputs"]
    cua ToolMessage research_agent_tool / vision_agent_tool -> gom luon."""
    out: Dict[str, str] = {}
    for m in _tool_messages(result):
        name, content, artifact = m
        if isinstance(artifact, dict):
            out.update(artifact.get("tool_outputs") or {})
        if name:
            out[name] = content
    return out


def _tool_messages(result: dict):
    """[(ten, noi dung text, artifact)] cua moi ToolMessage trong ket qua graph."""
    ds = []
    messages = result.get("messages") if isinstance(result, dict) else None
    for m in messages or []:
        get = m.get if isinstance(m, dict) else (lambda k, d=None, m=m: getattr(m, k, d))
        if get("type", None) != "tool":
            continue
        ds.append((get("name", "") or "", message_text(get("content", None)), get("artifact", None)))
    return ds


# Khuon do app/agents/research_agent/topics/news_agent/tools.py::dinh_dang() in ra.
TIN_RE = re.compile(
    r"Label: \[news: (gn-[0-9a-f]{8})\]\nTitle: (.*)\nSource: (.*?) \| Published: (.*)\nURL: (\S+)"
)


def _research_extras(result: dict, answer: str, response: dict) -> None:
    """Them `research_trace` (agent chu de nao da chay) va `link_map` (ma tin gn-... ->
    link bai bao) vao response. link_map chi giu ma THAT SU duoc trich trong cau tra
    loi de extras luu xuong DB khong phinh."""
    trace, bang_chung = [], []
    for _ten, _noi_dung, artifact in _tool_messages(result):
        if isinstance(artifact, dict):
            trace += artifact.get("topics") or []
            bang_chung.append(artifact.get("evidence") or "")
    if trace:
        response["research_trace"] = trace
    links = {}
    for ma, title, source, date, url in TIN_RE.findall("\n".join(bang_chung)):
        if ma in (answer or ""):
            links[ma] = {"url": url, "title": title, "source": source, "date": date}
    if links:
        response["link_map"] = links


def _video_cho_ui(ket: dict, duong_dan: List[Path], thoi_luong: float) -> dict:
    """Du lieu video cho UI: dong thoi gian so dem + khung tung khung hinh + anh nho."""
    kich_thuoc = None
    if duong_dan:
        try:
            kich_thuoc = list(mo_anh_dung_huong(duong_dan[0]).size)
        except Exception:  # noqa: BLE001
            kich_thuoc = None
    thumbs = []
    for p in duong_dan:
        try:
            thumbs.append(_thumb_nho_tu_bytes(Path(p).read_bytes(), 360))
        except OSError:
            thumbs.append("")
    return {
        "duration": round(float(thoi_luong or 0), 2),
        "frames": ket["frames"],
        "classes": ket["classes"],
        "groups": ket.get("groups", {}),
        "summary": ket["summary"],
        "verified": bool((ket.get("corrections") or {}).get("verified")),
        "notes": str((ket.get("corrections") or {}).get("notes") or ""),
        "image_size": kich_thuoc,
        "thumbs": thumbs,
        "ten_viet": nhan_viet(ket["classes"].keys()),
    }


def _so_sanh_extras(result: dict, response: dict) -> None:
    """Luot so sanh nhieu anh (huong 6): them `compared_images` ([1, 3]) va so dem YOLO
    cua tung anh (neu cau hoi la cau dem) de UI hien dai anh da so sanh."""
    for ten, _noi_dung, artifact in _tool_messages(result):
        if ten == "vision_agent_tool" and isinstance(artifact, dict) and artifact.get("compared_images"):
            response["compared_images"] = [int(x) for x in artifact["compared_images"]]
            if artifact.get("counts_per_image"):
                response["counts_per_image"] = {
                    str(k): v for k, v in artifact["counts_per_image"].items()
                }
                response["ten_viet"] = nhan_viet(
                    {c for dem in artifact["counts_per_image"].values() for c in dem}
                )


def _extract_vision_extras(tool_outputs: Dict[str, str], response: dict) -> None:
    """Doc ket qua cua detect_and_count_objects (neu co trong tool_outputs) va
    them counting/detections/annotated_image_base64 vao response, sua truc
    tiep tren dict truyen vao. Dung chung cho ca /api/vision va /api/ask (vi
    supervisor cung co the goi toi vision_agent)."""
    detect_raw = tool_outputs.get("detect_and_count_objects")
    if not detect_raw or detect_raw.startswith("ERROR:"):
        return
    try:
        payload = json.loads(detect_raw)
    except json.JSONDecodeError:
        return
    response["counting"] = payload.get("counting", {})
    response["detections"] = payload.get("detections", [])
    if payload.get("source"):  # "gemini": vat ngoai 80 loai COCO (huong 4)
        response["detect_source"] = payload["source"]
        response["detect_target"] = payload.get("target", "")
    annotated = payload.get("annotated_image")
    if annotated and Path(annotated).exists():
        response["annotated_image_base64"] = base64.b64encode(
            Path(annotated).read_bytes()
        ).decode("ascii")
        Path(annotated).unlink(missing_ok=True)


def _bo_sung_khung_yolo(saved_path, question: str, response: dict) -> None:
    """Dam bao cau hoi DEM co khung vat the de UI ve len anh.

    Vision agent chi tra khung khi no TU CHON goi YOLO; model co the chi nhin anh
    roi dem bang mat (khong co khung, khong co phan tram). O day: neu cau hoi la
    cau dem ma chua co ket qua YOLO thi chay YOLO truc tiep (nhanh, khong ton luot
    model). Luon them image_size de UI doi toa do bbox (pixel) sang phan tram.
    Cau hoi nhac toi mot loai ("co may con meo") thi chi giu loai do (labels.py),
    va gui kem ten tieng Viet (`ten_viet`) de UI goi dung mot ten.
    Khong bao gio raise: day chi la phan bo sung.
    """
    if saved_path is None:
        return
    try:
        if "detections" not in response:
            from app.agents.vision_agent.tools import (
                can_dem_vat_the,
                default_detector,
                parse_yolo_results,
            )

            if not can_dem_vat_the(question):
                return
            from app.agents.vision_agent.gemini_detect import can_dung_gemini

            if can_dung_gemini(question):
                # Vat ngoai 80 loai (qua xoai...): YOLO ve khung loai khac chi gay hieu nham.
                return
            payload = parse_yolo_results(default_detector(str(saved_path)))
            if not payload["counting"]:
                return
            response["counting"] = payload["counting"]
            response["detections"] = payload["detections"]

        # Loc theo loai ma cau hoi nhac toi (idempotent: ket qua da loc thi loc lai khong doi).
        loai_can = lop_tu_cau_hoi(question)
        tu_gemini = response.get("detect_source") == "gemini"  # nhan la cum tu, khong phai lop COCO
        if loai_can and not tu_gemini and response.get("detections") is not None:
            da_loc = loc_theo_lop(
                {"counting": response.get("counting", {}), "detections": response["detections"]},
                loai_can,
            )
            if da_loc["detections"]:
                response["counting"] = da_loc["counting"]
                response["detections"] = da_loc["detections"]
            else:  # khong co loai nao duoc hoi -> khong ve khung cua loai khac
                response.pop("counting", None)
                response.pop("detections", None)

        if response.get("detections"):
            response["image_size"] = list(mo_anh_dung_huong(saved_path).size)
            response["ten_viet"] = nhan_viet(response.get("counting") or {})
    except Exception:  # noqa: BLE001
        return


def _extract_agent_trace(result: dict):
    """Doc trace cua Supervisor de biet: (1) agent con nao da duoc goi, theo
    dung thu tu; (2) cau tra loi rieng cua tung agent con. Dung de UI hien thi
    dung con nao lam viec, thay vi chi thay 1 cau tra loi tong hop duy nhat.

    Ho tro ca hai kien truc: supervisor-as-tool (tool `research_agent_tool`,
    cau tra loi cua agent con = noi dung ToolMessage) va kieu cu handoff
    (`transfer_to_research_agent`, cau tra loi = AIMessage mang name agent)."""
    KNOWN_AGENTS = {"research_agent", "vision_agent"}
    TRANSFER_BACK_TEXT = "Transferring back to supervisor"

    agents_used: list[str] = []
    agent_answers: Dict[str, str] = {}

    messages = result.get("messages") if isinstance(result, dict) else None
    for m in messages or []:
        get = m.get if isinstance(m, dict) else (lambda k, d=None, m=m: getattr(m, k, d))
        mtype = get("type", None)
        name = get("name", None) or ""
        agent_name = ""
        if mtype == "tool":
            if name.startswith("transfer_to_"):
                agent_name = name[len("transfer_to_") :]
            elif name.endswith("_tool"):
                agent_name = name[: -len("_tool")]
        if agent_name in KNOWN_AGENTS:
            if agent_name not in agents_used:
                agents_used.append(agent_name)
            text = chuan_trich_dan(message_text(get("content", None))).strip()
            if name.endswith("_tool") and text and not text.startswith("ERROR:"):
                agent_answers[agent_name] = text

        if mtype == "ai" and name in KNOWN_AGENTS:
            text = message_text(get("content", None)).strip()
            if text and text != TRANSFER_BACK_TEXT:
                agent_answers[name] = text

    return agents_used, agent_answers


# Ma loi -> cau tieng Viet nguoi dung cuoi doc hieu ngay, khong can biet ten tool.
# Dong bo voi ma loi that su duoc tra ve trong app/agents/*/tools.py.
_TEN_LOI_DE_HIEU = {
    "YOLO_NOT_INSTALLED": "Server chua cai thu vien dem vat the (YOLO)",
    "NO_IMAGE_REF": "Khong tim thay duong dan/URL anh trong cau hoi",
    "IMAGE_UNREADABLE": "Khong doc duoc anh (sai duong dan, URL hong, hoac khong phai file anh)",
    "YOLO_INFERENCE_FAILED": "Model dem vat the xu ly anh bi loi",
    "VISION_LLM_FAILED": "Model doc anh gap loi",
    "VISION_EMPTY": "Model doc anh khong tra ve noi dung",
    "IMAGE_NOT_IN_MEMORY": "Anh nay khong con trong bo nho cua hoi thoai, hay gui lai anh",
    "ARXIV_UNAVAILABLE": "Khong tra cuu duoc arXiv luc nay",
    "WIKIPEDIA_UNAVAILABLE": "Khong tra cuu duoc Wikipedia luc nay",
    "EMPTY_QUERY": "Thieu noi dung de tim kiem",
    "NEWS_UNAVAILABLE": "Khong tra cuu duoc tin tuc luc nay",
    "TOPIC_AGENT_FAILED": "Mot agent chu de bi loi",
    "LLM_RATE_LIMITED": "Model cua agent chu de het han muc tam thoi",
}
_MA_LOI_RE = re.compile(r"^ERROR:\s*([A-Z_]+)\s*\|\s*(.*)$", re.DOTALL)


def _canh_bao_de_doc(ten_tool: str, text: str) -> str:
    """Doi 'ERROR: MA | chi tiet' (dinh dang noi bo cua tool_error) thanh cau
    nguoi dung cuoi doc hieu ngay tren giao dien, khong phai dan ky thuat vien.
    Khong doi GI trong contract cua tool (van la tool_error() nhu cu) - day chi
    la lop hien thi rieng cua API, giu nguyen o app/api.py."""
    khop = _MA_LOI_RE.match(text or "")
    if not khop:
        return f"{ten_tool}: {text}"
    ma, chi_tiet = khop.groups()
    tieu_de = _TEN_LOI_DE_HIEU.get(ma, ma)
    return f"{tieu_de}: {chi_tiet}" if chi_tiet else tieu_de


def _loi_ro_rang(exc: Exception) -> str:
    """Rut gon cac loi hay gap thanh cau tra ve doc duoc cho frontend, cung
    nhom loi voi _giai_thich_loi trong app/main.py nhung ngan hon vi day la
    JSON tra ve API chu khong phai text in ra console."""
    msg = str(exc)
    # 503/UNAVAILABLE/overloaded = may chu cua nha cung cap dang qua tai, KHONG
    # phai loi cua nguoi dung va cung khong phai het han muc. SDK cua Google da
    # tu thu lai 6 lan (1s -> 16s) truoc khi nem ra den day, nen khong retry
    # them o server nua: bao that ro va de nguoi dung bam "Thu lai" khi muon.
    if "503" in msg or "UNAVAILABLE" in msg or "overloaded" in msg.lower():
        return (
            "May chu cua model dang qua tai (bao loi 503). Day la su co tam thoi "
            "ben phia nha cung cap, khong phai loi cau hoi cua ban - bam Thu lai "
            "sau vai giay."
        )
    if "RESOURCE_EXHAUSTED" in msg or "rate_limit" in msg or "429" in msg:
        return "Da het han muc mien phi cua model hom nay. Thu lai sau hoac doi model trong .env."
    if "API key not valid" in msg or "API_KEY_INVALID" in msg or "invalid_api_key" in msg:
        return "API key khong hop le. Kiem tra GROQ_API_KEY / GEMINI_API_KEY trong .env."
    if "recursion" in msg.lower():
        return "Agent lap qua nhieu buoc (recursion limit). Thu cau hoi ro rang/ngan hon."
    return f"Loi khi chay agent: {msg}"


# --------------------------------------------------------------------------- #
# Lich su -> ngu canh cho graph
# --------------------------------------------------------------------------- #
def _lich_su_cho_graph(
    conversation_id: str, anh_con_nho: Optional[set] = None
) -> List[dict]:
    """Vai luot hoi-dap gan nhat, dang message de ghep vao dau graph.invoke().

    Day la thu lam nen "hoi tiep khong bi gian doan". Ba diem can luu y:

    1. CHI lay phan chu. Anh thu nho, so lieu dem, trace agent nam trong
       `extras` va bi bo lai - nhoi anh base64 vao lich su la cach nhanh nhat
       de no gioi han token va an loi 400 cua Groq.
    2. Tin nhan co anh duoc gan lai nhan anh. Anh nam trong bo nho anh cua hoi
       thoai (`anh_con_nho`, xem app/image_memory.py) thi gan bi danh "IMG3" -
       khop voi danh muc anh gui kem luot moi. Anh cua hoi thoai tao TRUOC khi
       co bo nho anh thi van gan duong dan file nhu cu, neu file con ton tai.
    3. So luot bi chan boi HISTORY_MAX_TURNS. Moi luot gui lai lam tang token
       cho MOI lan goi LLM cua luot moi, khong phai chi mot lan. Danh muc anh
       KHONG bi chan boi con so nay.
    """
    so_luot = settings.history_max_turns
    if so_luot <= 0:
        return []

    anh_con_nho = anh_con_nho or set()
    tat_ca = store.lay_tin_nhan(conversation_id)
    gan_nhat = tat_ca[-(so_luot * 2) :]
    bao_cao = None
    if settings.app_scope_hop_le() == "papers":
        bao_cao = next((m for m in reversed(tat_ca) if m.get("role") == "assistant"
                        and (m.get("extras") or {}).get("papers")), None)
        if bao_cao and bao_cao not in gan_nhat:
            gan_nhat = [bao_cao, *gan_nhat]

    ket_qua: List[dict] = []
    for m in gan_nhat:
        noi_dung = (m.get("content") or "").strip()
        if not noi_dung:
            continue
        if m.get("role") == "user":
            extras = m.get("extras") or {}
            so_anh = extras.get("image_no")
            duong_dan = extras.get("image_path")
            if so_anh in anh_con_nho:
                noi_dung = f"{noi_dung}\nImage: {image_memory.bi_danh(so_anh)}"
            elif so_anh is None and duong_dan and Path(duong_dan).exists():
                noi_dung = f"{noi_dung}\nImage: {duong_dan}"
        else:
            context = previous_report_context(m["extras"]) if m is bao_cao else ""
            noi_dung = context or _rut_gon_tra_loi_cu(noi_dung)
            if (m.get("extras") or {}).get("review_status") == "need_input":
                noi_dung = "[CLARIFY] " + noi_dung  # supervisor biet luot nay la tra loi cau hoi lam ro
        ket_qua.append({"role": m["role"], "content": noi_dung})
    return ket_qua


def _rut_gon_tra_loi_cu(text: str, toi_da: Optional[int] = None) -> str:
    """Cat cau tra loi CU (gui lai lam lich su) con `HISTORY_MAX_CHARS` ky tu.

    Giu phan dau (thuong la cau tra loi chinh), cat o cuoi dong gan nhat, ghi ro da
    rut gon de model khong tuong do la toan bo. Bang so lieu dai la thu bi cat
    nhieu nhat - dung la thu lam supervisor het ngan sach token.
    """
    toi_da = settings.history_max_chars if toi_da is None else toi_da
    if toi_da <= 0 or len(text) <= toi_da:
        return text
    cat = text[:toi_da]
    xuong_dong = cat.rfind("\n")
    if xuong_dong > toi_da // 2:
        cat = cat[:xuong_dong]
    return cat.rstrip() + "\n…(câu trả lời cũ đã được rút gọn)"


def _ghi_log_tra_loi_rong(result: dict, so_tin_lich_su: int) -> None:
    """Supervisor tra RONG: ghi finish_reason + so token ra terminal.

    Day la bang chung nhom can truoc khi quyet dinh co ha reasoning_effort cua
    supervisor hay khong (NHATKY_PHAT_TRIEN_RESEARCH_AGENT.md, muc 2026-08-30).
    """
    try:
        cuoi = (result.get("messages") or [None])[-1]
        meta = getattr(cuoi, "response_metadata", None) or {}
        dung = (meta.get("token_usage") or {})
        chi_tiet = dung.get("completion_tokens_details") or {}
        print(
            "[supervisor-rong] finish_reason=%s prompt_tokens=%s completion_tokens=%s "
            "reasoning_tokens=%s lich_su=%d tin"
            % (
                meta.get("finish_reason"), dung.get("prompt_tokens"), dung.get("completion_tokens"),
                chi_tiet.get("reasoning_tokens"), so_tin_lich_su,
            ),
            flush=True,
        )
    except Exception:  # noqa: BLE001 - chi la log
        pass


TRA_LOI_RONG = (
    "Hội thoại này đã quá dài nên AI tổng hợp không trả lời được. "
    "Hãy bấm \"Cuộc trò chuyện mới\" rồi hỏi lại."
)


def _ghi_nho_anh(
    conversation_id: str,
    saved_paths: List[Path],
    bo_giai: Optional[image_memory.BoGiaiAnh],
    ds_anh: List[dict],
    ket_qua_vision: str,
    ho_so_moi: Optional[List[Optional[dict]]] = None,
) -> List[int]:
    """Cap nhat bo nho anh sau khi da co cau tra loi. Tra ve so thu tu cua cac anh
    vua gui (rong neu luot nay khong co anh moi).

    Hai viec:
      1. Anh MOI (mot hoac nhieu): nen lai, lap ho so, ghi vao database theo thu tu.
      2. Anh CU duoc hoi lai: ghi them dieu vua biet vao ho so cua no.

    `ket_qua_vision` la cau tra loi cua vision agent trong luot nay. No chi duoc
    ghi vao ho so khi luot nay dung DUNG MOT anh: dung hai anh tro len (so sanh)
    thi khong biet cau tra loi thuoc ve anh nao, ghi nham con te hon khong ghi.

    Bo nho anh la phan cong them: loi o day KHONG duoc lam hong cau tra loi da
    co, nen moi thu boc trong try/except va chi ghi log.
    """
    so_moi: List[int] = []
    try:
        da_dung = list(bo_giai.da_dung) if bo_giai is not None else []
        anh_moi = bo_giai.anh_moi if bo_giai is not None else {}
        ghi_chu = ket_qua_vision if len(da_dung) == 1 else ""
        # anh_moi: {so du kien: duong dan}, dung de biet ghi chu thuoc anh moi nao.
        so_cua_duong_dan = {str(v): k for k, v in anh_moi.items()}

        for i, duong_dan in enumerate(saved_paths):
            so_du_kien = so_cua_duong_dan.get(str(duong_dan))
            ghi_chu_moi = ghi_chu if ghi_chu and so_du_kien is not None and da_dung[0] == so_du_kien else ""
            ho_so_san = (ho_so_moi or [None] * len(saved_paths))[i] if ho_so_moi else None
            if ho_so_san is not None:
                # Ho so da lap truoc khi tra loi (de biet chu de): chi them ghi chu.
                ho_so = image_memory.them_ghi_chu(ho_so_san, ghi_chu_moi)
            else:
                ho_so = image_memory.tao_ho_so(duong_dan, ghi_chu_moi)
            so_moi.append(
                store.them_anh(
                    conversation_id,
                    image_memory.nen_anh(duong_dan),
                    temp_path=str(duong_dan),
                    profile=ho_so,
                    gioi_han=settings.image_memory_max,
                )
            )
        if ghi_chu and da_dung[0] not in anh_moi:
            ho_so = next((a["profile"] for a in ds_anh if a["stt"] == da_dung[0]), {})
            store.cap_nhat_anh(
                conversation_id,
                da_dung[0],
                profile=image_memory.them_ghi_chu(ho_so, ghi_chu),
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[image_memory] khong ghi nho duoc anh: {type(exc).__name__}: {exc}")
    return so_moi


MAX_KY_TU_NGU_CANH = 500


def _ngu_canh_nguoi_dung(uid: str, project_id: Optional[str]) -> List[dict]:
    """Ho so nguoi dung (muc 4) + huong dan cua project (muc 6) -> mot cap tin nhan
    dat DAU lich su gui cho graph.

    Dung cap user/assistant chu khong phai them mot SystemMessage: prompt cua agent da
    la SystemMessage dau tien, mot so provider (Gemini) tu choi SystemMessage thu hai.
    Moi phan cat toi da MAX_KY_TU_NGU_CANH ky tu: ton it token va chan nhoi prompt.
    """
    phan = []
    ho_so = store.lay_ho_so(uid) if uid else None
    if ho_so:
        cac_y = [
            f"{nhan}: {ho_so[k]}"
            for nhan, k in (("name", "display_name"), ("field", "linh_vuc"), ("notes", "ghi_chu"))
            if ho_so.get(k)
        ]
        if cac_y:
            phan.append(("User profile -- " + "; ".join(cac_y))[:MAX_KY_TU_NGU_CANH])
    project = store.lay_project(project_id, uid) if (uid and project_id) else None
    if project and project["instructions"]:
        phan.append(
            f"Project \"{project['name']}\" instructions -- {project['instructions']}"[:MAX_KY_TU_NGU_CANH]
        )
    if not phan:
        return []
    return [
        {
            "role": "user",
            "content": "[Context set by the user in their settings, apply it to every answer. "
            "It is NOT a question.]\n" + "\n".join(phan),
        },
        {"role": "assistant", "content": "OK."},
    ]


def _kiem_tra_user(user_id: str) -> str:
    uid = (user_id or "").strip()
    if not uid:
        raise HTTPException(status_code=400, detail="Thieu user_id.")
    return uid[:64]


def _lay_phieu(authorization: Optional[str]) -> str:
    """Tach phan phieu ra khoi header `Authorization: Bearer <phieu>`."""
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def _danh_tinh_tuy_chon(authorization: Optional[str], user_id: str = "") -> str:
    """Ai dang goi? Tra ve chuoi RONG neu la khach chua dang nhap.

    Hai che do, quyet dinh boi cau hinh cua server chu KHONG phai boi client:

      - Da bat dang nhap (co GOOGLE_CLIENT_ID + SESSION_SECRET): danh tinh LUON
        lay tu phieu trong header Authorization. `user_id` client gui len bi bo
        qua hoan toan - neu tin no thi ai cung doc duoc lich su nguoi khac chi
        bang cach doi mot chuoi.
      - Chua bat dang nhap: giu nguyen kieu cu, moi trinh duyet mot ma ngau
        nhien. Nho vay ai trong nhom chua cau hinh OAuth van chay duoc local.

    Chuoi rong co nghia "khach vang lai": van hoi agent duoc, nhung khong co cho
    nao de luu lich su, va cung khong doc duoc lich su cua ai.
    """
    if not settings.dang_nhap_bat():
        return (user_id or "").strip()[:64]

    ruot = auth.doc_phieu(_lay_phieu(authorization))
    return str(ruot["sub"])[:64] if ruot else ""


def _danh_tinh(authorization: Optional[str], user_id: str = "") -> str:
    """Nhu tren nhung BAT BUOC phai co danh tinh.

    Dung cho cac endpoint dong vao mot hoi thoai co that (mo, doi ten, ghim,
    xoa) - nhung viec ma khach vang lai khong the lam vi ho khong so huu hoi
    thoai nao.
    """
    uid = _danh_tinh_tuy_chon(authorization, user_id)
    if not uid:
        if settings.dang_nhap_bat():
            raise HTTPException(status_code=401, detail="Can dang nhap lai.")
        raise HTTPException(status_code=400, detail="Thieu user_id.")
    return uid


def _bat_buoc_co_hoi_thoai(conversation_id: str, user_id: str) -> dict:
    hoi_thoai = store.lay_hoi_thoai(conversation_id, user_id)
    if hoi_thoai is None:
        raise HTTPException(status_code=404, detail="Khong tim thay hoi thoai.")
    return hoi_thoai


# --------------------------------------------------------------------------- #
# Endpoint - tien ich
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def config():
    """Vai tro -> provider/model, KHONG lo API key. Dung de debug tu Swagger/Postman."""
    return {
        "config": settings.mo_ta_cau_hinh(),
        # Web UI doc 2 truong nay de bat/tat nut chon che do tra cuu.
        "app_scope": settings.app_scope_hop_le(),
        "research_arch": settings.research_arch,
        "research_mode": settings.research_mode,
    }


# --------------------------------------------------------------------------- #
# Endpoint - lich su hoi thoai
# --------------------------------------------------------------------------- #
@app.post("/api/auth/google")
def dang_nhap_google(credential: str = Form(..., description="ID token tu nut Google")):
    """Doi ID token cua Google lay phieu dang nhap cua he thong nay."""
    if not settings.dang_nhap_bat():
        raise HTTPException(status_code=400, detail="Server chua bat dang nhap Google.")
    try:
        ho_so = auth.xac_minh_google(credential)
    except auth.LoiDangNhap as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    store.luu_nguoi_dung(ho_so)
    return {"token": auth.tao_phieu(ho_so), "user": ho_so}


@app.get("/api/me")
def toi_la_ai(authorization: Optional[str] = Header(None)):
    """Trang web goi dau tien: can dang nhap khong, va dang la ai?

    Tra ve ca `client_id` de trang tu dung nut dang nhap - nho vay doi Client ID
    chi phai sua .env, khong phai sua lai HTML.
    """
    if not settings.dang_nhap_bat():
        return {"login_required": False, "client_id": "", "user": None}

    phieu = ""
    if authorization and authorization.lower().startswith("bearer "):
        phieu = authorization[7:].strip()
    ruot = auth.doc_phieu(phieu)
    nguoi_dung = None
    if ruot:
        nguoi_dung = {
            "sub": ruot["sub"],
            "email": ruot.get("email", ""),
            "name": ruot.get("name", ""),
            "picture": ruot.get("picture", ""),
        }
    return {
        "login_required": True,
        "client_id": settings.google_client_id,
        "user": nguoi_dung,
    }


@app.get("/api/conversations")
def list_conversations(user_id: str = "", authorization: Optional[str] = Header(None)):
    """Danh sach hoi thoai cua mot nguoi: ghim len truoc, roi toi moi nhat.

    Khach chua dang nhap khong co hoi thoai nao -> tra danh sach rong. Tra rong
    thay vi bao loi de giao dien cua khach khong phai hien mot thong bao do ma
    ho chang lam gi duoc.
    """
    uid = _danh_tinh_tuy_chon(authorization, user_id)
    if not uid:
        return {"conversations": []}
    return {"conversations": store.danh_sach_hoi_thoai(uid)}


@app.get("/api/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    user_id: str = "",
    authorization: Optional[str] = Header(None),
):
    """Toan bo tin nhan cua mot hoi thoai - dung khi bam vao no o sidebar."""
    uid = _danh_tinh(authorization, user_id)
    hoi_thoai = _bat_buoc_co_hoi_thoai(conversation_id, uid)
    hoi_thoai["messages"] = store.lay_tin_nhan(conversation_id)
    return hoi_thoai


def _thumb_nho_tu_bytes(raw: Optional[bytes], canh: int = 200) -> str:
    """Anh nho (canh dai toi da `canh` px) dang base64 cho thu vien anh."""
    if not raw:
        return ""
    try:
        im = mo_anh_dung_huong(io.BytesIO(raw))
        im.thumbnail((canh, canh))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001 - thieu anh nho khong dang lam hong request
        return ""


@app.get("/api/conversations/{conversation_id}/images")
def list_conversation_images(
    conversation_id: str,
    user_id: str = "",
    authorization: Optional[str] = Header(None),
):
    """Thu vien anh cua hoi thoai: cac anh dang duoc bo nho anh nho, kem ho so AI
    da lap (chu de, mau sac, boi canh...) va anh nho. Chi doc, khong goi model."""
    uid = _danh_tinh(authorization, user_id)
    _bat_buoc_co_hoi_thoai(conversation_id, uid)
    ket_qua: List[dict] = []
    for anh in store.danh_sach_anh(conversation_id, settings.image_memory_max):
        ho_so = anh.get("profile") or {}
        muc = {
            "stt": anh["stt"],
            "con_anh": bool(anh.get("con_anh")),
            "notes": [g for g in ho_so.get("notes", []) if isinstance(g, str)],
        }
        for ten in image_memory.TRUONG_HO_SO:
            muc[ten] = ho_so.get(ten, "")
        muc["thumb_base64"] = (
            _thumb_nho_tu_bytes(store.lay_du_lieu_anh(conversation_id, anh["stt"]))
            if muc["con_anh"]
            else ""
        )
        ket_qua.append(muc)
    return {"images": ket_qua}


@app.patch("/api/conversations/{conversation_id}")
def update_conversation(
    conversation_id: str,
    user_id: str = Form(""),
    title: Optional[str] = Form(None),
    pinned: Optional[bool] = Form(None),
    project_id: Optional[str] = Form(None, description="Gan vao project; chuoi rong = go khoi project"),
    authorization: Optional[str] = Header(None),
):
    """Doi ten, ghim/bo ghim, hoac chuyen mot hoi thoai vao/ra project."""
    uid = _danh_tinh(authorization, user_id)
    _bat_buoc_co_hoi_thoai(conversation_id, uid)
    if project_id is not None:
        if project_id and store.lay_project(project_id, uid) is None:
            raise HTTPException(status_code=404, detail="Khong tim thay project.")
        store.gan_project(conversation_id, project_id or None)
    if title is not None:
        ten = title.strip()
        if not ten:
            raise HTTPException(status_code=400, detail="Tieu de khong duoc de trong.")
        store.doi_ten_hoi_thoai(conversation_id, uid, ten)
    if pinned is not None:
        store.ghim_hoi_thoai(conversation_id, uid, pinned)
    return store.lay_hoi_thoai(conversation_id, uid)


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    user_id: str = "",
    authorization: Optional[str] = Header(None),
):
    uid = _danh_tinh(authorization, user_id)
    if not store.xoa_hoi_thoai(conversation_id, uid):
        raise HTTPException(status_code=404, detail="Khong tim thay hoi thoai.")
    return {"deleted": conversation_id}


# --------------------------------------------------------------------------- #
# Endpoint - ho so nguoi dung (muc 4) va project (muc 6)
# --------------------------------------------------------------------------- #
@app.get("/api/profile")
def get_profile(user_id: str = "", authorization: Optional[str] = Header(None)):
    uid = _danh_tinh(authorization, user_id)
    return {"profile": store.lay_ho_so(uid)}


@app.put("/api/profile")
def put_profile(
    user_id: str = Form(""),
    display_name: str = Form(""),
    linh_vuc: str = Form(""),
    ghi_chu: str = Form(""),
    authorization: Optional[str] = Header(None),
):
    """Ghi de ho so. Cat do dai o store.GIOI_HAN_HO_SO."""
    uid = _danh_tinh(authorization, user_id)
    return {"profile": store.luu_ho_so(uid, display_name=display_name, linh_vuc=linh_vuc, ghi_chu=ghi_chu)}


@app.delete("/api/profile")
def delete_profile(user_id: str = "", authorization: Optional[str] = Header(None)):
    uid = _danh_tinh(authorization, user_id)
    store.xoa_ho_so(uid)
    return {"profile": None}


@app.get("/api/projects")
def list_projects(user_id: str = "", authorization: Optional[str] = Header(None)):
    uid = _danh_tinh_tuy_chon(authorization, user_id)
    return {"projects": store.danh_sach_project(uid) if uid else []}


@app.post("/api/projects")
def create_project(
    name: str = Form(...),
    instructions: str = Form(""),
    user_id: str = Form(""),
    authorization: Optional[str] = Header(None),
):
    uid = _danh_tinh(authorization, user_id)
    if not name.strip():
        raise HTTPException(status_code=400, detail="Ten project khong duoc de trong.")
    return store.tao_project(uid, name, instructions)


@app.patch("/api/projects/{project_id}")
def update_project(
    project_id: str,
    name: Optional[str] = Form(None),
    instructions: Optional[str] = Form(None),
    user_id: str = Form(""),
    authorization: Optional[str] = Header(None),
):
    uid = _danh_tinh(authorization, user_id)
    if name is not None and not name.strip():
        raise HTTPException(status_code=400, detail="Ten project khong duoc de trong.")
    if not store.sua_project(project_id, uid, name, instructions):
        raise HTTPException(status_code=404, detail="Khong tim thay project.")
    return store.lay_project(project_id, uid)


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str, user_id: str = "", authorization: Optional[str] = Header(None)):
    """Xoa project, KHONG xoa hoi thoai ben trong (chi go nhom)."""
    uid = _danh_tinh(authorization, user_id)
    if not store.xoa_project(project_id, uid):
        raise HTTPException(status_code=404, detail="Khong tim thay project.")
    return {"deleted": project_id}


# --------------------------------------------------------------------------- #
# Endpoint - chay agent
# --------------------------------------------------------------------------- #
@app.post("/api/vision")
def ask_vision(
    file: UploadFile = File(..., description="Anh PNG/JPG/JPEG/WEBP/BMP"),
    question: str = Form(
        "Describe this image and count the objects in it.",
        description="Cau hoi ve buc anh, vd 'Co may con cho trong anh?'",
    ),
):
    """Nhan 1 anh upload + 1 cau hoi -> chay thang vision_agent, tra JSON.

    Co y KHONG di qua supervisor de tiet kiem luot Groq + Gemini, va co y KHONG
    luu lich su - day la endpoint de debug rieng vision agent.

    Ham nay khai bao `def` (khong phai `async def`) CO CHU DICH: graph.invoke()
    va doc/ghi file la cac thao tac dong (blocking), FastAPI se tu chay no
    trong threadpool rieng thay vi chan luon vong lap su kien - neu doi sang
    `async def` ma khong await dung cho thi moi request khac se bi treo theo.
    """
    saved_path = _save_upload(file)
    try:
        graph = _get_vision_graph()
        message = f"{question}\nImage: {saved_path}"
        run_config = {"recursion_limit": settings.recursion_limit}

        with dung_cau_hoi(question):
            result = graph.invoke(
                {"messages": [{"role": "user", "content": message}]}, config=run_config
            )
        answer = _final_answer(result)
        tool_outputs = _collect_tool_outputs(result)

        response: dict = {"answer": answer}
        # Tra anh da khoanh vung ve thang trong JSON (base64) thay vi mot duong
        # dan tren dia server - trinh duyet cua nguoi dung khac khong doc duoc
        # "C:/..." hay "/tmp/..." cua server.
        _extract_vision_extras(tool_outputs, response)

        warnings = [
            _canh_bao_de_doc(name, text)
            for name, text in tool_outputs.items()
            if text.startswith("ERROR:")
        ]
        if warnings:
            response["warnings"] = warnings

        return response
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - doi loi ky thuat thanh message doc duoc
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc
    finally:
        saved_path.unlink(missing_ok=True)


@app.post("/api/research")
def ask_research(
    question: str = Form(..., description="Cau hoi tim kiem hoc thuat, vd 'rotary positional encoding'"),
):
    """Chay thang research_agent (arXiv + Wikipedia), khong qua supervisor -
    tiet kiem 2 luot dieu phoi cho moi cau hoi. Khong luu lich su."""
    try:
        graph = _get_research_graph()
        run_config = {"recursion_limit": settings.recursion_limit}
        result = graph.invoke(
            {"messages": [{"role": "user", "content": question}]}, config=run_config
        )
        answer = _final_answer(result)
        tool_outputs = _collect_tool_outputs(result)

        response: dict = {"answer": answer}
        warnings = [
            _canh_bao_de_doc(name, text)
            for name, text in tool_outputs.items()
            if text.startswith("ERROR:")
        ]
        if warnings:
            response["warnings"] = warnings
        return response
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc


def _deep_research_cu(question: str, che_do: str) -> dict:
    """APP_SCOPE=all: chuyen sau kieu cu, goi cac agent chu de (tin tuc, hoc thuat...)."""
    from app.agents.research_agent.deep_research import run_deep_research

    try:
        kq = run_deep_research(question, che_do or None)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc
    response = {
        "answer": kq["report"],
        "agents_used": ["research_agent"],
        "markdown": kq["markdown"],
        "filename": kq["filename"],
        "sub_questions": kq["sub_questions"],
        "research_mode": kq["mode"],
        "grounding": kq["grounding"],
        "deep": True,
    }
    # Giong che do thuong: agent chu de nao da chay + ma tin gn-... -> link bai bao.
    if kq.get("trace"):
        response["research_trace"] = kq["trace"]
    links = {
        ma: {"url": url, "title": title, "source": source, "date": date}
        for ma, title, source, date, url in TIN_RE.findall(kq.get("evidence") or "")
        if ma in (kq["report"] or "")
    }
    if links:
        response["link_map"] = links
    return response


@app.post("/api/deep_research")
def deep_research(
    question: str = Form(..., description="Cau hoi can tim hieu sau, vd 'rotary positional encoding'"),
    research_mode: str = Form("", description="eco | standard | full - de trong = theo RESEARCH_MODE cua server"),
    user_id: str = Form("", description="Id ngau nhien trinh duyet tu sinh, de tach lich su"),
    conversation_id: str = Form("", description="De trong = mo hoi thoai moi"),
    project_id: str = Form("", description="Chi dung khi mo hoi thoai moi: tao luon trong project nay"),
    request_id: str = Form("", description="Ma luot do trinh duyet tao; bam Dung -> /api/ask/cancel"),
    authorization: Optional[str] = Header(None),
):
    """Tim kiem chuyen sau: quy trinh co dinh plan -> research (goi agent chu de) -> refine
    -> write (xem app/agents/research_agent/deep_research.py), ghi bao cao .md vao
    runs/research/ va tra noi dung ve cho UI. Ton 1 + (2-4 x so cau hoi con) + 0-1 + 1
    luot LLM (moi agent chu de tu goi LLM cua no).

    Luu lich su GIONG /api/ask: co danh tinh -> luu cau hoi + bao cao vao hoi thoai
    (tao moi neu chua co, chi tao khi da co bao cao). Khach vang lai -> khong luu.
    Cau hoi chuyen sau khong doc lich su lam ngu canh: moi bao cao dung mot minh."""
    che_do = research_mode.strip().lower()
    if che_do and che_do not in RESEARCH_MODES:
        raise HTTPException(status_code=400, detail=f"research_mode phai la mot trong {list(RESEARCH_MODES)}")
    if not question.strip():
        raise HTTPException(status_code=400, detail="Cau hoi khong duoc de trong.")
    uid = _danh_tinh_tuy_chon(authorization, user_id)
    hoi_thoai: Optional[dict] = None
    if uid and conversation_id:
        # Kiem tra quyen TRUOC khi ton 1-2 phut chay bao cao.
        hoi_thoai = _bat_buoc_co_hoi_thoai(conversation_id, uid)
    if settings.app_scope_hop_le() == "papers":
        # Pham vi bai bao: Chuyen sau = luong tim bai bao voi ho so "deep" (doc toan van,
        # nhieu y, bang so sanh), khong goi cac agent chu de nhu tin tuc / thoi tiet.
        from app.agents.research_agent.paper_review import run_paper_review

        review = run_paper_review(question.strip(), "deep")
        response = report_response([(None, None, {"paper_review": review})], "", "deep")
        response.update(agents_used=["research_agent"], deep=True)
    else:
        response = _deep_research_cu(question.strip(), che_do)

    ma_luot = (request_id or "").strip()[:80]
    if ma_luot and ma_luot in _LUOT_DA_HUY:
        _LUOT_DA_HUY.pop(ma_luot, None)  # nguoi dung da bam Dung: khong luu gi
        return {"cancelled": True, "answer": ""}

    if uid:
        if hoi_thoai is None:
            hoi_thoai = store.tao_hoi_thoai(uid, store.dat_tieu_de(question))
            if project_id and store.lay_project(project_id, uid) is not None:
                store.gan_project(hoi_thoai["id"], project_id)
        cid = hoi_thoai["id"]
        store.them_tin_nhan(cid, "user", question, {"deep": True})
        # extras giu ca markdown (vai KB) de mo lai hoi thoai van tai duoc bao cao .md.
        store.them_tin_nhan(cid, "assistant", response["answer"],
                            {k: v for k, v in response.items() if k != "answer"})
        response["conversation_id"] = cid
        response["title"] = hoi_thoai["title"]
    return response


# Gui nhieu anh mot luot de so sanh: khop so anh toi da cua mot luot so sanh
# (vision_agent.tools.SO_ANH_SO_SANH_TOI_DA).
SO_ANH_MOI_LUOT_TOI_DA = 5

# Nguoi dung bam "Dung": trinh duyet bo cho, nhung luot dang chay tren server KHONG
# ngat giua chung duoc (dang goi model). Ghi lai ma luot de khi chay xong thi BO ket qua,
# khong luu cau hoi viet lon vao lich su (no se bi gui kem lam ngu canh cho cau sau).
_LUOT_DA_HUY: "OrderedDict[str, float]" = OrderedDict()
_SO_LUOT_HUY_GIU = 500


def _danh_dau_huy(ma: str) -> None:
    _LUOT_DA_HUY[ma] = time.time()
    while len(_LUOT_DA_HUY) > _SO_LUOT_HUY_GIU:
        _LUOT_DA_HUY.popitem(last=False)


@app.post("/api/ask/cancel")
def huy_luot_hoi(request_id: str = Form(..., description="Ma luot do trinh duyet tao khi gui")):
    """Bam Dung: danh dau luot nay de server bo ket qua, khong luu vao lich su."""
    ma = (request_id or "").strip()[:80]
    if ma:
        _danh_dau_huy(ma)
    return {"cancelled": ma}
@app.get("/api/agent-options")
def get_agent_options():
    """Tra danh sach agent va model dang duoc cau hinh cho giao dien chon."""
    return {
        "options": [
            {
                "agent": "supervisor",
                "label": "Supervisor",
                "model": _model_spec_for_agent("supervisor"),
            },
            {
                "agent": "research_agent",
                "label": "Research Agent",
                "model": _model_spec_for_agent("research_agent"),
            },
            {
                "agent": "vision_agent",
                "label": "Vision Agent",
                "model": _model_spec_for_agent("vision_agent"),
            },
        ]
    }

@app.post("/api/ask")
def ask_supervisor(
    question: str = Form("", description="Cau hoi bat ky - supervisor tu chon agent con phu hop"),
    user_id: str = Form("", description="Id ngau nhien trinh duyet tu sinh, de tach lich su"),
    conversation_id: str = Form("", description="De trong = mo hoi thoai moi"),
    project_id: str = Form("", description="Chi dung khi mo hoi thoai moi: tao luon trong project nay"),
    research_mode: str = Form("", description="eco | standard | full - de trong = theo RESEARCH_MODE cua server. Chi co tac dung khi RESEARCH_ARCH=topics"),
    agent: str = Form("supervisor", description="supervisor (mac dinh, tu dinh tuyen) | research_agent | vision_agent"),
    model: str = Form("", description="Model UI dang hien cho agent da chon; lech voi cau hinh server -> 422"),
    file: UploadFile = File(
        None, description="Anh (tuy chon) - chi can khi cau hoi lien quan toi hinh anh"
    ),
    files: List[UploadFile] = File(
        None, description=f"Nhieu anh trong MOT tin nhan (vd de so sanh), toi da {SO_ANH_MOI_LUOT_TOI_DA}"
    ),
    pdf: List[UploadFile] = File(None, description="Một file PDF, tối đa 15 MB"),
    video_frames: List[UploadFile] = File(
        None, description="Khung hinh cua video ngan, TRINH DUYET da tach san (toi da 8, rai deu)"
    ),
    video_times: str = Form("", description='Thoi diem (giay) cua tung khung, JSON vd "[0,1,2]"'),
    video_duration: float = Form(0.0, description="Do dai video (giay), toi da 30"),
    request_id: str = Form("", description="Ma luot do trinh duyet tao; bam Dung -> /api/ask/cancel"),
    authorization: Optional[str] = Header(None),
):
    """Di qua Supervisor, co nho ngu canh cua chinh hoi thoai do.

    Luong chay:
      1. Khong co conversation_id -> tao hoi thoai moi, dat ten theo cau hoi dau.
      2. Doc vai luot gan nhat cua hoi thoai do tu database.
      3. Ghep lich su + cau hoi moi roi dua vao graph -> agent hieu ngu canh.
      4. Luu ca cau hoi lan cau tra loi xuong database.

    user_id de trong -> van tra loi binh thuong nhung KHONG luu gi (giu tuong
    thich cho ai dang goi API kieu cu).
    """
    # Khach vang lai (uid rong) VAN hoi duoc agent, chi khong luu lai gi. Day la
    # cho duy nhat trong ca file cho phep goi ma khong co danh tinh: dung thu
    # phai de dang, con lich su thi phai co chu.
    uid = _danh_tinh_tuy_chon(authorization, user_id)
    che_do = research_mode.strip().lower()
    if che_do and che_do not in RESEARCH_MODES:
        raise HTTPException(status_code=400, detail=f"research_mode phai la mot trong {list(RESEARCH_MODES)}")
    papers = settings.app_scope_hop_le() == "papers"
    # Nhận dạng danh sách để phát hiện cả trường multipart pdf gửi lặp.
    if pdf and not papers:
        raise HTTPException(400, "Hãy dùng chức năng đọc tài liệu để gửi PDF.")
    if pdf and len(pdf) > 1:
        raise HTTPException(400, "Mỗi lần gửi một file PDF nhé.")
    if papers:
        agent, model = "supervisor", ""
    agent = (agent or "supervisor").strip()
    if agent not in _AGENT_MODEL_ROLES:
        raise HTTPException(
            status_code=422,
            detail="Agent không hợp lệ. Chọn supervisor, research_agent hoặc vision_agent.",
        )
    selected_model = _model_spec_for_agent(agent)
    if model and model != selected_model:
        # UI con giu model cu (server vua doi .env): bao ro thay vi am tham chay model khac.
        raise HTTPException(status_code=422, detail="Model không khớp với cấu hình hiện tại của agent đã chọn.")
    luu_lich_su = bool(uid)
    hoi_thoai: Optional[dict] = None
    tai_len = [f for f in [file, *(files or [])] if f is not None and f.filename]
    if papers:
        if video_frames or any((f.content_type or "").startswith("video/") or
                               Path(f.filename).suffix.lower() in {".mp4", ".mov", ".webm"} for f in tai_len):
            raise HTTPException(400, "Chế độ tìm bài báo chưa nhận video.")
        if len(tai_len) > 3:
            raise HTTPException(400, "Mỗi lần gửi tối đa 3 hình.")
        if not question.strip() and (pdf or tai_len):
            target = "hình và file PDF này" if pdf and tai_len else "file PDF này" if pdf else "hình này"
            question = f"Tìm các bài báo liên quan đến {target}."
    if not question.strip():
        raise HTTPException(422, "Hãy nhập câu hỏi hoặc đính kèm tài liệu.")
    if len(tai_len) > SO_ANH_MOI_LUOT_TOI_DA:
        raise HTTPException(
            status_code=400, detail=f"Toi da {SO_ANH_MOI_LUOT_TOI_DA} anh trong mot tin nhan."
        )
    saved_paths: List[Path] = []
    khung_video = [f for f in (video_frames or []) if f is not None and f.filename]
    thoi_diem_video: List[float] = []
    if khung_video:
        from app.agents.vision_agent.video import SO_KHUNG_TOI_DA, THOI_LUONG_TOI_DA

        if len(khung_video) > SO_KHUNG_TOI_DA:
            raise HTTPException(status_code=400, detail=f"Video: toi da {SO_KHUNG_TOI_DA} khung hinh.")
        if video_duration > THOI_LUONG_TOI_DA + 0.5:
            raise HTTPException(status_code=400, detail=f"Video dai toi da {THOI_LUONG_TOI_DA:.0f} giay.")
        try:
            thoi_diem_video = [float(x) for x in json.loads(video_times or "[]")]
        except (ValueError, TypeError):
            thoi_diem_video = []
        if len(thoi_diem_video) != len(khung_video):
            thoi_diem_video = [float(i) for i in range(len(khung_video))]

    pdf_path = None
    try:
        if pdf:
            pdf_path = save_pdf(pdf[0], UPLOAD_DIR)
        for f in tai_len:
            saved_paths.append(_save_upload(f))
        # Anh "chinh" cua luot: dung cho khung YOLO ve len anh (chi khi gui MOT anh).
        saved_path: Optional[Path] = saved_paths[0] if len(saved_paths) == 1 else None

        lich_su: List[dict] = []
        ds_anh: List[dict] = []
        if luu_lich_su:
            if conversation_id:
                hoi_thoai = _bat_buoc_co_hoi_thoai(conversation_id, uid)
                # Bo nho anh: MOI anh con duoc nho cua hoi thoai, khong bi cat
                # theo HISTORY_MAX_TURNS nhu phan chu cua lich su.
                ds_anh = store.danh_sach_anh(conversation_id, settings.image_memory_max)
                lich_su = _lich_su_cho_graph(conversation_id, {a["stt"] for a in ds_anh})
                project_id = hoi_thoai.get("project_id") or ""
            elif project_id and store.lay_project(project_id, uid) is None:
                project_id = ""
            lich_su = _ngu_canh_nguoi_dung(uid, project_id) + lich_su
            # Hoi thoai moi: CHUA tao trong database o day. Tao som roi lo agent
            # loi giua chung (vd Gemini qua tai 503) se de lai mot hoi thoai
            # rong khong co tin nhan nao, hien trong sidebar nhung mo ra trong
            # trơn. Doi den luc chac chan co cau tra loi moi tao (xem ben duoi).

        # tool_sink: vision_tool ghi vao day ket qua cac tool BEN TRONG agent con
        # (dem vat the, loi YOLO...) vi supervisor chi thay cau tra loi cuoi cua no.
        tool_sink: Dict[str, str] = {}
        run_config: dict = {
            "recursion_limit": settings.recursion_limit,
            "configurable": {
                "tool_sink": tool_sink,
                "research_mode": che_do or None,
                # Cau hoi GOC: vision_tool chi so sanh nhieu anh khi chinh nguoi dung hoi so sanh.
                "user_question": question,
            },
        }
        bo_giai: Optional[image_memory.BoGiaiAnh] = None
        ho_so_moi: List[Optional[dict]] = []
        message = question
        findings = []
        if papers:
            run_config["configurable"].update(
                image_paths=[str(p) for p in saved_paths],
                pdf_path=str(pdf_path) if pdf_path else None,
                figure_findings=findings,
            )
            if saved_paths:
                message += f"\n[ATTACHED: {len(saved_paths)} image(s)]"
            if pdf_path:
                message += "\n[ATTACHED: 1 PDF]"
            if luu_lich_su:
                bo_giai = image_memory.BoGiaiAnh(conversation_id or None, ds_anh, UPLOAD_DIR)
                run_config["configurable"]["image_resolver"] = bo_giai
        elif luu_lich_su or len(saved_paths) > 1:
            # Nguoi co lich su: anh duoc goi bang bi danh IMG<n>. Supervisor chi
            # can chep 4-5 ky tu thay vi mot duong dan file dai, va anh cu da bi
            # don khoi o dia van dung lai duoc tu database khi can.
            # Khach vang lai gui NHIEU anh: cung danh so IMG1..IMGn cho rieng luot nay
            # (khong luu gi) de supervisor so sanh duoc trong mot lan goi.
            ds_so_moi: List[int] = []
            if saved_paths:
                so_dau = store.so_anh_ke_tiep(conversation_id) if (luu_lich_su and conversation_id) else 1
                ds_so_moi = [so_dau + i for i in range(len(saved_paths))]
                bi_danh = ", ".join(image_memory.bi_danh(so) for so in ds_so_moi)
                if len(ds_so_moi) == 1:
                    message = f"{question}\nImage: {bi_danh}"
                else:
                    message = (
                        f"{question}\nImages: {bi_danh} "
                        f"({len(ds_so_moi)} images attached to THIS message; compare them "
                        f"only if the question asks to)"
                    )
                if settings.vision_topics and luu_lich_su:
                    # Chu de anh phai biet TRUOC khi vision agent nhin anh de luot
                    # dau da dung loi dan dung chu de. Day chi la doi cho lap ho so
                    # (van mot luot goi model nhu truoc): khong lap lai sau khi tra loi.
                    ho_so_moi = [image_memory.tao_ho_so(p) for p in saved_paths]
            danh_muc = image_memory.khoi_danh_muc(ds_anh, ds_so_moi)
            if danh_muc:
                message = f"{danh_muc}\n\n{message}"
                bo_giai = image_memory.BoGiaiAnh(
                    (conversation_id or None) if luu_lich_su else None,
                    ds_anh,
                    UPLOAD_DIR,
                    anh_moi={so: str(p) for so, p in zip(ds_so_moi, saved_paths)},
                    ho_so_moi={so: h for so, h in zip(ds_so_moi, ho_so_moi) if h is not None},
                )
                run_config["configurable"]["image_resolver"] = bo_giai
        elif saved_path is not None:
            # Khach vang lai gui MOT anh: khong luu gi nen khong co bo nho anh, giu cach cu.
            message = f"{question}\nImage: {saved_path}"

        # Video ngan (nhom C-7): YOLO dem tung khung -> dong thoi gian + tom tat.
        ket_video: Optional[dict] = None
        duong_dan_khung: List[Path] = []
        if khung_video:
            from app.agents.vision_agent import video
            from app.agents.vision_agent.video import khoi_cho_supervisor, phan_tich_khung_hinh

            duong_dan_khung = [_save_upload(f) for f in khung_video]
            ket_video = phan_tich_khung_hinh(
                [str(p) for p in duong_dan_khung],
                thoi_diem_video,
                question,
                # Model nhìn ảnh kiểm tra lại nhãn + số đếm của YOLO nhỏ (VIDEO_VERIFY).
                xac_minh=(
                    video.tao_xac_minh([str(p) for p in duong_dan_khung], thoi_diem_video)
                    if settings.video_verify
                    else None
                ),
            )
            message = f"{message}\n\n{khoi_cho_supervisor(ket_video, video_duration or (thoi_diem_video[-1] + 1))}"
            # Khung chinh (dau, giua, cuoi) cho vision_agent_tool neu cau hoi can NHIN (video ve
            # gi, mau gi...). So 901+ de khong trung so anh that trong bo nho hoi thoai.
            n = len(duong_dan_khung)
            chon = list(range(n))  # TẤT CẢ khung (tối đa 8): kể chi tiết cần thấy hết, không bỏ khung
            anh_kf = {901 + i: str(duong_dan_khung[j]) for i, j in enumerate(chon)}
            if bo_giai is None:
                bo_giai = image_memory.BoGiaiAnh(None, [], UPLOAD_DIR, anh_moi=anh_kf)
                run_config["configurable"]["image_resolver"] = bo_giai
            else:
                bo_giai.anh_moi.update(anh_kf)
            run_config["configurable"]["video_times"] = {
                so: float(thoi_diem_video[j]) for so, j in zip(anh_kf, chon)
            }
            message += "\nVideo keyframes: " + ", ".join(
                f"IMG{so} (t={thoi_diem_video[j]:g}s)" for so, j in zip(anh_kf, chon)
            ) + " (frames of the video above, NOT separate photos)"
            # Hoi NOI DUNG clip: YOLO khong ke duoc va hay doan nham lop (cho -> gau bong ->
            # nguoi). Bat buoc cho model NHIN cac khung chinh, khong phu thuoc viec
            # supervisor co tu nho goi vision_agent_tool hay khong.
            if video.la_cau_hoi_noi_dung(question):
                from app.agents.supervisor.tools import xem_khung_video

                try:
                    mo_ta_video = xem_khung_video(question, list(anh_kf), run_config)[0]
                except Exception:  # noqa: BLE001 - loi model khong duoc lam hong ca luot hoi
                    __import__("logging").getLogger(__name__).exception("video: model nhin khung hinh that bai")
                    mo_ta_video = ""
                if mo_ta_video and not str(mo_ta_video).lstrip().startswith("ERROR"):
                    message += (
                        "\n[VIDEO CONTENT - what a vision model SAW in the key frames above]\n"
                        f"{mo_ta_video}\n"
                        "This description is already done: do NOT call vision_agent_tool for the video again. "
                        "Reproduce it IN FULL and keep every frame's details (the user asked for details): "
                        "do NOT shorten it into a summary unless the user asked for a summary. Then add the "
                        "per-frame counts. If the description and the counts disagree about an object, "
                        "trust the description.\n"
                        "[END VIDEO CONTENT]"
                    )

        if agent == "vision_agent" and saved_paths:
            # Vision Agent nhan duong dan anh THAT; bi danh IMG<n> chi tool cua supervisor giai duoc.
            message = f"{question}\nImage: " + ", ".join(str(p) for p in saved_paths)
        if agent == "research_agent":
            graph = _get_research_graph()
        elif agent == "vision_agent":
            graph = _get_vision_graph()
        else:
            graph = _get_supervisor_graph()
        # chay_graph = graph.invoke, tru khi dang chay qua /api/ask_stream (stream token).
        inputs = {"messages": lich_su + [{"role": "user", "content": message}]}
        # SSE vẫn giữ kết nối, nhưng chỉ gửi báo cáo hoàn chỉnh trong chế độ papers.
        result = graph.invoke(inputs, config=run_config) if papers else streaming.chay_graph(graph, inputs, run_config)
        answer = _final_answer(result)
        if not answer.strip():
            _ghi_log_tra_loi_rong(result, len(lich_su))
        if not papers and not answer.strip() and lich_su and not _tool_messages(result):
            # Supervisor tra RONG ma chua goi tool nao (chua ton luot Gemini): gan nhu
            # luon la do lich su qua dai. Thu lai MOT lan chi voi luot gan nhat.
            result = streaming.chay_graph(
                graph, {"messages": lich_su[-2:] + [{"role": "user", "content": message}]}, run_config
            )
            answer = _final_answer(result)
        tool_outputs = _collect_tool_outputs(result)
        # Ket qua tool cua agent con (vd detect_and_count_objects) chi co trong tool_sink.
        for ten, noi_dung in tool_sink.items():
            tool_outputs.setdefault(ten, noi_dung)
        if agent == "supervisor":
            agents_used, agent_answers = _extract_agent_trace(result)
        else:
            agents_used, agent_answers = [agent], {}
        nguon_rut = []
        report = {}
        if papers:
            report = report_response(_tool_messages(result), answer, che_do or settings.research_mode)
            answer = report.pop("answer")
            ho_so_moi = [{} for _ in saved_paths]
            if len(saved_paths) == 1 and len(findings) == 1:
                figure = findings[0]
                ho_so_moi[0] = {"subject": figure.title or figure.kind, "topic": "chart",
                                "notes": list(figure.highlights[:3])}
        else:
            answer = bu_danh_sach_nguon(answer, result)
            nguon_rut = kiem_tra_nguon_rut(answer, tool_outputs, result)
        if nguon_rut:
            answer = answer.rstrip() + "\n\n" + CANH_BAO_NGUON_RUT.format(n=len(nguon_rut))
        if not answer.strip():
            # Van rong: khong bao gio de UI hien "(khong co noi dung tra ve)". Agent con
            # da tra loi thi UI van hien phan cua tung agent ben duoi cau bao nay.
            answer = TRA_LOI_RONG

        response: dict = {
            "answer": answer,
            "agents_used": agents_used,
            "selected_agent": agent,
            "selected_model": selected_model,
        }
        if nguon_rut:
            response["canh_bao_nguon"] = nguon_rut
        if "research_agent" in agents_used and settings.research_arch == "topics":
            # Che do THUC SU da dung cho luot nay (de UI hien, va de kiem chung nut chon).
            response["research_mode"] = che_do or settings.research_mode
        if papers:
            response.update(report)
        elif agent_answers:
            response["agent_answers"] = agent_answers
        _extract_vision_extras(tool_outputs, response)
        _research_extras(result, answer, response)
        _so_sanh_extras(result, response)
        if ket_video is not None:
            response["video"] = _video_cho_ui(ket_video, duong_dan_khung, video_duration)
        elif not papers and "compared_images" not in response:
            _bo_sung_khung_yolo(saved_path, question, response)

        warnings = [
            _canh_bao_de_doc(name, text)
            for name, text in tool_outputs.items()
            if text.startswith("ERROR:")
        ]
        if warnings and not papers:
            response["warnings"] = warnings

        ma_luot = (request_id or "").strip()[:80]
        if ma_luot and ma_luot in _LUOT_DA_HUY:
            # Nguoi dung da bam Dung (thuong la de sua cau hoi): khong luu gi ca.
            _LUOT_DA_HUY.pop(ma_luot, None)
            return {"cancelled": True, "answer": ""}

        if luu_lich_su:
            if hoi_thoai is None:
                # Hoi thoai moi: chi tao khi da chac chan co cau tra loi de luu.
                hoi_thoai = store.tao_hoi_thoai(uid, store.dat_tieu_de(question))
                if project_id:
                    store.gan_project(hoi_thoai["id"], project_id)
            cid = hoi_thoai["id"]
            extras_user: dict = {}
            # Dieu vua biet ve anh = cau tra loi cua vision agent trong luot nay.
            ds_so_anh = _ghi_nho_anh(
                cid,
                saved_paths,
                bo_giai,
                ds_anh,
                "" if papers else tool_outputs.get("vision_agent_tool", ""),
                ho_so_moi,
            )
            if saved_paths:
                # image_path / image_no / image_thumb_base64: anh DAU, giu cho tuong
                # thich nguoc (UI cu, lich su cu). Gui nhieu anh: them danh sach
                # image_nos / image_thumbs_base64 de mo lai hoi thoai van thay du anh.
                extras_user["image_path"] = str(saved_paths[0])
                if ds_so_anh:
                    extras_user["image_no"] = ds_so_anh[0]
                    response["image_no"] = ds_so_anh[0]
                anh_nho = [_thumbnail_base64(p) for p in saved_paths]
                if anh_nho[0]:
                    extras_user["image_thumb_base64"] = anh_nho[0]
                if len(saved_paths) > 1:
                    extras_user["image_nos"] = ds_so_anh
                    response["image_nos"] = ds_so_anh
                    extras_user["image_thumbs_base64"] = anh_nho
            if ket_video is not None and response["video"]["thumbs"]:
                extras_user["video_thumb_base64"] = response["video"]["thumbs"][0]
                extras_user["video_duration"] = response["video"]["duration"]
            store.them_tin_nhan(cid, "user", question, extras_user)
            store.them_tin_nhan(
                cid,
                "assistant",
                answer,
                {k: v for k, v in response.items() if k != "answer"},
            )
            response["conversation_id"] = cid
            response["title"] = hoi_thoai["title"]

        return response
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc
    finally:
        if pdf_path:
            pdf_path.unlink(missing_ok=True)


@app.post("/api/ask_stream")
async def ask_supervisor_stream(request: Request, authorization: Optional[str] = Header(None)):
    """Giong HET /api/ask (cung truong form, cung luu lich su) nhung tra ve SSE: chu cua
    supervisor hien dan trong luc chay, cuoi cung la su kien "done" chua response cua /api/ask.
    Xem app/streaming.py. Truong form doc theo chu ky cua ask_supervisor nen them tham so
    moi vao /api/ask thi endpoint nay tu theo."""
    import inspect
    import typing

    from fastapi import params as fa_params

    form = await request.form()
    goi_y = typing.get_type_hints(ask_supervisor)

    async def _sao(f):
        # Chep file vao bo nho: FastAPI co the dong file upload goc truoc khi luong phu doc.
        return UploadFile(file=io.BytesIO(await f.read()), filename=f.filename, headers=f.headers)

    kw: dict = {}
    try:
        papers = settings.app_scope_hop_le() == "papers"
        question = form.get("question")
        attachments = any(hasattr(form.get(k), "filename") for k in ("pdf", "file", "files"))
        if not (isinstance(question, str) and question.strip()) and not (papers and attachments):
            raise HTTPException(422, "Hãy nhập câu hỏi hoặc đính kèm tài liệu.")
        pdf_files = form.getlist("pdf")
        if len(pdf_files) > 1:
            raise HTTPException(400, "Mỗi lần gửi một file PDF nhé.")
        if pdf_files and (getattr(pdf_files[0], "size", 0) or 0) > MAX_PDF_BYTES:
            raise HTTPException(413, "PDF tối đa 15 MB.")
        if papers:
            if form.getlist("video_frames"):
                raise HTTPException(400, "Chế độ tìm bài báo chưa nhận video.")
            images = form.getlist("file") + form.getlist("files")
            if len(images) > 3:
                raise HTTPException(400, "Mỗi lần gửi tối đa 3 hình.")
            if any((getattr(f, "size", 0) or 0) > MAX_UPLOAD_BYTES for f in images):
                raise HTTPException(413, "Mỗi ảnh tối đa 8 MB.")
        for ten, ts in inspect.signature(ask_supervisor).parameters.items():
            mac_dinh = ts.default
            if isinstance(mac_dinh, fa_params.Header):
                kw[ten] = authorization
            elif isinstance(mac_dinh, fa_params.File):
                if typing.get_origin(goi_y.get(ten)) is list:
                    ds = [await _sao(x) for x in form.getlist(ten) if hasattr(x, "filename")]
                    kw[ten] = ds or None
                else:
                    x = form.get(ten)
                    kw[ten] = await _sao(x) if hasattr(x, "filename") else None
            else:
                v = form.get(ten)
                if not isinstance(v, str):
                    if mac_dinh.is_required():
                        raise HTTPException(status_code=422, detail=f"Thiếu trường {ten}.")
                    kw[ten] = mac_dinh.default
                elif isinstance(mac_dinh.default, float):
                    try:
                        kw[ten] = float(v or 0)
                    except ValueError as exc:
                        raise HTTPException(status_code=422, detail=f"Trường {ten} phải là số.") from exc
                else:
                    kw[ten] = v
    finally:
        await form.close()  # da chep het file vao bo nho (hoac loi): dong file tam goc
    return StreamingResponse(
        streaming.chay_va_day(lambda: ask_supervisor(**kw)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/models")
def models_pool():
    """Model pool: thu tu model se thu cho tung vai tro + model dang bi tam cat (het token/qua tai)."""
    from app.core.config import VAI_TRO_MODEL
    from app.core.llm import danh_sach_model
    from app.core.model_pool import trang_thai_nghi

    vai_tro = {}
    for ten in VAI_TRO_MODEL:
        try:
            vai_tro[ten] = danh_sach_model(ten)
        except Exception as exc:  # noqa: BLE001 - chi de hien thi
            vai_tro[ten] = {"error": str(exc)[:200]}
    return {"tu_chuyen": settings.model_fallback, "vai_tro": vai_tro, "dang_nghi": trang_thai_nghi()}


# --------------------------------------------------------------------------- #
# Endpoint - tom tat / viet lai de doc (muc 2 KE_HOACH_NANG_CAP)
# --------------------------------------------------------------------------- #
_CHE_DO_TOM_TAT = {
    "tldr": "Summarize the text below in exactly 3 short bullet points, each starting with '- '.",
    "de_hieu": (
        "Rewrite the text below so a first-year student understands it: short sentences, "
        "simple words, and explain each technical term in brackets the first time it appears."
    ),
    "y_chinh": (
        "Keep ONLY the conclusions and the important numbers, dates and names from the text "
        "below, as bullet points starting with '- '."
    ),
}
_LUAT_TOM_TAT = (
    " Write in the same language as the text (Vietnamese WITH full diacritics if the text is "
    "Vietnamese). Keep citation numbers such as [1] exactly as they are. Do NOT add any "
    "information that is not in the text. Output only the result, no preamble."
)
MAX_KY_TU_TOM_TAT = 8000


@app.post("/api/summarize")
def summarize(
    text: str = Form(..., description="Cau tra loi can tom tat / viet lai"),
    mode: str = Form("tldr", description="tldr | de_hieu | y_chinh"),
):
    """Mot luot LLM vai tro "utility" (model nhe), khong qua supervisor, khong luu DB."""
    if mode not in _CHE_DO_TOM_TAT:
        raise HTTPException(status_code=400, detail=f"mode phai la mot trong {sorted(_CHE_DO_TOM_TAT)}")
    noi_dung = (text or "").strip()[:MAX_KY_TU_TOM_TAT]
    if not noi_dung:
        raise HTTPException(status_code=400, detail="Khong co noi dung de tom tat.")
    try:
        from app.core import llm

        ket_qua = llm.get_llm("utility").invoke(
            [("system", _CHE_DO_TOM_TAT[mode] + _LUAT_TOM_TAT), ("user", noi_dung)]
        )
        return {"mode": mode, "summary": message_text(ket_qua.content).strip()}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc


# --------------------------------------------------------------------------- #
# Luu mot luot "tien ich" (doc tai lieu, so sanh, review) vao lich su - giong deep research
# --------------------------------------------------------------------------- #
def _luu_luot_tien_ich(
    uid: str,
    conversation_id: str,
    project_id: str,
    question: str,
    extras_user: dict,
    response: dict,
    request_id: str,
) -> dict:
    """Co danh tinh -> luu cau hoi + cau tra loi (tao hoi thoai neu chua co). Khach -> khong
    luu. Nguoi dung da bam Dung -> tra {"cancelled": True}, khong luu gi."""
    ma_luot = (request_id or "").strip()[:80]
    if ma_luot and ma_luot in _LUOT_DA_HUY:
        _LUOT_DA_HUY.pop(ma_luot, None)
        return {"cancelled": True, "answer": ""}
    if not uid:
        return response
    if conversation_id:
        hoi_thoai = _bat_buoc_co_hoi_thoai(conversation_id, uid)
    else:
        hoi_thoai = store.tao_hoi_thoai(uid, store.dat_tieu_de(question))
        if project_id and store.lay_project(project_id, uid) is not None:
            store.gan_project(hoi_thoai["id"], project_id)
    cid = hoi_thoai["id"]
    store.them_tin_nhan(cid, "user", question, extras_user)
    store.them_tin_nhan(cid, "assistant", response["answer"], {k: v for k, v in response.items() if k != "answer"})
    response["conversation_id"] = cid
    response["title"] = hoi_thoai["title"]
    return response


# --------------------------------------------------------------------------- #
# Endpoint - doc URL / PDF (muc 8.1 KE_HOACH_NANG_CAP)
# --------------------------------------------------------------------------- #
@app.post("/api/read")
def read_document(
    question: str = Form("", description="Yeu cau kem theo (co the chua luon link). Trong = chi tom tat"),
    url: str = Form("", description="Link bai bao / trang web / file PDF. Trong thi lay link dau tien trong question"),
    file: UploadFile = File(None, description="File PDF (thay cho url)"),
    user_id: str = Form(""),
    conversation_id: str = Form(""),
    project_id: str = Form(""),
    request_id: str = Form(""),
    authorization: Optional[str] = Header(None),
):
    """Doc MOT tai lieu roi tra loi / tom tat tu dung van ban cua no (1 luot model utility).
    Cau hoi co 2-3 link -> doc tung bai roi SO SANH (muc 8.3), van 1 luot model.
    Dong NGUON do code ghi, khong de model chep link."""
    from app import tien_ich_ai

    uid = _danh_tinh_tuy_chon(authorization, user_id)
    if uid and conversation_id:
        _bat_buoc_co_hoi_thoai(conversation_id, uid)  # kiem quyen TRUOC khi tai tai lieu
    co_file = file is not None and bool(file.filename)
    cac_link = [] if co_file else ([url.strip()] if (url or "").strip() else tien_ich_ai.tim_cac_url(question))
    if len(cac_link) > 1:
        return _so_sanh_tai_lieu(
            uid, conversation_id, project_id, question, cac_link, request_id
        )
    link = cac_link[0] if cac_link else None
    if not co_file and not link:
        raise HTTPException(status_code=400, detail="Cần một link (http/https) hoặc một file PDF.")
    yeu_cau = question.replace(link, " ").strip() if link else question.strip()
    try:
        if co_file:
            du_lieu = file.file.read(tien_ich_ai.MAX_BYTES_TAI_LIEU + 1)
            if len(du_lieu) > tien_ich_ai.MAX_BYTES_TAI_LIEU:
                raise tien_ich_ai.LoiTaiLieu("File PDF lớn quá 15MB.")
            if not tien_ich_ai.la_pdf(file.content_type or "", du_lieu):
                raise tien_ich_ai.LoiTaiLieu("Chỉ đọc được file PDF.")
            doc = tien_ich_ai.doc_tai_lieu(pdf_bytes=du_lieu, ten_file=Path(file.filename).name)
        else:
            doc = tien_ich_ai.doc_tai_lieu(url=link)
    except tien_ich_ai.LoiTaiLieu as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - mang chap chon, timeout...
        raise HTTPException(status_code=502, detail=f"Không tải được tài liệu ({type(exc).__name__}).") from exc
    try:
        from app.core import llm

        answer = tien_ich_ai.doc_va_tra_loi(llm.get_llm("utility"), doc, yeu_cau)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc
    nguon = {k: doc[k] for k in ("title", "url", "kind", "pages", "truncated")}
    response = {
        "answer": answer,
        "agents_used": ["doc_tai_lieu"],
        "selected_agent": "doc_tai_lieu",
        "document": nguon,
    }
    cau_hoi_luu = question.strip() or f"Đọc tài liệu: {doc['title']}"
    return _luu_luot_tien_ich(
        uid, conversation_id, project_id, cau_hoi_luu, {"document": nguon}, response, request_id
    )


def _so_sanh_tai_lieu(uid, conversation_id, project_id, question, cac_link, request_id) -> dict:
    """2-3 link -> doc tung bai -> mot luot model lap bang so sanh."""
    from app import tien_ich_ai

    if len(cac_link) > tien_ich_ai.SO_BAI_SO_SANH_TOI_DA:
        raise HTTPException(
            status_code=400, detail=f"So sánh tối đa {tien_ich_ai.SO_BAI_SO_SANH_TOI_DA} bài một lần."
        )
    docs = []
    for i, link in enumerate(cac_link, 1):
        try:
            docs.append(tien_ich_ai.doc_tai_lieu(url=link))
        except tien_ich_ai.LoiTaiLieu as exc:
            raise HTTPException(status_code=400, detail=f"Link {i} ({link}): {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502, detail=f"Không tải được link {i} ({type(exc).__name__})."
            ) from exc
    yeu_cau = question
    for link in cac_link:
        yeu_cau = yeu_cau.replace(link, " ")
    try:
        from app.core import llm

        answer = tien_ich_ai.so_sanh_tai_lieu(llm.get_llm("utility"), docs, yeu_cau.strip())
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc
    nguon = [{k: d[k] for k in ("title", "url", "kind", "pages", "truncated")} for d in docs]
    response = {
        "answer": answer,
        "agents_used": ["doc_tai_lieu"],
        "selected_agent": "doc_tai_lieu",
        "documents": nguon,
    }
    return _luu_luot_tien_ich(
        uid, conversation_id, project_id, question.strip(), {"documents": nguon}, response, request_id
    )


# --------------------------------------------------------------------------- #
# Endpoint - literature review tu nguon da trich trong hoi thoai (muc 8.4)
# --------------------------------------------------------------------------- #
@app.post("/api/review")
def literature_review(
    conversation_id: str = Form(..., description="Hoi thoai can gom nguon"),
    topic: str = Form("", description="Chu de review (trong = tu suy ra tu ghi chu)"),
    user_id: str = Form(""),
    request_id: str = Form(""),
    authorization: Optional[str] = Header(None),
):
    """Gom moi cau tra loi co NGUON trong hoi thoai -> danh so lai trich dan thanh MOT danh
    muc chung (bang code) -> 1 luot model viet bai review -> go trich dan khong co trong danh
    muc -> luu nhu mot luot hoi thoai + file .md tai ve duoc. Can dang nhap (hoi thoai luu)."""
    from app import tien_ich_ai

    uid = _danh_tinh(authorization, user_id)
    _bat_buoc_co_hoi_thoai(conversation_id, uid)
    cac_tra_loi = [
        m["content"]
        for m in store.lay_tin_nhan(conversation_id)
        if m["role"] == "assistant" and not (m.get("extras") or {}).get("review")
    ]
    try:
        from app.core import llm

        kq = tien_ich_ai.viet_literature_review(llm.get_llm("utility"), cac_tra_loi, topic)
    except tien_ich_ai.LoiTaiLieu as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc
    tieu_de = topic.strip() or "Literature review"
    markdown = f"# {tieu_de}\n\n{kq['markdown']}\n"
    response = {
        "answer": kq["markdown"],
        "agents_used": ["doc_tai_lieu"],
        "selected_agent": "literature_review",
        "review": True,
        "markdown": markdown,
        "filename": "literature-review-" + time.strftime("%Y%m%d-%H%M") + ".md",
        "so_nguon": kq["so_nguon"],
    }
    if kq["trich_dan_bi_go"]:
        response["warnings"] = [
            f"Đã gỡ {kq['trich_dan_bi_go']} trích dẫn không có trong danh mục nguồn (model tự thêm)."
        ]
    cau_hoi = "Xuất literature review" + (f": {topic.strip()}" if topic.strip() else "")
    return _luu_luot_tien_ich(
        uid, conversation_id, "", cau_hoi, {"review": True}, response, request_id
    )


# --------------------------------------------------------------------------- #
# Endpoint - goi y cau hoi tiep theo (muc 8.2 KE_HOACH_NANG_CAP)
# --------------------------------------------------------------------------- #
@app.post("/api/suggest")
def suggest(
    question: str = Form("", description="Cau hoi cua nguoi dung o luot vua xong"),
    answer: str = Form(..., description="Cau tra loi vua hien tren UI"),
):
    """2-3 cau hoi goi y (mot luot model utility). Khong luu DB, loi thi UI chi an nut di."""
    if not (answer or "").strip():
        raise HTTPException(status_code=400, detail="Khong co cau tra loi de goi y.")
    try:
        from app import tien_ich_ai
        from app.core import llm

        return {"suggestions": tien_ich_ai.goi_y_cau_hoi(llm.get_llm("utility"), question, answer)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_loi_ro_rang(exc)) from exc


# --------------------------------------------------------------------------- #
# Model YOLO cho trinh duyet (video: o vuong bam theo vat khi phat)
# --------------------------------------------------------------------------- #
# Trinh duyet tu chay CHINH file yolo11n.onnx bang onnxruntime-web: o vuong bam theo
# vat khi video dang phat ma server khong ton them CPU/RAM nao (Render Free 512MB).
def _file_model_onnx() -> Optional[Path]:
    goc = Path(__file__).resolve().parent.parent
    for ung_vien in (Path(settings.yolo_weights), goc / settings.yolo_weights, goc / "yolo11n.onnx"):
        if ung_vien.suffix.lower() == ".onnx" and ung_vien.is_file():
            return ung_vien
    return None


@app.get("/api/model/yolo.onnx", include_in_schema=False)
def tai_model_yolo():
    tep = _file_model_onnx()
    if tep is None:
        raise HTTPException(status_code=404, detail="Chua co file yolo11n.onnx tren server.")
    return FileResponse(tep, media_type="application/octet-stream",
                        headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/model/info")
def thong_tin_model():
    """Ten 80 lop (dung thu tu trong model) + ten tieng Viet + co anh dau vao."""
    tep = _file_model_onnx()
    if tep is None:
        raise HTTPException(status_code=404, detail="Chua co file yolo11n.onnx tren server.")
    from app.agents.vision_agent.labels import COCO_VI
    from app.agents.vision_agent.onnx_detector import _nap_phien

    _phien, ten_lop, canh = _nap_phien(str(tep))
    names = [ten_lop[i] for i in sorted(ten_lop)]
    return {"names": names, "imgsz": canh, "ten_viet": {n: COCO_VI.get(n, n) for n in names},
            "conf": settings.yolo_conf, "iou": settings.yolo_iou}


# --------------------------------------------------------------------------- #
# Web UI - de FastAPI phuc vu luon trang web
# --------------------------------------------------------------------------- #
# Mot dia chi duy nhat cho ca API lan giao dien: gui mot link la ca lop vao test
# duoc, va vi cung origin nen khong con chuyen trinh duyet chan CORS.
@app.get("/", include_in_schema=False)
def trang_chu():
    trang = WEB_DIR / "UI_style.html"
    if not trang.is_file():
        raise HTTPException(status_code=404, detail="Chua co web/UI_style.html")
    return FileResponse(trang)
