"""Tools bọc các sub-agents (Research & Vision) để Supervisor gọi trực tiếp."""

from __future__ import annotations

import inspect
import logging
import re
import threading
import time
from typing import Any, Optional, Tuple

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from app.agents.research_agent.agent import build_research_agent
from app.agents.supervisor.budget import budget_from_config
from app.agents.vision_agent.agent import build_vision_agent
from app.agents.vision_agent.image_utils import extract_image_ref
from app.agents.vision_agent.tools import can_dem_vat_the, tra_loi_truc_tiep
from app.agents.vision_agent.labels import dung_cau_hoi
from app.agents.vision_agent.topics import chon_chu_de, dung_chu_de, khong_dau
from app.core.contracts import tool_error

_LOG = logging.getLogger(__name__)
# Nhiều yêu cầu cùng tới lúc server vừa khởi động có thể cùng thấy cache rỗng và dựng
# trùng agent con (tốn thời gian, tốn RAM). Khoá này cho đúng một luồng dựng.
_KHOA_CACHE = threading.Lock()

# Bí danh ảnh trong bộ nhớ hội thoại: "IMG3" (xem app/image_memory.py). Tầng web
# liệt kê ảnh cho supervisor bằng mã này thay vì đường dẫn file dài, rồi đưa một
# hàm đổi mã -> file qua config["configurable"]["image_resolver"].
_BI_DANH_RE = re.compile(r"\bIMG[\s_#-]?(\d{1,3})\b", re.IGNORECASE)
# Supervisor đôi khi chỉ truyền "3", "#3" hay "Ảnh 3" vào image_path.
_CHI_SO_RE = re.compile(
    r"^\s*(?:image|ảnh|anh|hình|hinh)?\s*#?\s*(\d{1,3})\s*$", re.IGNORECASE
)

# Quản lý Singleton instance để tránh rebuild agent mỗi lần gọi tool
_research_agent_instance = None
_vision_agent_instance = None
# research_mode (eco/standard/full) -> research lead dựng với SearchProfile đó. Profile
# được đọc lúc DỰNG agent, nên mỗi chế độ cần một bản riêng (tối đa 3 bản).
_research_agent_theo_che_do: dict = {}


def get_research_agent(mode: Optional[str] = None):
    """Tái sử dụng instance của Research Agent.

    mode (eco/standard/full, từ nút chọn trên UI) chỉ có tác dụng khi RESEARCH_ARCH=topics;
    không truyền hoặc đang chạy "single" thì dùng bản mặc định như cũ.
    """
    global _research_agent_instance
    from app.core import config as app_config

    if mode and app_config.settings.research_arch_hop_le() == "topics":
        with _KHOA_CACHE:
            if mode not in _research_agent_theo_che_do:
                from app.agents.research_agent.lead import build_research_lead
                from app.agents.research_agent.profiles import get_profile

                _research_agent_theo_che_do[mode] = build_research_lead(profile=get_profile(mode))
            return _research_agent_theo_che_do[mode]
    with _KHOA_CACHE:
        if _research_agent_instance is None:
            _research_agent_instance = build_research_agent()
        return _research_agent_instance


def get_vision_agent():
    """Tái sử dụng instance của Vision Agent."""
    global _vision_agent_instance
    with _KHOA_CACHE:
        if _vision_agent_instance is None:
            _vision_agent_instance = build_vision_agent()
        return _vision_agent_instance


def reset_sub_agent_instances():
    """Reset lại các singleton instances (dùng cho pytest/mocking)."""
    global _research_agent_instance, _vision_agent_instance
    _research_agent_instance = None
    _vision_agent_instance = None
    _research_agent_theo_che_do.clear()


# Lỗi TẠM THỜI (mạng chập chờn, nhà cung cấp quá tải): thử lại đúng MỘT lần. So theo TÊN lớp
# để không phải import SDK của từng nhà cung cấp (google, openai, groq, httpx...).
_TRANSIENT_ERROR_NAMES = frozenset({
    "TimeoutError", "ConnectionError", "ConnectionResetError", "ConnectTimeout", "ReadTimeout",
    "APITimeoutError", "APIConnectionError", "RateLimitError", "ResourceExhausted",
    "ServiceUnavailable", "InternalServerError", "DeadlineExceeded",
})
_RETRY_BACKOFF_SECONDS = 0.1

# Khoá nội bộ của LangGraph trong configurable (scratchpad, checkpoint của graph CHA). Đưa
# chúng xuống graph con sẽ làm graph con tưởng mình là một node của graph cha -> bỏ đi.
_KHOA_NOI_BO_PREFIX = ("__pregel_", "checkpoint_")
_KHOA_CAU_HINH_TRUYEN = ("recursion_limit", "callbacks", "tags", "metadata", "max_concurrency")


def _la_loi_tam_thoi(exc: BaseException) -> bool:
    return any(lop.__name__ in _TRANSIENT_ERROR_NAMES for lop in type(exc).__mro__)


def _config_cho_agent_con(config: Optional[dict]) -> Optional[dict]:
    """Config của lượt supervisor -> config cho graph con.

    Giữ recursion_limit, callbacks, metadata và configurable của NGƯỜI DÙNG (ngân sách,
    tool_sink, image_resolver, research_mode...), bỏ khoá nội bộ của LangGraph.
    """
    if not config:
        return None
    con = {k: config[k] for k in _KHOA_CAU_HINH_TRUYEN if config.get(k) is not None}
    configurable = config.get("configurable")
    if isinstance(configurable, dict):
        con["configurable"] = {
            k: v for k, v in configurable.items() if not str(k).startswith(_KHOA_NOI_BO_PREFIX)
        }
    return con


def _nhan_config(agent) -> bool:
    """Agent có nhận tham số config không (graph thật: có; agent giả kiểu cũ: có thể không)."""
    try:
        tham_so = inspect.signature(agent.invoke).parameters
    except (TypeError, ValueError):
        return True
    return "config" in tham_so or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in tham_so.values()
    )


def _invoke_agent(agent, state: dict, config: Optional[dict]):
    if config is not None and _nhan_config(agent):
        return agent.invoke(state, config=config)
    return agent.invoke(state)


def _loi_agent(code: str, agent_name: str, message: str) -> str:
    return tool_error(code, f"agent={agent_name}: {message}")


def _giu_ngan_sach(agent_name: str, config: Optional[dict]) -> Optional[str]:
    """Xin một lượt gọi agent con từ CallBudget của lượt này. None = được phép."""
    allowed, reason, agent_calls, total_calls = budget_from_config(config).reserve(agent_name)
    if allowed:
        return None
    if reason == "agent":
        return _loi_agent(
            "CALL_BUDGET_AGENT_LIMIT", agent_name,
            f"already called {agent_calls} times this turn. Do NOT call it again; "
            "answer from the information you already have.",
        )
    return _loi_agent(
        "CALL_BUDGET_TOTAL_LIMIT", agent_name,
        f"the turn already used {total_calls} sub-agent calls. Do NOT call any agent "
        "again; answer from the information you already have.",
    )


def _chay_agent_con(agent, query: str, config: Optional[dict] = None, agent_name: Optional[str] = None,
                    da_giu_ngan_sach: bool = False):
    """Chạy agent con, trả (câu trả lời cuối, artifact cho web UI).

    Đây là nơi DUY NHẤT supervisor chạm vào agent con, nên mọi lớp bảo vệ nằm ở đây:
    kiểm tra agent hợp lệ -> xin ngân sách (CallBudget) -> gọi kèm config của lượt cha
    (thử lại 1 lần nếu lỗi tạm thời) -> kiểm tra state trả về -> gom artifact. Lỗi KHÔNG
    raise mà trả chuỗi "ERROR: ..." có cấu trúc (IF-05) để supervisor tự xử lý.

    artifact KHÔNG gửi cho LLM của supervisor (response_format="content_and_artifact"),
    chỉ nằm trong ToolMessage.artifact để app/api.py đọc: kết quả tool bên trong
    agent con (ảnh khoanh vùng của YOLO...), các agent chủ đề đã chạy, bằng chứng.
    Không có lớp này thì supervisor-as-tool "nuốt" hết, UI chỉ thấy câu trả lời trần.
    """
    from langchain_core.messages import ToolMessage

    from app.core.pretty import message_text

    ten = agent_name or getattr(agent, "name", None) or "sub_agent"
    if not callable(getattr(agent, "invoke", None)):
        return _loi_agent("SUB_AGENT_INVALID", ten, "object has no invoke() method."), {}

    if not da_giu_ngan_sach:   # vision_tool đã xin lượt từ đầu (tính cả các đường tắt)
        het_luot = _giu_ngan_sach(ten, config)
        if het_luot:
            return het_luot, {}

    config_con = _config_cho_agent_con(config)
    result = None
    for lan in range(2):
        try:
            result = _invoke_agent(agent, {"messages": [("user", query)]}, config_con)
            break
        except Exception as exc:  # noqa: BLE001 - đổi mọi lỗi agent con thành chuỗi lỗi
            if lan == 0 and _la_loi_tam_thoi(exc):
                time.sleep(_RETRY_BACKOFF_SECONDS)
                continue
            return _loi_agent("SUB_AGENT_ERROR", ten, f"{type(exc).__name__}: {exc}"[:500]), {}

    chuyen_ket_qua_tool_con(result, config)
    messages = result.get("messages") if isinstance(result, dict) else None
    if not messages:
        return _loi_agent(
            "SUB_AGENT_EMPTY_STATE", ten, "the agent returned no messages."
        ), {}
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    topics, bang_chung = [], []
    for m in tool_msgs:
        a = m.artifact if isinstance(m.artifact, dict) else {}
        if "topic" in a:  # agent chủ đề của research lead (RESEARCH_ARCH=topics)
            topics.append({
                "topic": a["topic"], "status": a.get("status"), "sub_question": a.get("sub_question", ""),
                "usage": a.get("usage", {}), "removed": (a.get("grounding_report") or {}).get("removed", 0),
            })
            bang_chung.append(a.get("evidence_text") or "")
        else:
            bang_chung.append(message_text(m.content))
    artifact = {
        "tool_outputs": {m.name: message_text(m.content) for m in tool_msgs if m.name},
        "topics": topics,
        "evidence": "\n".join(bang_chung),
        "grounding": (getattr(messages[-1], "response_metadata", None) or {}).get("grounding"),
    }
    return message_text(messages[-1].content), artifact


def so_bi_danh(query: str, image_path: Optional[str]) -> Optional[int]:
    """Số thứ tự ảnh nếu supervisor gọi ảnh bằng bí danh (IMG3, "3", "#3"...)."""
    if image_path:
        khop = _BI_DANH_RE.search(image_path) or _CHI_SO_RE.match(image_path)
    else:
        khop = _BI_DANH_RE.search(query or "")
    return int(khop.group(1)) if khop else None


_SO_SANH_SO_LUONG_RE = re.compile(
    r"\b(?:nhieu|it|dong)\b.*\bhon\b|\bbang nhau\b|\bchenh\b|\bmore\b|\bfewer\b|\bless\b"
)


# Câu hỏi có ý SO SÁNH / liên hệ các ảnh với nhau (viết không dấu). Gửi nhiều ảnh
# KHÔNG đồng nghĩa với so sánh: không có ý này thì trả lời từng ảnh riêng.
_SO_SANH_RE = re.compile(
    r"\b(?:so sanh|doi chieu|khac (?:gi|nhau|biet|nhu the nao|o diem nao|cho nao)|"
    r"diem khac|giong (?:nhau|khong|gi|nhu)|co giong|giong .* khong|cung (?:loai|mot|giong|loai)|"
    r"(?:anh|tam|buc) nao\b|ca hai|hai anh nay|cac anh nay deu|"
    r"compare|comparison|difference|differ|same|similar|which (?:image|one|photo))\b"
)


def la_cau_so_sanh(query: str) -> bool:
    """Câu hỏi có muốn so sánh / liên hệ các ảnh không (đếm "nhiều hơn" cũng tính)."""
    chuan = khong_dau(query or "")
    return bool(_SO_SANH_RE.search(chuan) or _SO_SANH_SO_LUONG_RE.search(chuan))


def tra_loi_tung_anh(query: str, ds_so: list, config: Optional[dict]):
    """Nhiều ảnh nhưng câu hỏi KHÔNG đòi so sánh: hỏi từng ảnh riêng, ghép theo nhãn.

    Mỗi ảnh đi đúng đường một ảnh như bình thường (đường nhanh / YOLO / Gemini).
    Không trả artifact khung vật thể: giao diện chỉ vẽ khung khi có MỘT ảnh.
    """
    from app.agents.vision_agent.tools import SO_ANH_SO_SANH_TOI_DA

    phan = []
    for so in ds_so[:SO_ANH_SO_SANH_TOI_DA]:
        ket = vision_tool.func(query, f"IMG{so}", config=config)
        noi_dung = ket[0] if isinstance(ket, tuple) else ket
        phan.append(f"**Ảnh {so}:** {noi_dung}")
    return "\n\n".join(phan), {"per_image": ds_so[:SO_ANH_SO_SANH_TOI_DA]}


# Số bí danh dành cho khung hình chính của video (app/api.py đặt IMG901, IMG902...).
SO_KHUNG_VIDEO_DAU = 901


def xem_khung_video(query: str, ds_so: list, config: Optional[dict]):
    """Nhóm C-7: một lượt model nhìn TẤT CẢ khung của video, theo thứ tự thời gian.

    Mặc định kể CHI TIẾT từng khung (VIDEO_DETAIL_SYSTEM_PROMPT); chỉ khi người dùng xin
    "tóm tắt / ngắn gọn" mới dùng bản ngắn. Giờ của từng khung (nếu api.py có đặt
    `video_times`) được ghi vào nhãn khung để câu trả lời nêu đúng thời điểm.
    """
    from app.agents.vision_agent.prompts import VIDEO_DETAIL_SYSTEM_PROMPT, VIDEO_FRAMES_SYSTEM_PROMPT
    from app.agents.vision_agent.tools import tra_loi_nhieu_anh
    from app.agents.vision_agent.video import SO_KHUNG_TOI_DA, _giay, muon_ngan_gon

    cfg = (config or {}).get("configurable") or {}
    giai = cfg.get("image_resolver")
    gio = cfg.get("video_times") or {}
    anh = []
    for i, so in enumerate(sorted(ds_so)):
        duong_dan = giai(so) if giai is not None else None
        if not duong_dan:
            return tool_error("IMAGE_NOT_IN_MEMORY", f"Video keyframe IMG{so} is not available."), {}
        t = gio.get(so)
        anh.append((f"{i + 1} (t={_giay(float(t))})" if t is not None else i + 1, duong_dan))
    prompt = VIDEO_FRAMES_SYSTEM_PROMPT if muon_ngan_gon(query) else VIDEO_DETAIL_SYSTEM_PROMPT
    tra_loi = tra_loi_nhieu_anh(
        anh, query, system_prompt=prompt, tien_to="Khung", toi_da=SO_KHUNG_TOI_DA
    )
    return tra_loi, {}


def cac_bi_danh(query: str, image_path: Optional[str]) -> list:
    """Mọi số ảnh được nhắc tới (giữ thứ tự, bỏ trùng): "IMG1,IMG3", "1, 3", "IMG1 và IMG3".

    Lấy cả trong image_path lẫn query, vì supervisor đôi khi để một mã ở image_path
    và mã kia trong câu hỏi ("so sánh với IMG3").
    """
    so: list = []
    for phan in re.split(r"[,;|&]|\bva\b|\bvà\b|\band\b", image_path or ""):
        khop = _BI_DANH_RE.search(phan) or _CHI_SO_RE.match(phan)
        if khop:
            so.append(int(khop.group(1)))
    so += [int(k.group(1)) for k in _BI_DANH_RE.finditer(query or "")]
    return list(dict.fromkeys(so))


def so_sanh_nhieu_anh(query: str, ds_so: list, config: Optional[dict]):
    """Hướng 6: so sánh 2-5 ảnh trong MỘT lượt model (thay vì gọi riêng từng ảnh rồi ghép).

    Câu hỏi đếm ("ảnh nào nhiều chó hơn") thì đếm từng ảnh bằng YOLO trước (miễn phí)
    rồi đưa số đếm cho model, vì model nhìn ảnh đếm không đáng tin bằng YOLO.
    Trả (câu trả lời, artifact) như các tool content_and_artifact khác.
    """
    from app.agents.vision_agent.labels import loc_theo_lop, lop_tu_cau_hoi
    from app.agents.vision_agent.tools import (
        SO_ANH_SO_SANH_TOI_DA,
        default_detector,
        parse_yolo_results,
        tra_loi_nhieu_anh,
    )

    giai = ((config or {}).get("configurable") or {}).get("image_resolver")
    if giai is None:
        return tool_error(
            "NO_IMAGE_MEMORY",
            "Comparing images needs the conversation image memory (IMG ids); "
            "ask the user to send the images in one conversation.",
        ), {}
    ds_so = ds_so[:SO_ANH_SO_SANH_TOI_DA]
    anh = []
    for so in ds_so:
        duong_dan = giai(so)
        if not duong_dan:
            return tool_error(
                "IMAGE_NOT_IN_MEMORY",
                f"IMG{so} is not available any more. Use only ids listed in IMAGE MEMORY.",
            ), {}
        anh.append((so, duong_dan))

    so_dem = None
    loai = lop_tu_cau_hoi(query)
    # Câu so sánh số lượng ("ảnh nào nhiều chó hơn") không có chữ "bao nhiêu/đếm" nhưng
    # vẫn là câu đếm.
    so_luong = bool(loai) and bool(_SO_SANH_SO_LUONG_RE.search(khong_dau(query)))
    if can_dem_vat_the(query) or so_luong:
        try:
            so_dem = {
                so: loc_theo_lop(parse_yolo_results(default_detector(p)), loai)["counting"]
                for so, p in anh
            }
        except Exception:  # noqa: BLE001 - thiếu YOLO: vẫn so sánh được, chỉ không có số đếm
            so_dem = None

    # Chủ đề: câu hỏi chỉ thẳng tới chủ đề nào thì dùng; không thì chỉ dùng chủ đề của
    # ảnh khi MỌI ảnh cùng một chủ đề (ảnh chó so với ảnh món ăn thì để "chung").
    chu_de = None
    from app.core import config as app_config

    if app_config.settings.vision_topics:
        cua_anh = {giai.chu_de(so) if hasattr(giai, "chu_de") else None for so in ds_so}
        chu_de = chon_chu_de(query, cua_anh.pop() if len(cua_anh) == 1 else None)
    with dung_chu_de(chu_de):
        tra_loi = tra_loi_nhieu_anh(anh, query, so_dem=so_dem)
    if tra_loi.startswith("ERROR:"):
        return tra_loi, {}
    return tra_loi, {"compared_images": ds_so, "counts_per_image": so_dem or {}}


def chon_chu_de_cho_anh(query: str, so_anh: Optional[int], config: Optional[dict]) -> Optional[str]:
    """Chủ đề cho lượt nhìn ảnh này; None khi VISION_TOPICS tắt (hành vi như cũ)."""
    from app.core import config as app_config

    if not app_config.settings.vision_topics:
        return None
    giai = ((config or {}).get("configurable") or {}).get("image_resolver")
    chu_de_anh = None
    if so_anh is not None and giai is not None and hasattr(giai, "chu_de"):
        chu_de_anh = giai.chu_de(so_anh)
    return chon_chu_de(query, chu_de_anh)


def chuyen_ket_qua_tool_con(result: Any, config: Optional[dict]) -> None:
    """Đưa kết quả các tool BÊN TRONG agent con ra ngoài cho tầng web.

    Supervisor chỉ thấy câu trả lời cuối của `vision_agent_tool`; kết quả thô của
    `detect_and_count_objects` (số đếm, khung, ảnh khoanh vùng) và lỗi của tool con
    (vd YOLO chưa cài) nằm trong tin nhắn của agent con và bị mất. Tầng web đưa vào
    `config["configurable"]["tool_sink"]` một dict; ở đây ghi vào đó theo tên tool.
    Không có dict (CLI, test cũ) thì không làm gì. Gọi cùng một tool nhiều lần: giữ lần
    sau cùng.
    """
    kho = ((config or {}).get("configurable") or {}).get("tool_sink")
    if kho is None or not isinstance(result, dict):
        return
    for tin in result.get("messages") or []:
        ten = getattr(tin, "name", None)
        if getattr(tin, "type", None) == "tool" and ten:
            noi_dung = getattr(tin, "content", "")
            kho[ten] = noi_dung if isinstance(noi_dung, str) else str(noi_dung)


def thu_tra_loi_truc_tiep(query: str, image_path: Optional[str]) -> Optional[str]:
    """Thử trả lời bằng MỘT lượt model nhìn ảnh. None = hãy đi đường agent cũ.

    Đi đường cũ khi: VISION_DIRECT tắt, câu hỏi cần đếm / phát hiện vật thể (phải
    qua YOLO), không tìm được ảnh, hoặc lượt gọi model lỗi. Hàm KHÔNG raise: đường
    nhanh chỉ là phần tăng tốc, không được làm hỏng câu trả lời đang có.
    """
    from app.core import config as app_config

    if not app_config.settings.vision_direct or can_dem_vat_the(query):
        return None
    try:
        ref = image_path or extract_image_ref(query)
        if not ref:
            return None
        cau_hoi = query.replace(ref, "").strip() or query
        ket_qua = tra_loi_truc_tiep(ref, cau_hoi)
    except Exception as exc:  # noqa: BLE001 - đường nhanh hỏng thì đi đường agent, nhưng phải để lại dấu vết
        _LOG.warning("vision: duong tra loi nhanh loi (%s: %s), chuyen sang vision agent",
                     type(exc).__name__, str(exc)[:200])
        return None
    return None if ket_qua.startswith("ERROR:") else ket_qua


def thu_dem_bang_gemini(query: str, image_path: Optional[str], config: Optional[dict]) -> Optional[str]:
    """Hướng 4, đường tắt: câu đếm vật NGOÀI 80 loại COCO ("có mấy quả xoài").

    Gọi thẳng tool đếm (bên trong nó gọi Gemini MỘT lượt) thay vì chạy vision agent
    ReAct (thêm 2 lượt model chỉ để quyết định gọi tool). Kết quả thô được ghi vào
    tool_sink như khi agent tự gọi, để web UI vẽ khung. None = không phải loại câu này.
    """
    from app.agents.vision_agent.gemini_detect import can_dung_gemini, tra_loi_tu_payload
    from app.agents.vision_agent.tools import make_detect_and_count_tool

    if not can_dem_vat_the(query) or not can_dung_gemini(query):
        return None
    ref = image_path or extract_image_ref(query)
    if not ref:
        return None
    ket = make_detect_and_count_tool().invoke({"text": ref})
    kho = ((config or {}).get("configurable") or {}).get("tool_sink")
    if kho is not None:
        kho["detect_and_count_objects"] = ket
    if ket.startswith("ERROR:"):
        return ket
    import json

    payload = json.loads(ket)
    if payload.get("source") == "gemini":
        return tra_loi_tu_payload(payload)
    # Gemini lỗi, YOLO đếm loại gốc: đưa nguyên số đếm + ghi chú cho supervisor diễn đạt.
    return json.dumps(
        {k: payload[k] for k in ("counting", "labels_vi", "note") if k in payload}, ensure_ascii=False
    )


def giai_bi_danh_anh(
    query: str, image_path: Optional[str], config: Optional[dict]
) -> Tuple[Optional[str], Optional[str]]:
    """Đổi bí danh ảnh (IMG3) thành đường dẫn file thật.

    Trả (image_path, lỗi). Không có hàm đổi trong config (CLI, khách vãng lai),
    hoặc supervisor truyền thẳng đường dẫn/URL thật -> trả nguyên image_path,
    hành vi y như trước khi có bộ nhớ ảnh.
    """
    giai = ((config or {}).get("configurable") or {}).get("image_resolver")
    if giai is None:
        return image_path, None

    so = so_bi_danh(query, image_path)
    if so is None:
        return image_path, None

    duong_dan = giai(so)
    if not duong_dan:
        return None, tool_error(
            "IMAGE_NOT_IN_MEMORY",
            f"IMG{so} is not available any more (unknown id, or the stored file is gone). "
            "Use only ids listed in IMAGE MEMORY, or ask the user to send the image again.",
        )
    return duong_dan, None


@tool("research_agent_tool", response_format="content_and_artifact")
def research_tool(query: str, config: RunnableConfig = None):
    """Use for ANY information question: scientific papers (arXiv, OpenAlex...), explanations
    of concepts (Wikipedia), and recent news, interviews or events (news search).
    Input should be a clear, self-contained question.
    """
    mode = ((config or {}).get("configurable") or {}).get("research_mode")
    return _chay_agent_con(get_research_agent(mode), query, config, agent_name="research_agent")


@tool("vision_agent_tool", response_format="content_and_artifact")
def vision_tool(
    query: str, image_path: Optional[str] = None, config: RunnableConfig = None
):
    """Useful for analyzing images, object detection/counting with YOLO, or visual description.
    Input should be a clear query describing what to analyze or detect.
    `image_path` is the image to look at: an id from IMAGE MEMORY such as "IMG3",
    or a file path / URL exactly as the user gave it. One image per call, EXCEPT when
    the user asks to COMPARE 2-5 remembered images: then pass all their ids in one
    call, comma-separated, e.g. image_path="IMG1,IMG3".
    """
    # Mọi đường đi của công cụ ảnh (kể cả các đường tắt gọi thẳng model) đều tốn lượt LLM,
    # nên xin MỘT lượt CallBudget ngay từ đầu thay vì chỉ khi chạy vision agent đầy đủ.
    het_luot = _giu_ngan_sach("vision_agent", config)
    if het_luot:
        return het_luot, {}

    # Nhiều ảnh: CHỈ so sánh khi câu hỏi có ý so sánh; không thì trả lời từng ảnh riêng.
    ds_so = cac_bi_danh(query, image_path)
    # Khung hình chính của video (IMG901+): xem cùng lúc như MỘT cảnh theo thời gian.
    if ds_so and all(so >= SO_KHUNG_VIDEO_DAU for so in ds_so):
        return xem_khung_video(query, ds_so, config)
    if len(ds_so) >= 2:
        # Xét câu hỏi GỐC của người dùng (supervisor có thể tự viết lại thành "so sánh"
        # dù người dùng không hề hỏi vậy). Không có câu gốc (CLI, test cũ) -> xét query.
        cau_goc = ((config or {}).get("configurable") or {}).get("user_question") or query
        if la_cau_so_sanh(cau_goc):
            return so_sanh_nhieu_anh(query, ds_so, config)
        # Hỏi từng ảnh bằng chính câu của người dùng (không phải câu supervisor viết lại).
        return tra_loi_tung_anh(cau_goc, ds_so, config)

    so_anh = so_bi_danh(query, image_path)
    image_path, loi = giai_bi_danh_anh(query, image_path, config)
    if loi:
        return loi, {}

    # Ghép image_path vào query nếu Supervisor truyền riêng biệt
    full_query = query
    if image_path and image_path not in query:
        full_query = f"{query} Image: {image_path}"

    # Chủ đề ảnh: lời dặn riêng cho lượt nhìn ảnh (xem topics.py). Không có chủ đề
    # trong hồ sơ (khách vãng lai, ảnh cũ) thì chỉ dựa vào câu hỏi, rồi đến "chung".
    # dung_cau_hoi: để detect_and_count_objects chỉ trả loại vật thể mà câu hỏi nhắm tới.
    with dung_chu_de(chon_chu_de_cho_anh(query, so_anh, config)), dung_cau_hoi(query):
        # Hướng 4: đếm vật ngoài 80 loại COCO bằng Gemini, một lượt.
        dem_gemini = thu_dem_bang_gemini(query, image_path, config)
        if dem_gemini is not None:
            return dem_gemini, {}
        # Đường nhanh: một lượt model nhìn ảnh và trả lời luôn (xem VISION_DIRECT).
        nhanh = thu_tra_loi_truc_tiep(query, image_path)
        if nhanh is not None:
            return nhanh, {}
        return _chay_agent_con(get_vision_agent(), full_query, config, agent_name="vision_agent",
                               da_giu_ngan_sach=True)


def make_sub_agent_tool(agent: Any) -> BaseTool:
    """Bọc động một agent (LangGraph CompiledGraph hoặc object) thành một LangChain Tool hợp lệ.
    
    Phục vụ cho việc test contract cũ và hỗ trợ truyền `agents=[...]` vào build_supervisor.
    """
    if isinstance(agent, BaseTool):
        return agent

    agent_name = getattr(agent, "name", None) or getattr(agent, "__name__", "sub_agent")
    tool_name = f"{agent_name}_tool" if not agent_name.endswith("_tool") else agent_name

    @tool(tool_name)
    def dynamic_sub_agent_tool(query: str, config: RunnableConfig = None) -> str:
        """Forward query to the sub-agent and return the final response text."""
        return _chay_agent_con(agent, query, config, agent_name=agent_name)[0]

    return dynamic_sub_agent_tool


# Tập hợp danh sách các tools mặc định cho Supervisor
SUPERVISOR_TOOLS = [research_tool, vision_tool]