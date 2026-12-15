"""Tool của Vision Agent: image_describer + detect_and_count_objects.

Cả hai tool đều nhận đúng một tham số `text` (câu hỏi tự do có chứa đường dẫn/URL
ảnh) và trả về `str`, đúng hợp đồng ở app/contracts.py.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, Callable, List, Optional

from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.contracts import tool_error
from app.agents.vision_agent.prompts import (
    COMPARE_SYSTEM_PROMPT,
    DIRECT_ANSWER_SYSTEM_PROMPT,
    IMAGE_DESCRIBER_SYSTEM_PROMPT,
)
from app.agents.vision_agent.image_utils import draw_detections, encode_image, extract_image_ref
from app.agents.vision_agent.labels import (
    cau_hoi_hien_tai,
    loc_theo_lop,
    lop_dang_loc,
    lop_tu_cau_hoi,
    nhan_viet,
    ten_viet,
    tong_theo_nhom,
)
from app.agents.vision_agent.topics import khong_dau, loi_dan_hien_tai


class ImageToolInput(BaseModel):
    text: str = Field(
        description="Path or URL to the image (PNG/JPG/JPEG/WEBP), optionally inside a sentence."
    )


class ImageDescription(BaseModel):
    image_description: str = Field(description="Detailed description of the image")


def _message_content_text(result: Any) -> str:
    content = getattr(result, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()
    return str(content).strip() if content else ""


# --------------------------------------------------------------------------- #
# Tool 1: image_describer
# --------------------------------------------------------------------------- #
def describe_image(image_path_or_url: str, vision_llm) -> str:
    """Gửi ảnh (base64) kèm system prompt tới vision LLM, nhận mô tả có cấu trúc."""
    from langchain_core.messages import HumanMessage, SystemMessage

    b64, mime = encode_image(image_path_or_url, get_mime_type=True)
    if not b64 or not mime:
        return tool_error(
            "IMAGE_UNREADABLE",
            f"Không đọc được ảnh từ {image_path_or_url!r} "
            "(sai đường dẫn, URL hỏng, hoặc không phải file ảnh).",
        )

    image_url: dict = {"url": f"data:{mime};base64,{b64}"}
    # `detail` là tham số riêng của OpenAI. Một số endpoint tương thích (Gemini,
    # Groq...) không hiểu nó — để VISION_DETAIL rỗng trong .env là bỏ hẳn trường này.
    if settings.vision_detail:
        image_url["detail"] = settings.vision_detail

    # Chủ đề ảnh (topics.py): thêm lời dặn riêng vào system prompt của CHÍNH lượt
    # nhìn ảnh này, không tốn thêm lượt gọi. Không có chủ đề -> prompt như cũ.
    loi_dan = loi_dan_hien_tai()
    system_prompt = (
        f"{IMAGE_DESCRIBER_SYSTEM_PROMPT}\n\n{loi_dan}" if loi_dan else IMAGE_DESCRIBER_SYSTEM_PROMPT
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                {"type": "text", "text": "Describe the following image for me:"},
                {"type": "image_url", "image_url": image_url},
            ]
        ),
    ]
    try:
        result = vision_llm.with_structured_output(ImageDescription).invoke(messages)
        description = getattr(result, "image_description", None)
    except Exception as structured_exc:
        try:
            description = _message_content_text(vision_llm.invoke(messages))
        except Exception as plain_exc:
            return tool_error("VISION_LLM_FAILED", str(plain_exc or structured_exc))
        if not description:
            return tool_error("VISION_LLM_FAILED", str(structured_exc))
    if not description:
        return tool_error("VISION_EMPTY", "Vision model không trả về mô tả.")
    return description


# --------------------------------------------------------------------------- #
# Đường nhìn ảnh nhanh: một lượt model, không qua agent ReAct
# --------------------------------------------------------------------------- #
# Câu hỏi cần ĐẾM / khoanh vật thể thì phải đi qua detect_and_count_objects (YOLO),
# model nhìn ảnh không đếm đáng tin. Viết KHÔNG DẤU: so khớp sau khi bỏ dấu.
# Cố ý khớp rộng: nhầm sang đường cũ chỉ chậm hơn, còn nhầm sang đường nhanh mới sai
# (vd "đêm" bỏ dấu thành "dem" cũng bị coi là đếm; chấp nhận được).
# Khung dưới mức này là YOLO "không chắc" (UI ghi "+N không chắc", khớp NGUONG_CHAC trong web/UI_style.html).
NGUONG_CHAC = 0.5

_CAN_YOLO_RE = re.compile(
    r"\b(?:bao nhieu|dem|so luong|may (?:con|nguoi|chiec|cai|qua|cay|xe|vat|doi tuong)"
    r"|how many|count|counting|detect|phat hien|bounding box)\b"
)


def can_dem_vat_the(query: str) -> bool:
    """Câu hỏi có cần đếm / phát hiện vật thể (-> phải qua YOLO) không."""
    return bool(_CAN_YOLO_RE.search(khong_dau(query)))


def tra_loi_truc_tiep(image_ref: str, cau_hoi: str, vision_llm=None) -> str:
    """MỘT lượt model đa phương thức: nhìn ảnh và trả lời thẳng câu hỏi.

    Dùng vai trò "describe" (model đã được dùng để nhìn ảnh), kèm lời dặn của chủ
    đề ảnh nếu đang trong `dung_chu_de`. Không raise: lỗi trả về chuỗi
    `ERROR: ...` để nơi gọi quay về đường agent cũ.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    b64, mime = encode_image(image_ref, get_mime_type=True)
    if not b64 or not mime:
        return tool_error(
            "IMAGE_UNREADABLE",
            f"Không đọc được ảnh từ {image_ref!r} "
            "(sai đường dẫn, URL hỏng, hoặc không phải file ảnh).",
        )

    image_url: dict = {"url": f"data:{mime};base64,{b64}"}
    if settings.vision_detail:
        image_url["detail"] = settings.vision_detail

    loi_dan = loi_dan_hien_tai()
    system_prompt = (
        f"{DIRECT_ANSWER_SYSTEM_PROMPT}\n\n{loi_dan}" if loi_dan else DIRECT_ANSWER_SYSTEM_PROMPT
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                {"type": "text", "text": cau_hoi or "Describe the image."},
                {"type": "image_url", "image_url": image_url},
            ]
        ),
    ]
    try:
        llm = vision_llm
        if llm is None:
            from app.core.llm import get_llm

            llm = get_llm("describe")
        text = _message_content_text(llm.invoke(messages))
    except Exception as exc:  # noqa: BLE001 - thiếu key, hết hạn mức, model không đọc được ảnh
        return tool_error("VISION_LLM_FAILED", str(exc))
    if not text:
        return tool_error("VISION_EMPTY", "Vision model không trả về câu trả lời.")
    return text


# Giới hạn số ảnh trong một lượt so sánh: mỗi ảnh thêm là thêm token, và quá nhiều
# ảnh thì model dễ nhầm ảnh nào là ảnh nào.
SO_ANH_SO_SANH_TOI_DA = 5


def tra_loi_nhieu_anh(
    anh: List[tuple],
    cau_hoi: str,
    vision_llm=None,
    so_dem: Optional[dict] = None,
    system_prompt: Optional[str] = None,
    tien_to: str = "Ảnh",
    toi_da: int = SO_ANH_SO_SANH_TOI_DA,
) -> str:
    """MỘT lượt model nhìn 2-5 ảnh cùng lúc và trả lời câu hỏi so sánh.

    anh   : [(nhãn, đường dẫn/URL), ...], nhãn là số thứ tự ảnh trong hội thoại (1, 3...)
    so_dem: {nhãn: {"dog": 2, ...}} số đếm YOLO của từng ảnh (câu hỏi đếm), để model
            so sánh trên số đo được thay vì tự đếm bằng mắt.

    Khác với gọi từng ảnh rồi ghép: model thấy CÙNG LÚC các ảnh nên so được chi tiết
    (màu, bố cục, khác biệt nhỏ). Không raise: lỗi trả về `ERROR: ...`.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    noi_dung: list = [{"type": "text", "text": cau_hoi or "So sánh các ảnh này."}]
    for nhan, ref in anh[:toi_da]:
        b64, mime = encode_image(ref, get_mime_type=True)
        if not b64 or not mime:
            return tool_error("IMAGE_UNREADABLE", f"Không đọc được Ảnh {nhan} ({ref!r}).")
        image_url: dict = {"url": f"data:{mime};base64,{b64}"}
        if settings.vision_detail:
            image_url["detail"] = settings.vision_detail
        noi_dung.append({"type": "text", "text": f"{tien_to} {nhan}:"})
        noi_dung.append({"type": "image_url", "image_url": image_url})
    if so_dem:
        dong = []
        for nhan, dem in so_dem.items():
            ta = ", ".join(f"{ten_viet(c)} {n}" for c, n in dem.items()) or "không phát hiện vật nào"
            dong.append(f"- {tien_to} {nhan}: {ta}")
        noi_dung.append({"type": "text", "text": "Object counts measured by the detector (YOLO):\n" + "\n".join(dong)})

    loi_dan = loi_dan_hien_tai()
    goc = system_prompt or COMPARE_SYSTEM_PROMPT
    system_prompt = f"{goc}\n\n{loi_dan}" if loi_dan else goc
    try:
        llm = vision_llm
        if llm is None:
            from app.core.llm import get_llm

            llm = get_llm("describe")
        text = _message_content_text(
            llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=noi_dung)])
        )
    except Exception as exc:  # noqa: BLE001
        return tool_error("VISION_LLM_FAILED", str(exc))
    if not text:
        return tool_error("VISION_EMPTY", "Vision model không trả về câu trả lời.")
    return text


def make_image_describer_tool(
    vision_llm=None,
    extractor_llm=None,
    return_direct: Optional[bool] = None,
):
    """Tạo tool mô tả ảnh.

    vision_llm / extractor_llm để None -> lấy từ app.llm (cần API key).
    Truyền model giả vào đây để test mà không tốn tiền.
    """
    from langchain_core.tools import StructuredTool

    if return_direct is None:
        return_direct = settings.image_describer_return_direct

    def _run(text: str) -> str:
        llm = vision_llm
        if llm is None:
            from app.core.llm import get_llm

            llm = get_llm("describe")
        ref = extract_image_ref(text, llm=extractor_llm)
        if not ref:
            return tool_error(
                "NO_IMAGE_REF", f"Không tìm thấy đường dẫn hay URL ảnh trong: {text!r}"
            )
        return describe_image(ref, llm)

    return StructuredTool.from_function(
        func=_run,
        name="image_describer",
        description=(
            "Describe the visible content of an image in detail: objects, colors, "
            "composition, actions, and any text present. Input is the image path or "
            "URL. Use this for 'what is in the image', colors, or context questions."
        ),
        args_schema=ImageToolInput,
        return_direct=return_direct,
    )


# --------------------------------------------------------------------------- #
# Tool 2: detect_and_count_objects
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _load_yolo(weights: str):
    """Nạp YOLO một lần duy nhất. Import trễ để ai không làm vision khỏi phải cài torch."""
    from ultralytics import YOLO

    return YOLO(weights)


def default_detector(image_ref: str) -> Any:
    """Chạy model phát hiện vật thể. Chọn cách chạy theo ĐUÔI FILE của YOLO_WEIGHTS:

      *.onnx  -> ONNX Runtime, không cần torch. Đỉnh RAM đo được ~123MB.
      *.pt    -> ultralytics + torch như cũ. Đỉnh RAM đo được ~780MB.

    Vì sao phải có hai đường: gói Free của Render chỉ cấp 512MB RAM cho CẢ tiến
    trình (tính luôn FastAPI + uvicorn), nên đường torch luôn bị kill khi deploy.
    Cả hai đường dùng CHUNG một bộ trọng số yolo11n, chỉ khác định dạng file, nên
    kết quả giống nhau — đã đối chiếu trên assets/: cùng số vật thể, cùng nhãn,
    khung lệch dưới 1 pixel.

    Máy dev vẫn để YOLO_WEIGHTS=yolo11n.pt như cũ cũng chạy bình thường.
    """
    weights = settings.yolo_weights
    if weights.lower().endswith(".onnx"):
        from app.agents.vision_agent.onnx_detector import onnx_detect

        return onnx_detect(image_ref, weights, settings.yolo_conf, settings.yolo_iou)

    model = _load_yolo(weights)
    return model(image_ref, conf=settings.yolo_conf, iou=settings.yolo_iou, verbose=False)


def parse_yolo_results(results: Any) -> dict:
    """Chuyển kết quả ultralytics -> dict thuần Python (JSON-serializable)."""
    detections: List[dict] = []
    counting: dict = {}
    for result in results:
        boxes, class_names = result.boxes, result.names
        for box in boxes:
            class_id = int(box.cls[0])
            class_name = class_names[class_id]
            confidence = round(float(box.conf[0]), 3)
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
            detections.append(
                {
                    "class": class_name,
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],  # x1,y1 góc trên-trái; x2,y2 góc dưới-phải
                }
            )
            counting[class_name] = counting.get(class_name, 0) + 1
    return {"counting": counting, "detections": detections}


def make_detect_and_count_tool(
    detector: Optional[Callable[[str], Any]] = None,
    extractor_llm=None,
    open_vocab_llm=None,
):
    """Tạo tool phát hiện + đếm vật thể.

    detector: callable(image_ref) -> kết quả kiểu ultralytics. Mặc định là YOLOv11.
    Cho phép truyền detector giả để test không cần tải model 100MB.
    """
    from langchain_core.tools import StructuredTool

    run_detector = detector or default_detector

    def _run(text: str) -> str:
        ref = extract_image_ref(text, llm=extractor_llm)
        if not ref:
            return tool_error(
                "NO_IMAGE_REF", f"Không tìm thấy đường dẫn hay URL ảnh trong: {text!r}"
            )
        # Hướng 4: vật ngoài 80 loại COCO ("quả xoài", "người đội mũ bảo hiểm") -> Gemini.
        from app.agents.vision_agent.gemini_detect import can_dung_gemini, dem_bang_gemini

        cau_hoi = cau_hoi_hien_tai()
        muc_tieu = can_dung_gemini(cau_hoi) if cau_hoi else None
        gemini_loi = None
        if muc_tieu:
            ket = dem_bang_gemini(ref, muc_tieu, llm=open_vocab_llm)
            if "error" not in ket:
                return json.dumps(ket, ensure_ascii=False)
            if not lop_tu_cau_hoi(muc_tieu):
                return tool_error(
                    "OPEN_VOCAB_FAILED",
                    f"'{muc_tieu}' is not one of the detector's 80 classes and Gemini could not "
                    f"count it ({ket['error']}). Tell the user it cannot be counted right now.",
                )
            # Cụm có loại COCO ("người đội mũ" -> người): YOLO vẫn đếm được loại gốc.
            gemini_loi = ket["error"]
        try:
            results = run_detector(ref)
        except ImportError:
            # Thiếu gói nào thì bảo cài đúng gói đó — người dùng đang chạy
            # đường .onnx mà bị bảo đi cài ultralytics (2GB) là sai địa chỉ.
            if settings.yolo_weights.lower().endswith(".onnx"):
                return tool_error(
                    "YOLO_NOT_INSTALLED",
                    "Chưa cài onnxruntime. Chạy: pip install onnxruntime",
                )
            return tool_error(
                "YOLO_NOT_INSTALLED",
                "Chưa cài ultralytics. Chạy: pip install ultralytics==8.3.108",
            )
        except Exception as exc:
            return tool_error("YOLO_INFERENCE_FAILED", str(exc))
        payload = parse_yolo_results(results)
        # Hỏi "có mấy con mèo" thì chỉ trả mèo (xem labels.py). Câu không nêu loại cụ
        # thể thì không lọc gì, như cũ.
        loai_can = lop_dang_loc()
        if loai_can:
            payload = loc_theo_lop(payload, loai_can)
        if not payload["counting"]:
            if loai_can:
                ten = ", ".join(ten_viet(c) for c in sorted(loai_can))
                return json.dumps(
                    {
                        "counting": {},
                        "detections": [],
                        "filtered_by": sorted(loai_can),
                        "note": f"No {ten} detected in the image: the answer is 0. "
                        "Other objects were deliberately left out because the user "
                        "asked only about this kind.",
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {"counting": {}, "detections": [], "note": "No object detected."},
                ensure_ascii=False,
            )
        payload["labels_vi"] = nhan_viet(payload["counting"])
        # Tổng theo nhóm (người / phương tiện / động vật / khác) để câu trả lời nêu được
        # "9 người, 7 phương tiện (4 xe máy, 3 ô tô)" thay vì chỉ liệt kê từng lớp.
        payload["totals_by_group"] = {g["ten"]: g["tong"] for g in tong_theo_nhom(payload["counting"])}
        if gemini_loi:
            ten = ", ".join(ten_viet(c) for c in payload["counting"])
            payload["note"] = (
                f"Gemini failed ({gemini_loi}), so YOLO counted ALL {ten}: it cannot tell which "
                f"ones are '{muc_tieu}'. Say this clearly instead of presenting it as the answer."
            )
        # Khung dưới 50% là YOLO "không chắc". Báo riêng để câu trả lời không nói "6" chắc nịch
        # trong khi UI chỉ tính 5 và ghi "+1 không chắc" (xem NGUONG_CHAC trong web/UI_style.html).
        chac = [d for d in payload["detections"] if d["confidence"] >= NGUONG_CHAC]
        if chac and len(chac) < len(payload["detections"]):
            ko_chac: dict = {}
            for d in payload["detections"]:
                if d["confidence"] < NGUONG_CHAC:
                    ko_chac[d["class"]] = ko_chac.get(d["class"], 0) + 1
            payload["uncertain_counting"] = ko_chac
            payload["note"] = (payload.get("note", "") + " " if payload.get("note") else "") + (
                f"Detections below {int(NGUONG_CHAC * 100)}% confidence are listed in `uncertain_counting` "
                "and are still included in `counting`. Report the confident count and mention the "
                "uncertain ones separately (for example '5, and possibly 1 more'), never as sure."
            )
        # Vẽ khung lên ảnh gốc chỉ khi bật DRAW_DETECTIONS=1 trong .env -- mặc định
        # TẮT để không sinh file "_detected.jpg" rác mỗi lần đếm vật thể.
        if settings.draw_detections_enabled:
            annotated_path = draw_detections(ref, payload["detections"])
            if annotated_path:
                payload["annotated_image"] = annotated_path
        return json.dumps(payload, ensure_ascii=False)

    return StructuredTool.from_function(
        func=_run,
        name="detect_and_count_objects",
        description=(
            "Detect and count objects inside an image using an object detector. "
            "Input is the image path or URL. Returns JSON with `counting` (how many "
            "instances of each class), `detections` (class, confidence, bbox in "
            "x1,y1,x2,y2 format), and `annotated_image` (path to a copy of the image "
            "with boxes drawn on it, when available). Use this for any 'how many' "
            "question about an image, and mention the annotated_image path to the user "
            "if present so they can open it and see the boxes. When `labels_vi` is present, "
            "call each class by its Vietnamese name from it."
        ),
        args_schema=ImageToolInput,
    )


def default_vision_tools() -> List:
    return [make_image_describer_tool(), make_detect_and_count_tool()]
