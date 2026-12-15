"""Nhóm C-7: phân tích video ngắn bằng cách đếm vật thể trên từng khung hình.

Khung hình được TRÌNH DUYỆT tách sẵn (thẻ <video> + canvas, tối đa 8 khung rải đều;
video tới 30 giây nên khung có thể cách nhau tới ~4 giây) rồi
gửi lên như các ảnh JPEG nhỏ. Lý do không giải mã video trên server:
  - repo chưa có thư viện đọc video (opencv/ffmpeg), thêm vào là đổi bộ phụ thuộc đã
    khoá của nhóm (QUY_TAC_THIET_KE.md, MT-03) và nặng thêm vài chục MB;
  - giải mã video tốn RAM, mà gói Free của Render chỉ có 512MB cho CẢ tiến trình.

Ở đây chỉ còn việc nhẹ: YOLO (ONNX, ~55ms/khung) đếm từng khung, gom thành dòng thời
gian và một bản tóm tắt bằng chữ cho supervisor. Không tốn lượt Gemini nào.

Lưu ý quan trọng khi diễn giải: đếm theo KHUNG, không theo dõi từng cá thể. "Nhiều nhất
3 người cùng lúc" là đúng; "video có tổng cộng 3 người" thì không suy ra được (một người
đi ra rồi người khác đi vào vẫn là 1 mỗi khung).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable, Dict, List, Optional

from app.agents.vision_agent.topics import khong_dau
from app.agents.vision_agent.labels import NHOM_KHAC, NHOM_VAT, loc_theo_lop, lop_tu_cau_hoi, nhom_cua, ten_viet

SO_KHUNG_TOI_DA = 8
THOI_LUONG_TOI_DA = 30.0  # giây. Luôn tối đa 8 khung: video dài thì khung thưa hơn.

# --- Độ chính xác của YOLO nhỏ (yolo11n) trên khung video ---------------------------
# Khung video bị nén, mờ, hay nhoè chuyển động nên yolo11n hay đoán nhầm: chó con thành
# gấu bông, thành người, thành bát. Ba lớp phòng thủ, đều xác định (không tốn lượt model):
#   1. bỏ phát hiện có độ tin cậy dưới VIDEO_CONF_TOI_THIEU (phần lớn là nhiễu);
#   2. nhãn "dễ nhầm" (chó/mèo/gấu bông/cừu/gấu) có độ tin cậy thấp thì đổi sang nhãn
#      CHỦ ĐẠO của video (nhãn nhìn thấy chắc chắn ở nhiều khung nhất);
#   3. phát hiện còn lại nhưng độ tin cậy dưới CONF_CHAC_CHAN bị đánh dấu "không chắc"
#      để supervisor không kể như sự thật.
VIDEO_CONF_TOI_THIEU = 0.35
CONF_CHAC_CHAN = 0.50
CONF_DOI_NHAN_DUOI = 0.60
SO_KHUNG_CHU_DAO_TOI_THIEU = 2
NHOM_DE_NHAM = frozenset({"dog", "cat", "teddy bear", "sheep", "bear"})


def _dem_lai(detections: List[dict]) -> Dict[str, int]:
    dem: Dict[str, int] = {}
    for d in detections:
        dem[d["class"]] = dem.get(d["class"], 0) + 1
    return dem


def nhan_chu_dao(ds_khung: List[List[dict]]) -> Optional[str]:
    """Nhãn dễ nhầm xuất hiện CHẮC CHẮN (>= CONF_CHAC_CHAN) ở nhiều khung nhất, hoặc None.

    Cần ít nhất SO_KHUNG_CHU_DAO_TOI_THIEU khung; hoà thì lấy nhãn có tổng độ tin cậy cao hơn.
    """
    so_khung: Dict[str, int] = {}
    tong: Dict[str, float] = {}
    for dets in ds_khung:
        thay = set()
        for d in dets:
            c = d["class"]
            if c in NHOM_DE_NHAM and d.get("confidence", 0) >= CONF_CHAC_CHAN:
                tong[c] = tong.get(c, 0.0) + float(d["confidence"])
                thay.add(c)
        for c in thay:
            so_khung[c] = so_khung.get(c, 0) + 1
    ung_vien = [c for c, n in so_khung.items() if n >= SO_KHUNG_CHU_DAO_TOI_THIEU]
    if not ung_vien:
        return None
    return max(ung_vien, key=lambda c: (so_khung[c], tong[c]))


def loc_va_sua_nhan(ket_qua_tung_khung: List[dict]) -> tuple:
    """Lọc nhiễu + sửa nhãn nhầm cho kết quả YOLO của MỌI khung (đã parse_yolo_results).

    Trả (kết quả đã sửa theo cùng thứ tự, ghi chú). Mỗi kết quả vẫn có dạng
    {"counting", "detections"}; detection bị đổi nhãn có thêm "relabeled_from".
    """
    loc = [
        [d for d in kq["detections"] if d.get("confidence", 1.0) >= VIDEO_CONF_TOI_THIEU]
        for kq in ket_qua_tung_khung
    ]
    chu_dao = nhan_chu_dao(loc)
    so_doi = 0
    ra = []
    for dets in loc:
        moi = []
        for d in dets:
            d = dict(d)
            if (
                chu_dao
                and d["class"] in NHOM_DE_NHAM
                and d["class"] != chu_dao
                and d.get("confidence", 1.0) < CONF_DOI_NHAN_DUOI
            ):
                d["relabeled_from"] = d["class"]
                d["class"] = chu_dao
                so_doi += 1
            moi.append(d)
        ra.append({"counting": _dem_lai(moi), "detections": moi})
    ghi_chu = {"dominant": chu_dao, "relabeled": so_doi}
    return ra, ghi_chu


def so_khong_chac(detections: List[dict]) -> Dict[str, int]:
    """{lớp: số phát hiện có độ tin cậy dưới CONF_CHAC_CHAN} của một khung."""
    dem: Dict[str, int] = {}
    for d in detections:
        if d.get("confidence", 1.0) < CONF_CHAC_CHAN:
            dem[d["class"]] = dem.get(d["class"], 0) + 1
    return dem


# --- Kiểm tra lại số đếm bằng model nhìn ảnh -------------------------------------------
# YOLO nhỏ vẫn có thể sai kể cả sau khi lọc ở trên (không có "nhãn chủ đạo" nào để dựa
# vào). Nên với video, MỘT lượt model nhìn tất cả khung cùng số đếm của YOLO và sửa lại:
# model giỏi gọi TÊN vật (chó con, bát), YOLO giỏi cho KHUNG vật. Khi hai bên khác nhau,
# ảnh thắng. Lỗi model / trả JSON hỏng -> bỏ qua, dùng số đếm của YOLO như cũ.
SO_VAT_TOI_DA_MOI_KHUNG = 40
log = logging.getLogger(__name__)


def _doc_json_xac_minh(text: str) -> Optional[dict]:
    if not text:
        return None
    khop = re.search(r"\{.*\}", text, re.S)
    if not khop:
        return None
    try:
        data = json.loads(khop.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) and isinstance(data.get("frames"), list) else None


# Model hay viết "puppy", "girl"... dù đã dặn dùng tên COCO: gom về đúng lớp COCO để biểu đồ,
# tên tiếng Việt và ô nhận diện trên trình duyệt (so khớp theo tên lớp) đều khớp.
_DONG_NGHIA_LOP = {
    "puppy": "dog", "puppies": "dog", "pup": "dog", "doggy": "dog", "dogs": "dog", "canine": "dog",
    "kitten": "cat", "kitty": "cat", "cats": "cat",
    "girl": "person", "boy": "person", "child": "person", "kid": "person", "baby": "person",
    "toddler": "person", "man": "person", "woman": "person", "human": "person", "people": "person",
    "persons": "person", "lady": "person", "adult": "person",
    "plush": "teddy bear", "stuffed toy": "teddy bear", "teddy": "teddy bear",
    "plastic basin": "bowl", "basin": "bowl", "dish": "bowl",
}


def _ten_lop(ten) -> Optional[str]:
    ten = str(ten).strip().lower()
    if not ten or len(ten) > 30:
        return None
    return _DONG_NGHIA_LOP.get(ten, ten)


def doc_xac_minh(text: str, so_khung: int) -> Optional[tuple]:
    """Đọc JSON model trả về -> ([{lớp: số}, ...] đúng `so_khung` phần tử, ghi chú) hoặc None.

    "objects" có thể là danh sách {"label", "box_2d"} (mỗi vật một phần tử) hoặc dict
    {lớp: số} (định dạng cũ). JSON sai / thiếu khung / số vô lý -> None.
    """
    data = _doc_json_xac_minh(text)
    if data is None:
        return None
    theo_so: Dict[int, Dict[str, int]] = {}
    for muc in data["frames"]:
        try:
            n = int(muc["n"])
            vat = muc.get("objects") or {}
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        dem: Dict[str, int] = {}
        if isinstance(vat, dict):
            for ten, k in vat.items():
                ten = _ten_lop(ten)
                try:
                    k = int(k)
                except (TypeError, ValueError):
                    return None
                if ten is None or k < 0 or k > SO_VAT_TOI_DA_MOI_KHUNG:
                    return None
                if k:
                    dem[ten] = k
        elif isinstance(vat, list):
            for o in vat:
                ten = _ten_lop(o.get("label")) if isinstance(o, dict) else None
                if ten is None:
                    return None
                dem[ten] = dem.get(ten, 0) + 1
            if sum(dem.values()) > SO_VAT_TOI_DA_MOI_KHUNG:
                return None
        else:
            return None
        theo_so[n] = dem
    if any(i not in theo_so for i in range(1, so_khung + 1)):
        return None
    ghi_chu = data.get("notes")
    return [theo_so[i] for i in range(1, so_khung + 1)], (ghi_chu if isinstance(ghi_chu, str) else "")


def doc_hop_xac_minh(text: str, so_khung: int, kich_thuoc: List[tuple]) -> List[Optional[List[dict]]]:
    """Khung (hộp) mà model vẽ: mỗi khung hình một danh sách {"class","bbox"} theo pixel ảnh.

    box_2d [ymin,xmin,ymax,xmax] chuẩn hoá 0-1000 -> [x1,y1,x2,y2] pixel. Khung hình không
    có hộp hợp lệ cho MỌI vật (định dạng cũ, hộp hỏng) thì phần tử đó là None: khi ấy chỉ
    dùng số đếm. Luôn trả đúng `so_khung` phần tử.
    """
    ra: List[Optional[List[dict]]] = [None] * so_khung
    data = _doc_json_xac_minh(text)
    if data is None:
        return ra
    for muc in data["frames"]:
        try:
            i = int(muc["n"]) - 1
            vat = muc.get("objects")
            w, h = kich_thuoc[i]
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            continue
        if not 0 <= i < so_khung or not isinstance(vat, list) or not w or not h:
            continue
        hop: List[dict] = []
        ok = True
        for o in vat:
            ten = _ten_lop(o.get("label")) if isinstance(o, dict) else None
            try:
                y1, x1, y2, x2 = (min(1000.0, max(0.0, float(v))) for v in o["box_2d"])
            except (KeyError, TypeError, ValueError):
                ten = None
            if ten is None or y2 <= y1 or x2 <= x1:
                ok = False
                break
            hop.append({
                "class": ten,
                "bbox": [round(x1 / 1000 * w), round(y1 / 1000 * h), round(x2 / 1000 * w), round(y2 / 1000 * h)],
                "source": "vision",
            })
        if ok:
            ra[i] = hop
    return ra


def ap_dung_dem(kq: dict, dem_moi: Dict[str, int]) -> dict:
    """Đưa số đếm đã kiểm tra vào một khung: số đếm = `dem_moi`, các khung vẽ cho khớp.

    Hộp của lớp đúng được giữ (ưu tiên độ tin cậy cao). Hộp thừa được đổi nhãn sang lớp mà
    model thấy nhưng YOLO thiếu (vd hộp "gấu bông" thật ra là chó). Hộp còn thừa thì bỏ; lớp
    YOLO bỏ sót thì chỉ có số đếm, không có hộp.
    """
    dets = sorted(kq["detections"], key=lambda d: d.get("confidence", 0), reverse=True)
    giu: List[dict] = []
    thua: List[dict] = []
    da_giu: Dict[str, int] = {}
    for d in dets:
        c = d["class"]
        if da_giu.get(c, 0) < dem_moi.get(c, 0):
            giu.append(d)
            da_giu[c] = da_giu.get(c, 0) + 1
        else:
            thua.append(d)
    thieu = {c: n - da_giu.get(c, 0) for c, n in dem_moi.items() if n > da_giu.get(c, 0)}
    for d in thua:
        dich = next((c for c, n in thieu.items() if n > 0), None)
        if dich is None:
            break
        d = dict(d)
        d["relabeled_from"] = d["class"]
        d["class"] = dich
        thieu[dich] -= 1
        giu.append(d)
    return {"counting": dict(dem_moi), "detections": giu}


def _kich_thuoc_anh(duong_dan: str) -> tuple:
    try:
        from PIL import Image

        with Image.open(duong_dan) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return (0, 0)


def tao_xac_minh(duong_dan: List[str], thoi_diem: List[float], vision_llm=None) -> Callable:
    """Hàm kiểm tra cho phan_tich_khung_hinh(xac_minh=...): (kết quả YOLO, thời điểm) -> đếm mới / None."""

    def _chay(da_sua: List[dict], ds_t: List[float]) -> Optional[tuple]:
        from app.agents.vision_agent.prompts import VIDEO_VERIFY_SYSTEM_PROMPT
        from app.agents.vision_agent.tools import tra_loi_nhieu_anh

        n = len(da_sua)
        anh = [(f"{i + 1} (t={_giay(t)})", p) for i, (p, t) in enumerate(zip(duong_dan[:n], ds_t))]
        so_dem = {nhan: kq["counting"] for (nhan, _), kq in zip(anh, da_sua)}
        kich_thuoc = [_kich_thuoc_anh(p) for _, p in anh]
        try:
            text = tra_loi_nhieu_anh(
                anh,
                "Check the detector's counts for each frame and reply with the JSON only.",
                vision_llm=vision_llm,
                so_dem=so_dem,
                system_prompt=VIDEO_VERIFY_SYSTEM_PROMPT,
                tien_to="Khung",
                toi_da=SO_KHUNG_TOI_DA,
            )
        except Exception:  # noqa: BLE001 - không để lỗi model làm hỏng cả lượt hỏi
            log.exception("video: kiểm tra lại số đếm bằng model thất bại")
            return None
        if str(text).lstrip().startswith("ERROR"):
            log.warning("video: model kiểm tra trả lỗi: %s", str(text)[:200])
            return None
        dem = doc_xac_minh(text, n)
        if dem is None:
            return None
        return dem[0], dem[1], doc_hop_xac_minh(text, n, kich_thuoc)

    return _chay


# Câu hỏi muốn BIẾT NỘI DUNG video (cảnh gì, đang làm gì, màu gì...) chứ không chỉ đếm.
# Với câu này phải có model NHÌN khung hình: YOLO chỉ cho tên lớp và số đếm, không kể được
# nội dung, và có thể đoán nhầm lớp. Viết KHÔNG DẤU vì so khớp sau khi bỏ dấu.
_NOI_DUNG_RE = re.compile(
    r"\b(?:noi dung|chi tiet|mo ta|ve gi|dien ra|xay ra|dang lam|lam gi|hanh dong|"
    r"boi canh|khung canh|mau gi|mau sac|nhu the nao|trong clip co gi|trong video co gi|"
    r"tom tat|ke lai|giai thich|what happens|describe|what is the video|what is the clip)\b"
)


def la_cau_hoi_noi_dung(cau_hoi: str) -> bool:
    """Câu hỏi có đòi nội dung / mô tả video không (cần model nhìn, không chỉ YOLO)."""
    return bool(_NOI_DUNG_RE.search(khong_dau(cau_hoi or "")))


_NGAN_GON_RE = re.compile(r"\b(?:tom tat|ngan gon|vai cau|mot cau|1 cau|summary|summarize|briefly)\b")


def muon_ngan_gon(cau_hoi: str) -> bool:
    """Người dùng CHỈ muốn bản tóm tắt (còn lại coi là muốn kể chi tiết từng khung)."""
    return bool(_NGAN_GON_RE.search(khong_dau(cau_hoi or "")))


def _giay(t: float) -> str:
    """2.1 -> "2,1s"; 3.0 -> "3s" (dấu phẩy thập phân kiểu Việt)."""
    return f"{t:.1f}".rstrip("0").rstrip(".").replace(".", ",") + "s"


def phan_tich_khung_hinh(
    duong_dan: List[str],
    thoi_diem: List[float],
    cau_hoi: str = "",
    detector: Optional[Callable] = None,
    xac_minh: Optional[Callable] = None,
) -> dict:
    """YOLO từng khung -> {"frames": [...], "classes": {...}, "summary": "..."}.

    Câu hỏi nêu loại vật ("có mấy con chó") thì chỉ giữ loại đó (labels.py), như ảnh.
    """
    from app.agents.vision_agent.tools import default_detector, parse_yolo_results

    chay = detector or default_detector
    loai = lop_tu_cau_hoi(cau_hoi)
    frames: List[dict] = []
    ds_t = [float(t) for t in thoi_diem[:SO_KHUNG_TOI_DA]]
    # Sửa nhãn nhầm TRƯỚC khi lọc theo câu hỏi, để chó bị đoán thành gấu bông vẫn được
    # tính là chó khi người dùng hỏi "có mấy con chó".
    da_sua, ghi_chu = loc_va_sua_nhan(
        [parse_yolo_results(chay(p)) for p in duong_dan[:SO_KHUNG_TOI_DA]]
    )
    ghi_chu["verified"] = False
    if xac_minh is not None:
        log.info("video: kiem tra lai bang model nhin anh (%d khung)", len(da_sua))
        # Model nhìn ảnh kiểm tra lại (chạy trên kết quả CHƯA lọc theo câu hỏi).
        ket_xm = xac_minh(da_sua, ds_t)
        if ket_xm:
            dem_moi, nhan_xet, *phu = ket_xm
            hop = phu[0] if phu else [None] * len(da_sua)
            moi = []
            for kq, dem, h in zip(da_sua, dem_moi, hop):
                if h is not None:
                    # Model nhìn ảnh đã chỉ rõ từng vật + hộp: tin hơn YOLO nhỏ ở cả tên lẫn số lượng.
                    moi.append({"counting": _dem_lai(h), "detections": h, "source": "vision"})
                else:
                    moi.append(ap_dung_dem(kq, dem))
            da_sua = moi
            ghi_chu["verified"] = True
            ghi_chu["notes"] = nhan_xet
        else:
            log.warning("video: model nhin anh KHONG kiem tra lai duoc -> dung nhan YOLO (co the sai)")
    for t, kq0 in zip(ds_t, da_sua):
        kq = loc_theo_lop(kq0, loai)
        frames.append({
            "t": round(t, 2),
            "counting": kq["counting"],
            "detections": kq["detections"],
            # đã được model kiểm tra thì không còn "không chắc" theo độ tin cậy của YOLO
            "uncertain": {} if ghi_chu["verified"] else so_khong_chac(kq["detections"]),
            "source": "vision" if kq0.get("source") == "vision" else "yolo",
        })

    cac_lop = sorted({c for f in frames for c in f["counting"]})
    lop: Dict[str, dict] = {}
    for c in cac_lop:
        dem = [f["counting"].get(c, 0) for f in frames]
        co_mat = [f["t"] for f in frames if f["counting"].get(c)]
        cao_nhat = max(dem)
        lop[c] = {
            "ten": ten_viet(c),
            "counts": dem,
            "max": cao_nhat,
            "max_at": [f["t"] for f in frames if f["counting"].get(c, 0) == cao_nhat],
            "frames_present": len(co_mat),
            "first": co_mat[0],
            "last": co_mat[-1],
        }
    nhom = tong_nhom_theo_khung(frames)
    return {
        "frames": frames,
        "classes": lop,
        "groups": nhom,
        "filtered_by": sorted(loai),
        "corrections": ghi_chu,
        "summary": tom_tat(frames, lop, nhom),
    }


def tong_nhom_theo_khung(frames: List[dict]) -> Dict[str, dict]:
    """Mỗi nhóm (người / phương tiện / động vật / khác): tổng từng khung, nhiều nhất lúc nào.

    "Tổng" ở đây là tổng số vật của nhóm TRONG MỘT KHUNG (vd 4 xe máy + 3 ô tô = 7
    phương tiện cùng lúc), không phải số cá thể khác nhau trong cả video.
    """
    ten_nhom = {m: v[0] for m, v in NHOM_VAT.items()}
    ten_nhom[NHOM_KHAC[0]] = NHOM_KHAC[1]
    ra: Dict[str, dict] = {}
    for ma, ten in ten_nhom.items():
        tong = [sum(k for c, k in f["counting"].items() if nhom_cua(c) == ma) for f in frames]
        if not any(tong):
            continue
        cao = max(tong)
        i = tong.index(cao)
        ra[ma] = {
            "ten": ten,
            "counts": tong,
            "max": cao,
            "max_at": [f["t"] for f, k in zip(frames, tong) if k == cao],
            # thành phần của nhóm ở khung đông nhất (vd xe máy 4, ô tô 3)
            "chi_tiet_luc_max": {c: k for c, k in frames[i]["counting"].items() if nhom_cua(c) == ma},
        }
    return ra


def tom_tat(frames: List[dict], lop: Dict[str, dict], nhom: Optional[Dict[str, dict]] = None) -> str:
    """Tóm tắt bằng chữ, tiếng Việt, xác định (không gọi model)."""
    if not frames:
        return "Không có khung hình nào."
    n = len(frames)
    if not lop:
        return f"YOLO không phát hiện vật thể nào trong {n} khung hình."
    dong = []
    if nhom:
        phan = []
        for v in nhom.values():
            ct = ", ".join(f"{k} {ten_viet(c)}" for c, k in sorted(v["chi_tiet_luc_max"].items(), key=lambda x: -x[1]))
            phan.append(f"{v['ten']} {v['max']}" + (f" ({ct})" if len(v["chi_tiet_luc_max"]) > 1 else ""))
        dong.append("Theo nhóm, nhiều nhất cùng lúc: " + "; ".join(phan) + ".")
    for c, v in sorted(lop.items(), key=lambda kv: -kv[1]["max"]):
        luc = ", ".join(_giay(t) for t in v["max_at"][:3])
        if v["frames_present"] == n:
            co_mat = f"có mặt cả {n}/{n} khung"
        else:
            co_mat = f"có mặt {v['frames_present']}/{n} khung (từ {_giay(v['first'])} đến {_giay(v['last'])})"
        dau, cuoi = v["counts"][0], v["counts"][-1]
        xu_huong = "tăng" if cuoi > dau else "giảm" if cuoi < dau else "không đổi"
        dong.append(
            f"- {v['ten']}: nhiều nhất {v['max']} cùng lúc (lúc {luc}); {co_mat}; "
            f"đầu video {dau}, cuối video {cuoi} ({xu_huong})."
        )
    return "\n".join(dong)


def khoi_cho_supervisor(ket: dict, thoi_luong: float) -> str:
    """Khối chữ gửi kèm câu hỏi: số đếm từng khung + tóm tắt + cách diễn giải đúng."""
    frames = ket["frames"]
    cach = thoi_luong / max(1, len(frames))
    dong = [
        f"[VIDEO] {_giay(thoi_luong)} video, {len(frames)} frames sampled evenly "
        f"(about one every {_giay(cach)}; anything shorter than that may be missed). "
        "Object counts by the detector (YOLO) in EACH frame:"
    ]
    for f in frames:
        ta = ", ".join(f"{ten_viet(c)} {k}" for c, k in f["counting"].items()) or "không có gì"
        kc = f.get("uncertain") or {}
        if kc:
            ta += " (không chắc: " + ", ".join(f"{ten_viet(c)} {k}" for c, k in kc.items()) + ")"
        nhom = {}
        for c, k in f["counting"].items():
            nhom[nhom_cua(c)] = nhom.get(nhom_cua(c), 0) + k
        ten = {m: v[0] for m, v in NHOM_VAT.items()} | {NHOM_KHAC[0]: NHOM_KHAC[1]}
        tong = ", ".join(f"{ten[m]} {k}" for m, k in nhom.items())
        dong.append(f"t={_giay(f['t'])}: {ta}" + (f" | theo nhóm: {tong}" if tong else ""))
    dong += [
        "Summary (Vietnamese):",
        ket["summary"],
        "Counts are PER FRAME, not tracked individuals: say 'nhiều nhất N cùng lúc', never claim "
        "a total number of different individuals in the whole video.",
    ]
    ghi = ket.get("corrections") or {}
    if ghi.get("verified"):
        dong.append(
            "These per-frame counts were CHECKED by a vision model looking at the frames, so the "
            "object names and numbers above are reliable."
            + (f" Detector errors it fixed: {ghi['notes']}" if ghi.get("notes") else "")
        )
    else:
        dong.append(
            "The detector is a small model and can mislabel blurry frames (a puppy as a teddy bear "
            "or a person). Items marked 'không chắc' are low-confidence guesses: do not state them as "
            "fact. If a vision description of the frames is available, trust IT for what the "
            "objects are and use the detector only for how many."
        )
    if ghi.get("relabeled"):
        dong.append(
            f"Note: {ghi['relabeled']} low-confidence detection(s) were relabeled "
            f"as '{ghi['dominant']}', the label seen with confidence in several frames."
        )
    dong += [
        "[END VIDEO]",
    ]
    return "\n".join(dong)
