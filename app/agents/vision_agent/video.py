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


def _giay(t: float) -> str:
    """2.1 -> "2,1s"; 3.0 -> "3s" (dấu phẩy thập phân kiểu Việt)."""
    return f"{t:.1f}".rstrip("0").rstrip(".").replace(".", ",") + "s"


def phan_tich_khung_hinh(
    duong_dan: List[str],
    thoi_diem: List[float],
    cau_hoi: str = "",
    detector: Optional[Callable] = None,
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
    for t, kq0 in zip(ds_t, da_sua):
        kq = loc_theo_lop(kq0, loai)
        frames.append({
            "t": round(t, 2),
            "counting": kq["counting"],
            "detections": kq["detections"],
            "uncertain": so_khong_chac(kq["detections"]),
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
        "The detector is a small model and can mislabel blurry frames (a puppy as a teddy bear "
        "or a person). Items marked 'không chắc' are low-confidence guesses: do not state them as "
        "fact. If a vision description of the frames is available, trust IT for what the "
        "objects are and use the detector only for how many.",
    ]
    ghi = ket.get("corrections") or {}
    if ghi.get("relabeled"):
        dong.append(
            f"Note: {ghi['relabeled']} low-confidence detection(s) were relabeled "
            f"as '{ghi['dominant']}', the label seen with confidence in several frames."
        )
    dong += [
        "[END VIDEO]",
    ]
    return "\n".join(dong)
