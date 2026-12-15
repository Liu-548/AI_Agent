"""Nhóm C-7: video ngắn. Trình duyệt tách khung, server đếm từng khung bằng YOLO.

Lời hứa:
  - Dòng thời gian số đếm đúng từng khung, tóm tắt nêu "nhiều nhất N cùng lúc", lúc nào,
    có mặt bao nhiêu khung, tăng/giảm. Câu hỏi nêu loại vật thì chỉ giữ loại đó.
  - Supervisor nhận khối [VIDEO] (đếm theo KHUNG, không phải cá thể) và mã khung chính.
  - Câu hỏi cần "nhìn" -> MỘT lượt model xem các khung chính như một cảnh.
  - Giới hạn: tối đa 8 khung, video tối đa 30 giây.
Không cần mạng/API key: YOLO và model đều giả.
"""

from __future__ import annotations

import io
import json

from langchain_core.messages import AIMessage
from PIL import Image

from app.agents.vision_agent.video import khoi_cho_supervisor, phan_tich_khung_hinh
from tests.fakes import fake_detector_factory
from tests.test_image_memory import he  # noqa: F401

# số chó / người theo từng khung (giả)
KICH_BAN = [
    [("dog", 0.9, (1, 1, 5, 5))],
    [("dog", 0.9, (1, 1, 5, 5)), ("dog", 0.8, (6, 6, 9, 9)), ("person", 0.9, (1, 1, 9, 9))],
    [("dog", 0.9, (1, 1, 5, 5)), ("dog", 0.8, (6, 6, 9, 9)), ("dog", 0.7, (2, 2, 3, 3))],
    [("person", 0.9, (1, 1, 9, 9))],
]


def _detector_theo_thu_tu():
    i = {"n": 0}

    def _chay(_ref):
        kq = fake_detector_factory(KICH_BAN[i["n"] % len(KICH_BAN)])(_ref)
        i["n"] += 1
        return kq

    return _chay


def test_dong_thoi_gian_va_tom_tat():
    ket = phan_tich_khung_hinh(["a", "b", "c", "d"], [0, 1, 2, 3], "", detector=_detector_theo_thu_tu())
    assert [f["counting"].get("dog", 0) for f in ket["frames"]] == [1, 2, 3, 0]
    cho = ket["classes"]["dog"]
    assert cho["max"] == 3 and cho["max_at"] == [2] and cho["frames_present"] == 3
    assert cho["first"] == 0 and cho["last"] == 2
    assert "chó: nhiều nhất 3 cùng lúc (lúc 2s)" in ket["summary"]
    assert "có mặt 3/4 khung (từ 0s đến 2s)" in ket["summary"]
    assert "đầu video 1, cuối video 0 (giảm)" in ket["summary"]


def test_cau_hoi_neu_loai_thi_chi_giu_loai_do():
    ket = phan_tich_khung_hinh(["a", "b", "c", "d"], [0, 1, 2, 3], "Có mấy người?", detector=_detector_theo_thu_tu())
    assert set(ket["classes"]) == {"person"}
    assert ket["filtered_by"] == ["person"]


def test_khong_thay_gi():
    ket = phan_tich_khung_hinh(["a"], [0], "", detector=fake_detector_factory([]))
    assert "không phát hiện" in ket["summary"]


def test_khoi_cho_supervisor_noi_ro_dem_theo_khung():
    ket = phan_tich_khung_hinh(["a", "b"], [0, 1.5], "", detector=_detector_theo_thu_tu())
    khoi = khoi_cho_supervisor(ket, 2.0)
    assert khoi.startswith("[VIDEO] 2s video, 2 frames sampled evenly") and khoi.endswith("[END VIDEO]")
    assert "t=0s: chó 1" in khoi and "t=1,5s: chó 2, người 1" in khoi
    assert "PER FRAME" in khoi


# ------------------------------- qua API ----------------------------------- #
def _khung(mau):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), mau).save(buf, "JPEG")
    return buf.getvalue()


def _gui_video(he, so_khung=4, thoi_luong=4.0, cau_hoi="Trong video có mấy con chó?"):  # noqa: F811
    files = [("video_frames", (f"k{i}.jpg", _khung((i * 40, 80, 80)), "image/jpeg")) for i in range(so_khung)]
    data = {"question": cau_hoi, "video_times": json.dumps(list(range(so_khung))), "video_duration": str(thoi_luong)}
    return he.client.post("/api/ask", data=data, files=files, headers=he.headers)


def test_api_video_tra_dong_thoi_gian(he, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.agents.vision_agent.tools.default_detector", _detector_theo_thu_tu())
    he.model.kich_ban(AIMessage(content="Nhiều nhất 3 con chó cùng lúc, lúc 2 giây."))
    r = _gui_video(he)
    assert r.status_code == 200, r.text
    v = r.json()["video"]
    assert len(v["frames"]) == 4 and len(v["thumbs"]) == 4 and v["image_size"] == [64, 48]
    assert v["classes"]["dog"]["max"] == 3 and v["duration"] == 4.0
    tin = he.model.tin_nguoi_dung_cuoi
    assert "[VIDEO]" in tin and "t=2s: chó 3" in tin
    assert "Video keyframes: IMG901 (t=0s), IMG902 (t=1s), IMG903 (t=2s), IMG904 (t=3s)" in tin
    # lịch sử giữ ảnh nhỏ khung đầu cho bong bóng tin nhắn
    cid = r.json()["conversation_id"]
    assert he.store.lay_tin_nhan(cid)[0]["extras"]["video_thumb_base64"]


def test_api_video_qua_dai_hoac_qua_nhieu_khung(he):  # noqa: F811
    assert _gui_video(he, so_khung=9).status_code == 400
    assert _gui_video(he, so_khung=3, thoi_luong=45).status_code == 400


def test_api_video_12_giay_duoc_nhan(he, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.agents.vision_agent.tools.default_detector", _detector_theo_thu_tu())
    he.model.kich_ban(AIMessage(content="Ok."))
    r = _gui_video(he, so_khung=8, thoi_luong=12.0)
    assert r.status_code == 200, r.text
    assert r.json()["video"]["duration"] == 12.0
    assert "about one every 1,5s" in he.model.tin_nguoi_dung_cuoi


def test_xem_khung_video_mot_luot(monkeypatch, tmp_path):
    import app.agents.supervisor.tools as sup
    from app.agents.vision_agent.prompts import VIDEO_DETAIL_SYSTEM_PROMPT

    goi = []

    class _Llm:
        def invoke(self, m):
            goi.append(m)
            return AIMessage(content="Một con chó chạy qua sân.")

    monkeypatch.setattr("app.core.llm.get_llm", lambda role, *a, **k: _Llm())
    anh = {}
    for so in (901, 902, 903):
        p = tmp_path / f"{so}.jpg"
        Image.new("RGB", (8, 8)).save(p)
        anh[so] = str(p)
    tin = sup.vision_tool.invoke(
        {"type": "tool_call", "id": "t", "name": "vision_agent_tool",
         "args": {"query": "Video này về gì?", "image_path": "IMG901,IMG902,IMG903"}},
        config={"configurable": {"image_resolver": lambda so: anh.get(int(so))}},
    )
    assert tin.content == "Một con chó chạy qua sân."
    assert len(goi) == 1 and goi[0][0].content.startswith(VIDEO_DETAIL_SYSTEM_PROMPT)  # mặc định: kể chi tiết
    nhan = [p["text"] for p in goi[0][1].content if p.get("type") == "text"]
    assert "Khung 1:" in nhan and "Khung 3:" in nhan


def test_phuc_vu_model_cho_trinh_duyet(he):  # noqa: F811
    """Trình duyệt tải đúng file .onnx và danh sách tên lớp theo thứ tự trong model."""
    import pytest

    pytest.importorskip("onnxruntime")
    if he.api._file_model_onnx() is None:
        pytest.skip("chưa có yolo11n.onnx")
    info = he.client.get("/api/model/info").json()
    assert len(info["names"]) == 80 and info["names"][0] == "person" and info["names"][16] == "dog"
    assert info["ten_viet"]["dog"] == "chó" and info["imgsz"] == 640
    r = he.client.get("/api/model/yolo.onnx")
    assert r.status_code == 200 and len(r.content) > 1_000_000


def test_video_tong_theo_nhom():
    ket = phan_tich_khung_hinh(["a", "b", "c", "d"], [0, 1, 2, 3], "", detector=_detector_theo_thu_tu())
    g = ket["groups"]
    assert g["dong_vat"]["max"] == 3 and g["dong_vat"]["max_at"] == [2]
    assert g["nguoi"]["counts"] == [0, 1, 0, 1]
    assert ket["summary"].startswith("Theo nhóm, nhiều nhất cùng lúc: Người 1; Động vật 3.")
    khoi = khoi_cho_supervisor(ket, 4.0)
    assert "t=1s: chó 2, người 1 | theo nhóm: Động vật 2, Người 1" in khoi


# --- Sửa nhãn nhầm của YOLO nhỏ trên khung video ---------------------------------------
def _kich_ban(ds):
    it = iter(ds)
    return lambda ref: fake_detector_factory(next(it))(ref)


def test_nhan_de_nham_do_tin_cay_thap_doi_sang_nhan_chu_dao():
    # Chó chắc chắn ở 3 khung; khung 4 bị đoán là gấu bông 0.45 -> phải tính là chó.
    ds = [
        [("dog", 0.9, (1, 1, 5, 5))],
        [("dog", 0.8, (1, 1, 5, 5))],
        [("dog", 0.7, (1, 1, 5, 5))],
        [("teddy bear", 0.45, (1, 1, 5, 5))],
    ]
    ket = phan_tich_khung_hinh(["a", "b", "c", "d"], [0, 1, 2, 3], "", detector=_kich_ban(ds))
    assert [f["counting"] for f in ket["frames"]] == [{"dog": 1}] * 4
    assert ket["corrections"]["dominant"] == "dog" and ket["corrections"]["relabeled"] == 1
    assert "teddy bear" not in ket["classes"]


def test_nhan_nham_van_duoc_dem_khi_hoi_rieng_ve_cho():
    ds = [[("dog", 0.9, (1, 1, 5, 5))], [("dog", 0.8, (1, 1, 5, 5))], [("teddy bear", 0.5, (1, 1, 5, 5))]]
    ket = phan_tich_khung_hinh(["a", "b", "c"], [0, 1, 2], "Có mấy con chó?", detector=_kich_ban(ds))
    assert [f["counting"].get("dog", 0) for f in ket["frames"]] == [1, 1, 1]


def test_gau_bong_tin_cay_cao_khong_bi_doi_va_khong_co_chu_dao_thi_giu_nguyen():
    ds = [[("teddy bear", 0.9, (1, 1, 5, 5))], [("dog", 0.9, (1, 1, 5, 5))]]
    ket = phan_tich_khung_hinh(["a", "b"], [0, 1], "", detector=_kich_ban(ds))
    assert ket["frames"][0]["counting"] == {"teddy bear": 1}  # chỉ 1 khung chó -> chưa đủ làm chủ đạo
    assert ket["corrections"]["relabeled"] == 0


def test_nhieu_duoi_nguong_bi_bo_va_do_tin_cay_thap_duoc_danh_dau_khong_chac():
    ds = [[("person", 0.2, (1, 1, 5, 5)), ("dog", 0.9, (1, 1, 5, 5))], [("person", 0.42, (1, 1, 5, 5))]]
    ket = phan_tich_khung_hinh(["a", "b"], [0, 1], "", detector=_kich_ban(ds))
    assert ket["frames"][0]["counting"] == {"dog": 1}  # 0.2 < 0.35: bỏ
    assert ket["frames"][1]["uncertain"] == {"person": 1}
    assert "không chắc: người 1" in khoi_cho_supervisor(ket, 2.0)


def test_cau_hoi_noi_dung():
    from app.agents.vision_agent.video import la_cau_hoi_noi_dung

    assert la_cau_hoi_noi_dung("Nội dung chi tiết về clip và có bao nhiêu vật thể trong clip")
    assert la_cau_hoi_noi_dung("trong clip đang làm gì vậy")
    assert not la_cau_hoi_noi_dung("Trong video có mấy con chó?")


def test_api_hoi_noi_dung_clip_thi_model_nhin_khung_truoc(he, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.agents.vision_agent.tools.default_detector", _detector_theo_thu_tu())
    da_goi = {}

    def _nhin(query, ds_so, config):
        da_goi["so"] = list(ds_so)
        return "Ba chú chó con vàng chơi trên nền xi măng.", {}

    monkeypatch.setattr("app.agents.supervisor.tools.xem_khung_video", _nhin)
    he.model.kich_ban(AIMessage(content="ok"))
    r = _gui_video(he, cau_hoi="Nội dung chi tiết về clip và có bao nhiêu vật thể")
    assert r.status_code == 200, r.text
    assert da_goi["so"] == [901, 902, 903, 904]
    tin = he.model.tin_nguoi_dung_cuoi
    assert "[VIDEO CONTENT" in tin and "Ba chú chó con vàng" in tin and "do NOT call vision_agent_tool" in tin


def test_api_cau_hoi_dem_thuan_tuy_khong_goi_model_nhin(he, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.agents.vision_agent.tools.default_detector", _detector_theo_thu_tu())
    monkeypatch.setattr(
        "app.agents.supervisor.tools.xem_khung_video",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("khong duoc goi")),
    )
    he.model.kich_ban(AIMessage(content="ok"))
    r = _gui_video(he, cau_hoi="Trong video có mấy con chó?")
    assert r.status_code == 200, r.text
    assert "[VIDEO CONTENT" not in he.model.tin_nguoi_dung_cuoi


def test_api_model_nhin_loi_thi_van_tra_loi_tu_yolo(he, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.agents.vision_agent.tools.default_detector", _detector_theo_thu_tu())
    monkeypatch.setattr("app.agents.supervisor.tools.xem_khung_video", lambda *a, **k: ("ERROR: VISION_LLM_FAILED", {}))
    he.model.kich_ban(AIMessage(content="ok"))
    r = _gui_video(he, cau_hoi="Mô tả clip này")
    assert r.status_code == 200, r.text
    assert "[VIDEO CONTENT" not in he.model.tin_nguoi_dung_cuoi and "[VIDEO]" in he.model.tin_nguoi_dung_cuoi


def _goi_xem_khung(monkeypatch, tmp_path, query, times=None):
    import app.agents.supervisor.tools as sup

    goi = []

    class _Llm:
        def invoke(self, m):
            goi.append(m)
            return AIMessage(content="ok")

    monkeypatch.setattr("app.core.llm.get_llm", lambda role, *a, **k: _Llm())
    anh = {}
    for so in range(901, 909):  # 8 khung: phải nhìn đủ, không bị cắt còn 5
        p = tmp_path / f"{so}.jpg"
        Image.new("RGB", (8, 8)).save(p)
        anh[so] = str(p)
    cfg = {"image_resolver": lambda so: anh.get(int(so))}
    if times:
        cfg["video_times"] = {so: t for so, t in zip(sorted(anh), times)}
    sup.xem_khung_video(query, sorted(anh), {"configurable": cfg})
    return goi[0]


def test_xem_khung_video_nhin_du_8_khung_va_ghi_gio(monkeypatch, tmp_path):
    m = _goi_xem_khung(monkeypatch, tmp_path, "Nội dung chi tiết về clip", times=[0, 2, 4, 6, 8.1, 10.1, 12.1, 14.1])
    nhan = [p["text"] for p in m[1].content if p.get("type") == "text"]
    assert "Khung 8 (t=14,1s):" in nhan and "Khung 5 (t=8,1s):" in nhan
    assert sum(1 for p in m[1].content if p.get("type") == "image_url") == 8


def test_xin_tom_tat_thi_dung_ban_ngan(monkeypatch, tmp_path):
    from app.agents.vision_agent.prompts import VIDEO_DETAIL_SYSTEM_PROMPT, VIDEO_FRAMES_SYSTEM_PROMPT

    ngan = _goi_xem_khung(monkeypatch, tmp_path, "Tóm tắt clip này ngắn gọn thôi")
    assert ngan[0].content.startswith(VIDEO_FRAMES_SYSTEM_PROMPT)
    chi_tiet = _goi_xem_khung(monkeypatch, tmp_path, "Nội dung chi tiết về clip")
    assert chi_tiet[0].content.startswith(VIDEO_DETAIL_SYSTEM_PROMPT)


# --- Model nhìn ảnh kiểm tra lại số đếm của YOLO ----------------------------------------
def test_doc_xac_minh_json_dung_va_sai():
    from app.agents.vision_agent.video import doc_xac_minh

    ok = doc_xac_minh(
        'Đây: {"frames":[{"n":1,"objects":{"Dog":2}},{"n":2,"objects":{}}],"notes":"gấu bông là chó"}', 2
    )
    assert ok == ([{"dog": 2}, {}], "gấu bông là chó")
    assert doc_xac_minh("khong co json", 2) is None
    assert doc_xac_minh('{"frames":[{"n":1,"objects":{"dog":2}}]}', 2) is None  # thiếu khung 2
    assert doc_xac_minh('{"frames":[{"n":1,"objects":{"dog":999}}]}', 1) is None  # số vô lý
    assert doc_xac_minh('{"frames":[{"n":1,"objects":{"dog":"hai"}}]}', 1) is None


def test_ap_dung_dem_doi_nhan_hop_thua_va_giu_hop_dung():
    from app.agents.vision_agent.video import ap_dung_dem

    kq = {
        "counting": {"teddy bear": 1, "person": 1},
        "detections": [
            {"class": "teddy bear", "confidence": 0.4, "bbox": [1, 1, 5, 5]},
            {"class": "person", "confidence": 0.9, "bbox": [6, 6, 9, 9]},
        ],
    }
    moi = ap_dung_dem(kq, {"dog": 1, "person": 1})
    assert moi["counting"] == {"dog": 1, "person": 1}
    lop = sorted(d["class"] for d in moi["detections"])
    assert lop == ["dog", "person"]
    chu = next(d for d in moi["detections"] if d["class"] == "dog")
    assert chu["relabeled_from"] == "teddy bear" and chu["bbox"] == [1, 1, 5, 5]
    # lớp YOLO bỏ sót chỉ có số đếm, không có hộp; hộp thừa không có chỗ đổi thì bỏ
    them = ap_dung_dem(kq, {"person": 1, "dog": 2})
    assert them["counting"]["dog"] == 2 and len(them["detections"]) == 2
    bot = ap_dung_dem(kq, {"person": 1})
    assert bot["counting"] == {"person": 1} and [d["class"] for d in bot["detections"]] == ["person"]


def test_phan_tich_voi_xac_minh_thay_so_dem_va_bo_danh_dau_khong_chac():
    ds = [
        [("teddy bear", 0.45, (1, 1, 5, 5))],
        [("person", 0.4, (1, 1, 5, 5)), ("dog", 0.9, (6, 6, 9, 9))],
    ]
    ket = phan_tich_khung_hinh(
        ["a", "b"], [0, 1], "", detector=_kich_ban(ds),
        xac_minh=lambda da_sua, ds_t: ([{"dog": 2}, {"dog": 2}], "gấu bông và người đều là chó con"),
    )
    assert [f["counting"] for f in ket["frames"]] == [{"dog": 2}, {"dog": 2}]
    assert all(f["uncertain"] == {} for f in ket["frames"])
    assert ket["corrections"]["verified"] is True
    tin = khoi_cho_supervisor(ket, 2.0)
    assert "CHECKED by a vision model" in tin and "gấu bông và người đều là chó con" in tin


def test_xac_minh_that_bai_thi_dung_so_dem_yolo():
    ds = [[("dog", 0.9, (1, 1, 5, 5))]]
    ket = phan_tich_khung_hinh(["a"], [0], "", detector=_kich_ban(ds), xac_minh=lambda *_: None)
    assert ket["frames"][0]["counting"] == {"dog": 1} and ket["corrections"]["verified"] is False


def test_tao_xac_minh_goi_model_mot_luot_voi_so_dem_yolo(monkeypatch, tmp_path):
    from app.agents.vision_agent.video import tao_xac_minh

    goi = []

    class _Llm:
        def invoke(self, m):
            goi.append(m)
            return AIMessage(content='{"frames":[{"n":1,"objects":{"dog":2}},{"n":2,"objects":{"dog":1}}],"notes":""}')

    duong = []
    for i in range(2):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (8, 8)).save(p)
        duong.append(str(p))
    da_sua = [{"counting": {"teddy bear": 1}, "detections": []}, {"counting": {}, "detections": []}]
    kq = tao_xac_minh(duong, [0, 2], vision_llm=_Llm())(da_sua, [0.0, 2.0])
    assert kq[:2] == ([{"dog": 2}, {"dog": 1}], "")
    assert kq[2] == [None, None]  # định dạng cũ (dict) không có hộp -> chỉ dùng số đếm
    assert len(goi) == 1
    chu = [p["text"] for p in goi[0][1].content if p.get("type") == "text"]
    assert "Khung 2 (t=2s):" in chu and any("Khung 1 (t=0s): gấu bông 1" in c for c in chu)


def test_api_xac_minh_bat_thi_supervisor_nhan_so_dem_da_sua(he, monkeypatch):  # noqa: F811
    from dataclasses import replace

    import app.api as api

    monkeypatch.setattr(api, "settings", replace(api.settings, video_verify=True))
    monkeypatch.setattr("app.agents.vision_agent.tools.default_detector", _detector_theo_thu_tu())
    monkeypatch.setattr(
        "app.agents.vision_agent.video.tao_xac_minh",
        lambda duong, ds_t: (lambda da_sua, t: ([{"dog": 2}] * len(da_sua), "mọi vật đều là chó con")),
    )
    he.model.kich_ban(AIMessage(content="ok"))
    r = _gui_video(he)
    assert r.status_code == 200, r.text
    tin = he.model.tin_nguoi_dung_cuoi
    assert "t=2s: chó 2" in tin and "CHECKED by a vision model" in tin
    assert r.json()["video"]["classes"]["dog"]["max"] == 2


# --- Model vẽ hộp từng vật (đếm + định vị chính xác hơn YOLO nhỏ) --------------------------
JSON_CO_HOP = (
    '{"frames":[{"n":1,"objects":['
    '{"label":"Dog","box_2d":[100,200,500,600]},{"label":"dog","box_2d":[0,0,1000,500]},'
    '{"label":"bowl","box_2d":[800,800,900,900]}]},{"n":2,"objects":[]}],"notes":"chim là chó con"}'
)


def test_doc_xac_minh_dang_danh_sach_vat_co_hop():
    from app.agents.vision_agent.video import doc_hop_xac_minh, doc_xac_minh

    assert doc_xac_minh(JSON_CO_HOP, 2) == ([{"dog": 2, "bowl": 1}, {}], "chim là chó con")
    hop = doc_hop_xac_minh(JSON_CO_HOP, 2, [(400, 200), (400, 200)])
    # box_2d [ymin,xmin,ymax,xmax] 0-1000 -> [x1,y1,x2,y2] pixel
    assert hop[0][0] == {"class": "dog", "bbox": [80, 20, 240, 100], "source": "vision"}
    assert hop[1] == []


def test_hop_hong_thi_khung_do_chi_dung_so_dem():
    from app.agents.vision_agent.video import doc_hop_xac_minh

    xau = '{"frames":[{"n":1,"objects":[{"label":"dog","box_2d":[500,500,100,100]}]}]}'  # ymax < ymin
    assert doc_hop_xac_minh(xau, 1, [(100, 100)]) == [None]
    thieu = '{"frames":[{"n":1,"objects":[{"label":"dog"}]}]}'
    assert doc_hop_xac_minh(thieu, 1, [(100, 100)]) == [None]


def test_phan_tich_dung_hop_cua_model_thay_hop_yolo_sai():
    ds = [[("bird", 0.45, (1, 1, 5, 5)), ("bird", 0.33, (6, 6, 9, 9))]]
    hop = [[
        {"class": "dog", "bbox": [1, 1, 5, 5], "source": "vision"},
        {"class": "dog", "bbox": [6, 6, 9, 9], "source": "vision"},
        {"class": "dog", "bbox": [2, 2, 4, 4], "source": "vision"},
    ]]
    ket = phan_tich_khung_hinh(
        ["a"], [5.5], "", detector=_kich_ban(ds), xac_minh=lambda *_: ([{"dog": 3}], "chim là chó", hop)
    )
    f = ket["frames"][0]
    assert f["counting"] == {"dog": 3} and f["source"] == "vision" and len(f["detections"]) == 3
    assert "bird" not in ket["classes"] and ket["classes"]["dog"]["max"] == 3


def test_ten_dong_nghia_duoc_gom_ve_lop_coco():
    from app.agents.vision_agent.video import doc_xac_minh

    txt = '{"frames":[{"n":1,"objects":[{"label":"Puppy","box_2d":[0,0,10,10]},{"label":"girl","box_2d":[0,0,10,10]}]}]}'
    assert doc_xac_minh(txt, 1)[0] == [{"dog": 1, "person": 1}]
