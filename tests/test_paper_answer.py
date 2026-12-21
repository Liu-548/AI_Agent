"""Câu trả lời gom ý: bằng chứng, đếm bài, chia chung / riêng, soi con số. Không gọi mạng/LLM."""

import pytest

from app.agents.research_agent import paper_answer as pa, paper_review as pr
from app.agents.research_agent.paper_answer import BangChung, NhomY
from tests.test_paper_review import AIGia, bai, chay, nguon  # noqa: F401 - nguon là fixture

ABSTRACT = ("We followed 1 000 children. PM<sub>2.5</sub> was not associated with asthma symptoms. "
            "FEV1 fell by 7.68 mL (2.1%) per 10.7 µg/m³ increase. Girls were more affected than boys.")


# --- Bằng chứng (TL-02) ------------------------------------------------------ #
def test_cau_trich_phai_co_that_va_duoc_noi_ra_tron_cau():
    # AI cắt mất chữ "not": lấy lại trọn câu gốc
    assert "was not associated" in pa.cau_chua("associated with asthma symptoms", ABSTRACT)
    assert pa.cau_chua("pm2.5 was NOT associated with  asthma", ABSTRACT)
    assert pa.cau_chua("asthma symptoms. FEV1 fell by 7.68 mL", ABSTRACT).count(".") >= 3  # vắt qua hai câu
    for bia in ("FEV1 fell by 9.99 mL per", "Girls were", "", "children [...] PM2.5 was not associated"):
        assert pa.cau_chua(bia, ABSTRACT) == ""


def test_lay_bang_chung():
    raw = [{"quote": "FEV1 fell by 7.68 mL (2.1%)", "point": "FEV1 giảm 7,68 mL, tức khoảng 2%.", "q": 2},
           {"quote": "Girls were more affected than boys", "point": "Bé gái bị nặng hơn 30%.", "q": 9},
           {"quote": "This sentence is not in the abstract", "point": "Bịa.", "q": 1}, "rác", {"quote": None}]
    a, b = pa.lay_bang_chung(raw, 4, ABSTRACT, 2)
    assert (a.bai, a.y, a.hoi) == (4, "FEV1 giảm 7,68 mL, tức khoảng 2%.", 2)
    assert (b.y, b.hoi) == ("Girls were more affected than boys.", 0)  # ý có số lạ -> dùng câu gốc
    assert pa.lay_bang_chung("không phải list", 1, ABSTRACT, 2) == []


# --- Con số (TL-04) ----------------------------------------------------------- #
@pytest.mark.parametrize("cau, dung", [
    ("FEV1 giảm 7,68 mL khi PM2.5 tăng 10,7 µg/m³ [1].", True),
    ("FEV1 giảm khoảng 2% [1].", True),                       # làm tròn 2.1
    ("Nghiên cứu theo dõi 1.000 trẻ [1].", True),             # nguồn ghi "1 000"
    ("Giống GPT-4, COVID-19 và PM 10, đây chỉ là tên [1].", True),
    ("Nguy cơ tăng 8,3% [2].", True),
    ("Tương đương 30 lượt trên mỗi 1.000 trẻ [1].", False),   # số AI bịa ở lượt thử 18/12
    ("FEV1 giảm 3% [1].", False),
    ("Nguy cơ tăng 8,3% [1].", False),                        # đúng số, sai bài
    ("FEV1 giảm 7,68 mL [2], còn nguy cơ tăng 8,3% [1].", False),  # hai số bị tráo nguồn
    ("FEV1 giảm 7,68 mL [1], còn nguy cơ tăng 8,3% [2].", True),
    ("Bài [1] thấy FEV1 giảm 7,68 mL, còn bài [2] thấy nguy cơ tăng 8,3%.", True),
    ("Hai bài cùng thấy ảnh hưởng xấu [1][2].", True),
    ("Bốn bài cùng thấy ảnh hưởng xấu [1][2].", False),
    ("4 nghiên cứu cùng thấy ảnh hưởng xấu [1], [2].", False),
    ("Kết quả được khẳng định lại [7].", False),              # bài không có bằng chứng
])
def test_cau_co_can_cu(cau, dung):
    so = {1: pa._so_cua_nguon(ABSTRACT), 2: pa._so_cua_nguon("Risk rose by 8.3% in three cities.")}
    assert pa.cau_co_can_cu(cau, so) is dung


def test_hang_nghin_va_so_le():
    def bang(a, b):
        return pa._khop(pa.cac_so(a)[0], pa._so_cua_nguon(b))

    assert bang("1.200", "1,200") and bang("1200", "1 200") and bang("0,125", "0.125") and bang("1.234,5", "1,234.5")
    assert bang("3", "three cities") and not bang("12", "1.2") and not bang("130", "131") and not bang("125", "0.125")


# --- Gom và chia ý (TL-18, TL-19) --------------------------------------------- #
def bc(n, y="ý", **kw):
    return BangChung(n, kw.pop("trich", f"Finding of paper {n}."), y, **kw)


def test_mot_bai_ba_bang_chung_van_la_mot_bai():
    nhom = pa.gom_y([{"idea": "Ý gom", "support": ["E1", "E2", "E3", "E4"]}], [bc(1), bc(1), bc(1), bc(2)])
    assert pa.so_bai(nhom[0].ung_ho) == [1, 2]
    chung, rieng = pa.chia_y(nhom)
    assert not chung and pa.liet_ke_y_rieng(rieng) == "- Bài [1] và [2]: Ý gom."


def test_gom_y_khong_lam_mat_bang_chung():
    ds = [bc(1, "a"), bc(2, "b"), bc(3, "c")]
    raw = [{"idea": "Tăng 50%", "support": ["E1", "E2", "E99"], "against": ["E1"]}, "rác", {"idea": "rỗng"}]
    nhom = pa.gom_y(raw, ds)
    assert [(n.y, pa.so_bai(n.ung_ho)) for n in nhom] == [("a", [1, 2]), ("c", [3])]  # ý có số lạ bị thay
    assert len(pa.gom_y(None, ds)) == 3  # AI hỏng: mỗi bằng chứng một ý


def test_y_trai_chieu_luon_o_doan_chung():
    nhom = pa.gom_y([{"idea": "Có hại", "support": ["E1"], "against": ["E2"]}], [bc(1), bc(2, "Không thấy liên quan.")])
    chung, rieng = pa.chia_y(nhom)
    assert len(chung) == 1 and not rieng and 'CONTRARY [2] "Finding of paper 2."' in pa.khoi_y_chung(chung, ["h"], 5_000)
    assert pa.them_y_trai("Có hại [1].", chung).endswith("Tuy vậy, bài [2] cho kết quả khác: Không thấy liên quan.")
    assert pa.them_y_trai("Có hại [1], riêng [2] thì không.", chung) == "Có hại [1], riêng [2] thì không."


def test_qua_nhieu_y_le_thi_noi_ro():
    assert pa.liet_ke_y_rieng([NhomY("ý", [bc(i)]) for i in range(1, 14)]).endswith("- Còn 3 ý lẻ khác không liệt kê ở đây.")


# --- Soi bản nháp (TL-04, TL-20) ---------------------------------------------- #
def test_soi_tra_loi():
    nhap = ("Dưới đây là câu trả lời:\n### Trả lời\n"
            "12.5% là mức tăng được ghi nhận【1】. Mức này tương đương 30 lượt khám [1]. Hai bài cùng hướng [1, 2].\n"
            "Xem thêm tại https://bia.example [1]. Bụi nhỏ có thể vào sâu trong phổi. Tuy nhiên.\n\n"
            "Đoạn hai vẫn còn nguyên [2].\n"
            "### Chưa rõ nguồn\n- WHO khuyến nghị 10 µg/m³ mỗi năm.\n- PM2.5 có thể gây viêm đường thở.\n"
            "- Ý thứ ba không có nguồn.\n- Ý thứ tư không có nguồn.\nNGUỒN\n[1] bịa")
    doan, chua_ro, xoa = pa.soi_tra_loi(nhap, [bc(1, trich="A 12.5% gain was seen."), bc(2)])
    assert doan == "12.5% là mức tăng được ghi nhận[1]. Hai bài cùng hướng [1][2].\n\nĐoạn hai vẫn còn nguyên [2]."
    assert chua_ro == ["Bụi nhỏ có thể vào sâu trong phổi.", "PM2.5 có thể gây viêm đường thở.", "Ý thứ ba không có nguồn."]
    assert xoa == 3  # câu 30 lượt, câu có link, câu WHO


def test_doan_mau_da_duyet_di_qua_nguyen_ven():
    """Đoạn mẫu ở mục 3 của kế hoạch 18/12: bộ kiểm tra không được xóa nhầm câu đúng."""
    mau = ("Khi nồng độ PM2.5 tăng, chức năng phổi của trẻ thường kém đi và trẻ phải nhập viện nhiều hơn [1][2][4]. "
           "Bốn bài cùng thấy chức năng phổi giảm, từ học sinh khỏe mạnh đến trẻ bị hen [1][4][5][8]. "
           "Mức giảm FEV1 là 1,0% cho mỗi khoảng tứ phân vị PM2.5 [1], 131 mL khi PM2.5 tăng 10,7 µg/m³ [5], "
           "và 7,68 mL khi liều hít vào tăng 1 µg/kg mỗi ngày [4]. "
           "Cùng chiều đó, ba bài thấy số lượt khám hoặc nhập viện tăng [2][6][7]; riêng nhập viện do hen ở trẻ "
           "0–4 tuổi tăng 8,3% cho mỗi 10 µg/m³ [6]. "
           "Tuy vậy, ở 271 trẻ hen sống nơi PM2.5 thấp, triệu chứng liên quan tới ozone chứ không phải PM2.5 [3].")
    ds = [bc(1, trich="An IQR increase in PM2.5 was associated with a 1.0% decrease in FEV1."),
          bc(2), bc(3, trich="Among 271 children, ozone but not PM2.5 was associated with symptoms."),
          bc(4, trich="FEV1 fell by 7.68 mL per 1 µg/kg/day increase in inhaled dose."),
          bc(5, trich="FEV1 fell by 131 mL per 10.7 µg/m3 increase in PM2.5."),
          bc(6, trich="Asthma admissions at ages 0-4 years rose by 8.3% per 10 μg/m3."), bc(7), bc(8)]
    assert pa.soi_tra_loi("### Trả lời\n" + mau, ds) == (mau, [], 0)


def test_tieu_de_tung_y_duoc_giu_khong_thanh_cau_chua_ro_nguon():
    nhap = ("### Trả lời\n**PM2.5 là gì và nguồn gốc**\nĐoạn một có nguồn [1] .\n#### Mức độ\nĐoạn hai [2].\n"
            "**Ý không còn câu nào**\nCâu bịa có số 99% [1].\n### Chưa rõ nguồn\n**Tiêu đề lạc ở đây nữa**\n")
    doan, chua_ro, xoa = pa.soi_tra_loi(nhap, [bc(1), bc(2)])
    assert doan == "### PM2.5 là gì và nguồn gốc\n\nĐoạn một có nguồn [1].\n\n### Mức độ\n\nĐoạn hai [2]."
    assert chua_ro == [] and xoa == 1 and pa.so_cau(doan) == 2


# --- Cả luồng ------------------------------------------------------------------ #
def test_thu_tu_bao_cao_va_y_chua_tra_loi(nguon):  # noqa: F811
    nguon(arxiv=[bai(i) for i in range(1, 5)])
    ai = AIGia(sub_questions=["Mức tăng bao nhiêu?", "Vì sao tăng?"],
               nhom=[{"idea": "Đều tăng", "support": ["E1", "E2", "E3"]}],
               tra_loi=pr_nhap("Cơ chế này đã được nhắc tới từ lâu."))
    kq = chay(ai)
    moc = [kq.report_md.index(x) for x in (
        "## Trả lời\nBa bài", "**Chưa trả lời được:** Vì sao tăng?", "## Ý chỉ có ở một vài bài\n- Chỉ bài [4]: Ý của Paper number 4.",
        "## Chưa rõ nguồn (AI bổ sung, cần kiểm tra)\n- Cơ chế này", "## Danh sách bài báo", "## Tóm tắt từng bài",
        "## Tài liệu tham khảo")]
    assert moc == sorted(moc) and kq.report_md in kq.markdown
    assert "1. Mức tăng bao nhiêu?\n2. Vì sao tăng?" in ai.prompts["summary"][0]
    assert "Reported by 3 paper(s): [1][2][3]" in ai.prompts["answer"][0] and len(ai.prompts["answer"]) == 1


def pr_nhap(chua_ro):
    from tests.test_paper_review import TRA_LOI

    return TRA_LOI + f"- {chua_ro}"


def test_cau_hoi_con_thieu_thi_dung_cau_goc():
    assert pr.lam_sach_cau_hoi(["một"], "câu gốc") == pr.lam_sach_cau_hoi(None, "câu gốc") == ["câu gốc"]
    assert pr.lam_sach_cau_hoi(["a", "a", " b ", 3, "c", "d", "e"], "x") == ["a", "b", "c", "d"]


def test_khong_co_bang_chung_thi_khong_goi_answer(nguon):  # noqa: F811
    nguon(arxiv=[bai(1), bai(2), bai(3)])
    ai = AIGia()
    ai.bang_chung = lambda *a: [{"quote": "made up quote that is not there", "point": "Bịa.", "q": 1}]
    kq = chay(ai)
    assert kq.status == "ok" and pr.KHONG_BANG_CHUNG in kq.report_md
    assert ai.prompts["group"] == ai.prompts["answer"] == [] and len(ai.prompts["summary"]) == 2  # đọc lại đúng một lần
    assert any(n.startswith("Chưa rút được bằng chứng từ bài [1] Paper number 1; [2]") for n in kq.notes)
    assert kq.papers[0].goal == "Mục tiêu thử."


def test_chi_doc_lai_bai_thieu_bang_chung(nguon):  # noqa: F811
    nguon(arxiv=[bai(1), bai(2), bai(3)])
    ai = AIGia()
    lan = []
    that = ai.bang_chung
    ai.bang_chung = lambda td, ab: that(td, ab) if td != "Paper number 2" or lan.append(td) or len(lan) > 1 else []
    kq = chay(ai)
    assert len(ai.prompts["summary"]) == 2 and "[1] " not in ai.prompts["summary"][1].split("PAPERS:\n")[1]
    assert not any("bằng chứng" in n for n in kq.notes)


def test_khong_co_diem_chung_thi_noi_ro(nguon):  # noqa: F811
    nguon(arxiv=[bai(1), bai(2), bai(3)])
    ai = AIGia(nhom=[])
    kq = chay(ai)
    assert pr.CHUA_CO_DIEM_CHUNG in kq.report_md and kq.report_md.count("- Chỉ bài [") == 3
    assert ai.prompts["answer"] == []


@pytest.mark.parametrize("nhap", [RuntimeError("429"), "", "### Trả lời\nTất cả đều bịa ra hết cả [9]."])
def test_ban_nhap_hong_thi_viet_lai_mot_lan_roi_liet_ke_y(nguon, nhap):  # noqa: F811
    nguon(arxiv=[bai(i) for i in range(1, 5)])
    ai = AIGia(tra_loi=nhap, nhom=[{"idea": "Đều tăng", "support": ["E1", "E2", "E3"], "against": ["E4"]}])
    kq = chay(ai)
    assert kq.status == "ok" and len(ai.prompts["answer"]) == 2 and "draft was rejected" in ai.prompts["answer"][1]
    assert ("## Trả lời\n- Đều tăng [1][2][3].\n\nTuy vậy, bài [4] cho kết quả khác: Ý của Paper number 4.") in kq.report_md
    assert pr.CHUA_VIET_DUOC in kq.notes


# --- Toàn văn (đợt 2) và Chuyên sâu ------------------------------------------ #
def test_chon_doan_bo_tai_lieu_tham_khao_va_giu_thu_tu():
    from app.agents.research_agent import paper_fulltext as ft

    than = " ".join(f"Sentence {i} about weather and cats." for i in range(60))
    lien_quan = "Lung function fell with PM2.5 exposure in children. "
    text = lien_quan + than + " Pul- monary lung damage was seen. " + than + " References " + lien_quan * 30
    doan = ft.chon_doan(text, ["PM2.5 children lung function", "pulmonary damage"], 2)
    assert len(doan) == 2 and doan[0].startswith("Lung function fell") and "Pulmonary lung damage" in doan[1]
    assert all(len(d) <= 2 * ft.DO_DAI_DOAN for d in doan) and ft.chon_doan("", ["x"], 3) == []


def test_doc_toan_van_qua_gio_thi_bo_qua(monkeypatch):
    import time

    from app.agents.research_agent import paper_fulltext as ft

    monkeypatch.setattr(ft, "link_mo", lambda r: [r.title])
    monkeypatch.setattr(ft, "_tai", lambda r: time.sleep(2) or "" if r.title == "slow" else "Lung data here.")
    ket = ft.doc_toan_van({1: bai(1, title="fast"), 2: bai(2, title="slow")}, ["lung"], 3, 0.5)
    assert ket == {1: ["Lung data here."]}
    assert ft.doc_toan_van({1: bai(1)}, ["lung"], 0, 5) == {}


def test_bang_chung_lay_tu_toan_van_va_che_do_sau(nguon, monkeypatch):  # noqa: F811
    from app.agents.research_agent import paper_fulltext as ft

    nguon(arxiv=[bai(i) for i in range(1, 5)])
    doan = "In the full cohort, FEV1 fell by 131 mL per 10.7 ug/m3 increase in exposure."
    monkeypatch.setattr(ft, "doc_toan_van", lambda recs, kw, n, giay: {1: [doan]} if n == 6 else {})
    ai = AIGia(sub_questions=["a", "b", "c", "d"])
    goc = ai.bang_chung
    ai.bang_chung = lambda td, ab: goc(td, ab) + ([{"quote": doan, "point": "FEV1 giảm 131 mL.", "q": 2}]
                                                if "FULL TEXT" in ab else [])
    ai._summary = lambda p, s=ai._summary: s(p.replace("\nFULL TEXT EXCERPTS:\n", " FULL TEXT "))
    kq = chay(ai, mode="deep")
    assert "4-6 short Vietnamese" in ai.prompts["plan"][0] and "IN-DEPTH" in ai.prompts["summary"][0]
    assert "300-450 words" in ai.prompts["answer"][0] and "FULL TEXT EXCERPTS" in ai.prompts["summary"][0]
    assert [p.full_text for p in kq.papers] == [True, False, False, False]
    assert "- **Đã đọc:** abstract và đoạn liên quan trong toàn văn bản mở" in kq.report_md
    assert "## So sánh các nghiên cứu\n| # | Năm |" in kq.report_md and "| [1] | 2023 | Cách làm. |" in kq.report_md
    assert "Đọc thêm đoạn liên quan trong toàn văn bản mở của 1/4 bài" in kq.markdown
    assert len(ai.prompts["summary"][0].split("PAPERS:\n")[1].split("\n\n[")) == 3  # có toàn văn: 3 bài một lượt
    kq2 = chay(AIGia())
    assert "So sánh các nghiên cứu" not in kq2.report_md and "Tóm tắt dựa trên abstract" in kq2.markdown


def test_chuyen_sau_viet_tu_moi_y_va_viet_lai_khi_qua_ngan(nguon, monkeypatch):  # noqa: F811
    from app.agents.research_agent import paper_fulltext as ft

    nguon(arxiv=[bai(i) for i in range(1, 6)])
    monkeypatch.setattr(ft, "doc_toan_van", lambda *a: {})
    ngan = "### Trả lời\nA tăng [1][2][3]. B giảm [4]. C khác [1].\n"
    dai = "### Trả lời\n" + " ".join(f"Câu số liệu thứ {chr(65 + i)} vẫn rất dài và đủ ý [1][2][3]." for i in range(3)) * 30
    ai = AIGia(sub_questions=["a", "b"], nhom=[{"idea": "Chung", "support": ["E1", "E2", "E3"]},
                                              {"idea": "Lẻ của bốn", "support": ["E4"]}, {"idea": "Lẻ của năm", "support": ["E5"]}])
    lan = iter([ngan, dai])
    ai._answer = lambda _: next(lan)
    kq = chay(ai, mode="deep")
    assert len(ai.prompts["answer"]) == 2 and "far too short" in ai.prompts["answer"][1]
    assert "Reported by 1 paper(s): [4]" in ai.prompts["answer"][0]
    assert "Câu số liệu thứ A" in kq.report_md and "## Ý chỉ có ở một vài bài\n- Chỉ bài [4]" in kq.report_md
    ai2 = AIGia(nhom=[{"idea": "Chung", "support": ["E1", "E2", "E3"]}, {"idea": "Lẻ", "support": ["E4"]}])
    assert chay(ai2).status == "ok" and "Reported by 1 paper" not in ai2.prompts["answer"][0]  # bản thường giữ như cũ


def test_cau_lan_chu_han_bi_xoa():
    nhap = "### Trả lời\nCâu đúng có nguồn hẳn hoi [1]. Hệ thống làm giàu khí溶胶 rất mới [1].\n### Chưa rõ nguồn\n- Ý nền 背景 không có nguồn nào.\n"
    assert pa.soi_tra_loi(nhap, [bc(1)]) == ("Câu đúng có nguồn hẳn hoi [1].", [], 2)
