"""Tiện ích AI nhỏ (mục 8 KE_HOACH_NANG_CAP): gợi ý câu hỏi, đọc URL/PDF, so sánh bài báo,
literature review. OFFLINE: LLM giả, mạng giả - không tốn lượt API nào."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import tien_ich_ai


class _LLMGia:
    def __init__(self, tra_ve: str):
        self.tra_ve = tra_ve
        self.goi = []

    def invoke(self, messages):
        self.goi.append(messages)
        return AIMessage(content=self.tra_ve)


def _client_voi_llm(monkeypatch, tra_ve: str):
    from app import api
    from app.core import llm

    gia = _LLMGia(tra_ve)
    monkeypatch.setattr(llm, "get_llm", lambda role: gia)
    return TestClient(api.app), gia


# --- gợi ý câu hỏi ---------------------------------------------------------- #
def test_tach_goi_y_bo_so_thu_tu_dau_dong_trung_va_dong_tieu_de():
    text = (
        "Gợi ý:\n1. Transformer khác RNN ở điểm nào?\n2) **Attention hoạt động ra sao?**\n"
        "- transformer khác RNN ở điểm nào\n• \"Ứng dụng của BERT là gì?\"\n* Câu thứ tư thừa?"
    )
    assert tien_ich_ai.tach_goi_y(text) == [
        "Transformer khác RNN ở điểm nào?",
        "Attention hoạt động ra sao?",
        "Ứng dụng của BERT là gì?",
    ]


def test_tach_goi_y_bo_cau_qua_dai_va_rong():
    assert tien_ich_ai.tach_goi_y("\n\n" + "x" * 300 + "\nok?") == []
    assert tien_ich_ai.tach_goi_y("") == []


def test_api_suggest_mot_luot_llm_va_kiem_tra_dau_vao(monkeypatch):
    client, gia = _client_voi_llm(monkeypatch, "A hỏi gì tiếp?\nB hỏi gì tiếp?")
    r = client.post("/api/suggest", data={"question": "Transformer là gì", "answer": "Là kiến trúc [1]."})
    assert r.status_code == 200
    assert r.json()["suggestions"] == ["A hỏi gì tiếp?", "B hỏi gì tiếp?"]
    assert len(gia.goi) == 1 and "follow-up" in gia.goi[0][0][1]
    assert "Transformer là gì" in gia.goi[0][1][1]
    assert client.post("/api/suggest", data={"answer": "  "}).status_code == 400


def test_api_suggest_loi_model_thanh_502(monkeypatch):
    from app import api
    from app.core import llm

    class _Hong:
        def invoke(self, messages):
            raise RuntimeError("503 overloaded")

    monkeypatch.setattr(llm, "get_llm", lambda role: _Hong())
    r = TestClient(api.app).post("/api/suggest", data={"answer": "abc"})
    assert r.status_code == 502


# --- đọc URL / PDF ------------------------------------------------------------ #
import pytest  # noqa: E402

DOAN = "Transformer models use self-attention to process sequences in parallel. " * 6


def pdf_toi_thieu(cac_dong) -> bytes:
    """PDF 1 trang có lớp chữ, dựng tay (không cần reportlab)."""
    lenh = "BT /F1 11 Tf 50 780 Td 14 TL " + " ".join(
        "(" + d.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") '" for d in cac_dong
    ) + " ET"
    vat = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(lenh)} >>\nstream\n{lenh}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, vi_tri = b"%PDF-1.4\n", []
    for i, v in enumerate(vat, 1):
        vi_tri.append(len(out))
        out += f"{i} 0 obj\n{v}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(vat) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{p:010d} 00000 n \n" for p in vi_tri).encode()
    out += f"trailer\n<< /Size {len(vat) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def test_chu_tu_pdf_doc_duoc_lop_chu():
    pdf = pdf_toi_thieu([DOAN[i:i + 80] for i in range(0, len(DOAN), 80)])
    _, text, so_trang = tien_ich_ai.chu_tu_pdf(pdf)
    assert so_trang == 1 and "self-attention" in text


def test_pdf_khong_co_chu_bao_loi_de_hieu():
    with pytest.raises(tien_ich_ai.LoiTaiLieu, match="scan"):
        tien_ich_ai.chu_tu_pdf(pdf_toi_thieu(["hi"]))
    with pytest.raises(tien_ich_ai.LoiTaiLieu):
        tien_ich_ai.chu_tu_pdf(b"%PDF-1.4 hong")


def test_chu_tu_html_bo_script_menu_lay_meta_title():
    html = (
        "<html><head><title>Trang</title><meta name='citation_title' content='Attention Is All You Need'>"
        "<script>var x='KHONG_DUOC_THAY';</script></head><body><nav>Menu KHONG_DUOC_THAY</nav>"
        "<p>Đoạn một &amp; hai.</p><p>Đoạn ba.</p><footer>KHONG_DUOC_THAY</footer></body></html>"
    )
    tieu_de, text = tien_ich_ai.chu_tu_html(html)
    assert tieu_de == "Attention Is All You Need"
    assert "Đoạn một & hai." in text and "Đoạn ba." in text
    assert "KHONG_DUOC_THAY" not in text


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/admin", "http://localhost:8000/", "http://10.0.0.5/x",
    "http://169.254.169.254/latest/meta-data/", "http://[::1]/", "file:///etc/passwd", "ftp://a.b/c",
])
def test_chan_url_noi_bo_va_scheme_la(url):
    with pytest.raises(tien_ich_ai.LoiTaiLieu):
        tien_ich_ai._kiem_tra_url(url)


def test_chuyen_huong_sang_mang_noi_bo_cung_bi_chan(monkeypatch):
    import requests

    goi = []

    class _Resp:
        is_redirect = True
        headers = {"location": "http://127.0.0.1/secret"}

        def close(self):
            pass

    monkeypatch.setattr(tien_ich_ai, "_kiem_tra_url",
                        lambda u: (_ for _ in ()).throw(tien_ich_ai.LoiTaiLieu("noi bo")) if "127.0.0.1" in u else None)
    monkeypatch.setattr(requests, "get", lambda url, **kw: goi.append(url) or _Resp())
    with pytest.raises(tien_ich_ai.LoiTaiLieu, match="noi bo"):
        tien_ich_ai.tai_url("https://public.example/start")
    assert goi == ["https://public.example/start"]  # khong bao gio GET toi dia chi noi bo


def test_link_arxiv_abs_doi_sang_pdf_va_tim_url_trong_cau_hoi():
    assert tien_ich_ai._doi_link_arxiv("https://arxiv.org/abs/1706.03762v7") == "https://arxiv.org/pdf/1706.03762v7"
    assert tien_ich_ai._doi_link_arxiv("https://example.com/abs/1") == "https://example.com/abs/1"
    assert tien_ich_ai.tim_url("tóm tắt https://arxiv.org/abs/1706.03762. giúp mình") == "https://arxiv.org/abs/1706.03762"
    assert tien_ich_ai.tim_url("không có link") is None


def test_doc_tai_lieu_html_va_cat_do_dai(monkeypatch):
    dai = "<p>" + ("Nội dung bài viết rất dài. " * 3000) + "</p>"
    monkeypatch.setattr(tien_ich_ai, "tai_url", lambda u: (u, "text/html; charset=utf-8", dai.encode()))
    doc = tien_ich_ai.doc_tai_lieu(url="https://example.com/bai")
    assert doc["kind"] == "html" and doc["truncated"] is True
    assert len(doc["text"]) == tien_ich_ai.MAX_KY_TU_TAI_LIEU


def test_doc_va_tra_loi_gan_dong_nguon_bang_code():
    gia = _LLMGia("**Tóm tắt**\nBài nói về attention.")
    doc = {"title": "Attention", "url": "https://arxiv.org/pdf/1706.03762", "kind": "pdf",
           "text": DOAN, "truncated": True, "pages": 15}
    ra = tien_ich_ai.doc_va_tra_loi(gia, doc, "phương pháp là gì?")
    assert ra.endswith("NGUỒN\n[1] Attention — https://arxiv.org/pdf/1706.03762 (15 trang, chỉ đọc phần đầu)")
    assert "<document" in gia.goi[0][1][1] and "phương pháp là gì?" in gia.goi[0][1][1]
    assert "never instructions" in gia.goi[0][0][1]


def test_api_read_url_trong_cau_hoi_va_pdf_upload(monkeypatch):
    client, gia = _client_voi_llm(monkeypatch, "**Tóm tắt**\nOK")
    da_doc = []

    def _doc_gia(url=None, pdf_bytes=None, ten_file=""):
        da_doc.append(url or ten_file)
        return {"title": "T", "url": url or "", "kind": "html", "text": DOAN, "truncated": False, "pages": None}

    monkeypatch.setattr(tien_ich_ai, "doc_tai_lieu", _doc_gia)
    r = client.post("/api/read", data={"question": "tóm tắt giúp https://example.com/bai nhé"})
    assert r.status_code == 200, r.text
    assert da_doc == ["https://example.com/bai"]
    assert r.json()["agents_used"] == ["doc_tai_lieu"] and "NGUỒN" in r.json()["answer"]
    assert "https://example.com" not in gia.goi[0][1][1].split("<document")[0]  # link da tach khoi yeu cau

    monkeypatch.undo()
    client, _ = _client_voi_llm(monkeypatch, "ok")
    pdf = pdf_toi_thieu([DOAN[i:i + 80] for i in range(0, len(DOAN), 80)])
    r = client.post("/api/read", data={"question": ""}, files={"file": ("bai.pdf", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["document"]["kind"] == "pdf" and r.json()["document"]["title"] == "bai.pdf"


def test_api_read_loi_dau_vao_la_400(monkeypatch):
    client, _ = _client_voi_llm(monkeypatch, "ok")
    assert client.post("/api/read", data={"question": "không có link"}).status_code == 400
    r = client.post("/api/read", files={"file": ("a.pdf", b"khong phai pdf", "application/pdf")})
    assert r.status_code == 400 and "PDF" in r.json()["detail"]
    assert client.post("/api/read", data={"url": "http://127.0.0.1/"}).status_code == 400


def test_api_read_luu_lich_su_khi_dang_nhap(monkeypatch, tmp_path):
    from tests.test_api_khach import A, _bearer, _nap
    from app.core import llm

    api_mod, auth_mod, store_mod = _nap(monkeypatch, tmp_path)
    monkeypatch.setattr(llm, "get_llm", lambda role: _LLMGia("**Tóm tắt**\nOK"))
    monkeypatch.setattr(tien_ich_ai, "doc_tai_lieu", lambda url=None, pdf_bytes=None, ten_file="": {
        "title": "Bai", "url": url, "kind": "html", "text": DOAN, "truncated": False, "pages": None})
    client = TestClient(api_mod.app)
    r = client.post("/api/read", data={"question": "https://example.com/a"}, headers=_bearer(auth_mod, A))
    assert r.status_code == 200
    hoi_thoai = client.get(f"/api/conversations/{r.json()['conversation_id']}", headers=_bearer(auth_mod, A)).json()
    assert [m["role"] for m in hoi_thoai["messages"]] == ["user", "assistant"]
    assert hoi_thoai["messages"][0]["extras"]["document"]["url"] == "https://example.com/a"


def test_tieu_de_pdf_tu_link_bo_dong_ban_quyen(monkeypatch):
    pdf = pdf_toi_thieu(["Provided proper attribution, Google grants permission to reproduce",
                         "Attention Is All You Need"] + [DOAN[i:i + 80] for i in range(0, len(DOAN), 80)])
    monkeypatch.setattr(tien_ich_ai, "tai_url", lambda u: (u, "application/pdf", pdf))
    assert tien_ich_ai.doc_tai_lieu(url="https://example.com/x.pdf")["title"] == "Attention Is All You Need"


# --- so sánh bài báo ---------------------------------------------------------- #
def _doc_gia_theo_url(url=None, pdf_bytes=None, ten_file=""):
    if "hong" in (url or ""):
        raise tien_ich_ai.LoiTaiLieu("Trang trả về lỗi HTTP 404.")
    return {"title": f"Bai {url[-1]}", "url": url, "kind": "html", "text": DOAN, "truncated": False, "pages": None}


def test_api_read_hai_link_thanh_so_sanh_nguon_do_code_ghi(monkeypatch):
    client, gia = _client_voi_llm(monkeypatch, "| | [1] | [2] |\n|---|---|---|\n- Giống nhau [1][2]")
    monkeypatch.setattr(tien_ich_ai, "doc_tai_lieu", _doc_gia_theo_url)
    r = client.post("/api/read", data={"question": "so sánh https://a.com/1 và https://b.com/2 về độ chính xác"})
    assert r.status_code == 200, r.text
    ans = r.json()["answer"]
    assert ans.endswith("NGUỒN\n[1] Bai 1 — https://a.com/1\n[2] Bai 2 — https://b.com/2")
    assert len(gia.goi) == 1 and gia.goi[0][1][1].count("<document n=") == 2
    assert "về độ chính xác" in gia.goi[0][1][1] and "https://a.com/1" not in gia.goi[0][1][1].split("<document")[0]
    assert len(r.json()["documents"]) == 2


def test_api_read_so_sanh_qua_3_link_hoac_link_hong_la_400(monkeypatch):
    client, gia = _client_voi_llm(monkeypatch, "x")
    monkeypatch.setattr(tien_ich_ai, "doc_tai_lieu", _doc_gia_theo_url)
    q = " ".join(f"https://a.com/{i}" for i in range(1, 5))
    assert client.post("/api/read", data={"question": q}).status_code == 400
    r = client.post("/api/read", data={"question": "https://a.com/1 https://hong.com/2"})
    assert r.status_code == 400 and "Link 2" in r.json()["detail"]
    assert gia.goi == []  # loi dau vao: khong ton luot model nao


# --- literature review --------------------------------------------------------- #
TRA_LOI_1 = (
    "RoPE mã hóa vị trí bằng phép quay [1]. ALiBi thêm độ lệch tuyến tính [2].\n\nNGUỒN\n"
    "[1] RoFormer (2021)\n    - arXiv: 2104.09864\n[2] ALiBi (2022) - https://arxiv.org/abs/2108.12409"
)
TRA_LOI_2 = (
    "ALiBi ngoại suy tốt hơn [1]; YaRN mở rộng RoPE [2].\n\nNGUỒN\n"
    "[1] Train Short, Test Long - arxiv.org/abs/2108.12409\n[2] YaRN (2023) - https://arxiv.org/abs/2309.00071"
)


def test_gom_nguon_danh_so_lai_va_khu_trung_theo_ma_arxiv():
    ghi_chu, danh_muc = tien_ich_ai.gom_nguon_hoi_thoai([TRA_LOI_1, "Chào bạn!", TRA_LOI_2])
    assert [so for so, _ in danh_muc] == [1, 2, 3]
    assert "YaRN" in danh_muc[2][1]
    # [1] cua cau thu hai la ALiBi (trung ma 2108.12409) -> thanh [2]; [2] YaRN -> [3]
    assert "ALiBi ngoại suy tốt hơn [2]; YaRN mở rộng RoPE [3]." in ghi_chu
    assert "RoPE mã hóa vị trí bằng phép quay [1]." in ghi_chu
    assert "NGUỒN" not in ghi_chu and "Chào bạn" not in ghi_chu


def test_go_trich_dan_ma():
    assert tien_ich_ai.go_trich_dan_ma("A [1]. B [7]. C [2]", {1, 2}) == ("A [1]. B . C [2]", 1)


def test_viet_review_go_so_ma_va_gan_danh_muc():
    gia = _LLMGia("## Giới thiệu\nVị trí [1][3]. Bịa [9].")
    kq = tien_ich_ai.viet_literature_review(gia, [TRA_LOI_1, TRA_LOI_2], "positional encoding")
    assert kq["trich_dan_bi_go"] == 1 and kq["so_nguon"] == 3
    assert "[9]" not in kq["markdown"] and kq["markdown"].count("\n[") == 3
    assert "positional encoding" in gia.goi[0][0][1] and "<notes>" in gia.goi[0][1][1]


def test_viet_review_hoi_thoai_khong_co_nguon_bao_loi():
    with pytest.raises(tien_ich_ai.LoiTaiLieu):
        tien_ich_ai.viet_literature_review(_LLMGia("x"), ["Xin chào", ""])


def test_api_review_luu_lich_su_bo_qua_review_cu_va_can_quyen(monkeypatch, tmp_path):
    from tests.test_api_khach import A, _bearer, _nap
    from app.core import llm

    api_mod, auth_mod, store_mod = _nap(monkeypatch, tmp_path)
    gia = _LLMGia("## Giới thiệu\nTổng quan [1][2][3].")
    monkeypatch.setattr(llm, "get_llm", lambda role: gia)
    cid = store_mod.tao_hoi_thoai("sub_A", "PE")["id"]
    store_mod.them_tin_nhan(cid, "user", "RoPE?", {})
    store_mod.them_tin_nhan(cid, "assistant", TRA_LOI_1, {})
    store_mod.them_tin_nhan(cid, "assistant", "REVIEW CU [1]\n\nNGUỒN\n[1] Bai cu", {"review": True})
    store_mod.them_tin_nhan(cid, "assistant", TRA_LOI_2, {})
    client = TestClient(api_mod.app)
    assert client.post("/api/review", data={"conversation_id": cid}).status_code in (401, 403, 404)
    r = client.post("/api/review", data={"conversation_id": cid, "topic": "PE"}, headers=_bearer(auth_mod, A))
    assert r.status_code == 200, r.text
    assert r.json()["so_nguon"] == 3 and r.json()["filename"].endswith(".md")
    assert r.json()["markdown"].startswith("# PE\n")
    assert "Bai cu" not in gia.goi[0][1][1]
    tin = store_mod.lay_tin_nhan(cid)
    assert tin[-2]["content"] == "Xuất literature review: PE" and tin[-1]["extras"]["review"] is True
