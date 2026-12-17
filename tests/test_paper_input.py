"""Nhận bài báo có sẵn: DOI, link, PDF. OFFLINE: nguồn học thuật và trang web đều là giả."""

from __future__ import annotations

import pytest

from app import tien_ich_ai
from app.agents.research_agent import paper_input as pi
from app.agents.research_agent.sources.base import PaperRecord, SourceError
from app.core.paper_contracts import FigureFindings


@pytest.mark.parametrize("text, ma", [
    ("https://arxiv.org/abs/2104.09864", ("arxiv", "2104.09864")),
    ("xem https://arxiv.org/pdf/2104.09864v5.pdf", ("arxiv", "2104.09864")),
    ("arXiv:2104.09864v5 [cs.CL]", ("arxiv", "2104.09864")),
    ("10.48550/arXiv.2104.09864", ("arxiv", "2104.09864")),
    ("Bài https://doi.org/10.1038/nature14539.", ("doi", "10.1038/nature14539")),
    ("https://dl.acm.org/doi/10.1145/3292500.3330701?download=true", ("doi", "10.1145/3292500.3330701")),
    ("https://pubmed.ncbi.nlm.nih.gov/12345678/", ("pubmed", "12345678")),
    ("https://vnexpress.net/bui-min-pm2-5-4812345.html", None),
    # Đuôi link của nhà xuất bản không thuộc DOI
    ("https://www.frontiersin.org/articles/10.3389/fimmu.2020.01234/full", ("doi", "10.3389/fimmu.2020.01234")),
    ("https://link.springer.com/content/pdf/10.1007/s11263-015-0816-y.pdf", ("doi", "10.1007/s11263-015-0816-y")),
    ("https://www.biorxiv.org/content/10.1101/2020.01.30.927871v1.full", ("doi", "10.1101/2020.01.30.927871")),
    ("doi:10.1016/S0140-6736(20)30183-5", ("doi", "10.1016/s0140-6736(20)30183-5")),
    ("https://onlinelibrary.wiley.com/doi/10.1002%2Fabc.123", ("doi", "10.1002/abc.123")),
])
def test_nhan_ma(text, ma):
    assert pi.nhan_ma(text) == ma


@pytest.fixture
def nguon(monkeypatch):
    """Crossref biết đúng một DOI; mọi nguồn tìm kiếm khác trả rỗng. Ghi lại DOI đã tra."""
    da_tra = []

    def lookup(doi):
        da_tra.append(doi)
        if doi != "10.1000/goc":
            raise SourceError("DOI_NOT_FOUND", "x")
        return PaperRecord(title="Original Paper About Things", year=2020, abstract="A.", ids={"doi": doi})

    monkeypatch.setattr(pi.crossref_source, "lookup", lookup)
    for mod in (pi.arxiv_source, pi.openalex_source, pi.pubmed_source, pi.semantic_scholar_source):
        monkeypatch.setattr(mod, "search", lambda q, n: [])
    return da_tra


def _pdf(monkeypatch, tmp_path, chu, tieu_de=""):
    def chu_tu_pdf(_):
        if isinstance(chu, Exception):
            raise chu
        return tieu_de, chu, 10

    monkeypatch.setattr(tien_ich_ai, "chu_tu_pdf", chu_tu_pdf)
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF-")
    return str(f)


def test_pdf_doi_o_dau_file_duoc_nhan(nguon, monkeypatch, tmp_path):
    vao = pi.doc_dau_vao("", _pdf(monkeypatch, tmp_path, "Journal\ndoi:10.1000/goc\n" + "x " * 4000))
    assert vao.record.title == "Original Paper About Things"


def test_pdf_doi_o_tham_khao_bi_bo_qua(nguon, monkeypatch, tmp_path):
    chu = "Deep Learning For Small Cats And Dogs\nAbstract ..." + " x" * 2000 + "\nReferences 10.1000/goc"
    vao = pi.doc_dau_vao("", _pdf(monkeypatch, tmp_path, chu))
    assert nguon == [] and vao.record is None and len(vao.text) <= 6000
    # Không có mã nhưng vẫn nhận ra chính bài đó trong kết quả tìm, nhờ tiêu đề ở đầu trang 1
    assert vao.la_bai_goc(PaperRecord(title="Deep learning for small cats and dogs"))
    assert not vao.la_bai_goc(PaperRecord(title="Deep learning for large horses"))


def test_pdf_arxiv_co_dau_o_cuoi_trang_1(nguon, monkeypatch, tmp_path):
    monkeypatch.setattr(pi.arxiv_source, "search", lambda q, n: [PaperRecord(title=f"Bai {q}", abstract="A.")])
    trang_1 = "ROFORMER " + "x " * 1800
    path = _pdf(monkeypatch, tmp_path, trang_1 + "arXiv:2104.09864v5  [cs.CL]  8 Nov 2023\n\nRoFormer")
    assert pi.doc_dau_vao("", path).record.title == "Bai 2104.09864"
    path = _pdf(monkeypatch, tmp_path, trang_1 + "References arXiv:1607.06450, 2016.")
    assert pi.doc_dau_vao("", path).record is None


def test_pdf_scan_tra_need_input(nguon, monkeypatch, tmp_path):
    path = _pdf(monkeypatch, tmp_path, tien_ich_ai.LoiTaiLieu("scan"))
    assert pi.doc_dau_vao("tìm bài liên quan", path).need_input == pi.HOI_LAI_PDF


def test_thieu_abstract_chi_nhan_khi_tieu_de_trung(nguon, monkeypatch):
    monkeypatch.setattr(pi.crossref_source, "lookup", lambda d: PaperRecord(title="My Paper: One", ids={"doi": d}))
    monkeypatch.setattr(pi.openalex_source, "search", lambda q, n: [PaperRecord(title="My Paper Two", abstract="SAI")])
    monkeypatch.setattr(pi.semantic_scholar_source, "search",
                        lambda q, n: [PaperRecord(title="My paper - one", abstract="DUNG")])
    assert pi.tra_ma("doi", "10.1000/x").abstract == "DUNG"


def test_ma_khong_tra_duoc(nguon):
    assert pi.doc_dau_vao("https://doi.org/10.1000/khongco").need_input == pi.HOI_LAI_MA
    vao = pi.doc_dau_vao("tìm bài về bụi mịn giống 10.1000/khongco")
    assert not vao.need_input and vao.note == pi.GHI_CHU_KHONG_TRA_DUOC


def test_link_thuong_chi_mo_qua_doc_tai_lieu(nguon, monkeypatch):
    monkeypatch.setattr(tien_ich_ai, "doc_tai_lieu",
                        lambda u: {"title": "Bụi mịn", "text": "nội dung " * 2000, "kind": "html"})
    vao = pi.doc_dau_vao("https://bao.example/bui-min")
    assert vao.title == "Bụi mịn" and len(vao.text) == 6000


def test_link_noi_bo_bi_chan():
    assert pi.doc_dau_vao("http://127.0.0.1/bi-mat").need_input == pi.HOI_LAI_LINK


def test_doi_in_trong_hinh(nguon):
    vao = pi.doc_dau_vao("giải thích hình", figures=[FigureFindings(kind="paper_figure", doi="10.1000/goc")])
    assert vao.record.title == "Original Paper About Things"
