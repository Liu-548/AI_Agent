"""Nhận bài báo người dùng đưa sẵn: DOI, link, PDF (đặc tả 4.1).

Không gọi AI. Nhận ra mã bài thì tra ở nguồn học thuật để có metadata thật; không có mã thì
trả phần chữ đọc được để bước `understand` tự hiểu chủ đề.

Link của người dùng CHỈ mở qua doc_tai_lieu: hàm đó đã chặn mạng nội bộ và giới hạn 15 MB.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Tuple
from urllib.parse import unquote

from app import tien_ich_ai
from app.agents.research_agent.paper_identity import candidate, heading, identify, normalized
from app.agents.research_agent.pdf_identity import identify_document
from app.agents.research_agent.paper_tools import TRAN_GIAY_MOT_NGUON, _tim_nguon_co_tran
from app.agents.research_agent.sources import (
    arxiv_source,
    crossref_source,
    openalex_source,
    pubmed_source,
    semantic_scholar_source,
)
from app.agents.research_agent.sources.base import PaperRecord, _chuan_tieu_de, _cung_bai, _gop

ARXIV_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv[:.]\s*)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
DOI_RE = re.compile(r'10\.\d{4,9}/[^\s"<>]+', re.I)
PUBMED_RE = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{1,9})", re.I)
# Phần đuôi link nhà xuất bản dính sau DOI: ".../10.3389/xxx/full", "10.1007/xxx.pdf", "...v1.full".
_DUOI_LINK_RE = re.compile(
    r"(?:/(?:full|e?pdf|abstract|html|meta)(?:/.*)?|\.pdf|(?<=\d)v\d+(?:\.full(?:[-.]text)?(?:\.pdf)?)?)$", re.I
)

# Dấu arXiv in dọc lề trang 1: pypdf xếp nó CUỐI trang nên hay vượt mốc 3.000 ký tự. Có chuyên
# mục và ngày tháng đi kèm nên không lẫn với "arXiv:1607.06450, 2016" trong tài liệu tham khảo.
_DAU_ARXIV_RE = re.compile(r"arxiv:(\d{4}\.\d{4,5})v\d+\s+\[[\w.-]+\]\s+\d{1,2}\s+[a-z]{3}\s+\d{4}", re.I)
KY_TU_TIM_DAU_ARXIV = 10_000

KY_TU_TIM_MA = 3_000        # ~ trang 1; DOI ở phần sau thường thuộc tài liệu tham khảo
KY_TU_CHO_AI = 6_000
KY_TU_TIM_TIEU_DE = 1_500

HOI_LAI_LINK = "Mình không mở được link này. Bạn gửi DOI, tiêu đề hoặc file PDF nhé."
HOI_LAI_PDF = (
    "File PDF này là bản scan hoặc có mật khẩu nên mình không đọc được chữ. "
    "Bạn gửi DOI hoặc tiêu đề bài nhé."
)
HOI_LAI_MA = (
    "Mình chưa tra được bài có mã này (mã sai hoặc nguồn đang lỗi). "
    "Bạn kiểm tra lại mã hoặc gửi tiêu đề bài nhé."
)
GHI_CHU_KHONG_TRA_DUOC = "Chưa tra được bài gốc bạn đưa vào nên chỉ tìm theo phần chữ trong yêu cầu."


@dataclass
class PaperInput:
    record: Optional[PaperRecord] = None  # bài gốc đã tra được
    title: str = ""
    text: str = ""          # chữ của PDF / trang web khi không có mã bài
    tu_pdf: bool = False
    need_input: str = ""    # khác rỗng = phải hỏi lại người dùng
    note: str = ""
    origin: dict = field(default_factory=dict)

    def la_bai_goc(self, r: PaperRecord) -> bool:
        if self.record:
            return _cung_bai(r, self.record)
        # PDF không có mã: kết quả nào có tiêu đề nằm ngay đầu trang 1 chính là bài đó.
        td = normalized(r.title)
        return self.tu_pdf and bool(td) and (
            td == normalized(self.title) or
            (len(td.split()) >= 4 and td in normalized(self.text[:KY_TU_TIM_TIEU_DE]))
        )


def nhan_ma(text: str) -> Optional[Tuple[str, str]]:
    """("arxiv" | "doi" | "pubmed", mã) của bài ĐẦU TIÊN trong văn bản, None nếu không có.

    shortcut: chỉ nhận một bài gốc mỗi yêu cầu, mở rộng khi hợp đồng cho phép nhiều bài gốc.
    """
    text = unquote(text or "")
    m = ARXIV_RE.search(text)  # TRƯỚC DOI: 10.48550/arXiv.xxxx là DOI mà Crossref không có
    if m:
        return "arxiv", m.group(1)
    m = DOI_RE.search(text)
    if m:
        doi = re.split(r"[?#]", m.group(0))[0].rstrip(".,;:)]}'")
        return "doi", _DUOI_LINK_RE.sub("", doi).lower()
    m = PUBMED_RE.search(text)
    return ("pubmed", m.group(1)) if m else None


def bo_ma(text: str) -> str:
    """Yêu cầu sau khi bỏ link và mã bài: phần chữ người dùng tự viết."""
    for mau in (tien_ich_ai.URL_RE, ARXIV_RE, DOI_RE):
        text = mau.sub(" ", text or "")
    return " ".join(text.split())


def tra_ma(loai: str, ma: str) -> Optional[PaperRecord]:
    """Mã bài -> metadata thật. None nếu không có bài hoặc nguồn lỗi."""
    if loai == "doi":
        try:
            r = crossref_source.lookup(ma)
        except Exception:  # SourceError hoặc phản hồi lạ: đều là "không tra được"
            return None
    else:
        mod, q = (arxiv_source, ma) if loai == "arxiv" else (pubmed_source, f"{ma}[uid]")
        ket_qua, _ = _tim_nguon_co_tran(loai, mod, q, 1, TRAN_GIAY_MOT_NGUON)
        r = ket_qua[0] if ket_qua else None
    if r is None or not r.title:
        return None
    if not r.abstract:
        _bo_sung_abstract(r)
    return r


def _bo_sung_abstract(r: PaperRecord) -> None:
    """Tìm đúng tiêu đề ở OpenAlex rồi Semantic Scholar. Tiêu đề lệch thì không nhận."""
    can_tim = _chuan_tieu_de(r.title)
    if not can_tim:
        return
    for ten, mod in (("openalex", openalex_source), ("semantic_scholar", semantic_scholar_source)):
        ket_qua, _ = _tim_nguon_co_tran(ten, mod, r.title, 3, TRAN_GIAY_MOT_NGUON)
        for b in ket_qua:
            if _chuan_tieu_de(b.title) != can_tim:
                continue
            if any(r.ids.get(k) and b.ids.get(k) and r.ids[k].lower() != b.ids[k].lower()
                   for k in ("doi", "pmid")):
                continue
            merged = _gop([r, b])
            r.abstract, r.retracted = merged.abstract, merged.retracted
            r.found_in, r.evidence = merged.found_in, merged.evidence
            r.alerts, r.retraction_checked = merged.alerts, merged.retraction_checked
        if r.abstract:
            return


def _tu_chu_pdf(tieu_de: str, chu: str) -> PaperInput:
    chu = unicodedata.normalize("NFKC", chu)
    dau = _DAU_ARXIV_RE.search(chu[:KY_TU_TIM_DAU_ARXIV])
    header = re.split(r"(?im)^\s*(?:references|bibliography|tài liệu tham khảo)\s*$", chu[:KY_TU_TIM_MA])[0]
    ma = ("arxiv", dau.group(1)) if dau else nhan_ma(header)
    r = tra_ma(*ma) if ma else None
    if r:
        # Một DOI nhắc trong phần mở đầu có thể thuộc bài được trích dẫn.
        printed = normalized(tieu_de)
        if not (len(printed.split()) >= 4 and printed in normalized(header) and printed != normalized(r.title)):
            return PaperInput(record=r, title=r.title, tu_pdf=True)
    return PaperInput(title=tieu_de, text=chu[:KY_TU_CHO_AI], tu_pdf=True)


def doc_dau_vao(question: str, pdf_path: Optional[str] = None, figures: Iterable = ()) -> PaperInput:
    """Tìm bài gốc theo thứ tự: PDF, mã trong yêu cầu, DOI in trong hình, link thường."""
    ma = nhan_ma(question)
    if pdf_path:
        try:
            tieu_de, chu, _ = tien_ich_ai.chu_tu_pdf(Path(pdf_path).read_bytes())
            return _tu_chu_pdf(tieu_de, chu)
        except tien_ich_ai.LoiTaiLieu:
            if not ma:
                return PaperInput(need_input=HOI_LAI_PDF)
    if ma:
        r = tra_ma(*ma)
        if r:
            return PaperInput(record=r, title=r.title)
        if len(bo_ma(question).split()) < 3:  # chỉ có mã, không còn gì để tìm
            return PaperInput(need_input=HOI_LAI_MA)
        return PaperInput(note=GHI_CHU_KHONG_TRA_DUOC)
    # Một bài gốc cho mỗi yêu cầu. Chọn ảnh có thông tin rõ nhất, không ghép hai ảnh khác bài.
    f = max(figures, key=lambda x: (bool((x.doi and not x.id_hint) or x.pmid or x.arxiv_id), bool(heading(x)),
                                     bool(x.authors), len(x.abstract_excerpt), len(x.caption)), default=None)
    origin = {}
    if f:
        r, origin = identify(f, tra_ma, nhan_ma, check_pdf=search_intent(question) != "related")
        if r:
            return PaperInput(record=r, title=r.title, origin=origin)
    url = tien_ich_ai.tim_url(question)
    if url:
        try:
            doc = tien_ich_ai.doc_tai_lieu(url)
        except Exception:  # LoiTaiLieu hoặc lỗi mạng của requests
            return PaperInput(need_input=HOI_LAI_LINK)
        if doc["kind"] == "pdf":
            return _tu_chu_pdf(doc["title"], doc["text"])
        return PaperInput(title=doc["title"], text=doc["text"][:KY_TU_CHO_AI])
    return PaperInput(origin=origin, title=heading(f) if f else "")


def search_intent(question: str) -> str:
    """Phân biệt yêu cầu truy nguồn cụ thể với việc xin nguồn tham khảo cho chủ đề."""
    q = normalized(bo_ma(question))
    negative = r"\b(?:khong|dung|khoi)(?: can)?(?: tim| liet ke)? "
    q = re.sub(negative + r"(?:(?:cac|nhung) )?(?:bai bao |bai |nghien cuu )?(?:lien quan|tuong tu)\b", "", q)
    q = re.sub(negative + r"(?:nguon(?: goc)?|bai (?:bao )?goc)\b", "", q)
    item = r"(?:bai(?: bao| viet| nghien cuu)?|file|pdf|tai lieu|anh|hinh|bieu do|nghien cuu)"
    image = r"(?:hinh anh|anh|hinh|bieu do|so do)(?: nay| tren| do| dinh kem)?"
    sent = r"(?:(?:toi|minh|em) )?(?:vua |da )?(?:gui|tai len|dinh kem)"
    source = re.search(
        r"\b(?:bai (?:bao )?goc|ban goc|link goc|nguon goc|nguon xuat ban|"
        rf"(?:nguon|link|doi) (?:cua )?(?:bai(?: bao| viet)? )?(?:ma |tu |trong |theo |dua tren |dua vao )?{image} (?:ma )?{sent}|"
        rf"(?:nguon|link|doi) (?:cua )?bai(?: bao| viet)? (?:tu|trong|theo|dua tren|dua vao) {image}|"
        rf"{image} (?:duoc )?(?:(?:lay|trich) tu|nam trong|thuoc|co trong|xuat hien trong|trong) bai (?:bao )?nao|"
        rf"bai bao(?: nao)? (?:co|co chua|chua|su dung|dang) {image}|"
        rf"tim(?: kiem)? bai bao(?: khoa hoc)? (?:tu|bang|dua vao|dua tren) {image}|"
        rf"nguon (?:cua )?hinh anh(?: nay| tren| do|$)|"
        rf"(?:nguon|link|doi) (?:cua |cho )?{item}(?: nay| tren| do| trong pdf|$)|"
        r"(?:tim|tra|truy|kiem tra|xac minh|cho|xin|xem) (?:giup (?:toi|minh) )?nguon(?:$| tu (?:file|pdf|anh|hinh))|"
        rf"{item} nay (?:co |duoc )?(?:nguon|lay tu|tu dau|dang o dau|xuat ban o dau)|"
        r"(?:tim|tra|xin|cho) (?:ma )?doi|original (?:paper|article|source)|source of (?:this|the))\b", q)
    if not source:
        return "related"
    related = re.search(r"\b(?:lien quan|tuong tu|cung chu de|cung linh vuc|related|similar|"
                        r"tim (?:them|cac|nhung) (?:bai|nghien cuu))\b", q)
    return "both" if related else "origin"


def resolve_origin(vao: PaperInput) -> None:
    """Bổ sung thông tin xuất xứ chỉ khi người dùng yêu cầu."""
    if vao.origin:  # Ảnh đã được đối chiếu trong doc_dau_vao.
        return
    if vao.record:
        record = vao.record
        keys = [key.upper() for key in ("doi", "arxiv", "pmid") if record.ids.get(key)]
        reason = "khớp mã " + "/".join(keys) if keys else "tra cứu theo mã bài"
        vao.origin = dict(status="identifier", candidates=[candidate(record, [reason])])
    elif vao.text or vao.title:
        vao.record, vao.origin = identify_document(vao.title, vao.text, tra_ma, nhan_ma, pdf=vao.tu_pdf)
    else:
        vao.origin = dict(status="insufficient", candidates=[])
    vao.origin["input"] = "pdf" if vao.tu_pdf else "reference"
