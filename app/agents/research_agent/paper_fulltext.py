"""Đọc toàn văn bản MỞ của bài báo (kế hoạch 18/12, đợt 2). Không có thì lùi về abstract.

Chỉ lấy link mở đã biết (arXiv, PMC, PLOS, PDF mở OpenAlex chỉ tới), tải qua tai_url (chặn địa
chỉ nội bộ, tối đa 15 MB) và đọc bằng chu_tu_pdf (tối đa 40 trang). Rồi cắt toàn văn thành
đoạn khoảng 1.200 ký tự và chỉ giữ vài đoạn có nhiều từ khóa nhất, để prompt không phình.
"""

from __future__ import annotations

import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Dict, Iterable, List

from app.agents.research_agent.sources.base import PaperRecord

log = logging.getLogger(__name__)

DO_DAI_DOAN = 1_200
SO_LUONG_TAI = 4
_PDF = threading.Lock()  # pypdf ăn RAM: đọc từng file một (Render miễn phí chỉ có 512 MB)
_THAM_KHAO_RE = re.compile(r"\b(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY)\b")
_CAU_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_TU_RE = re.compile(r"[a-z][a-z0-9.\-]{2,}")
_TU_CHUNG = set("the and for with from that this are was were has have its into using based study "
                "effect effects analysis between among than also which".split())


def link_mo(record: PaperRecord) -> List[str]:
    from app.agents.research_agent.visual_match import open_pdf

    return [u for u in dict.fromkeys((open_pdf(record), record.open_pdf_url)) if u]


def _tai(record: PaperRecord) -> str:
    """Toàn văn của một bài, "" nếu không có bản mở hoặc tải lỗi. Không bao giờ raise."""
    from app.tien_ich_ai import chu_tu_pdf, la_pdf, tai_url

    for link in link_mo(record):
        try:
            _, loai, du_lieu = tai_url(link, timeout=12)
            if not la_pdf(loai, du_lieu):
                continue
            with _PDF:
                return chu_tu_pdf(du_lieu)[1]
        except Exception as exc:  # noqa: BLE001 - lỗi ở bước nào cũng lùi về abstract
            log.info("paper_fulltext: bỏ một link (%s)", type(exc).__name__)
    return ""


def chon_doan(text: str, tu_khoa: Iterable[str], so_doan: int) -> List[str]:
    """Toàn văn -> tối đa `so_doan` đoạn có nhiều từ khóa nhất, giữ thứ tự trong bài."""
    text = " ".join((text or "").split())
    if (m := list(_THAM_KHAO_RE.finditer(text))) and m[-1].start() > len(text) // 2:
        text = text[: m[-1].start()]  # danh sách tài liệu tham khảo toàn từ khóa mà không có kết quả
    text = re.sub(r"(?<=[a-z])- (?=[a-z])", "", text)  # "pul- monary" do PDF ngắt dòng
    doan, cur = [], ""
    for cau in _CAU_RE.split(text):
        if cur and len(cur) + len(cau) > DO_DAI_DOAN:
            doan.append(cur)
            cur = ""
        cur = f"{cur} {cau}".strip()[: DO_DAI_DOAN * 2]
    doan.append(cur)
    tu = {t for k in tu_khoa for t in _TU_RE.findall(k.lower())} - _TU_CHUNG
    diem = [(sum(d.lower().count(t) for t in tu), i) for i, d in enumerate(doan) if d]
    chon = sorted(i for s, i in sorted(diem, reverse=True)[:so_doan] if s > 0)
    return [doan[i] for i in chon]


def doc_toan_van(records: Dict[int, PaperRecord], tu_khoa: List[str], so_doan: int,
                 giay: float) -> Dict[int, List[str]]:
    """{số bài: các đoạn chọn được}. Bài quá giờ hoặc không có bản mở thì vắng mặt."""
    if so_doan <= 0 or not records:
        return {}
    ex = ThreadPoolExecutor(SO_LUONG_TAI)
    viec = {ex.submit(_tai, r): n for n, r in records.items() if link_mo(r)}
    xong, _ = wait(viec, timeout=giay)
    ex.shutdown(wait=False, cancel_futures=True)  # bài chậm không giữ cả lượt hỏi
    ket = {}
    for f in xong:
        if doan := chon_doan(f.result(), tu_khoa, so_doan):
            ket[viec[f]] = doan
    return ket
