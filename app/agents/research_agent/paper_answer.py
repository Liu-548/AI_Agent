"""Từ bằng chứng của từng bài -> câu trả lời ba phần (kế hoạch 18/12, đợt 1).

    ## Trả lời                   đoạn chung: ý từ 3 bài trở lên, và mọi ý có bài trái chiều
    ## Ý chỉ có ở một vài bài    ý chỉ 1-2 bài nói, do code ghép, không nhờ AI viết lại
    ## Chưa rõ nguồn             câu AI viết mà không dẫn bài nào: tối đa 3 câu, không có số

File này là Python thuần, không gọi AI: AI chỉ đưa bản nháp, còn đếm bài, chia nhóm, soi số và
soi trích dẫn là việc của code.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from app.agents.research_agent.sources.base import cat_gon
from app.core.grounding import tach_cau, tach_danh_sach_nguon

NGUONG_CHUNG = 3              # từ ngần này bài thì ý vào đoạn chung (K-05: xem lại sau nghiệm thu)
BANG_CHUNG_MOI_BAI = 4
Y_RIENG_TOI_DA = 10
CAU_CHUA_RO_TOI_DA = 3
CAU_TOI_THIEU = 3             # đoạn trả lời còn ít câu hơn thì viết lại


@dataclass(frozen=True)
class BangChung:
    bai: int                  # số [n] của bài
    trich: str                # nguyên văn trong abstract, đã nới ra trọn câu
    y: str                    # ý chính bằng tiếng Việt
    hoi: int = 0              # trả lời ý thứ mấy của câu hỏi, 0 = không rõ


@dataclass
class NhomY:
    y: str
    ung_ho: List[BangChung]
    trai: List[BangChung] = field(default_factory=list)


def so_bai(ds: Iterable[BangChung]) -> List[int]:
    """Các bài KHÁC NHAU: một bài có 3 bằng chứng vẫn chỉ tính là 1."""
    return sorted({b.bai for b in ds})


def bo_the(text: str) -> str:
    """"CO<sub>2</sub>" -> "CO2"."""
    return re.sub(r"</?[a-zA-Z][^<>]*>", "", text or "")


def _the(ds: Iterable[int]) -> str:
    return "".join(f"[{n}]" for n in ds)


# --------------------------------------------------------------------------- #
# Con số
# --------------------------------------------------------------------------- #
# Tên có số không phải số liệu: PM2.5, "PM 10", FEV1, GPT-4, COVID-19, m3, 3D.
_TEN_CO_SO_RE = re.compile(
    r"\bPM\s?(?:2[.,]5|10|1|0[.,]1)(?![\d.,]*\d)|(?<![\w])[^\W\d_]+[-‐‑–]?\d[^\W_]*(?:[.,]\d+)*|\b\d+D\b")
_SO_RE = re.compile(r"(?<!\d)\d{1,3}(?: \d{3})+(?!\d)|\d+(?:[.,]\d+)*")
_SO_CHU_ANH = {t: str(i) for i, t in enumerate("one two three four five six seven eight nine ten".split(), 1)}
_SO_CHU_ANH_RE = re.compile(rf"\b({'|'.join(_SO_CHU_ANH)})\b", re.I)


def _cach_hieu(so: str) -> Set[Tuple[Decimal, int]]:
    """Một con số -> các cách hiểu (giá trị, số chữ số lẻ). "1,234" có thể là 1234 hoặc 1.234."""
    so = so.replace(" ", "")
    dau = re.findall(r"[.,]", so)
    ung_vien = []
    if not dau:
        ung_vien.append(so)
    if dau and re.fullmatch(r"[1-9]\d{0,2}(?:[.,]\d{3})+", so) and len(set(dau)) == 1:
        ung_vien.append(re.sub(r"[.,]", "", so))
    if len(dau) == 1:
        ung_vien.append(so.replace(",", "."))
    if len(set(dau)) == 2:  # 1,234.5 hoặc 1.234,5
        nguyen, le = re.split(r"[.,](?=\d+$)", so)
        ung_vien.append(re.sub(r"[.,]", "", nguyen) + "." + le)
    ket = set()
    for s in ung_vien:
        try:
            ket.add((Decimal(s), len(s.partition(".")[2])))
        except InvalidOperation:
            pass
    return ket


def cac_so(text: str) -> List[Set[Tuple[Decimal, int]]]:
    t = _TEN_CO_SO_RE.sub(" ", unicodedata.normalize("NFKC", _TRICH_RE.sub(" ", bo_the(text))))
    return [_cach_hieu(s) for s in _SO_RE.findall(t)]


def _khop(so: Set[Tuple[Decimal, int]], nguon: Set[Tuple[Decimal, int]]) -> bool:
    """Bằng nhau, hoặc là bản làm tròn của số trong nguồn (2,1% -> 2%)."""
    return any(a == b or (a and la < lb and abs(a - b) <= Decimal(5).scaleb(-la - 1))
               for a, la in so for b, lb in nguon)


def _so_cua_nguon(text: str) -> Set[Tuple[Decimal, int]]:
    chu = [_cach_hieu(_SO_CHU_ANH[m.lower()]) for m in _SO_CHU_ANH_RE.findall(text)]
    return set().union(*cac_so(text), *chu)


# --------------------------------------------------------------------------- #
# Bằng chứng: câu trích phải có thật trong abstract
# --------------------------------------------------------------------------- #
def _chuan(text: str) -> str:
    """Bỏ khác biệt vô hại khi AI chép lại: hoa thường, khoảng trắng, kiểu gạch nối và ngoặc kép."""
    t = unicodedata.normalize("NFKC", bo_the(text)).casefold()
    return re.sub(r"[\s\"'“”‘’]", "", re.sub(r"[‐‑–—−]", "-", t))


def cau_chua(trich: str, van_ban: str) -> str:
    """Trọn câu (tối đa 3 câu liền nhau) chứa đoạn trích, "" nếu đoạn trích không có thật.
    Nới ra trọn câu để AI không cắt mất chữ "not" đứng trước."""
    can = _chuan(trich).strip(".")
    if len(can) < 15 or len(trich.split()) < 4:
        return ""
    cau = tach_cau(van_ban)
    for dai in range(1, 4):
        for i in range(len(cau) - dai + 1):
            doan = " ".join(cau[i: i + dai])
            if can in _chuan(doan):
                return doan
    return ""


def lay_bang_chung(raw, bai: int, abstract: str, so_hoi: int, toi_da: int = BANG_CHUNG_MOI_BAI) -> List[BangChung]:
    """Phần "evidence" AI trả cho một bài -> bằng chứng đã đối chiếu với văn bản đã đọc của đúng bài đó."""
    ket: List[BangChung] = []
    for d in raw if isinstance(raw, list) else []:
        if not isinstance(d, dict):
            continue
        trich = cau_chua(str(d.get("quote") or ""), abstract)
        if not trich or any(b.trich == trich for b in ket):
            continue
        y = " ".join(str(d.get("point") or "").split())
        nguon = _so_cua_nguon(trich)
        if not y or not all(_khop(s, nguon) for s in cac_so(y)):
            y = trich  # ý của AI có số lạ: thà hiện câu gốc còn hơn mất bằng chứng
        hoi = d.get("q")
        ket.append(BangChung(bai, trich, y, hoi if type(hoi) is int and 1 <= hoi <= so_hoi else 0))
    return ket[:toi_da]


# --------------------------------------------------------------------------- #
# Gom ý và chia chung / riêng
# --------------------------------------------------------------------------- #
def gom_y(raw, bang_chung: Sequence[BangChung]) -> List[NhomY]:
    """Nhóm AI trả (mã E1, E2...) -> các ý. Bằng chứng AI bỏ quên vẫn thành một ý riêng."""
    con = dict(enumerate(bang_chung, 1))

    def lay(ma) -> List[BangChung]:
        so = [int(m.group(1)) for x in (ma if isinstance(ma, list) else [])
              if (m := re.fullmatch(r"\s*E?(\d{1,4})\s*", str(x)))]
        return [con.pop(n) for n in so if n in con]

    nhom: List[NhomY] = []
    for d in raw if isinstance(raw, list) else []:
        if not isinstance(d, dict):
            continue
        ung_ho, trai = lay(d.get("support")), lay(d.get("against"))
        if not ung_ho:
            ung_ho, trai = trai, []
        if not ung_ho:
            continue
        trai = [b for b in trai if b.bai not in so_bai(ung_ho)]
        y = " ".join(str(d.get("idea") or "").split())
        nguon = set().union(*(_so_cua_nguon(b.trich) for b in ung_ho))
        if len(ung_ho) == 1 or not y or not all(_khop(s, nguon) for s in cac_so(y)):
            y = ung_ho[0].y
        nhom.append(NhomY(y, ung_ho, trai))
    return nhom + [NhomY(b.y, [b]) for b in con.values()]


def chia_y(nhom: Sequence[NhomY]) -> Tuple[List[NhomY], List[NhomY]]:
    """(ý chung, ý riêng). Ý có bài trái chiều luôn là ý chung, dù mỗi bên chỉ một bài."""
    chung = [n for n in nhom if n.trai or len(so_bai(n.ung_ho)) >= NGUONG_CHUNG]
    rieng = [n for n in nhom if n not in chung]
    return (sorted(chung, key=lambda n: -len(so_bai(n.ung_ho))),
            sorted(rieng, key=lambda n: -len(so_bai(n.ung_ho))))


def khoi_y_chung(chung: Sequence[NhomY], cau_hoi: Sequence[str], tran: int) -> str:
    """Khối IDEAS của ANSWER_PROMPT, không dài quá `tran` ký tự."""
    moi_cau = max(80, tran // max(1, sum(len(n.ung_ho) + len(n.trai) for n in chung)) - 20)
    khoi = []
    for i, n in enumerate(chung, 1):
        bai = so_bai(n.ung_ho)
        hoi = next((cau_hoi[b.hoi - 1] for b in n.ung_ho if b.hoi), "")
        khoi.append("\n".join([
            f"IDEA {i}: {cat_gon(n.y, moi_cau)}", *([f"Answers: {hoi}"] if hoi else []),
            f"Reported by {len(bai)} paper(s): {_the(bai)}",
            *(f'[{b.bai}] "{cat_gon(b.trich, moi_cau)}"' for b in n.ung_ho),
            *(f'CONTRARY [{b.bai}] "{cat_gon(b.trich, moi_cau)}"' for b in n.trai),
        ]))
    return "\n\n".join(khoi)


# --------------------------------------------------------------------------- #
# Kiểm tra bản nháp của AI
# --------------------------------------------------------------------------- #
_TRICH_RE = re.compile(r"\[(\d{1,3})\]")
_CUM_TRICH_RE = re.compile(r"\[\d{1,3}\](?:(?:\s|,|;|và)*\[\d{1,3}\])*")
_NGUON_NGOAI_RE = re.compile(r"https?://|www\.|\b10\.\d{4,9}/|\b(?:doi|pmid|arxiv)\s*:", re.I)
_DAU_DONG_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_MUC_CHUA_RO_RE = re.compile(r"^\s*(?:#+|\*\*)\s*chưa rõ nguồn.*$", re.I | re.M)
_MUC_TRA_LOI_RE = re.compile(r"^\s*(?:#+|\*\*)\s*trả lời.*$", re.I | re.M)
# Tiêu đề từng ý AI tự đặt: "### Mức độ" hoặc cả dòng in đậm "**Mức độ**".
_TIEU_DE_RE = re.compile(r"^\s*(?:#{1,6}\s+(.+?)|\*\*([^*]+)\*\*:?)\s*$")
# "năm" cố ý không có: "năm nghiên cứu" còn nghĩa là năm làm nghiên cứu.
_SO_CHU_VIET = dict(hai=2, ba=3, bốn=4, sáu=6, bảy=7, tám=8, chín=9, mười=10)
_DEM_BAI_RE = re.compile(rf"\b(\d{{1,3}}|{'|'.join(_SO_CHU_VIET)})\s+(?:bài|nghiên cứu)\b", re.I)
# Model đôi khi lẫn chữ Hán/Nhật/Hàn vào câu tiếng Việt ("khí溶胶" thay cho "khí dung").
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_CHAN = "\u2060"  # tach_cau() bỏ "12." của câu mở đầu bằng "12.5%": chặn bằng ký tự không in


def _tach_so_gop(m: "re.Match") -> str:
    """[1, 3] -> [1][3]; [2-4] -> [2][3][4]."""
    so: List[int] = []
    for p in re.split(r"[,;]", m.group(1)):
        a, *b = [int(x) for x in re.findall(r"\d+", p)]
        so += range(a, b[0] + 1) if b and a <= b[0] <= a + 50 else [a, *b]
    return _the(so)


def _cac_cau(dong: str) -> List[str]:
    return [c for c in (x.replace(_CHAN, "").strip() for x in tach_cau(_CHAN + _DAU_DONG_RE.sub("", dong.strip()))) if c]


def cau_co_can_cu(cau: str, so_theo_bai: Dict[int, Set]) -> bool:
    """Mọi [n] là bài có bằng chứng, và mọi con số nằm trong bằng chứng của bài dẫn NGAY CẠNH nó."""
    cum = list(_CUM_TRICH_RE.finditer(cau))
    nhom = [list(dict.fromkeys(int(x) for x in _TRICH_RE.findall(m.group()))) for m in cum]
    if not nhom or any(n not in so_theo_bai for g in nhom for n in g):
        return False
    tat_ca = {n for g in nhom for n in g}
    moc = [0, *(x for m in cum for x in m.span()), len(cau)]
    for i in range(len(nhom) + 1):
        doan = cau[moc[2 * i]: moc[2 * i + 1]]
        ke = nhom[max(0, i - 1): i + 1]
        nguon = set().union(*(so_theo_bai[n] for g in ke for n in g))

        def dem(m: "re.Match") -> str:
            """"Bốn bài" phải khớp số bài được dẫn, trừ khi chính nguồn nói con số đó."""
            k = int(_SO_CHU_VIET.get(m.group(1).lower(), 0) or m.group(1))
            return " " if k in (len(tat_ca), *map(len, ke)) else f" {k} "

        if not all(_khop(s, nguon) for s in cac_so(_DEM_BAI_RE.sub(dem, doan))):
            return False
    return True


def soi_tra_loi(nhap: str, bang_chung: Sequence[BangChung]) -> Tuple[str, List[str], int]:
    """Bản nháp của AI -> (đoạn trả lời sạch, câu chưa rõ nguồn, số câu bị xóa)."""
    nhap = re.sub(r"【([^【】\n]{1,300})】", r"[\1]", nhap)
    nhap = re.sub(r"\[(\d{1,3}(?:\s*[,;–-]\s*\d{1,3})+)\]", _tach_so_gop, nhap)
    nhap = tach_danh_sach_nguon(nhap)[0]
    than, *duoi = _MUC_CHUA_RO_RE.split(nhap, maxsplit=1)
    than = _MUC_TRA_LOI_RE.split(than, maxsplit=1)[-1]  # bỏ lời mở đầu thừa

    so_theo_bai: Dict[int, Set] = {}
    for b in bang_chung:
        so_theo_bai.setdefault(b.bai, set()).update(_so_cua_nguon(b.trich))

    doan, chua_ro, xoa, tieu_de = [], [], 0, ""
    for dong in than.splitlines():
        if m := _TIEU_DE_RE.match(dong):
            tieu_de = _cham(m.group(1) or m.group(2))[:-1].rstrip(":")
            continue
        if dong.lstrip().startswith("#"):
            continue
        giu = []
        for c in _cac_cau(dong):
            if not _TRICH_RE.search(c):
                chua_ro.append(c)
            elif _NGUON_NGOAI_RE.search(c) or _CJK_RE.search(c) or not cau_co_can_cu(c, so_theo_bai):
                xoa += 1
            else:
                giu.append(c)
        if giu:
            # Tiêu đề chỉ giữ khi dưới nó còn câu có nguồn.
            doan += [f"### {tieu_de}"] if tieu_de else []
            doan.append(re.sub(r"\]\s+([.,;:])", r"]\1", " ".join(giu)))
            tieu_de = ""
    for dong in "".join(duoi).splitlines():
        if not _TIEU_DE_RE.match(dong):
            chua_ro += _cac_cau(dong)

    sach = []
    for c in chua_ro:
        if len(c.split()) < 4 or c.lstrip().startswith("#"):
            continue  # "Tuy nhiên." hay tiêu đề lạc, không phải một ý
        if _TRICH_RE.search(c) or _NGUON_NGOAI_RE.search(c) or _CJK_RE.search(c) or cac_so(c):
            xoa += 1
        elif c not in sach:
            sach.append(c)
    return "\n\n".join(doan), sach[:CAU_CHUA_RO_TOI_DA], xoa


def so_cau(doan: str) -> int:
    return sum(len(_cac_cau(d)) for d in doan.splitlines() if not d.startswith("#"))


# --------------------------------------------------------------------------- #
# Ghép phần trả lời
# --------------------------------------------------------------------------- #
def _cham(text: str) -> str:
    """Chữ của AI hoặc của abstract -> một câu an toàn: không có [n] lạ, kết thúc bằng dấu chấm."""
    return " ".join(bo_the(text).replace("[", "(").replace("]", ")").split()).rstrip(" .") + "."


def them_y_trai(doan: str, chung: Sequence[NhomY]) -> str:
    """Bài trái chiều mà AI bỏ quên thì code tự thêm vào đoạn trả lời."""
    da_dan = {int(x) for x in _TRICH_RE.findall(doan)}
    thieu = {b.bai: b for n in chung for b in n.trai if b.bai not in da_dan}
    cau = [f"Tuy vậy, bài [{n}] cho kết quả khác: {_cham(b.y)}" for n, b in sorted(thieu.items())]
    return "\n\n".join([doan, " ".join(cau)]) if cau else doan


def liet_ke_y_chung(chung: Sequence[NhomY]) -> str:
    """Dùng khi AI không viết nổi đoạn trả lời: ý và số bài vẫn đúng, chỉ là không thành văn."""
    return "\n".join(f"- {_cham(n.y)[:-1]} {_the(so_bai(n.ung_ho))}." for n in chung)


def liet_ke_y_rieng(rieng: Sequence[NhomY]) -> str:
    dong = []
    for n in rieng[:Y_RIENG_TOI_DA]:
        bai = so_bai(n.ung_ho)
        dau = f"Chỉ bài [{bai[0]}]" if len(bai) == 1 else "Bài " + " và ".join(f"[{b}]" for b in bai)
        dong.append(f"- {dau}: {_cham(n.y)}")
    if (du := len(rieng) - Y_RIENG_TOI_DA) > 0:
        dong.append(f"- Còn {du} ý lẻ khác không liệt kê ở đây.")
    return "\n".join(dong)
