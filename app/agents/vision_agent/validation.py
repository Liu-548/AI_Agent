"""Kiểm tra số đã đọc. Không sửa dữ liệu, không so sánh các đại lượng khác đơn vị."""
from __future__ import annotations

import re
from decimal import Decimal
from statistics import quantiles

from .chart import cell, _number


def _decimal(text):
    value = text.strip().strip("*").strip().removesuffix("%").strip().replace("−", "-")
    if re.fullmatch(r"[+-]?\d{1,15}(?:[.,]\d{1,10})?", value):
        return Decimal(value.replace(",", "."))
    return None


def _rows(table):
    lines = [[c.strip().strip("*").strip() for c in s.strip("|").split("|")] for s in table.splitlines()]
    if len(lines) < 3 or not all(re.fullmatch(r":?-{2,}:?", c) for c in lines[1]):
        return [], []
    if any(len(r) != len(lines[0]) for r in lines):
        return [], []
    return lines[0], lines[2:]


def table_checks(table, is_pie=False):
    header, rows = _rows(table)
    if not rows:
        return ()
    reports = []
    if len(header) == 2 and (is_pie or re.search(r"percentage|tỉ lệ|tỷ lệ|share|%", header[1], re.I)):
        totals = [r for r in rows if r[0].casefold() in {"total", "sum", "tổng", "tổng cộng"}]
        parts = [_decimal(v) for k, v in rows if [k, v] not in totals]
        if len(parts) >= 2 and None not in parts:
            total = sum(parts)
            if totals and _decimal(totals[0][1]) not in (None, total):
                reports.append(f"Tổng ghi trong bảng ({totals[0][1]}) khác tổng các dòng ({total}%).")
            if is_pie or totals:
                msg = f"Cộng {len(parts)} tỷ lệ được {total}%."
                if total != 100:
                    msg += " Tổng khác 100%. Kiểm tra cách làm tròn hoặc các nhóm bị thiếu, trùng."
                reports.append(msg)
    # Chỉ trừ ba cột liền nhau có nhãn rõ. Không đoán phép toán từ giá trị.
    count = 0
    mismatch = []
    for i in range(2, len(header)):
        hi, lo, diff = header[i-2:i+1]
        if not (re.search("peak|max|đỉnh|cao nhất", hi, re.I)
                and re.search("low|min|đáy|thấp nhất", lo, re.I)
                and re.search(r"peak[\s_-]*(?:to|[-−])[\s_-]*low|chênh lệch|difference|range|max\s*[-−]\s*min", diff, re.I)):
            continue
        units = set(re.findall(r"\b(?:[kMG]?W[h]?|[km]?g|USD|VND|[km]?m|[kM]?Hz)\b|%", " ".join([hi, lo, diff])))
        if len(units) > 1:
            reports.append(f"Bỏ qua {cell(diff)} vì các cột khác đơn vị.")
            continue
        unit = " " + next(iter(units)) if units else ""
        for row in rows:
            a, b, c = map(_decimal, row[i-2:i+1])
            if None in (a, b, c):
                continue
            count += 1
            if a-b != c:
                label = " · ".join(cell(x) for x in row[:min(2, i-2)] if _decimal(x) is None)
                label = label or cell(row[0])
                mismatch.append(f"{label} · {cell(diff)} ghi {c}{unit}. Tính lại {a} − {b} = {a-b}{unit}, "
                                f"lệch {abs(a-b-c)}{unit}.")
    if count:
        reports.append(f"{count-len(mismatch)}/{count} phép trừ khớp với số đọc được. "
                       "Giữ nguyên số liệu trong bảng.")
        reports.extend(mismatch[:10])
    return tuple(reports)


def axes_summary(plots):
    labels = []
    for p in plots[:32]:
        if not isinstance(p, dict):
            continue
        panel, x, y, unit, scale = (cell(p.get(k)) for k in ("panel", "x_axis", "axis", "unit", "scale"))
        ticks = p.get("y_ticks")
        ticks = [_number(t) for t in ticks[:100]] if isinstance(ticks, list) else []
        low, high = (_number(p.get(k)) for k in ("lower_edge_label", "upper_edge_label"))
        if not (x or y or ticks or low is not None or high is not None):
            continue
        suffix = " " + unit if unit else ""
        parts = [panel, f"X = {x}" if x else "", f"Y = {y}" if y else ""]
        if low is not None and high is not None:
            parts.append(f"biên Y từ {low:g} đến {high:g}{suffix}")
        elif len(ticks) >= 2 and None not in ticks:
            parts.append(f"vạch Y từ {ticks[0]:g} đến {ticks[-1]:g}{suffix}")
        if scale == "log":
            parts.append("thang log")
        elif scale == "linear" and (len(ticks) < 3 or None in ticks):
            parts.append("thang tuyến tính")
        if ticks and None not in ticks and scale != "linear":
            parts.append("vạch " + ", ".join(f"{v:g}" for v in ticks[:14]))
        if len(ticks) >= 3 and None not in ticks:
            diffs = [b-a for a, b in zip(ticks, ticks[1:])]
            if scale == "log" and min(ticks) > 0:
                ratios = [b/a for a, b in zip(ticks, ticks[1:])]
                if all(abs(v-ratios[0]) < 1e-6 for v in ratios):
                    parts.append(f"mỗi vạch nhân {ratios[0]:g}")
            elif scale == "linear" and diffs[0] and all(abs(v-diffs[0]) < 1e-8 for v in diffs):
                parts.append(f"bước chia {abs(diffs[0]):g}{suffix}")
        if isinstance(p.get("legend"), list) and p["legend"]:
            parts.append("chú thích " + ", ".join(cell(v) for v in p["legend"][:32] if cell(v)))
        labels.append(" · ".join(v for v in parts if v and v != "?"))
    return tuple(dict.fromkeys(labels))


def cross_checks(figures):
    """Đối chiếu bảng và biểu đồ khi nhóm, nhãn, đơn vị và đại lượng đều khớp."""
    indexed = {}
    reports = []
    for n, f in enumerate(figures, 1):
        header, rows = _rows(f.data_table)
        for row in rows:
            for col, val in zip(header[1:], row[1:]):
                number = _decimal(val)
                if number is None or not re.search(r"\b(?:[kMG]?Wh?|USD|kg|m|Hz)\b|%", col):
                    continue
                key = (row[0].casefold(), col.casefold())
                if key in indexed:
                    j, prev = indexed[key]
                    if j != n and prev != number:
                        reports.append(f"Hình {j} và {n} · {cell(row[0])} · {cell(col)} có hai số khác nhau "
                                       f"({prev} và {number}). Kiểm tra kỳ đo và phạm vi.")
                else:
                    indexed[key] = n, number
    return reports[:10]


def column_checks(table, panels):
    """Cảnh báo theo cột có đơn vị. Giữ nguyên số liệu bất thường."""
    header, rows = _rows(table)
    reports = []
    for i, col in enumerate(header[1:], 1):
        if not re.search(r"\b(?:[kMG]?Wh?|USD|kg|m|Hz)\b|%", col):
            continue
        values = [(cell(r[0]), _decimal(r[i].lstrip("~≈"))) for r in rows
                  if r[0].casefold() not in ("total", "sum", "tổng", "tổng cộng")]
        known = [(name, v) for name, v in values if v is not None]
        matches = [p for p in panels if isinstance(p, dict) and cell(p.get("panel"))
                   and cell(p["panel"]).casefold() in col.casefold()
                   and (not cell(p.get("unit")) or cell(p["unit"]) in col)]
        if len(matches) == 1:
            a, b = (_number(matches[0].get(k)) for k in ("lower_edge_label", "upper_edge_label"))
            if None not in (a, b):
                for name, v in known:
                    if not min(a,b) <= v <= max(a,b):
                        reports.append(f"{name} · {cell(col)} có số {v} ngoài biên Y. Cần kiểm tra lại.")
        if len(known) >= 8:
            q1, _, q3 = quantiles([v for _, v in known], n=4, method="inclusive")
            margin = 3*(q3-q1)
            for name, v in known:
                if margin > 0 and not q1-margin <= v <= q3+margin:
                    reports.append(f"{name} · {cell(col)} có giá trị khác xa các dòng còn lại "
                                   f"({v}, ngoài ngưỡng 3 IQR). Cần đối chiếu, có thể là biến động thực.")
    return tuple(reports[:6])
