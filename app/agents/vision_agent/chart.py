"""Các vùng phóng to và kiểm tra số liệu biểu đồ trước khi chuyển cho Research."""

from __future__ import annotations

import base64
import io
import math
import re

from PIL import Image, ImageOps

UNCHECKED_TICKS = "Một số ước lượng chưa đối chiếu được với hai vạch chia."


def detail_views(data: str) -> list[dict]:
    """Thêm hai vùng chồng lấn trong cùng lượt Vision. Không ghi ảnh ra đĩa."""
    if len(data) > 12_000_000:
        return []
    try:
        with Image.open(io.BytesIO(base64.b64decode(data))) as src:
            w, h = src.size
            if max(w, h) < 850 or min(w, h) < 280 or w * h > 10_000_000:
                return []
            overview = ImageOps.exif_transpose(src)
            w, h = overview.size
            if "A" in overview.getbands() or "transparency" in overview.info:
                rgba = overview.convert("RGBA")
                overview = Image.new("RGB", (w, h), "white")
                overview.paste(rgba, mask=rgba.getchannel("A"))
            if w >= h:
                crops = [("left", (0, 0, 3*w//5, h)), ("right", (2*w//5, 0, w, h))]
            else:
                crops = [("top", (0, 0, w, 3*h//5)), ("bottom", (0, 2*h//5, w, h))]
            views = []
            for label, box in crops:
                part = overview.crop(box).convert("RGB")
                ratio = min(2, 1400 / max(part.size))
                part = part.resize(tuple(max(1, round(d * ratio)) for d in part.size), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                part.save(buf, format="JPEG", quality=94, subsampling=0)
                if buf.tell() > 900_000:
                    continue
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
                views.extend([{"type": "text", "text": f"Detail ({label}) of previous full image"},
                              {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}])
            return views
    except (ValueError, OSError, Image.DecompressionBombError):
        return []


def cell(value) -> str:
    if type(value) not in (str, float, int):
        return ""
    return " ".join(str(value).translate(str.maketrans("|<>[]", "｜‹›()")).split())[:120]


def _number(raw):
    s = cell(raw).replace("−", "-")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s):
        n = float(s)
        if math.isfinite(n):
            return n
    return None


def _consistent(value, ticks, scale, low, high):
    """So vị trí hình học trên đoạn chia với số đọc trực tiếp, kể cả trục đảo."""
    if not ticks:
        return True  # Dạng 3 trường chỉ cho phép kiểm tra miền của trục.
    a, b, fraction = map(_number, ticks)
    if None in (a, b, fraction) or a == b or not 0 <= fraction <= 1:
        return False
    if not low <= min(a, b) <= value <= max(a, b) <= high:
        return False
    if scale == "log":
        if min(a, b, value) <= 0:
            return False
        a, b, value = map(math.log, (a, b, value))
    # Chênh hơn 15% một khoảng chia thì không đủ tin cậy để báo số.
    return a != b and abs((value - a) / (b - a) - fraction) <= .15


def _value(text):
    return _number(text.lstrip("~"))


def _observations(rows: dict, question: str) -> tuple[tuple, tuple]:
    """Tính cực trị và so sánh từ chính các hàng đã kiểm tra, kể cả mốc đồng hạng."""
    groups = {}
    for key, value in rows.items():
        if value != "?":
            groups.setdefault(key[:-1], {})[key[-1]] = value
    q = question.casefold()
    terms = set(re.findall(r"\w{3,}", q))
    panels, comparable, peaks = {}, {}, {}
    details = []

    def priority(key):
        return len(terms & set(re.findall(r"\w{3,}", key[1].casefold())))

    for key in sorted(groups, key=priority, reverse=True):
        panel, name, axis, unit, scale, color, style, x_axis = key
        samples = groups[key]
        label = " · ".join(dict.fromkeys(v for v in (panel, name if name != "?" else axis, color, style)
                                        if v not in ("?", "–", ""))) or "Giá trị"
        suffix = "" if unit == "–" else ("" if unit in ("%", "°") else " ") + unit
        times = list(samples)
        if all(_value(t) is not None for t in times):
            times.sort(key=_value)
        values = [_value(samples[t]) for t in times]
        hi, lo = max(values), min(values)
        parts = []
        if unit != "–" and axis != "?" and x_axis and len(times) > 1:
            peaks.setdefault((x_axis, axis, unit, scale), []).append((hi, name, suffix))

        def describe(tag, selected):
            coords = ", ".join(selected)
            if re.search(r"hours?|giờ", x_axis, re.I):
                coords = ", ".join(t + "h" if re.fullmatch(r"\d+", t) else t for t in selected)
            return f"{tag}{samples[selected[0]]}{suffix} tại {coords}"

        requested = [t for t in times if re.search(r"(?<!\w)" + re.escape(t.casefold()) + r"(?!\w)", q)]
        if not requested and re.search(r"cuối|kết thúc|final|last", q):
            requested = times[-1:]
        for t in requested:
            parts.append(describe("", [t]))
        extremes = []
        if hi != lo:
            for v, tag in ((hi, "cao nhất "), (lo, "thấp nhất ")):
                tied = [t for t in times if _value(samples[t]) == v]
                extremes.append(describe(tag, tied))
            parts += extremes
        elif not parts:
            parts.append(describe("", times))
        if len(groups) > 1 and len(parts) > 1 and len(label + parts[0] + parts[1]) < 142:
            parts = [parts[0] + ", " + parts[1], *parts[2:]]
        panels.setdefault(panel, []).extend(f"{label} — {part}." for part in parts)
        comparable.setdefault((panel, axis, unit, scale, style, x_axis), []).append((name, times, samples))
        if len(groups) <= 4 and len(times) >= 3:
            local = []
            for i in range(1, len(times)-1):
                prev, v, nxt = values[i-1:i+2]
                if max(prev, nxt) < v < hi:
                    local.append(describe("đỉnh phụ ", [times[i]]))
                if min(prev, nxt) > v > lo:
                    local.append(describe("đáy cục bộ ", [times[i]]))
            if local:
                details.append(f"{label} — " + ", ".join(local) + ".")

    # Ưu tiên một so sánh ở mốc chung cuối cùng cho từng ô trước khi thêm các chuỗi khác.
    for (panel, axis, unit, scale, style, x_axis), curves in comparable.items():
        if len(curves) < 2:
            continue
        common = set.intersection(*(set(t) for _, t, _ in curves))
        if not common:
            continue
        x = next(t for t in reversed(curves[0][1]) if t in common)
        ordered = sorted(((name, samples[x]) for name, _, samples in curves), key=lambda pair: _value(pair[1]))
        suffix = "" if unit == "–" else ("" if unit == "%" else " ") + unit
        prefix = " · ".join(v for v in (panel, style) if v and v != "–")
        summary = (prefix + " — " if prefix else "") + f"{x_axis or 'X'} = {x} → "
        first, last = ordered[0], ordered[-1]
        sign = " = " if _value(first[1]) == _value(last[1]) else " so với "
        summary += f"{first[0]} {first[1]}{suffix}{sign}{last[0]} {last[1]}{suffix}."
        panels[panel].insert(0 if not re.search("đứt|dash|chấm|dot", style, re.I) else 1, summary)
    if re.search(r"so sánh|compare|comparison", q):
        for peak_group in peaks.values():
            if len(peak_group) != 2:
                continue
            (low, a, suffix), (high, b, _) = sorted(peak_group)
            if a != b and high > low and math.isfinite(high - low):
                details.append(f"Đỉnh của {b} cao hơn đỉnh của {a} khoảng {high-low:.4g}{suffix}.")
    candidates = [xs[i] for i in range(4) for xs in panels.values() if i < len(xs)]
    selected = tuple(dict.fromkeys(t for t in candidates if len(t) <= 150))[:4]
    # Giữ đầy đủ các cực trị dài và đồng hạng ngoài giới hạn 150 ký tự của highlights.
    if len(groups) <= 4:
        details = [t for items in panels.values() for t in items if t not in selected] + details
    return selected, tuple(dict.fromkeys(details))


def _curves(series):
    for group in series:
        if not isinstance(group, dict):
            continue
        yield group
        other = group.get("other_points")
        if isinstance(other, list) and other:
            yield {**group, "style": group.get("other_style") or "nét phụ", "points": other}


def describe_axes(series: list, axes: str = "") -> str:
    labels = [axes] if axes else []
    for group in series[:32]:
        if not isinstance(group, dict):
            continue
        if axes:
            # Nhãn chi tiết từng chuỗi đã có trong bảng, chỉ bổ sung các mốc trục.
            ticks = group.get("y_ticks")
            if not isinstance(ticks, list) or not ticks:
                continue
            parts = [cell(group.get(k)) for k in ("panel", "axis", "scale")]
            parts.append(", ".join(cell(v) for v in ticks[:12] if cell(v)))
        else:
            panel, x, y, unit, scale, name = (
                cell(group.get(k)) for k in ("panel", "x_axis", "axis", "unit", "scale", "name")
            )
            parts = [panel, name, f"Trục X ({x})" if x else "", f"Trục Y ({y})" if y else "",
                     unit if unit not in y else "", scale]
        label = " · ".join(dict.fromkeys(p for p in parts if p and p not in ("?", "unknown")))
        if label and label not in labels:
            labels.append(label)
    return " / ".join(labels)[:1000]


def chart_table(series: list, question: str = "") -> tuple[str, tuple, tuple, tuple]:
    """Giữ riêng từng chuỗi. Hai giá trị mâu thuẫn tại cùng mốc sẽ thành '?'."""
    rows = {}
    notes = []
    at_ceiling = {}
    for group in _curves(series):
        if not isinstance(group.get("points"), list):
            continue
        panel, name, axis, unit = (cell(group.get(k)) for k in ("panel", "name", "axis", "unit"))
        scale = cell(group.get("scale")).lower()
        # Vạch có nhãn ngoài cùng có thể nằm bên trong khung biểu đồ.
        bounds = [_number(group.get("lower_edge_label", group.get("min"))),
                  _number(group.get("upper_edge_label", group.get("max")))]
        low, high = bounds if None in bounds else sorted(bounds)
        color, style, x_axis = (cell(group.get(k)) for k in ("color", "style", "x_axis"))
        ticks = group.get("y_ticks")
        tick_values = [_number(t) for t in ticks] if isinstance(ticks, list) else []
        ceiling = max(tick_values) if high is None and len(tick_values) >= 3 and None not in tick_values else None
        initial = []
        for point in group["points"]:
            if isinstance(point, dict):
                point = [point.get("x"), point.get("y", point.get("value")),
                         point.get("reading", point.get("kind", "estimated"))]
            if not isinstance(point, list) or len(point) not in (2, 3, 6):
                continue
            if len(point) == 2:
                point = [*point, "estimated"]
            x, raw, how = map(cell, point[:3])
            if not x:
                continue
            key = (panel or "–", name or "?", axis or "?", unit or "–", scale or "?", color, style, x_axis, x)
            if unit == "%" and raw.endswith("%"):
                raw = raw[:-1].strip()
            number = _number(raw.lstrip("~≈"))
            value = "?"
            if (number is None or how not in ("printed", "estimated") or "?" in (x, name, axis)
                    or (not name and len(series) > 1)):
                notes.append("Có điểm chưa đọc rõ giá trị hoặc chưa xác định được chuỗi.")
            elif ((low is not None and number < low) or (high is not None and number > high)
                  or (scale == "log" and number <= 0)):
                notes.append("Đã bỏ giá trị ngoài giới hạn trục hoặc không hợp lệ trên thang log.")
            elif how == "estimated" or raw.startswith(("~", "≈")):
                if (not axis or scale not in ("linear", "log") or (None not in bounds and low >= high)
                        or (scale == "log" and low is not None and low <= 0)):
                    notes.append("Thiếu mốc trục hoặc loại thang đo để kiểm tra số ước lượng.")
                elif not _consistent(number, point[3:], scale, low if low is not None else -math.inf,
                                     high if high is not None else math.inf):
                    notes.append("Số đọc không khớp vị trí giữa hai vạch chia trục.")
                else:
                    value = "~" + raw.lstrip("~≈")
                    if len(point) == 3:
                        notes.append(UNCHECKED_TICKS)
            else:
                value = raw
            if key in rows and rows[key] != value:
                notes.append("Các lần đọc cùng một điểm không thống nhất.")
                value = "?"
            rows[key] = value
            if ceiling is not None and value.startswith("~") and number == ceiling:
                initial.append(key)
            else:
                ceiling = None
        # Nhiều đường cùng bắt đầu ở vạch cao nhất có thể đã bị cắt ngoài khung.
        # Chỉ bỏ ước lượng đầu đường khi không có nhãn xác nhận biên trên.
        if initial and len(initial) < len(group["points"]):
            at_ceiling.setdefault((panel, axis, unit, x_axis, initial[0][-1], rows[initial[0]]), []).extend(initial)
    for keys in at_ceiling.values():
        if len({k[1] for k in keys}) >= 3:
            notes.append("Một số đường có thể bị cắt ở mép trên. Các mốc đầu chưa xác định được đánh dấu ?.")
            for key in keys:
                rows[key] = "?"
    if not rows:
        return "", (), (), ()
    header = ["Chuỗi", "X", "Giá trị", "Đơn vị", "Ô", "Màu", "Nét", "Trục", "Thang"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for (panel, name, axis, unit, scale, color, style, x_axis, x), value in rows.items():
        cells = (name, x, value, unit, panel, color or "–", style or "–", axis, scale)
        lines.append("| " + " | ".join(cells) + " |")
    highlights, details = _observations(rows, question)
    return "\n".join(lines), highlights, tuple(dict.fromkeys(notes)), details


def _hourly_trace(rgb, gray, group, channel):
    """Chỉ đo đường liền nguyên khung khi điểm mẫu, lưới giờ và hai biên Y khớp."""
    import numpy as np

    points = group.get("points")
    ticks = group.get("y_ticks")
    if not (isinstance(points, list) and len(points) >= 5 and isinstance(ticks, list) and len(ticks) >= 3
            and group.get("scale") == "linear" and not group.get("other_points")
            and cell(group.get("style")).lower() in ("solid", "nét liền", "liền")
            and re.search(r"\b(hours?|giờ|hrs?)\b", cell(group.get("x_axis")), re.I)):
        return
    anchors = {}
    for row in points:
        if not isinstance(row, list) or len(row) != 3 or row[2] != "estimated":
            return
        x, y = _number(row[0]), _number(row[1])
        if x is None or not x.is_integer() or y is None or x in anchors:
            return
        anchors[int(x)] = y
    start, end = min(anchors), max(anchors)
    low, high = (_number(group.get(k)) for k in ("lower_edge_label", "upper_edge_label"))
    if None in (low, high) or not 0 <= start < end <= 24 or not 0 < high-low < math.inf:
        return
    labels = [_number(t) for t in ticks]
    if None in labels or not np.allclose(labels, np.linspace(low, high, len(labels))):
        return

    mask = ((rgb[:, :, channel] > 160) & (rgb[:, :, (channel+1) % 3] < 90)
            & (rgb[:, :, (channel+2) % 3] < 90))
    xs = np.flatnonzero(mask.any(0))
    if len(xs) < 12 * (end-start) or xs[-1]-xs[0]+1 != len(xs):
        return
    # Hai cạnh ngang và dọc phải gặp nhau sát hai đầu đường màu.
    edges = np.flatnonzero((gray[:, xs[0]:xs[-1]] < 95).mean(1) > .85)
    if not len(edges) or edges[-1]-edges[0] < 180:
        return
    top, bottom = (np.median(edges[abs(edges-e) <= 5]) for e in (edges[0], edges[-1]))
    frame = gray[int(top)+5:int(bottom)-5]
    sides = np.flatnonzero((frame < 95).mean(0) > .85)
    left, right = (sides[abs(sides-x) <= 6] for x in (xs[0], xs[-1]))
    if not len(left) or not len(right):
        return
    a, b = np.median(left), np.median(right)
    dx = (b-a)/(end-start)
    grid = np.flatnonzero((frame < 245).mean(0) > .77)
    grid = grid[(grid > a+6) & (grid < b-6)]
    if not len(grid):
        return
    centers = [np.median(g) for g in np.split(grid, np.flatnonzero(np.diff(grid) > 1)+1)]
    if len(centers) < 2 or any(abs((c-a)/dx-round((c-a)/dx)) > .12 for c in centers):
        return

    measured = {}
    for x in range(start, end+1):
        column = int(np.clip(round(a+(x-start)*dx), xs[0], xs[-1]))
        ys = np.flatnonzero(mask[:, column])
        if ys[0] <= top or ys[-1] >= bottom or ys[-1]-ys[0] > .08*(bottom-top) or np.diff(ys).max(initial=0) > 2:
            return
        measured[x] = low + (bottom-np.median(ys))/(bottom-top)*(high-low)
    # Từ chối khung sai hoặc nhầm đường. Không nội suy qua chỗ mất nét.
    errors = [abs(measured[x]-y)/(high-low) for x, y in anchors.items()]
    if max(errors) > .1 or np.median(errors) > .025:
        return
    step = (high-low)/(len(labels)-1)/10
    if step > 0:
        return [[str(x), f"{low + round((y-low)/step)*step:.6g}", "estimated"] for x, y in measured.items()]


def check_hourly_curves(series, data):
    """Đối chiếu ảnh gốc, giữ dữ liệu Vision nếu không tách được đường màu."""
    channels = {"red": 0, "đỏ": 0, "green": 1, "xanh lá": 1, "blue": 2, "xanh dương": 2, "xanh lam": 2}
    if not isinstance(series, list) or not 1 <= len(series) <= 4 or len(data) > 12_000_000:
        return ()
    colors = [channels.get(cell(g.get("color")).lower()) if isinstance(g, dict) else None for g in series]
    if not any(c is not None and colors.count(c) == 1 and re.search(
            r"\b(hours?|giờ|hrs?)\b", cell(g.get("x_axis")), re.I) for c, g in zip(colors, series)):
        return ()
    try:
        import numpy as np
        with Image.open(io.BytesIO(base64.b64decode(data))) as src:
            if src.width*src.height > 6_000_000:
                return ()
            rgb = np.asarray(ImageOps.exif_transpose(src).convert("RGB"))
        gray = rgb.max(axis=2)
        verified = []
        for group, c in zip(series, colors):
            if c is not None and colors.count(c) == 1:
                points = _hourly_trace(rgb, gray, group, c)
                if points:
                    group["points"] = points
                    verified.append(cell(group.get("name")) or cell(group.get("color")))
        return tuple(verified)
    except (ImportError, ValueError, ArithmeticError, OSError, Image.DecompressionBombError):
        return ()
