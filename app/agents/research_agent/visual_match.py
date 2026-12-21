"""Đối chiếu một ảnh với trang PDF ứng viên. Không gửi ảnh đi tìm kiếm."""
from __future__ import annotations

from contextlib import closing
import json
import re
import subprocess
import sys
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import urlsplit


_LIMIT = 24 * 1024 * 1024
_SLOT = BoundedSemaphore(1)


def open_pdf(record):
    """Chỉ lấy tài liệu mở, không mở URL bất kỳ do mô hình trả về."""
    doi = record.ids.get("doi", "").lower()
    if re.fullmatch(r"10\.1371/journal\.pone\.\d+", doi):
        return "https://journals.plos.org/plosone/article/file?id=" + doi + "&type=printable"
    arxiv = record.ids.get("arxiv") or doi.removeprefix("10.48550/arxiv.")
    if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv):
        return "https://arxiv.org/pdf/" + arxiv
    pmc = record.ids.get("pmc", "")
    if re.fullmatch(r"PMC\d+", pmc):
        return f"https://europepmc.org/articles/{pmc}?pdf=render"
    for url in (record.open_pdf_url, record.url):
        if url and re.fullmatch(r"https://[a-zA-Z0-9./_%-]+\.pdf", url, re.I):
            if urlsplit(url).hostname in {"proceedings.mlr.press", "openaccess.thecvf.com",
                                          "arxiv.org", "aclanthology.org", "papers.nips.cc"}:
                return url
    return ""


def verify_image(f, record):
    from app.tien_ich_ai import tai_url

    link = open_pdf(record)
    if not link or not f.image_path:
        return {"status": "unavailable"}
    if not _SLOT.acquire(timeout=2):
        return {"status": "busy"}
    try:
        _, _, data = tai_url(link, timeout=9, max_bytes=_LIMIT)
        result = _compare_pdf(f.image_path, data, f.caption)
    except Exception:
        return {"status": "unavailable"}
    finally:
        _SLOT.release()
    return dict(result, url=link)


def compare_pdf(image_path, pdf, caption=""):
    if not _SLOT.acquire(timeout=2):
        return {"status": "busy"}
    try:
        return _compare_pdf(image_path, pdf, caption)
    finally:
        _SLOT.release()


def _compare_pdf(image_path, pdf, caption=""):
    """Chạy PDFium trong tiến trình riêng, giới hạn thời gian và kích thước."""
    if not pdf.startswith(b"%PDF-") or len(pdf) > _LIMIT:
        return {"status": "unavailable"}
    try:
        run = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), str(image_path)],
                             input=json.dumps(caption[:300]).encode() + b"\n" + pdf,
                             timeout=22, capture_output=True, check=True)
        return json.loads(run.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"status": "unavailable"}


def _locate(source, features, page, detector):
    """Đòi hỏi cả hình học lẫn nét vẽ ở nhiều vùng khớp sau căn chỉnh."""
    import cv2 as cv
    import numpy as np

    kp, desc = features
    kp2, desc2 = detector.detectAndCompute(page, None)
    if desc is None or desc2 is None or len(desc2) < 2:
        return False
    pairs = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64)).knnMatch(desc, desc2, k=2)
    good = [m for m, n in pairs if m.distance < .74*n.distance]
    if len(good) < 12:
        return False
    a = np.float32([kp[m.queryIdx].pt for m in good])
    b = np.float32([kp2[m.trainIdx].pt for m in good])
    matrix, inliers = cv.estimateAffinePartial2D(a, b, ransacReprojThreshold=3)
    if matrix is None or inliers.sum() < 12 or inliers.mean() < .35:
        return False
    h, w = source.shape
    hits = a[inliers.ravel().astype(bool)]
    if np.ptp(hits[:, 0]) < .35*w or np.ptp(hits[:, 1]) < .3*h:
        return False
    scale = float(np.linalg.norm(matrix[0, :2]))
    if not .15 < scale < 5:
        return False
    aligned = cv.warpAffine(page, matrix, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                            borderValue=255)
    # Kiểm tra riêng nửa trên để chú thích giống nhau không thể thay thế việc so hình.
    def overlap(x, y):
        x, y = (cv.GaussianBlur(255-z, (7, 7), 1.5).astype(np.float32) for z in (x, y))
        x -= x.mean()
        y -= y.mean()
        return float((x*y).sum() / max(float(np.linalg.norm(x)*np.linalg.norm(y)), 1.0))
    if overlap(source, aligned) < .76 or overlap(source[:h//2], aligned[:h//2]) < .70:
        return False
    corners = cv.transform(np.float32([[(0, 0), (w, 0), (w, h), (0, h)]]), matrix)[0]
    ph, pw = page.shape
    bounds = np.float32([(0, 0), (pw, 0), (pw, ph), (0, ph)])
    area, _ = cv.intersectConvexConvex(corners, bounds)
    if area < .85 * cv.contourArea(corners):
        return False
    return corners.tolist()


def _thumbnail(image, edge, limit=90000):
    """JPEG chỉ để xem trong hội thoại. Giới hạn cả ảnh nhiễu và trang quét."""
    from base64 import b64encode
    from io import BytesIO
    from PIL import Image

    image = image.copy()
    while True:
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=85, optimize=True)
        if buf.tell() <= limit:
            return b64encode(buf.getvalue()).decode("ascii")
        edge = int(edge * .75)


def _proof(original, page, scale, corners, label):
    """Cắt từ bản dựng màu của PDF trước khi đánh dấu trang, không vẽ lại hình."""
    from PIL import ImageDraw

    with closing(page.render(scale=scale)) as bitmap:
        sheet = bitmap.to_pil().convert("RGB")
    w, h = sheet.size
    outline = [(min(w-3, max(2, round(x))), min(h-3, max(2, round(y)))) for x, y in corners]
    xs, ys = zip(*outline)
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    crop = sheet.crop((left, top, right+1, bottom+1))
    draw = ImageDraw.Draw(sheet)
    for color, width in (("white", 10), ("#d51f37", 6)):
        draw.line([*outline, outline[0]], fill=color, width=width, joint="curve")
    proof = {"input": _thumbnail(original, 900), "crop": _thumbnail(crop, 900),
             "page": _thumbnail(sheet, 1050)}
    # Không gán số hình chỉ vì trên cùng trang có một chú thích trùng số.
    figure = ""
    if label and not page.get_rotation():
        with closing(page.get_textpage()) as text:
            nearby = text.get_text_bounded(left=left/scale, right=right/scale,
                                           top=(h-top)/scale, bottom=max(0, (h-bottom)/scale-40))
        numbers = re.findall(r"(?im)^\s*(?:fig(?:ure)?|hình)\.?\s*(\d+)\s*[.:]", nearby)
        if numbers == [label]:
            figure = label
    return proof, figure


def _rank_previews(doc, pages, src):
    """Ảnh bị cắt chú thích hoặc PDF dạng quét vẫn có thể nằm sâu trong tài liệu."""
    import cv2 as cv

    h, w = src.shape
    scale = min(1.0, 460/max(w, h))
    small = cv.resize(src, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    sift = cv.SIFT_create(nfeatures=850, contrastThreshold=.025)
    _, query = sift.detectAndCompute(small, None)
    if query is None:
        return pages
    ranked = []
    matcher = cv.BFMatcher()
    for score, i, number in pages:
        with closing(doc[i]) as page:
            size = max(page.get_size())
            if not 1 < size < 20000:
                continue
            with closing(page.render(scale=680/size, grayscale=True)) as bitmap:
                thumb = bitmap.to_numpy().reshape(bitmap.height, bitmap.width)
                _, desc = sift.detectAndCompute(thumb, None)
        if desc is not None and len(desc) >= 2:
            hits = matcher.knnMatch(query, desc, k=2)
            score -= len({a.trainIdx for a,b in hits if a.distance < .78*b.distance})
        ranked.append((score, i, number))
    return ranked


def _scan(path, data, caption):
    import cv2 as cv
    import numpy as np
    import pypdfium2 as pdfium
    from PIL import Image, ImageOps

    cv.setNumThreads(1)
    with Image.open(path) as im:
        if im.width*im.height > 16_000_000:
            return {"status": "unavailable"}
        original = ImageOps.exif_transpose(im).convert("RGB")
        original.thumbnail((1152, 1152))
        src = np.asarray(original.convert("L"))
    detector = cv.SIFT_create(nfeatures=4500, contrastThreshold=.025)
    features = detector.detectAndCompute(src, None)
    if len(features[0]) < 12:
        return {"status": "insufficient"}
    label = re.match(r"(?i)\s*(?:fig(?:ure)?|hình)\.?\s*(\d+)\b", caption)
    words = re.findall(r"\w{3,}", caption.lower())[:14]
    pages = []
    with pdfium.PdfDocument(data) as doc:
        for i in range(min(len(doc), 60)):
            with closing(doc[i]) as page, closing(page.get_textpage()) as textpage:
                text = textpage.get_text_bounded().lower()
                number = bool(label and re.search(r"(?m)^\s*fig(?:ure)?\.?\s*" + label[1] + r"\s*[.:]", text))
                score = sum(w in text for w in words) + 8*number
                pages.append((-score, i, number))
        if len(pages) > 12 and not any(number for _, _, number in pages):
            pages = _rank_previews(doc, pages, src)
        for checked, (_, i, number) in enumerate(sorted(pages)[:12], 1):
            with closing(doc[i]) as page:
                size = max(page.get_size())
                if not 1 < size < 20000:
                    continue
                scale = min(2.2, 1550/size)
                with closing(page.render(scale=scale, grayscale=True)) as bm:
                    corners = _locate(src, features, bm.to_numpy().reshape(bm.height, bm.width), detector)
                if corners:
                    proof, figure = _proof(original, page, scale, corners, label[1] if number else "")
                    return {"status": "matched", "page": i+1, "checked": checked,
                            "figure": figure, "proof": proof}
    return {"status": "not_found", "checked": min(len(pages), 12)}


if __name__ == "__main__":
    line = sys.stdin.buffer.readline()
    print(json.dumps(_scan(sys.argv[1], sys.stdin.buffer.read(), json.loads(line))))
