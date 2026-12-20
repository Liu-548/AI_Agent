"""Chuyển báo cáo và file của một lượt hỏi giữa web và các agent."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile

from app.core.paper_contracts import PaperReview

MAX_PDF_BYTES = 15 * 1024 * 1024
SOURCE_NAMES = {
    "openalex": "OpenAlex", "semantic_scholar": "Semantic Scholar",
    "crossref": "Crossref", "pubmed": "PubMed", "arxiv": "arXiv",
}


def save_pdf(upload: UploadFile, directory: Path) -> Path:
    if Path(upload.filename or "").suffix.lower() != ".pdf" or upload.file.read(5) != b"%PDF-":
        raise HTTPException(400, "File này không phải PDF.")
    dest = directory / f"{uuid4().hex}.pdf"
    try:
        with dest.open("xb") as out:
            out.write(b"%PDF-")
            while chunk := upload.file.read(1024 * 1024):
                if out.tell() + len(chunk) > MAX_PDF_BYTES:
                    raise HTTPException(413, "PDF tối đa 15 MB.")
                out.write(chunk)
        return dest
    except Exception:
        dest.unlink(missing_ok=True)
        raise


def report_response(messages, answer: str, mode: str) -> dict:
    """Lấy kết quả thành công cuối cùng. Không sửa nội dung hay đánh số lại trích dẫn."""
    review = None
    notes = []
    for _, _, artifact in messages:
        if not isinstance(artifact, dict):
            continue
        notes.extend(artifact.get("figure_notes") or [])
        candidate = artifact.get("paper_review")
        if isinstance(candidate, PaperReview) and (
            review is None or review.status != "ok" or candidate.status == "ok"
        ):
            review = candidate
    response = {"answer": answer, "research_mode": mode}
    if review is not None:
        response["review_status"] = review.status
        response["research_mode"] = review.mode
        if review.visual_only:
            response["visual_only"] = True
        if review.origin:
            response["origin"] = review.origin
        if review.status == "ok":
            intro = answer.strip()
            if len(intro) > 300 or re.search(r"\[\s*\d+\s*\]|https?://|www\.|doi\.org/", intro, re.I):
                intro = ""
            response.update(
                answer=(intro + "\n\n" if intro else "") + review.report_md,
                papers=[asdict(p) for p in review.papers], keywords=review.keywords,
                markdown=review.markdown, filename=review.filename,
            )
        else:
            response["answer"] = answer.strip() or review.message
            if review.report_md:
                response.update(answer=review.report_md + "\n\n" + response["answer"],
                                markdown=review.markdown, filename=review.filename)
        for source, code in review.sources_failed.items():
            reason = "chưa được cấu hình" if code.endswith("_NOT_CONFIGURED") else "không phản hồi"
            notes.append(f"{SOURCE_NAMES.get(source, source)} {reason} nên kết quả có thể thiếu một số bài.")
        notes.extend(review.notes)
    # Các ghi chú về số ước lượng đã nằm ngay dưới bảng của từng hình.
    warnings = list(dict.fromkeys(
        n for n in notes if n and re.sub(r"^Hình \d+\. ", "", n) not in response["answer"]
    ))
    if warnings:
        response["warnings"] = warnings
    return response
