"""PDF text and metadata extraction using PyMuPDF."""

from dataclasses import dataclass
from pathlib import Path
import re
import pymupdf


@dataclass
class ExtractedPage:
    page_number: int
    text: str


@dataclass
class ExtractedPDF:
    page_count: int
    metadata: dict[str, str | int]
    pages: list[ExtractedPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(
            f"[Page {p.page_number}]\n{p.text}" for p in self.pages
        )


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace while preserving paragraph structure."""
    if not raw_text:
        return ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    collapsed = "\n".join(lines)
    collapsed = re.sub(r"\n{3,}", "\n\n", collapsed)
    return collapsed.strip()


def extract_pdf_content(pdf_path: str | Path) -> ExtractedPDF:
    """Extract page-level text and metadata from a PDF file.

    Raises ValueError for unreadable, corrupted, or text-empty PDFs.
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise ValueError("PDF file does not exist on disk.")

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise ValueError(f"Unreadable or invalid PDF document: {exc}") from exc

    try:
        page_count = len(doc)
        if page_count == 0:
            raise ValueError("PDF contains zero pages.")

        raw_meta = doc.metadata or {}
        metadata: dict[str, str | int] = {
            "title": str(raw_meta.get("title") or "").strip(),
            "author": str(raw_meta.get("author") or "").strip(),
            "subject": str(raw_meta.get("subject") or "").strip(),
            "creator": str(raw_meta.get("creator") or "").strip(),
            "page_count": page_count,
        }

        pages: list[ExtractedPage] = []
        for idx in range(page_count):
            page = doc[idx]
            cleaned = clean_extracted_text(page.get_text("text"))
            if cleaned:
                pages.append(ExtractedPage(page_number=idx + 1, text=cleaned))

        if not pages:
            raise ValueError(
                "PDF contains no extractable text (empty or image-only document)."
            )

        return ExtractedPDF(page_count=page_count, metadata=metadata, pages=pages)
    finally:
        doc.close()
