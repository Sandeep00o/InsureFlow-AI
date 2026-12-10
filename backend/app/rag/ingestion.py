"""Memory-bounded PDF text and metadata extraction using PyMuPDF."""

from dataclasses import dataclass
import gc
from pathlib import Path
import re
import pymupdf

from backend.app.config import get_settings


class PDFMemoryError(MemoryError):
    """Raised when PDF extraction runs out of memory."""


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


def extract_pdf_content(
    pdf_path: str | Path,
    max_pages: int | None = None,
    max_chars: int | None = None,
) -> ExtractedPDF:
    """Extract page-level text and metadata from a PDF file with strict memory bounds.

    Raises ValueError for unreadable, corrupted, oversized, or text-empty PDFs,
    and PDFMemoryError if PyMuPDF runs out of memory.
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise ValueError("PDF file does not exist on disk.")

    cfg = get_settings()
    eff_max_pages = max_pages if max_pages is not None else cfg.MAX_PDF_PAGES
    eff_max_chars = max_chars if max_chars is not None else cfg.MAX_PDF_EXTRACTED_CHARS

    try:
        doc = pymupdf.open(str(path))
    except MemoryError as exc:
        gc.collect()
        raise PDFMemoryError("Insufficient memory to open PDF document.") from exc
    except Exception as exc:
        raise ValueError(f"Unreadable or invalid PDF document: {exc}") from exc

    try:
        page_count = len(doc)
        if page_count == 0:
            raise ValueError("PDF contains zero pages.")
        if eff_max_pages > 0 and page_count > eff_max_pages:
            raise ValueError(
                f"PDF contains {page_count} pages, exceeding the memory-safe limit of {eff_max_pages} pages."
            )

        raw_meta = doc.metadata or {}
        metadata: dict[str, str | int] = {
            "title": str(raw_meta.get("title") or "").strip(),
            "author": str(raw_meta.get("author") or "").strip(),
            "subject": str(raw_meta.get("subject") or "").strip(),
            "creator": str(raw_meta.get("creator") or "").strip(),
            "page_count": page_count,
        }

        pages: list[ExtractedPage] = []
        total_chars = 0
        for idx in range(page_count):
            page = doc[idx]
            cleaned = clean_extracted_text(page.get_text("text"))
            page = None
            if cleaned:
                total_chars += len(cleaned)
                if eff_max_chars > 0 and total_chars > eff_max_chars:
                    raise ValueError(
                        f"Extracted PDF text exceeds the memory-safe limit of {eff_max_chars} characters."
                    )
                pages.append(ExtractedPage(page_number=idx + 1, text=cleaned))

        if not pages:
            raise ValueError(
                "PDF contains no extractable text (empty or image-only document)."
            )

        return ExtractedPDF(page_count=page_count, metadata=metadata, pages=pages)
    except PDFMemoryError:
        raise
    except MemoryError as exc:
        gc.collect()
        raise PDFMemoryError("Insufficient memory while extracting PDF pages.") from exc
    finally:
        doc.close()
        gc.collect()
