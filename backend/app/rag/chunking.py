"""Text chunking with configurable chunk size, overlap, and page metadata."""

from dataclasses import dataclass, field
from backend.app.rag.ingestion import ExtractedPage


@dataclass
class DocumentChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    extra_metadata: dict[str, str | int] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, str | int]:
        meta: dict[str, str | int] = {}
        for key, val in self.extra_metadata.items():
            if val is not None:
                meta[key] = val
        meta.update(
            {
                "chunk_id": self.chunk_id,
                "document_id": self.document_id,
                "filename": self.filename,
                "page_number": self.page_number,
                "chunk_index": self.chunk_index,
            }
        )
        return meta


def split_text_with_overlap(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks preferring sentence/word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, sentence, or whitespace near the end
            window = cleaned[start:end]
            break_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("; "),
                window.rfind(" "),
            )
            if break_pos > chunk_size // 3:
                end = start + break_pos + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def chunk_document_pages(
    pages: list[ExtractedPage],
    document_id: str,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Chunk extracted PDF pages while preserving document and page provenance."""
    all_chunks: list[DocumentChunk] = []
    global_idx = 0

    for page in pages:
        pieces = split_text_with_overlap(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for piece in pieces:
            chunk_id = f"{document_id}_p{page.page_number}_c{global_idx}"
            all_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    text=piece,
                )
            )
            global_idx += 1

    return all_chunks
