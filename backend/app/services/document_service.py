"""Document upload, validation, ingestion, and lifecycle management."""

import hashlib
import json
import logging
from pathlib import Path
import re
import uuid

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.rag.chunking import chunk_document_pages
from backend.app.rag.ingestion import extract_pdf_content
from backend.app.rag.retrieval import VectorStore

logger = logging.getLogger(__name__)


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails security, format, or content checks."""


class DuplicateDocumentError(ValueError):
    """Raised when an uploaded PDF matches an existing SHA-256 hash."""


class DocumentNotFoundError(LookupError):
    """Raised when a document ID does not exist."""


def sanitize_filename(raw_filename: str) -> str:
    """Strip directory paths and unsafe characters to prevent path traversal."""
    base = Path(raw_filename or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned or cleaned in {".", ".."}:
        cleaned = "document.pdf"
    return cleaned


class DocumentService:
    """Manages PDF persistence, validation, and ChromaDB vector ingestion."""

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: VectorStore | None = None,
        db_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self._vector_store = vector_store
        self.db_path = db_path

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore(chroma_path=self.settings.CHROMA_PATH)
        return self._vector_store

    def upload_pdf(self, filename: str, content: bytes) -> dict:
        """Validate, hash, extract metadata/text, and store a PDF document."""
        safe_name = sanitize_filename(filename)
        if not safe_name.lower().endswith(".pdf"):
            raise DocumentValidationError("Only PDF files (.pdf) are supported.")

        if not content:
            raise DocumentValidationError("Uploaded file is empty.")

        max_bytes = self.settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if len(content) > max_bytes:
            raise DocumentValidationError(
                f"File exceeds maximum allowed size of {self.settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        if not content.lstrip().startswith(b"%PDF-"):
            raise DocumentValidationError("Invalid PDF signature; file is not a valid PDF.")

        file_hash = hashlib.sha256(content).hexdigest()

        with db_session(self.db_path) as conn:
            existing = conn.execute(
                "SELECT id, filename FROM documents WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()
            if existing:
                raise DuplicateDocumentError(
                    f"Duplicate document detected: already uploaded as '{existing['filename']}' (id={existing['id']})."
                )

        doc_id = str(uuid.uuid4())
        upload_dir = Path(self.settings.UPLOAD_DIR).resolve()
        upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = (upload_dir / f"{doc_id}_{safe_name}").resolve()
        if stored_path.parent != upload_dir:
            raise DocumentValidationError("Invalid storage path resolved.")

        stored_path.write_bytes(content)

        try:
            extracted = extract_pdf_content(stored_path)
        except MemoryError:
            stored_path.unlink(missing_ok=True)
            raise
        except ValueError as exc:
            stored_path.unlink(missing_ok=True)
            raise DocumentValidationError(str(exc)) from exc

        now = utc_now_iso()
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, stored_path, file_hash, file_size, page_count,
                    metadata_json, ingestion_status, chunk_count, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    safe_name,
                    str(stored_path),
                    file_hash,
                    len(content),
                    extracted.page_count,
                    json.dumps(extracted.metadata),
                    "uploaded",
                    0,
                    now,
                    now,
                ),
            )
            record_audit_event(
                conn,
                event_type="document_uploaded",
                entity_type="document",
                entity_id=doc_id,
                actor="user",
                details={"filename": safe_name, "page_count": extracted.page_count, "file_size": len(content)},
            )

        return self.get_document(doc_id)

    def ingest_document(self, document_id: str) -> dict:
        """Extract pages, chunk text, embed, and store vectors in ChromaDB."""
        doc = self.get_document_raw(document_id)
        stored_path = Path(doc["stored_path"])
        if not stored_path.exists():
            raise DocumentValidationError("Stored PDF file is missing on disk.")

        extracted = extract_pdf_content(stored_path)
        chunks = chunk_document_pages(
            pages=extracted.pages,
            document_id=document_id,
            filename=doc["filename"],
            chunk_size=self.settings.CHUNK_SIZE,
            chunk_overlap=self.settings.CHUNK_OVERLAP,
        )
        if not chunks:
            raise DocumentValidationError("No text chunks could be generated from PDF.")

        # Attach normalized provenance metadata without fabricating insurer/product/verification
        from backend.app.rag.knowledge_rag import build_chunk_context_header, detect_section_label

        try:
            doc_meta = json.loads(doc.get("metadata_json") or "{}")
        except Exception:
            doc_meta = {}
        title = str(doc_meta.get("title") or "").strip() or doc["filename"]
        base_doc_record = {
            "title": title,
            "filename": doc["filename"],
            "insurer_name": "Unknown",
            "product_name": "Not specified",
            "product_uin": "unknown",
            "document_version": "unknown",
            "jurisdiction": "unknown",
            "document_type": "Uploaded insurance document",
        }
        context_header = build_chunk_context_header(base_doc_record)
        for chunk in chunks:
            chunk.extra_metadata = {
                "title": title,
                "source_id": "uploaded",
                "document_type": "Uploaded insurance document",
                "insurer": "Unknown",
                "product": "Not specified",
                "product_uin": "unknown",
                "jurisdiction": "unknown",
                "publication_date": "unknown",
                "effective_date": "unknown",
                "document_version": "unknown",
                "section": detect_section_label(chunk.text),
                "verification_status": "unverified",
                "data_origin": "uploaded",
                "context_header": context_header,
            }

        # Clear any prior chunks for idempotency
        self.vector_store.delete_document(document_id)
        try:
            chunk_count = self.vector_store.index_chunks(chunks)
        except ValueError as exc:
            raise DocumentValidationError(str(exc)) from exc

        now = utc_now_iso()
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                UPDATE documents
                SET ingestion_status = ?, chunk_count = ?, updated_at = ?
                WHERE id = ?
                """,
                ("ingested", chunk_count, now, document_id),
            )
            record_audit_event(
                conn,
                event_type="document_ingested",
                entity_type="document",
                entity_id=document_id,
                actor="system",
                details={"filename": doc["filename"], "chunk_count": chunk_count},
            )

        return {
            "document_id": document_id,
            "ingestion_status": "ingested",
            "chunk_count": chunk_count,
            "message": f"Successfully ingested {chunk_count} chunks into vector store.",
        }

    def get_document_raw(self, document_id: str) -> dict:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
        if not row:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")
        return dict(row)

    def get_document(self, document_id: str) -> dict:
        row = self.get_document_raw(document_id)
        return {
            "id": row["id"],
            "filename": row["filename"],
            "file_hash": row["file_hash"],
            "file_size": row["file_size"],
            "page_count": row["page_count"],
            "metadata": json.loads(row["metadata_json"]),
            "ingestion_status": row["ingestion_status"],
            "chunk_count": row["chunk_count"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_documents(self) -> list[dict]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "id": r["id"],
                "filename": r["filename"],
                "file_hash": r["file_hash"],
                "file_size": r["file_size"],
                "page_count": r["page_count"],
                "metadata": json.loads(r["metadata_json"]),
                "ingestion_status": r["ingestion_status"],
                "chunk_count": r["chunk_count"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def delete_document(self, document_id: str) -> None:
        row = self.get_document_raw(document_id)
        try:
            self.vector_store.delete_document(document_id)
        except Exception as exc:
            logger.warning("Failed to delete Chroma chunks for %s: %s", document_id, exc)

        stored_path = Path(row["stored_path"])
        if stored_path.exists():
            stored_path.unlink(missing_ok=True)

        with db_session(self.db_path) as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            record_audit_event(
                conn,
                event_type="document_deleted",
                entity_type="document",
                entity_id=document_id,
                actor="user",
                details={"filename": row["filename"]},
            )
