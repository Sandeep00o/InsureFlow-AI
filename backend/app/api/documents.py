"""Document management REST API endpoints."""

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from backend.app.api.dependencies import (
    get_document_service,
    rate_limit_reads,
    rate_limit_writes,
    require_roles,
)
from backend.app.models.schemas import (
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentResponse,
)
from backend.app.services.auth_service import AuthenticatedUser, UserRole
from backend.app.services.document_service import (
    DocumentNotFoundError,
    DocumentService,
    DocumentValidationError,
    DuplicateDocumentError,
)
from backend.app.tools.insurance_tools import retrieve_document_evidence

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    _: AuthenticatedUser = Depends(require_roles(UserRole.REVIEWER, UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: DocumentService = Depends(get_document_service),
):
    """Upload and validate an insurance requirement PDF document (bounded streaming read)."""
    max_bytes = service.settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {service.settings.MAX_UPLOAD_SIZE_MB} MB.",
            )
        chunks.append(chunk)
    content = b"".join(chunks)
    try:
        return service.upload_pdf(filename=file.filename or "upload.pdf", content=content)
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("", response_model=DocumentListResponse)
def list_documents(
    _rl: None = Depends(rate_limit_reads),
    service: DocumentService = Depends(get_document_service),
):
    """List all uploaded insurance documents."""
    docs = service.list_documents()
    return {"documents": docs, "total": len(docs)}


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: str,
    _rl: None = Depends(rate_limit_reads),
    service: DocumentService = Depends(get_document_service),
):
    """Fetch metadata and ingestion status for a specific document."""
    try:
        return service.get_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: str,
    _: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: DocumentService = Depends(get_document_service),
):
    """Delete a document, its stored PDF, vector chunks, and linked records (admin only)."""
    try:
        service.delete_document(document_id)
        return {"deleted": True, "document_id": document_id}
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/{document_id}/ingest", response_model=DocumentIngestResponse)
def ingest_document(
    document_id: str,
    _: AuthenticatedUser = Depends(require_roles(UserRole.REVIEWER, UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: DocumentService = Depends(get_document_service),
):
    """Extract, chunk, embed, and store document passages in ChromaDB."""
    try:
        return service.ingest_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/{document_id}/search")
def search_document_chunks(
    document_id: str,
    query: str = Query(..., min_length=2, max_length=500),
    top_k: int = Query(default=5, ge=1, le=20),
    _rl: None = Depends(rate_limit_reads),
    service: DocumentService = Depends(get_document_service),
):
    """Perform semantic similarity search within an ingested document."""
    try:
        service.get_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    results = retrieve_document_evidence(
        query=query,
        document_id=document_id,
        top_k=top_k,
        vector_store=service.vector_store,
    )
    return {"document_id": document_id, "query": query, "results": results}
