"""Official insurance source registry, discovery, and acquisition REST APIs."""

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.dependencies import (
    get_source_service,
    rate_limit_reads,
    rate_limit_writes,
    require_roles,
)
from backend.app.models.knowledge_schemas import (
    ManualURLImportRequest,
    SourceCreateRequest,
)
from backend.app.services.auth_service import AuthenticatedUser, UserRole
from backend.app.services.source_service import (
    SourceDownloadError,
    SourceNotFoundError,
    SourceSecurityError,
    SourceService,
)

router = APIRouter(prefix="/api/sources", tags=["Knowledge Sources"])


@router.get("")
def list_sources(
    _rl: None = Depends(rate_limit_reads),
    service: SourceService = Depends(get_source_service),
):
    """List registered official regulatory and insurer sources."""
    sources = service.list_sources()
    return {"sources": sources, "total": len(sources)}


@router.post("", status_code=status.HTTP_201_CREATED)
def register_source(
    payload: SourceCreateRequest,
    _: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: SourceService = Depends(get_source_service),
):
    """Register a new allowlist-verified official insurance source (admin only)."""
    try:
        return service.register_source(**payload.model_dump())
    except SourceSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{source_id}/discover")
def discover_source(
    source_id: str,
    _: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: SourceService = Depends(get_source_service),
):
    """Discover downloadable insurance documents from an official source page (admin only)."""
    try:
        return service.discover_source_documents(source_id)
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SourceSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except SourceDownloadError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/{source_id}/sync")
def sync_source(
    source_id: str,
    max_documents: int = Query(default=3, ge=1, le=10),
    _: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: SourceService = Depends(get_source_service),
):
    """Discover and download up to max_documents validated PDFs from an official source (admin only)."""
    try:
        return service.sync_source(source_id, max_documents=max_documents)
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SourceSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except SourceDownloadError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/{source_id}/import-url", status_code=status.HTTP_201_CREATED)
def manual_import_url(
    source_id: str,
    payload: ManualURLImportRequest,
    _: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: SourceService = Depends(get_source_service),
):
    """Manually import a specific allowlisted official PDF URL under a registered source."""
    try:
        return service.acquire_document_from_url(
            document_url=payload.document_url,
            source_id=source_id,
            title=payload.title,
            insurer_name=payload.insurer_name,
            product_name=payload.product_name,
            product_uin=payload.product_uin,
            document_version=payload.document_version,
            jurisdiction=payload.jurisdiction,
        )
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SourceSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except SourceDownloadError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
