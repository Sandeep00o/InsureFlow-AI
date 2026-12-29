"""AI analysis and LangGraph workflow REST API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import (
    get_analysis_service,
    rate_limit_heavy_ai,
    rate_limit_reads,
    require_roles,
)
from backend.app.models.schemas import (
    AnalysisDetailResponse,
    AnalysisRunRequest,
    RecommendationRecord,
    RequirementRecord,
)
from backend.app.services.analysis_service import AnalysisNotFoundError, AnalysisService
from backend.app.services.auth_service import AuthenticatedUser, UserRole
from backend.app.services.document_service import DocumentNotFoundError, DocumentValidationError
from backend.app.services.llm_service import (
    AIConfigurationError,
    AIRateLimitError,
    AIServiceError,
    AITimeoutError,
)

router = APIRouter(prefix="/api/analysis", tags=["Analysis"])


@router.get("")
def list_analyses(
    _rl: None = Depends(rate_limit_reads),
    service: AnalysisService = Depends(get_analysis_service),
):
    """List all workflow analyses."""
    return {"analyses": service.list_analyses()}


@router.post("/{document_id}/run", response_model=AnalysisDetailResponse)
def run_analysis(
    document_id: str,
    payload: AnalysisRunRequest | None = None,
    _: AuthenticatedUser = Depends(require_roles(UserRole.REVIEWER, UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_heavy_ai),
    service: AnalysisService = Depends(get_analysis_service),
):
    """Run the LangGraph requirement extraction, RAG, validation, and recommendation workflow."""
    top_k = payload.top_k if payload else None
    try:
        return service.run_analysis(document_id=document_id, top_k=top_k)
    except AIConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except AIRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except AITimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except AIServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get("/{analysis_id}", response_model=AnalysisDetailResponse)
def get_analysis(
    analysis_id: str,
    _rl: None = Depends(rate_limit_reads),
    service: AnalysisService = Depends(get_analysis_service),
):
    """Get LangGraph workflow execution state, logs, and missing information."""
    try:
        return service.get_analysis(analysis_id)
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{analysis_id}/requirements", response_model=list[RequirementRecord])
def get_analysis_requirements(
    analysis_id: str,
    _rl: None = Depends(rate_limit_reads),
    service: AnalysisService = Depends(get_analysis_service),
):
    """Get structured requirements extracted during an analysis."""
    try:
        return service.get_requirements(analysis_id)
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{analysis_id}/recommendations", response_model=list[RecommendationRecord])
def get_analysis_recommendations(
    analysis_id: str,
    _rl: None = Depends(rate_limit_reads),
    service: AnalysisService = Depends(get_analysis_service),
):
    """Get AI-generated configuration recommendations for an analysis."""
    try:
        return service.get_recommendations(analysis_id)
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
