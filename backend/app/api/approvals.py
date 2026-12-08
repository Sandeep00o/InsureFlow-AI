"""Human-in-the-loop recommendation approval REST API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.dependencies import get_approval_service
from backend.app.models.schemas import ApprovalActionRequest, ApprovalActionResponse
from backend.app.services.approval_service import (
    ApprovalService,
    DuplicateApprovalError,
    RecommendationNotFoundError,
)

router = APIRouter(prefix="/api/recommendations", tags=["Approvals"])


@router.get("")
def list_recommendations(
    status_filter: str | None = Query(default=None, alias="status"),
    service: ApprovalService = Depends(get_approval_service),
):
    """List configuration recommendations, optionally filtered by approval status."""
    return {"recommendations": service.list_recommendations(status_filter=status_filter)}


@router.post("/{recommendation_id}/approve", response_model=ApprovalActionResponse)
def approve_recommendation(
    recommendation_id: str,
    payload: ApprovalActionRequest | None = None,
    service: ApprovalService = Depends(get_approval_service),
):
    """Explicitly approve a pending configuration recommendation."""
    req = payload or ApprovalActionRequest()
    try:
        return service.decide(
            recommendation_id=recommendation_id,
            decision="approved",
            reviewer=req.reviewer,
            notes=req.notes,
        )
    except RecommendationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DuplicateApprovalError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{recommendation_id}/reject", response_model=ApprovalActionResponse)
def reject_recommendation(
    recommendation_id: str,
    payload: ApprovalActionRequest | None = None,
    service: ApprovalService = Depends(get_approval_service),
):
    """Explicitly reject a pending configuration recommendation."""
    req = payload or ApprovalActionRequest()
    try:
        return service.decide(
            recommendation_id=recommendation_id,
            decision="rejected",
            reviewer=req.reviewer,
            notes=req.notes,
        )
    except RecommendationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DuplicateApprovalError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
