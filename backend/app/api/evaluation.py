"""Evaluation benchmark and data quality dashboard REST API endpoints."""

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from backend.app.api.dependencies import (
    get_evaluation_service,
    get_knowledge_service,
    rate_limit_reads,
    rate_limit_writes,
    require_roles,
)
from backend.app.services.auth_service import AuthenticatedUser, UserRole
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.knowledge_service import KnowledgeService

router = APIRouter(prefix="/api", tags=["Evaluation & Data Quality"])


class RunEvaluationRequest(BaseModel):
    top_k: int = Field(default=3, ge=1, le=10)
    seed_synthetic_if_empty: bool = True


@router.get("/evaluation/summary")
def get_evaluation_summary(
    _rl: None = Depends(rate_limit_reads),
    service: EvaluationService = Depends(get_evaluation_service),
):
    """Get evaluation dataset size and latest benchmark run metrics."""
    return service.get_summary()


@router.post("/evaluation/run")
def run_evaluation(
    payload: RunEvaluationRequest | None = None,
    _: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    service: EvaluationService = Depends(get_evaluation_service),
):
    """Run the 52-case insurance knowledge evaluation suite and persist metrics (admin only)."""
    req = payload or RunEvaluationRequest()
    return service.run_evaluation(
        top_k=req.top_k,
        seed_synthetic_if_empty=req.seed_synthetic_if_empty,
    )


@router.get("/evaluation/results")
def get_evaluation_results(
    run_id: str | None = None,
    category: str | None = None,
    passed_only: bool | None = None,
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _rl: None = Depends(rate_limit_reads),
    service: EvaluationService = Depends(get_evaluation_service),
):
    """Get paginated per-case evaluation results."""
    items, total = service.get_results(
        run_id=run_id,
        category=category,
        passed_only=passed_only,
        limit=limit,
        offset=offset,
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/data-quality/summary")
def get_data_quality_summary(
    _rl: None = Depends(rate_limit_reads),
    service: KnowledgeService = Depends(get_knowledge_service),
):
    """Return live data quality metrics (duplicates, failures, missing dates, unverified counts, conflicts)."""
    return service.get_data_quality_summary()
