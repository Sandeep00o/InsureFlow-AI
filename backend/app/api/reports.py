"""Reports, dashboard summary, and audit trail API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.dependencies import get_report_service, rate_limit_reads
from backend.app.models.schemas import (
    AuditEventRecord,
    DashboardSummaryResponse,
    ReportResponse,
)
from backend.app.services.analysis_service import AnalysisNotFoundError
from backend.app.services.report_service import ReportService

router = APIRouter(prefix="/api", tags=["Reports & Audit"])


@router.get("/reports/{analysis_id}", response_model=ReportResponse)
def get_report(
    analysis_id: str,
    _rl: None = Depends(rate_limit_reads),
    service: ReportService = Depends(get_report_service),
):
    """Get complete auditable report including requirements, test cases, and approval history."""
    try:
        return service.get_report(analysis_id)
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/audit", response_model=list[AuditEventRecord])
def get_audit_trail(
    limit: int = Query(default=100, ge=1, le=500),
    _rl: None = Depends(rate_limit_reads),
    service: ReportService = Depends(get_report_service),
):
    """Return persistent audit trail events ordered most recent first."""
    return service.list_audit_events(limit=limit)


@router.get("/dashboard/summary", response_model=DashboardSummaryResponse)
def get_dashboard_summary(
    _rl: None = Depends(rate_limit_reads),
    service: ReportService = Depends(get_report_service),
):
    """Return live dashboard KPIs and recent activity from SQLite."""
    return service.get_dashboard_summary()
