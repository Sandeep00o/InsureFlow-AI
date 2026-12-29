"""Knowledge library, structured extraction, RAG search, verification, and conflict APIs."""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from backend.app.api.dependencies import (
    get_answer_service,
    get_knowledge_service,
    get_source_service,
    rate_limit_heavy_ai,
    rate_limit_qa,
    rate_limit_reads,
    rate_limit_writes,
    require_demo_or_reviewer,
    require_roles,
)
from backend.app.config import get_settings
from backend.app.database.database import db_session
from backend.app.models.answer_schemas import AnswerQuestionRequest, GroundedAnswer
from backend.app.models.knowledge_schemas import (
    ClassificationOverrideRequest,
    KnowledgeVerifyRequest,
)
from backend.app.services.answer_service import AnswerNotFoundError, AnswerService
from backend.app.services.auth_service import AuthenticatedUser, UserRole
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.llm_service import (
    AIConfigurationError,
    AIRateLimitError,
    AIServiceError,
    AITimeoutError,
)
from backend.app.services.rate_limiter import get_client_ip, get_rate_limiter
from backend.app.services.source_service import SourceNotFoundError, SourceService
from backend.app.services.synthetic_data_service import SyntheticDataService

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge Base"])


def _sanitize_knowledge_doc_public(doc: dict) -> dict:
    """Remove internal server filesystem paths before returning metadata on public read APIs."""
    return {k: v for k, v in doc.items() if k != "local_file_path"}


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    collections: list[str] | None = Field(default=None, max_length=10)
    jurisdiction: str | None = Field(default=None, max_length=64)
    insurer: str | None = Field(default=None, max_length=120)
    product: str | None = Field(default=None, max_length=160)
    document_version: str | None = Field(default=None, max_length=32)
    document_type: str | None = Field(default=None, max_length=80)
    exclude_synthetic: bool = False
    include_brochures: bool = False
    top_k: int = Field(default=5, ge=1, le=20)
    use_hybrid: bool | None = None
    dense_candidates: int | None = Field(default=None, ge=1, le=100)
    bm25_candidates: int | None = Field(default=None, ge=1, le=100)
    rrf_k: int | None = Field(default=None, ge=1, le=500)
    use_query_understanding: bool | None = None
    max_chunks_per_doc: int | None = Field(default=None, ge=0, le=20)


@router.get("/documents")
def list_knowledge_documents(
    document_type: str | None = None,
    insurer_name: str | None = None,
    jurisdiction: str | None = None,
    verification_status: str | None = None,
    data_origin: str | None = None,
    search: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _rl: None = Depends(rate_limit_reads),
    source_svc: SourceService = Depends(get_source_service),
):
    """List acquired & classified knowledge documents with provenance filtering and pagination."""
    items, total = source_svc.list_knowledge_documents(
        document_type=document_type,
        insurer_name=insurer_name,
        jurisdiction=jurisdiction,
        verification_status=verification_status,
        data_origin=data_origin,
        search=search,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [_sanitize_knowledge_doc_public(d) for d in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/documents/{document_id}")
def get_knowledge_document(
    document_id: str,
    _rl: None = Depends(rate_limit_reads),
    source_svc: SourceService = Depends(get_source_service),
):
    """Get full provenance and classification metadata for a knowledge document."""
    try:
        return _sanitize_knowledge_doc_public(source_svc.get_knowledge_document(document_id))
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/documents/{document_id}/process")
def process_knowledge_document(
    document_id: str,
    request: Request,
    extract_with_llm: bool = Query(default=True),
    _: AuthenticatedUser = Depends(require_roles(UserRole.REVIEWER, UserRole.ADMIN)),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Index a knowledge document into ChromaDB and optionally run Gemini structured extraction."""
    if extract_with_llm:
        rate_limit_heavy_ai(request)
    else:
        rate_limit_writes(request)
    try:
        return knowledge_svc.process_document(document_id, extract_with_llm=extract_with_llm)
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AIConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except AIServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/documents/{document_id}/classify")
def override_document_classification(
    document_id: str,
    payload: ClassificationOverrideRequest,
    user: AuthenticatedUser = Depends(require_roles(UserRole.REVIEWER, UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Allow authenticated human correction of document classification (server-enforced reviewer)."""
    enforced_payload = payload.model_copy(update={"reviewer": user.username})
    try:
        return knowledge_svc.override_classification(document_id, enforced_payload)
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/documents/{document_id}/missing-info")
def get_document_missing_info(
    document_id: str,
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Analyze absent metadata and incomplete coverage fields for a knowledge document."""
    try:
        return knowledge_svc.analyze_missing_knowledge(document_id)
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/documents/{document_id}/regulatory-check")
def check_document_regulatory_alignment(
    document_id: str,
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Compare document requirements with retrieved regulatory knowledge in matching jurisdiction."""
    try:
        return {
            "document_id": document_id,
            "findings": knowledge_svc.check_regulatory_alignment(document_id),
        }
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/documents/{document_id}/test-cases")
def generate_knowledge_test_cases(
    document_id: str,
    _: AuthenticatedUser = Depends(require_roles(UserRole.REVIEWER, UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_heavy_ai),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Generate structured test cases from a document's extracted knowledge requirements."""
    try:
        cases = knowledge_svc.generate_knowledge_test_cases(document_id)
        return {"document_id": document_id, "test_cases": cases, "total": len(cases)}
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AIConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/search")
def search_knowledge_rag(
    payload: KnowledgeSearchRequest,
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Metadata-filtered, source-priority-ranked semantic retrieval across knowledge collections."""
    return knowledge_svc.vector_store.search(**payload.model_dump())


@router.get("/requirements")
def list_knowledge_requirements(
    source_document_id: str | None = None,
    verification_status: str | None = None,
    data_origin: str | None = None,
    jurisdiction: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    items, total = knowledge_svc.list_table_records(
        "knowledge_requirements",
        source_document_id=source_document_id,
        verification_status=verification_status,
        data_origin=data_origin,
        jurisdiction=jurisdiction,
        limit=limit,
        offset=offset,
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/coverage")
def list_knowledge_coverages(
    source_document_id: str | None = None,
    verification_status: str | None = None,
    data_origin: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    items, total = knowledge_svc.list_table_records(
        "knowledge_coverages",
        source_document_id=source_document_id,
        verification_status=verification_status,
        data_origin=data_origin,
        limit=limit,
        offset=offset,
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/exclusions")
def list_knowledge_exclusions(
    source_document_id: str | None = None,
    verification_status: str | None = None,
    data_origin: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    items, total = knowledge_svc.list_table_records(
        "knowledge_exclusions",
        source_document_id=source_document_id,
        verification_status=verification_status,
        data_origin=data_origin,
        limit=limit,
        offset=offset,
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/regulations")
def list_knowledge_regulations(
    source_document_id: str | None = None,
    verification_status: str | None = None,
    data_origin: str | None = None,
    jurisdiction: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    items, total = knowledge_svc.list_table_records(
        "knowledge_regulations",
        source_document_id=source_document_id,
        verification_status=verification_status,
        data_origin=data_origin,
        jurisdiction=jurisdiction,
        limit=limit,
        offset=offset,
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/conflicts")
def list_knowledge_conflicts(
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    with db_session(knowledge_svc.db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM knowledge_conflicts ORDER BY created_at DESC"
        ).fetchall()
    return {"items": [dict(r) for r in rows], "total": len(rows)}


@router.post("/{record_id}/verify")
def verify_knowledge_record(
    record_id: str,
    payload: KnowledgeVerifyRequest,
    user: AuthenticatedUser = Depends(require_roles(UserRole.REVIEWER, UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Explicit human verification or rejection of an extracted knowledge record (server-enforced reviewer)."""
    enforced_payload = payload.model_copy(update={"reviewer": user.username})
    try:
        return knowledge_svc.verify_record(record_id, enforced_payload)
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/synthetic/seed")
def seed_synthetic_benchmark(
    _: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    _rl: None = Depends(rate_limit_writes),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Generate and index the clearly labeled synthetic demonstration dataset (admin only)."""
    svc = SyntheticDataService(
        settings=knowledge_svc.settings,
        vector_store=knowledge_svc.vector_store,
        db_path=knowledge_svc.db_path,
    )
    return svc.generate_and_seed()


@router.post("/answer", response_model=GroundedAnswer)
def generate_grounded_answer(
    payload: AnswerQuestionRequest,
    request: Request,
    _user: AuthenticatedUser | None = Depends(require_demo_or_reviewer),
    _rl: None = Depends(rate_limit_qa),
    answer_svc: AnswerService = Depends(get_answer_service),
):
    """Run evidence-grounded Q&A via LangGraph (public demo-safe with per-IP rate limits)."""
    cfg = get_settings()
    client_ip = get_client_ip(request, cfg.TRUST_PROXY_HEADERS)
    limiter = get_rate_limiter(max_keys=cfg.RATE_LIMIT_MAX_TRACKED_KEYS)
    if cfg.RATE_LIMIT_ENABLED and cfg.RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS > 0:
        allowed_dup, retry_after = limiter.check_duplicate_qa(
            subject_key=f"ip:{client_ip}",
            question=payload.question,
            cooldown_seconds=cfg.RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS,
        )
        if not allowed_dup:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Duplicate Grounded Q&A request throttled. Retry after {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
    try:
        result = answer_svc.answer_question(payload)
        if cfg.RATE_LIMIT_ENABLED and cfg.RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS > 0:
            limiter.record_duplicate_qa(f"ip:{client_ip}", payload.question)
        return result
    except AIConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except AIRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except AITimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except AIServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get("/answers/{answer_id}", response_model=GroundedAnswer)
def get_grounded_answer(
    answer_id: str,
    _rl: None = Depends(rate_limit_reads),
    answer_svc: AnswerService = Depends(get_answer_service),
):
    """Retrieve a persisted grounded answer, verified claims, conflicts, and execution trace."""
    try:
        return answer_svc.get_answer(answer_id)
    except AnswerNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/answers/{answer_id}/evidence")
def get_grounded_answer_evidence(
    answer_id: str,
    _rl: None = Depends(rate_limit_reads),
    answer_svc: AnswerService = Depends(get_answer_service),
):
    """Retrieve validated source evidence passages backing a persisted grounded answer."""
    try:
        return answer_svc.get_answer_evidence(answer_id)
    except AnswerNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
