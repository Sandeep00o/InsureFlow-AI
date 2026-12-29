"""FastAPI dependency providers for services, authentication, RBAC, CSRF, and rate limiting."""

import logging
from urllib.parse import urlparse

from fastapi import Depends, HTTPException, Request, status

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.answer_service import AnswerService
from backend.app.services.approval_service import ApprovalService
from backend.app.services.auth_service import (
    AuthConfigurationError,
    AuthService,
    AuthenticatedUser,
    TokenValidationError,
    UserRole,
)
from backend.app.services.document_service import DocumentService
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.llm_service import GeminiService
from backend.app.services.rate_limiter import get_client_ip, get_rate_limiter
from backend.app.services.report_service import ReportService
from backend.app.services.source_service import SourceService

logger = logging.getLogger(__name__)


def get_auth_service() -> AuthService:
    return AuthService(settings=get_settings())


def get_document_service() -> DocumentService:
    return DocumentService(settings=get_settings())


def get_analysis_service() -> AnalysisService:
    settings = get_settings()
    return AnalysisService(
        settings=settings,
        llm_service=GeminiService(settings=settings),
    )


def get_approval_service() -> ApprovalService:
    return ApprovalService()


def get_report_service() -> ReportService:
    return ReportService()


def get_source_service() -> SourceService:
    return SourceService(settings=get_settings())


def get_knowledge_service() -> KnowledgeService:
    settings = get_settings()
    return KnowledgeService(
        settings=settings,
        llm_service=GeminiService(settings=settings),
        source_service=SourceService(settings=settings),
    )


def get_evaluation_service() -> EvaluationService:
    settings = get_settings()
    return EvaluationService(settings=settings)


def get_answer_service() -> AnswerService:
    settings = get_settings()
    return AnswerService(
        settings=settings,
        llm_service=GeminiService(settings=settings),
    )


def _extract_token(request: Request, cookie_name: str) -> tuple[str | None, str | None]:
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        tok = auth_header[7:].strip()
        if tok:
            return tok, "bearer"
    cookie_tok = request.cookies.get(cookie_name)
    if cookie_tok and cookie_tok.strip():
        return cookie_tok.strip(), "cookie"
    return None, None


def _normalize_origin(raw_origin: str) -> str:
    parsed = urlparse(raw_origin.strip())
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def enforce_csrf_for_cookie(request: Request, auth_scheme: str, settings: Settings) -> None:
    """Validate Origin/Referer on mutating requests authenticated via HttpOnly cookies."""
    if auth_scheme != "cookie":
        return
    if request.method.upper() not in {"POST", "PUT", "PATCH", "DELETE"}:
        return

    origin = request.headers.get("origin", "").strip()
    if not origin:
        referer = request.headers.get("referer", "").strip()
        if referer:
            origin = _normalize_origin(referer)
    else:
        origin = _normalize_origin(origin)

    if not origin:
        return

    allowed_origins = {_normalize_origin(o) for o in settings.CORS_ORIGINS if o.strip()}
    host = request.headers.get("host", "").strip().lower()
    if host:
        allowed_origins.add(f"http://{host}")
        allowed_origins.add(f"https://{host}")

    if origin not in allowed_origins:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-site request blocked by CSRF origin validation.",
        )


def get_optional_user(
    request: Request,
    auth_svc: AuthService = Depends(get_auth_service),
) -> AuthenticatedUser | None:
    """Return verified user if session cookie or Bearer token is valid; otherwise None."""
    token, scheme = _extract_token(request, auth_svc.settings.AUTH_COOKIE_NAME)
    if not token or not scheme:
        return None
    try:
        return auth_svc.verify_access_token(token, auth_scheme=scheme)
    except (TokenValidationError, AuthConfigurationError):
        return None


def require_authenticated_user(
    request: Request,
    auth_svc: AuthService = Depends(get_auth_service),
) -> AuthenticatedUser:
    """Require a valid, non-expired, non-revoked JWT via HttpOnly cookie or Bearer header."""
    token, scheme = _extract_token(request, auth_svc.settings.AUTH_COOKIE_NAME)
    if not token or not scheme:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Sign in to access this operation.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        user = auth_svc.verify_access_token(token, auth_scheme=scheme)
    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication configuration error.",
        ) from exc
    except TokenValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    enforce_csrf_for_cookie(request, user.auth_scheme, auth_svc.settings)
    return user


def require_roles(*allowed_roles: UserRole):
    """Enforce role-based authorization on top of verified JWT authentication."""
    allowed_set = set(allowed_roles)

    def _checker(
        request: Request,
        user: AuthenticatedUser = Depends(require_authenticated_user),
        auth_svc: AuthService = Depends(get_auth_service),
    ) -> AuthenticatedUser:
        if user.role not in allowed_set:
            try:
                with db_session(auth_svc.db_path) as conn:
                    record_audit_event(
                        conn,
                        event_type="auth_unauthorized_access",
                        entity_type="endpoint",
                        entity_id=request.url.path,
                        actor=user.username,
                        details={"role": user.role.value, "required": sorted(r.value for r in allowed_set)},
                    )
            except Exception:
                logger.warning("Failed to persist unauthorized access audit event for path=%s", request.url.path)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return user

    return _checker


def require_demo_or_reviewer(
    request: Request,
    auth_svc: AuthService = Depends(get_auth_service),
) -> AuthenticatedUser | None:
    """Allow anonymous portfolio demo Q&A when ALLOW_PUBLIC_DEMO_QA=true, else require reviewer/admin."""
    cfg = auth_svc.settings
    token, scheme = _extract_token(request, cfg.AUTH_COOKIE_NAME)

    if not cfg.ALLOW_PUBLIC_DEMO_QA:
        user = require_authenticated_user(request, auth_svc)
        if user.role not in {UserRole.REVIEWER, UserRole.ADMIN}:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions to query Grounded Q&A.",
            )
        return user

    if token and scheme == "bearer":
        # Explicit Bearer tokens must still be valid even on demo route
        user = require_authenticated_user(request, auth_svc)
        return user

    if token and scheme == "cookie":
        try:
            user = auth_svc.verify_access_token(token, auth_scheme=scheme)
            enforce_csrf_for_cookie(request, scheme, cfg)
            return user
        except TokenValidationError:
            # Expired/stale cookie does not lock out public portfolio Q&A demo
            return None
    return None


def _record_rate_limit_event(db_path: str | None, bucket: str, client_ip: str, path: str) -> None:
    try:
        with db_session(db_path) as conn:
            record_audit_event(
                conn,
                event_type="rate_limit_exceeded",
                entity_type="rate_limit",
                entity_id=bucket,
                actor=f"ip:{client_ip}",
                details={"path": path},
            )
    except Exception:
        logger.debug("Skipped rate limit audit record for bucket=%s", bucket)


def _check_bucket(
    request: Request,
    bucket: str,
    limit_per_window: int,
    window_seconds: int,
    settings: Settings,
    subject_suffix: str | None = None,
) -> None:
    if not settings.RATE_LIMIT_ENABLED:
        return
    client_ip = get_client_ip(request, settings.TRUST_PROXY_HEADERS)
    limiter = get_rate_limiter(max_keys=settings.RATE_LIMIT_MAX_TRACKED_KEYS)
    key = subject_suffix or f"ip:{client_ip}"
    allowed, retry_after = limiter.check_and_record(
        bucket=bucket,
        subject_key=key,
        limit=limit_per_window,
        window_seconds=window_seconds,
    )
    if not allowed:
        _record_rate_limit_event(settings.sqlite_path, bucket, client_ip, request.url.path)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {bucket}. Retry after {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


def rate_limit_auth(request: Request) -> None:
    cfg = get_settings()
    _check_bucket(request, "auth", cfg.RATE_LIMIT_AUTH_PER_MINUTE, 60, cfg)


def rate_limit_reads(request: Request) -> None:
    cfg = get_settings()
    _check_bucket(request, "reads", cfg.RATE_LIMIT_READS_PER_MINUTE, 60, cfg)


def rate_limit_writes(request: Request) -> None:
    cfg = get_settings()
    _check_bucket(request, "writes", cfg.RATE_LIMIT_WRITES_PER_MINUTE, 60, cfg)


def rate_limit_heavy_ai(request: Request) -> None:
    cfg = get_settings()
    _check_bucket(request, "heavy_ai", cfg.RATE_LIMIT_HEAVY_AI_PER_MINUTE, 60, cfg)


def rate_limit_qa(request: Request) -> None:
    cfg = get_settings()
    _check_bucket(request, "qa_min", cfg.RATE_LIMIT_QA_PER_MINUTE, 60, cfg)
    _check_bucket(request, "qa_hour", cfg.RATE_LIMIT_QA_PER_HOUR, 3600, cfg)
