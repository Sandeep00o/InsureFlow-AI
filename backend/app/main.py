"""FastAPI application entrypoint for InsureFlow AI."""

from contextlib import asynccontextmanager
import gc
import logging
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api import analysis, approvals, auth, documents, evaluation, knowledge, reports, sources
from backend.app.api.dependencies import get_optional_user
from backend.app.config import get_settings
from backend.app.database.database import init_db
from backend.app.models.schemas import AuthUserSummary, HealthResponse
from backend.app.services.auth_service import AuthService, AuthenticatedUser
from backend.app.services.source_service import SourceService

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("insureflow")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize storage directories, SQLite database, auth configuration, and source registry."""
    cfg = get_settings()
    cfg.ensure_directories()
    init_db(cfg.sqlite_path)
    auth_svc = AuthService(settings=cfg, db_path=cfg.sqlite_path)
    # Fail fast in production if AUTH_SECRET_KEY is not securely configured
    auth_svc._signing_secret()
    auth_svc.bootstrap_admin_from_env()
    SourceService(settings=cfg, db_path=cfg.sqlite_path).seed_official_sources()
    logger.info("InsureFlow AI initialized (env=%s, ai_configured=%s)", cfg.APP_ENV, cfg.is_ai_configured)
    yield


app = FastAPI(
    title="InsureFlow AI",
    description="Agentic Insurance Requirements Analysis Platform powered by LangGraph, ChromaDB, and Google Gemini.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.docs_enabled else None,
    redoc_url="/redoc" if settings.docs_enabled else None,
    openapi_url="/openapi.json" if settings.docs_enabled else None,
)

if settings.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.middleware("http")
async def security_and_payload_middleware(request: Request, call_next):
    """Enforce JSON payload caps and attach defensive HTTP security response headers."""
    cfg = get_settings()
    content_length = request.headers.get("content-length")
    if content_length and request.method.upper() in {"POST", "PUT", "PATCH"}:
        try:
            declared_bytes = int(content_length)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": "Invalid Content-Length header.", "code": "invalid_content_length"},
            )
        is_upload = request.url.path == "/api/documents/upload"
        max_allowed = (
            (cfg.MAX_UPLOAD_SIZE_MB + 1) * 1024 * 1024
            if is_upload
            else cfg.MAX_JSON_BODY_BYTES
        )
        if declared_bytes > max_allowed:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request payload exceeds allowed size limit.", "code": "payload_too_large"},
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
    if not request.url.path.startswith(("/docs", "/redoc")):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'",
        )
    if request.url.path.startswith(("/api/auth", "/health")):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(MemoryError)
async def safe_oom_exception_handler(request: Request, exc: MemoryError):
    """Handle out-of-memory errors gracefully on constrained instances without crashing silently."""
    gc.collect()
    logger.error("Memory limit exceeded handling %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Insufficient memory available to complete this operation on the current instance. Try a smaller PDF or retry shortly.",
            "code": "memory_limit_exceeded",
        },
    )


@app.exception_handler(Exception)
async def safe_global_exception_handler(_: Request, exc: Exception):
    """Prevent internal tracebacks or secrets from leaking in HTTP responses."""
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal error occurred.", "code": "internal_error"},
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(user: AuthenticatedUser | None = Depends(get_optional_user)):
    """Return service health, AI readiness, and optional authenticated session summary."""
    cfg = get_settings()
    ai_ready = cfg.is_ai_configured
    msg = (
        "All subsystems ready."
        if ai_ready
        else "Service running. Gemini API key is not configured (set GEMINI_API_KEY in .env to run AI analysis)."
    )
    auth_summary = (
        AuthUserSummary(user_id=user.user_id, username=user.username, role=user.role.value)
        if user
        else None
    )
    return HealthResponse(
        status="ok",
        app_env=cfg.APP_ENV,
        ai_configured=ai_ready,
        gemini_model=cfg.GEMINI_MODEL,
        message=msg,
        auth_user=auth_summary,
        public_demo_qa_enabled=cfg.ALLOW_PUBLIC_DEMO_QA,
        docs_enabled=cfg.docs_enabled,
    )


app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(analysis.router)
app.include_router(approvals.router)
app.include_router(reports.router)
app.include_router(sources.router)
app.include_router(knowledge.router)
app.include_router(evaluation.router)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the enterprise SaaS single-page dashboard."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse(
            status_code=404,
            content={"detail": "Frontend assets not found."},
        )
    return FileResponse(str(index_path))
