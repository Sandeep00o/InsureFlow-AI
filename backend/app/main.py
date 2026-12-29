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
from backend.app.api.dependencies import get_knowledge_service, get_optional_user, rate_limit_reads
from backend.app.config import get_settings
from backend.app.database.database import db_session, init_db
from backend.app.models.schemas import AuthUserSummary, HealthResponse, ReadinessResponse
from backend.app.rag.embeddings import EmbeddingServiceError, get_embedding_provider, is_onnx_model_cached
from backend.app.services.auth_service import AuthService, AuthenticatedUser
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.source_service import SourceService
from backend.app.services.synthetic_data_service import SYNTHETIC_SCENARIO_DOCS, SyntheticDataService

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
    """Initialize storage directories, SQLite database, auth configuration, source registry, and demo data."""
    cfg = get_settings()
    cfg.ensure_directories()
    init_db(cfg.sqlite_path)
    auth_svc = AuthService(settings=cfg, db_path=cfg.sqlite_path)
    # Fail fast in production if AUTH_SECRET_KEY is not securely configured
    auth_svc._signing_secret()
    auth_svc.bootstrap_admin_from_env()
    SourceService(settings=cfg, db_path=cfg.sqlite_path).seed_official_sources()
    if cfg.AUTO_SEED_DEMO_ON_STARTUP:
        try:
            seed_summary = SyntheticDataService(settings=cfg, db_path=cfg.sqlite_path).generate_and_seed()
            logger.info(
                "Startup demo seeding completed (%d docs)",
                len(seed_summary.get("documents", [])),
            )
        except Exception as exc:
            logger.exception("Startup demo seeding failed (service remains up; /ready reflects status): %s", exc)
    if cfg.ONNX_PRELOAD_ON_STARTUP:
        try:
            get_embedding_provider(cfg.EMBEDDING_MODEL)._ensure_loaded()
        except Exception as exc:
            logger.warning("ONNX preload on startup skipped/failed cleanly: %s", exc)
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


@app.exception_handler(EmbeddingServiceError)
async def safe_embedding_exception_handler(request: Request, exc: EmbeddingServiceError):
    """Return explicit HTTP 503 when ONNX or configured embedding backend cannot initialize."""
    logger.error("Embedding service unavailable handling %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={
            "detail": str(exc),
            "code": "embedding_unavailable",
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
    """Lightweight liveness probe (zero ONNX RAM load, zero Chroma or external network calls)."""
    cfg = get_settings()
    ai_ready = cfg.is_ai_configured
    db_ok = False
    demo_ok = False
    try:
        db_file = Path(cfg.sqlite_path)
        if db_file.exists():
            with db_session(cfg.sqlite_path) as conn:
                conn.execute("SELECT 1").fetchone()
                db_ok = True
                row = conn.execute(
                    "SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'synthetic' AND chunk_count > 0"
                ).fetchone()
                demo_ok = bool(row and row[0] >= len(SYNTHETIC_SCENARIO_DOCS))
    except Exception:
        db_ok = False
        demo_ok = False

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
        database_ready=db_ok,
        demo_data_ready=demo_ok,
        onnx_model_cached=is_onnx_model_cached(cfg.EMBEDDING_MODEL),
    )


@app.get("/ready", response_model=ReadinessResponse, tags=["System"])
def readiness_check(
    _rl: None = Depends(rate_limit_reads),
    knowledge_svc: KnowledgeService = Depends(get_knowledge_service),
):
    """Readiness probe verifying SQLite, official sources, demo knowledge, and Chroma vector counts without loading ONNX."""
    cfg = knowledge_svc.settings
    db_ok = False
    sources_cnt = 0
    synthetic_cnt = 0
    chroma_cnt = 0
    expected_synthetic = len(SYNTHETIC_SCENARIO_DOCS)

    try:
        with db_session(knowledge_svc.db_path) as conn:
            conn.execute("SELECT 1").fetchone()
            db_ok = True
            sources_cnt = int(conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0])
            synthetic_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'synthetic' AND chunk_count > 0"
                ).fetchone()[0]
            )
    except Exception:
        db_ok = False

    try:
        for col in knowledge_svc.vector_store.collections.values():
            chroma_cnt += int(col.count())
    except Exception:
        chroma_cnt = 0

    onnx_cached = is_onnx_model_cached(cfg.EMBEDDING_MODEL)
    embedder = knowledge_svc.vector_store.embedder
    onnx_loaded = bool(getattr(embedder, "is_loaded", False))
    ready = db_ok and sources_cnt > 0 and synthetic_cnt >= expected_synthetic and chroma_cnt > 0

    msg = (
        "Essential database and demo knowledge base are ready."
        if ready
        else "Essential database or seeded demo knowledge data is not ready yet."
    )
    payload = ReadinessResponse(
        status="ready" if ready else "not_ready",
        ready=ready,
        app_env=cfg.APP_ENV,
        database_ready=db_ok,
        official_sources_count=sources_cnt,
        synthetic_documents_count=synthetic_cnt,
        chroma_demo_chunks_count=chroma_cnt,
        onnx_model_cached=onnx_cached,
        onnx_loaded_in_memory=onnx_loaded,
        gemini_configured=cfg.is_ai_configured,
        message=msg,
    )
    if not ready:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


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
