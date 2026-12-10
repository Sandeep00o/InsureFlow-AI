"""FastAPI application entrypoint for InsureFlow AI."""

from contextlib import asynccontextmanager
import gc
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api import analysis, approvals, documents, evaluation, knowledge, reports, sources
from backend.app.config import get_settings
from backend.app.database.database import init_db
from backend.app.models.schemas import HealthResponse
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
    """Initialize storage directories, SQLite database, and seed official source registry on startup."""
    cfg = get_settings()
    cfg.ensure_directories()
    init_db(cfg.sqlite_path)
    SourceService(settings=cfg, db_path=cfg.sqlite_path).seed_official_sources()
    logger.info("InsureFlow AI initialized (env=%s, ai_configured=%s)", cfg.APP_ENV, cfg.is_ai_configured)
    yield


app = FastAPI(
    title="InsureFlow AI",
    description="Agentic Insurance Requirements Analysis Platform powered by LangGraph, ChromaDB, and Google Gemini.",
    version="1.0.0",
    lifespan=lifespan,
)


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
def health_check():
    """Return service health and AI configuration readiness."""
    cfg = get_settings()
    ai_ready = cfg.is_ai_configured
    msg = (
        "All subsystems ready."
        if ai_ready
        else "Service running. Gemini API key is not configured (set GEMINI_API_KEY in .env to run AI analysis)."
    )
    return HealthResponse(
        status="ok",
        app_env=cfg.APP_ENV,
        ai_configured=ai_ready,
        gemini_model=cfg.GEMINI_MODEL,
        message=msg,
    )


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
