"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings via environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_TIMEOUT_SECONDS: int = 45
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = "sqlite:///./data/insureflow.db"
    CHROMA_PATH: str = "./data/chroma"
    UPLOAD_DIR: str = "./data/uploads"
    KNOWLEDGE_DIR: str = "./data/knowledge"

    MAX_UPLOAD_SIZE_MB: int = 20
    MAX_DOWNLOAD_SIZE_MB: int = 25
    MAX_PDF_PAGES: int = 60
    MAX_PDF_EXTRACTED_CHARS: int = 500000
    MAX_CHUNKS_PER_DOCUMENT: int = 800
    REQUEST_TIMEOUT_SECONDS: int = 20
    SOURCE_RATE_LIMIT_SECONDS: float = 1.0
    ALLOWED_SOURCE_DOMAINS: list[str] = [
        "irdai.gov.in",
        "financialservices.gov.in",
        "www.hdfcergo.com",
        "hdfcergo.com",
        "ams.hdfcergo.com",
    ]
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_HYBRID_ENABLED: bool = True
    RETRIEVAL_DENSE_CANDIDATES: int = 20
    RETRIEVAL_BM25_CANDIDATES: int = 20
    RETRIEVAL_RRF_K: int = 60
    RETRIEVAL_PENALIZE_BROCHURES_WHEN_INCLUDED: bool = False
    RETRIEVAL_USE_CONTEXTUAL_EMBEDDINGS: bool = True
    RETRIEVAL_USE_CONTEXTUAL_BM25: bool = True
    RETRIEVAL_QUERY_FILTERING_ENABLED: bool = True
    RETRIEVAL_LLM_QUERY_UNDERSTANDING: bool = False
    RETRIEVAL_DIVERSIFICATION_ENABLED: bool = True
    RETRIEVAL_MAX_CHUNKS_PER_DOC: int = 2
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_BACKEND: str = "onnx"  # onnx | auto | sentence_transformers (auto never falls back to PyTorch)
    EMBEDDING_BATCH_SIZE: int = 16
    EMBEDDING_UNLOAD_AFTER_USE: bool = False
    AUTO_SEED_DEMO_ON_STARTUP: bool = True
    ONNX_PRELOAD_ON_STARTUP: bool = False

    # Stage 2 Security, Authentication & Rate-Limiting Settings
    AUTH_SECRET_KEY: str = ""
    AUTH_TOKEN_TTL_MINUTES: int = 60
    AUTH_COOKIE_NAME: str = "insureflow_session"
    AUTH_COOKIE_SAMESITE: str = "lax"
    AUTH_COOKIE_SECURE: bool | None = None
    AUTH_BOOTSTRAP_ADMIN_USERNAME: str = ""
    AUTH_BOOTSTRAP_ADMIN_PASSWORD: str = ""
    ALLOW_PUBLIC_DEMO_QA: bool = True
    EXPOSE_API_DOCS: bool | None = None
    CORS_ORIGINS: list[str] = []
    TRUST_PROXY_HEADERS: bool = False
    MAX_JSON_BODY_BYTES: int = 262144

    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_MAX_TRACKED_KEYS: int = 10000
    RATE_LIMIT_QA_PER_MINUTE: int = 6
    RATE_LIMIT_QA_PER_HOUR: int = 30
    RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS: int = 10
    RATE_LIMIT_HEAVY_AI_PER_MINUTE: int = 4
    RATE_LIMIT_WRITES_PER_MINUTE: int = 20
    RATE_LIMIT_AUTH_PER_MINUTE: int = 10
    RATE_LIMIT_READS_PER_MINUTE: int = 120

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.strip().lower() == "production"

    @property
    def docs_enabled(self) -> bool:
        if self.EXPOSE_API_DOCS is not None:
            return bool(self.EXPOSE_API_DOCS)
        return not self.is_production

    @property
    def cookie_secure(self) -> bool:
        if self.AUTH_COOKIE_SECURE is not None:
            return bool(self.AUTH_COOKIE_SECURE)
        return self.is_production

    @property
    def is_ai_configured(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip())

    @property
    def sqlite_path(self) -> str:
        """Extract filesystem path from sqlite DATABASE_URL."""
        prefix = "sqlite:///"
        if self.DATABASE_URL.startswith(prefix):
            return self.DATABASE_URL[len(prefix):]
        return self.DATABASE_URL

    def ensure_directories(self) -> None:
        """Create required local storage directories if missing."""
        Path(self.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        Path(self.KNOWLEDGE_DIR).mkdir(parents=True, exist_ok=True)
        db_path = self.sqlite_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
