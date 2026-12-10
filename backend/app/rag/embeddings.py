"""Lazy, memory-bounded text embedding service supporting lightweight ONNX and CPU SentenceTransformers."""

from functools import lru_cache
import gc
import logging
import math
import threading
from typing import Protocol, Sequence

from backend.app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingMemoryError(MemoryError):
    """Raised when loading or running the embedding model exceeds available memory."""


class EmbeddingProvider(Protocol):
    """Interface for text embedding providers."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


def _is_oom_exception(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("out of memory", "cannot allocate memory", "bad_alloc", "oom"))


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec)) or 1.0
    return [float(v) / norm for v in vec]


class SentenceTransformerEmbedder:
    """Lazy-loading, memory-bounded embedding provider.

    Uses ChromaDB's lightweight ONNX MiniLM-L6-V2 runtime when backend='auto'/'onnx'
    (saving ~300+ MB vs importing PyTorch) and falls back to CPU SentenceTransformers
    on demand without loading anything at module import or FastAPI startup.
    """

    def __init__(
        self,
        model_name: str | None = None,
        backend: str | None = None,
        batch_size: int | None = None,
        unload_after_use: bool | None = None,
    ) -> None:
        cfg = get_settings()
        self.model_name = model_name or cfg.EMBEDDING_MODEL
        self.backend = (backend or cfg.EMBEDDING_BACKEND or "auto").lower()
        self.batch_size = max(1, int(batch_size or cfg.EMBEDDING_BATCH_SIZE))
        self.unload_after_use = (
            cfg.EMBEDDING_UNLOAD_AFTER_USE if unload_after_use is None else bool(unload_after_use)
        )
        self._model = None
        self._onnx_ef = None
        self._active_backend: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None or self._onnx_ef is not None

    def unload(self) -> None:
        """Release loaded embedding weights and run garbage collection."""
        with self._lock:
            self._model = None
            self._onnx_ef = None
            self._active_backend = None
        gc.collect()

    def _can_use_onnx(self) -> bool:
        return self.backend in {"auto", "onnx"} and self.model_name in {
            "all-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
        }

    def _ensure_loaded(self) -> str:
        with self._lock:
            if self._onnx_ef is not None:
                return "onnx"
            if self._model is not None:
                return "sentence_transformers"

            if self._can_use_onnx():
                try:
                    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

                    logger.info("Lazily loading lightweight ONNX MiniLM-L6-V2 embedder (low-memory mode)")
                    self._onnx_ef = ONNXMiniLM_L6_V2()
                    self._active_backend = "onnx"
                    return "onnx"
                except Exception as exc:
                    if _is_oom_exception(exc):
                        self._onnx_ef = None
                        gc.collect()
                        raise EmbeddingMemoryError(
                            "Insufficient memory to load ONNX embedding model."
                        ) from exc
                    if self.backend == "onnx":
                        raise RuntimeError(f"ONNX embedding initialization failed: {exc}") from exc
                    logger.warning("ONNX embedder unavailable (%s); falling back to CPU SentenceTransformer.", exc)

            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Lazily loading SentenceTransformer on CPU: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name, device="cpu")
                self._active_backend = "sentence_transformers"
                return "sentence_transformers"
            except Exception as exc:
                self._model = None
                gc.collect()
                if _is_oom_exception(exc):
                    raise EmbeddingMemoryError(
                        f"Insufficient memory to load embedding model '{self.model_name}'."
                    ) from exc
                raise

    @property
    def model(self):
        self._ensure_loaded()
        return self._model if self._model is not None else self._onnx_ef

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        text_list = list(texts)
        try:
            active = self._ensure_loaded()
            results: list[list[float]] = []
            for start in range(0, len(text_list), self.batch_size):
                batch = text_list[start : start + self.batch_size]
                if active == "onnx":
                    raw_vecs = self._onnx_ef(batch)
                    results.extend(_l2_normalize(v) for v in raw_vecs)
                else:
                    vectors = self._model.encode(
                        batch,
                        normalize_embeddings=True,
                        batch_size=self.batch_size,
                        show_progress_bar=False,
                    )
                    results.extend(vec.tolist() for vec in vectors)
            return results
        except EmbeddingMemoryError:
            self.unload()
            raise
        except Exception as exc:
            if _is_oom_exception(exc):
                self.unload()
                raise EmbeddingMemoryError(
                    "Out of memory while generating document/query embeddings."
                ) from exc
            raise
        finally:
            if self.unload_after_use:
                self.unload()

    def embed_query(self, query: str) -> list[float]:
        vectors = self.embed_texts([query])
        return vectors[0]


@lru_cache
def get_embedding_provider(model_name: str | None = None) -> SentenceTransformerEmbedder:
    """Return cached lazy SentenceTransformerEmbedder instance (model stays unloaded until first use)."""
    return SentenceTransformerEmbedder(model_name=model_name)
