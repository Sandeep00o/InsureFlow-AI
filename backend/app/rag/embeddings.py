"""Sentence-Transformers embedding service wrapper."""

from functools import lru_cache
from typing import Protocol, Sequence
import logging

from backend.app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Interface for text embedding providers."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformer embedding provider."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().EMBEDDING_MODEL
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        vectors = self.embed_texts([query])
        return vectors[0]


@lru_cache
def get_embedding_provider(model_name: str | None = None) -> SentenceTransformerEmbedder:
    """Return cached SentenceTransformerEmbedder instance."""
    return SentenceTransformerEmbedder(model_name=model_name)
