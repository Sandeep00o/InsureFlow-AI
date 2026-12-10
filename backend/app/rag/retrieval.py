"""ChromaDB vector storage and semantic similarity retrieval."""

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any
import logging
import chromadb

from backend.app.config import get_settings
from backend.app.rag.chunking import DocumentChunk
from backend.app.rag.embeddings import EmbeddingProvider, get_embedding_provider

logger = logging.getLogger(__name__)
COLLECTION_NAME = "insureflow_documents"

_CHROMA_CLIENTS: dict[str, chromadb.PersistentClient] = {}
_CHROMA_LOCK = threading.Lock()


def get_chroma_client(chroma_path: str) -> chromadb.PersistentClient:
    """Return a shared thread-safe ChromaDB PersistentClient per resolved path."""
    resolved = str(Path(chroma_path).resolve())
    with _CHROMA_LOCK:
        client = _CHROMA_CLIENTS.get(resolved)
        if client is None:
            Path(resolved).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=resolved)
            _CHROMA_CLIENTS[resolved] = client
        return client


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    distance: float
    relevance_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "text": self.text,
            "distance": round(self.distance, 4),
            "relevance_score": round(self.relevance_score, 4),
        }


class VectorStore:
    """Persistent ChromaDB vector store for insurance requirement chunks."""

    def __init__(
        self,
        chroma_path: str | None = None,
        embedder: EmbeddingProvider | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.chroma_path = chroma_path or get_settings().CHROMA_PATH
        self.embedder = embedder or get_embedding_provider()
        self.client = get_chroma_client(self.chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Compute embeddings and upsert document chunks into ChromaDB."""
        if not chunks:
            return 0
        max_chunks = get_settings().MAX_CHUNKS_PER_DOCUMENT
        if max_chunks > 0 and len(chunks) > max_chunks:
            raise ValueError(
                f"Document produced {len(chunks)} chunks, exceeding the memory-safe limit of {max_chunks} chunks."
            )
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c.to_metadata() for c in chunks],
        )
        logger.info("Indexed %d chunks into ChromaDB at %s", len(chunks), self.chroma_path)
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        """Remove all chunks associated with a document ID."""
        self.collection.delete(where={"document_id": document_id})

    def count(self, document_id: str | None = None) -> int:
        """Return total chunks stored (optionally filtered by document_id)."""
        if document_id is None:
            return self.collection.count()
        res = self.collection.get(where={"document_id": document_id}, include=[])
        return len(res.get("ids", []))

    def search(
        self,
        query: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k semantically similar chunks with source metadata."""
        if not query or not query.strip():
            return []
        k = top_k or get_settings().RETRIEVAL_TOP_K
        available = self.count(document_id=document_id)
        if available == 0:
            return []
        k = min(k, available)

        query_embedding = self.embedder.embed_query(query.strip())
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if document_id:
            query_kwargs["where"] = {"document_id": document_id}

        raw = self.collection.query(**query_kwargs)
        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            distance = float(dist)
            # Cosine distance in [0, 2]; convert to bounded similarity score in [0, 1]
            relevance = max(0.0, min(1.0, 1.0 - (distance / 2.0)))
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", cid)),
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "")),
                    page_number=int(meta.get("page_number", 1)),
                    text=str(text),
                    distance=distance,
                    relevance_score=relevance,
                )
            )
        return results
