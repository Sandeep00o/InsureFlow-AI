"""Tests for lazy embedding loading, memory-safe PDF/chunk bounds, and graceful OOM handling."""

import sys
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.config import Settings, get_settings
from backend.app.main import app
from backend.app.rag.chunking import DocumentChunk
from backend.app.rag.embeddings import EmbeddingMemoryError, SentenceTransformerEmbedder, get_embedding_provider
from backend.app.rag.ingestion import PDFMemoryError, extract_pdf_content
from backend.tests.conftest import make_pdf_bytes


def test_startup_and_read_endpoints_do_not_load_embedding_model(test_env):
    """Startup and non-vector GET endpoints must never load embedding weights unnecessarily."""
    get_embedding_provider.cache_clear()
    embedder = get_embedding_provider()
    assert embedder.is_loaded is False

    client = test_env["client"]
    for path in (
        "/health",
        "/",
        "/api/dashboard/summary",
        "/api/documents",
        "/api/knowledge/documents",
        "/api/evaluation/summary",
        "/api/data-quality/summary",
    ):
        resp = client.get(path)
        assert resp.status_code == 200

    assert embedder.is_loaded is False


def test_lazy_embedder_batches_unload_and_oom_recovery(monkeypatch):
    """Verify batched encoding, unload_after_use, and EmbeddingMemoryError cleanup on OOM."""
    calls: list[list[str]] = []

    class FakeOnnx:
        def __call__(self, batch):
            calls.append(list(batch))
            return [[3.0, 4.0] + [0.0] * 382 for _ in batch]

    emb = SentenceTransformerEmbedder(
        model_name="all-MiniLM-L6-v2",
        backend="onnx",
        batch_size=2,
        unload_after_use=True,
    )
    assert emb.is_loaded is False

    with patch.dict(
        sys.modules,
        {"chromadb.utils.embedding_functions": type("M", (), {"ONNXMiniLM_L6_V2": FakeOnnx})()},
    ):
        vecs = emb.embed_texts(["a", "b", "c", "d", "e"])
        assert len(vecs) == 5
        assert [len(b) for b in calls] == [2, 2, 1]
        # Normalized [3, 4, ...] -> [0.6, 0.8, ...]
        assert abs(vecs[0][0] - 0.6) < 1e-6
        # Automatically unloaded after batch due to unload_after_use=True
        assert emb.is_loaded is False

        class OomOnnx:
            def __call__(self, batch):
                raise RuntimeError("CUDA/CPU out of memory allocating tensor")

        emb_oom = SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2", backend="onnx")
        with patch.dict(
            sys.modules,
            {"chromadb.utils.embedding_functions": type("M", (), {"ONNXMiniLM_L6_V2": OomOnnx})()},
        ):
            try:
                emb_oom.embed_query("trigger oom")
                assert False, "Expected EmbeddingMemoryError"
            except EmbeddingMemoryError:
                assert emb_oom.is_loaded is False


def test_large_pdf_page_and_char_limits_enforced(tmp_path, test_env, monkeypatch):
    """Oversized PDFs (> MAX_PDF_PAGES or > MAX_PDF_EXTRACTED_CHARS) must be rejected cleanly."""
    client = test_env["client"]

    # 1. Page limit test
    monkeypatch.setenv("MAX_PDF_PAGES", "3")
    get_settings.cache_clear()
    test_env["settings"].MAX_PDF_PAGES = 3

    four_page_pdf = make_pdf_bytes(["Page 1 text", "Page 2 text", "Page 3 text", "Page 4 text"])
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("too_many_pages.pdf", four_page_pdf, "application/pdf")},
    )
    assert resp.status_code == 400
    assert "memory-safe limit" in resp.json()["detail"].lower()

    # 2. Direct extracted character limit test
    large_text_pdf = make_pdf_bytes(["A" * 500, "B" * 500])
    pdf_path = tmp_path / "large_chars.pdf"
    pdf_path.write_bytes(large_text_pdf)
    try:
        extract_pdf_content(pdf_path, max_pages=10, max_chars=700)
        assert False, "Expected ValueError on max_chars"
    except ValueError as exc:
        assert "character" in str(exc).lower()

    # 3. Chunk count cap test on VectorStore
    test_env["settings"].MAX_PDF_PAGES = 60
    too_many_chunks = [
        DocumentChunk(chunk_id=f"c{i}", document_id="doc-cap", filename="cap.pdf", page_number=1, chunk_index=i, text="hello")
        for i in range(10)
    ]
    with patch("backend.app.rag.retrieval.get_settings", return_value=Settings(MAX_CHUNKS_PER_DOCUMENT=5, CHROMA_PATH=str(tmp_path / "c"))):
        try:
            test_env["vector_store"].index_chunks(too_many_chunks)
            assert False, "Expected ValueError on MAX_CHUNKS_PER_DOCUMENT"
        except ValueError as exc:
            assert "chunks" in str(exc).lower()


def test_api_graceful_503_on_oom_during_upload_ingest_and_qa(test_env):
    """OOM failures during PDF extraction, ingestion, search, or Q&A return HTTP 503 JSON cleanly."""
    client = test_env["client"]

    # Upload a valid PDF first
    pdf_bytes = make_pdf_bytes(["Hospitalization sum insured is INR 5,00,000."])
    up_resp = client.post(
        "/api/documents/upload",
        files={"file": ("small.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_resp.status_code == 201
    doc_id = up_resp.json()["id"]

    # Force MemoryError inside PDF extraction on upload -> 503
    oom_pdf_bytes = make_pdf_bytes(["Distinct PDF content to avoid SHA-256 duplicate hit."])
    with patch("backend.app.services.document_service.extract_pdf_content", side_effect=PDFMemoryError("OOM PDF")):
        oom_up = client.post(
            "/api/documents/upload",
            files={"file": ("oom.pdf", oom_pdf_bytes, "application/pdf")},
        )
        assert oom_up.status_code == 503
        assert oom_up.json()["code"] == "memory_limit_exceeded"

    # Force EmbeddingMemoryError during document ingest -> 503
    with patch.object(test_env["embedder"], "embed_texts", side_effect=EmbeddingMemoryError("OOM embed")):
        oom_ing = client.post(f"/api/documents/{doc_id}/ingest")
        assert oom_ing.status_code == 503
        assert oom_ing.json()["code"] == "memory_limit_exceeded"

    # Force EmbeddingMemoryError during Grounded Q&A -> 503
    with patch.object(test_env["embedder"], "embed_query", side_effect=EmbeddingMemoryError("OOM query")):
        oom_qa = client.post(
            "/api/knowledge/answer",
            json={"question": "What is the Base Sum Insured under Synthetic Health Shield v1.0?", "data_origin": "synthetic"},
        )
        assert oom_qa.status_code == 503
        assert oom_qa.json()["code"] == "memory_limit_exceeded"
