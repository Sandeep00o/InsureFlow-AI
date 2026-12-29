"""Stage 3 Data Reliability & Demo Readiness regression tests."""

import json
import math
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, init_db
from backend.app.main import app
from backend.app.rag.embeddings import (
    EmbeddingServiceError,
    SentenceTransformerEmbedder,
    get_embedding_provider,
    is_onnx_model_cached,
)
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.services.source_service import SourceService
from backend.app.services.synthetic_data_service import SYNTHETIC_SCENARIO_DOCS, SyntheticDataService


def _reset_app_caches() -> None:
    get_settings.cache_clear()
    get_embedding_provider.cache_clear()


def test_fresh_startup_seeds_demo_data_without_loading_onnx_or_gemini(tmp_path, monkeypatch):
    """Startup lifespan seeds official sources and 5 synthetic docs idempotently with 0 ONNX RAM load."""
    db_file = tmp_path / "fresh_stage3.db"
    chroma_dir = tmp_path / "chroma"
    upload_dir = tmp_path / "uploads"
    knowledge_dir = tmp_path / "knowledge"

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("CHROMA_PATH", str(chroma_dir))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(knowledge_dir))
    monkeypatch.setenv("AUTO_SEED_DEMO_ON_STARTUP", "true")
    monkeypatch.setenv("ONNX_PRELOAD_ON_STARTUP", "false")
    monkeypatch.setenv("EMBEDDING_BACKEND", "onnx")
    _reset_app_caches()

    orig_overrides = dict(app.dependency_overrides)
    app.dependency_overrides.clear()
    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            h_body = health.json()
            assert h_body["status"] == "ok"
            assert h_body["ai_configured"] is False
            assert h_body["database_ready"] is True
            assert h_body["demo_data_ready"] is True

            ready = client.get("/ready")
            assert ready.status_code == 200
            r_body = ready.json()
            assert r_body["ready"] is True
            assert r_body["database_ready"] is True
            assert r_body["official_sources_count"] >= 6
            assert r_body["synthetic_documents_count"] == len(SYNTHETIC_SCENARIO_DOCS)
            assert r_body["chroma_demo_chunks_count"] == 7
            assert r_body["onnx_loaded_in_memory"] is False
            assert r_body["gemini_configured"] is False
            assert get_embedding_provider().is_loaded is False

        # Re-open lifespan (simulated Render restart on persistent disk) -> idempotent counts
        _reset_app_caches()
        with TestClient(app) as client2:
            ready2 = client2.get("/ready")
            assert ready2.status_code == 200
            assert ready2.json()["synthetic_documents_count"] == len(SYNTHETIC_SCENARIO_DOCS)
            assert ready2.json()["chroma_demo_chunks_count"] == 7
            assert ready2.json()["onnx_loaded_in_memory"] is False
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        _reset_app_caches()


def test_repeated_seeding_idempotent_and_recovers_partial_failures(test_env):
    """Repeated seeding produces zero duplicates and heals deleted Chroma chunks or missing PDFs."""
    svc = SyntheticDataService(
        settings=test_env["settings"],
        vector_store=test_env["knowledge_vs"],
        db_path=test_env["db_path"],
    )

    first = svc.generate_and_seed()
    assert len(first["documents"]) == len(SYNTHETIC_SCENARIO_DOCS)

    # Snapshot exact counts after first seed
    with db_session(test_env["db_path"]) as conn:
        doc_count_1 = conn.execute(
            "SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'synthetic'"
        ).fetchone()[0]
        req_count_1 = conn.execute(
            "SELECT COUNT(*) FROM knowledge_requirements WHERE data_origin = 'synthetic'"
        ).fetchone()[0]
        cov_count_1 = conn.execute(
            "SELECT COUNT(*) FROM knowledge_coverages WHERE data_origin = 'synthetic'"
        ).fetchone()[0]
        excl_count_1 = conn.execute(
            "SELECT COUNT(*) FROM knowledge_exclusions WHERE data_origin = 'synthetic'"
        ).fetchone()[0]
        conf_count_1 = conn.execute(
            "SELECT COUNT(*) FROM knowledge_conflicts WHERE data_origin = 'synthetic'"
        ).fetchone()[0]
        sample_doc = conn.execute(
            "SELECT document_id, rag_collection, local_file_path FROM knowledge_documents WHERE data_origin = 'synthetic' LIMIT 1"
        ).fetchone()

    chroma_total_1 = sum(c.count() for c in test_env["knowledge_vs"].collections.values())
    assert doc_count_1 == len(SYNTHETIC_SCENARIO_DOCS)
    assert chroma_total_1 > 0
    assert conf_count_1 >= 1

    # Second run must report already_exists and change zero counts
    second = svc.generate_and_seed()
    assert all(d["status"] == "already_exists" for d in second["documents"])
    chroma_total_2 = sum(c.count() for c in test_env["knowledge_vs"].collections.values())
    assert chroma_total_2 == chroma_total_1

    with db_session(test_env["db_path"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'synthetic'").fetchone()[0] == doc_count_1
        assert conn.execute("SELECT COUNT(*) FROM knowledge_requirements WHERE data_origin = 'synthetic'").fetchone()[0] == req_count_1
        assert conn.execute("SELECT COUNT(*) FROM knowledge_coverages WHERE data_origin = 'synthetic'").fetchone()[0] == cov_count_1
        assert conn.execute("SELECT COUNT(*) FROM knowledge_exclusions WHERE data_origin = 'synthetic'").fetchone()[0] == excl_count_1
        assert conn.execute("SELECT COUNT(*) FROM knowledge_conflicts WHERE data_origin = 'synthetic'").fetchone()[0] == conf_count_1

    # Partial failure recovery: delete Chroma chunks and local PDF for one seeded doc while SQLite row remains
    target_id = sample_doc["document_id"]
    test_env["knowledge_vs"].delete_document(target_id)
    Path(sample_doc["local_file_path"]).unlink(missing_ok=True)
    assert sum(c.count() for c in test_env["knowledge_vs"].collections.values()) < chroma_total_1

    repaired = svc.generate_and_seed()
    statuses = {d["document_id"]: d["status"] for d in repaired["documents"]}
    assert statuses[target_id] == "repaired"
    assert Path(sample_doc["local_file_path"]).is_file()
    assert sum(c.count() for c in test_env["knowledge_vs"].collections.values()) == chroma_total_1
    with db_session(test_env["db_path"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'synthetic'").fetchone()[0] == doc_count_1


def test_precomputed_vector_snapshot_validation_and_live_onnx_parity(tmp_path):
    """Snapshot vectors validate exact chunk/embed parameters and match live ONNX outputs when cached."""
    snapshot_path = Path("backend/app/evaluation/synthetic_seed_vectors.json")
    assert snapshot_path.is_file()
    snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snap["schema_version"] == 1
    assert snap["model_name"] == "all-MiniLM-L6-v2"
    assert snap["dimension"] == 384
    assert snap["chunk_count"] == 7

    db_file = tmp_path / "snap_test.db"
    init_db(str(db_file))
    onnx_embedder = SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2", backend="onnx")

    # 1. Valid snapshot config uses precomputed vectors WITHOUT loading ONNX into RAM
    cfg_ok = Settings(
        DATABASE_URL=f"sqlite:///{db_file}",
        CHROMA_PATH=str(tmp_path / "chroma_ok"),
        UPLOAD_DIR=str(tmp_path / "up_ok"),
        KNOWLEDGE_DIR=str(tmp_path / "kn_ok"),
        CHUNK_SIZE=800,
        CHUNK_OVERLAP=150,
        RETRIEVAL_USE_CONTEXTUAL_EMBEDDINGS=True,
    )
    cfg_ok.ensure_directories()
    vs_ok = KnowledgeVectorStore(chroma_path=cfg_ok.CHROMA_PATH, embedder=onnx_embedder)
    svc_ok = SyntheticDataService(settings=cfg_ok, vector_store=vs_ok, db_path=str(db_file))
    svc_ok.generate_and_seed()
    assert onnx_embedder.is_loaded is False
    assert sum(c.count() for c in vs_ok.collections.values()) == 7

    # 2. Modified CHUNK_SIZE rejects precomputed snapshot cleanly
    cfg_diff = Settings(
        DATABASE_URL=f"sqlite:///{db_file}",
        CHROMA_PATH=str(tmp_path / "chroma_diff"),
        UPLOAD_DIR=str(tmp_path / "up_diff"),
        KNOWLEDGE_DIR=str(tmp_path / "kn_diff"),
        CHUNK_SIZE=600,
        CHUNK_OVERLAP=150,
        RETRIEVAL_USE_CONTEXTUAL_EMBEDDINGS=True,
    )
    svc_diff = SyntheticDataService(settings=cfg_diff, vector_store=vs_ok, db_path=str(db_file))
    assert svc_diff._load_validated_seed_vectors() is None

    # 3. Verify live ONNX vector parity against snapshot when ONNX model weights are cached locally
    if is_onnx_model_cached("all-MiniLM-L6-v2"):
        first_chunk = snap["chunks"][0]
        ctx_header = first_chunk["metadata"]["context_header"]
        live_vec = onnx_embedder.embed_query(f"{ctx_header}\n{first_chunk['document_text']}")
        snap_vec = first_chunk["embedding"]
        cos = sum(a * b for a, b in zip(live_vec, snap_vec)) / (
            math.sqrt(sum(a * a for a in live_vec)) * math.sqrt(sum(b * b for b in snap_vec))
        )
        assert cos >= 0.99999


def test_onnx_failure_never_falls_back_to_pytorch_and_returns_503(test_env):
    """ONNX failures raise EmbeddingServiceError cleanly without importing PyTorch and return HTTP 503."""
    broken = SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2", backend="auto")
    with patch(
        "chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2",
        side_effect=RuntimeError("corrupt onnx weights"),
    ):
        with pytest.raises(EmbeddingServiceError, match="ONNX embedding model is unavailable"):
            broken.embed_query("test query")

    # Ensure Grounded Q&A surfaces HTTP 503 embedding_unavailable cleanly
    with patch.object(
        test_env["embedder"],
        "embed_query",
        side_effect=EmbeddingServiceError("ONNX runtime unavailable"),
    ):
        resp = test_env["anon_client"].post(
            "/api/knowledge/answer",
            json={"question": "What is the Base Sum Insured under Synthetic Health Shield v1.0?"},
        )
        assert resp.status_code == 503
        body = resp.json()
        assert body["code"] == "embedding_unavailable"
        assert "ONNX" in body["detail"]


def test_readiness_endpoint_reflects_unready_then_ready_and_public_qa_works(test_env):
    """Readiness reports 503 when synthetic demo data is absent, 200 after seeding, and public Q&A cites seeded docs."""
    # Empty knowledge DB -> /ready returns 503 while /health stays lightweight 200
    pre_ready = test_env["anon_client"].get("/ready")
    assert pre_ready.status_code == 503
    assert pre_ready.json()["ready"] is False
    assert pre_ready.json()["synthetic_documents_count"] == 0

    health = test_env["anon_client"].get("/health")
    assert health.status_code == 200

    # Anonymous / viewer / reviewer cannot trigger admin seed; admin succeeds
    assert test_env["anon_client"].post("/api/knowledge/synthetic/seed").status_code == 401
    seed_resp = test_env["client"].post("/api/knowledge/synthetic/seed")
    assert seed_resp.status_code == 200

    post_ready = test_env["anon_client"].get("/ready")
    assert post_ready.status_code == 200
    r_body = post_ready.json()
    assert r_body["ready"] is True
    assert r_body["synthetic_documents_count"] == len(SYNTHETIC_SCENARIO_DOCS)
    assert r_body["chroma_demo_chunks_count"] >= 7

    # Unauthenticated recruiter demo visitor can run Grounded Q&A on seeded synthetic data
    qa = test_env["anon_client"].post(
        "/api/knowledge/answer",
        json={
            "question": "What is the Base Sum Insured under Synthetic Health Shield v1.0?",
            "data_origin": "synthetic",
        },
    )
    assert qa.status_code == 200
    qa_body = qa.json()
    assert qa_body["supporting_evidence"]
    assert all(ev["data_origin"] == "synthetic" for ev in qa_body["supporting_evidence"])
