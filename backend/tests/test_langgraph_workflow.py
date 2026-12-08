"""Tests for LangGraph workflow transitions, conditional routing, and missing evidence."""

from backend.app.agents.graph import build_insurance_workflow
from backend.app.rag.chunking import chunk_document_pages
from backend.app.rag.ingestion import ExtractedPage
from backend.app.rag.retrieval import VectorStore
from backend.tests.conftest import DeterministicHashEmbedder, MockGeminiService, make_pdf_bytes


def test_langgraph_happy_path_and_resume(tmp_path):
    embedder = DeterministicHashEmbedder()
    store = VectorStore(chroma_path=str(tmp_path / "lg_chroma"), embedder=embedder)
    chunks = chunk_document_pages(
        pages=[
            ExtractedPage(
                page_number=1,
                text=(
                    "Commercial auto coverage is eligible only for registered businesses operating "
                    "fleets between 2 and 150 commercial vehicles. Combined Single Limit (CSL) bodily "
                    "injury and property damage liability coverage must default to $1,000,000 per occurrence."
                ),
            )
        ],
        document_id="doc-lg-1",
        filename="auto.pdf",
    )
    store.index_chunks(chunks)

    workflow = build_insurance_workflow(
        llm_service=MockGeminiService(mode="valid"),
        vector_store=store,
    )

    out = workflow.invoke(
        {
            "analysis_id": "an-1",
            "document_id": "doc-lg-1",
            "filename": "auto.pdf",
            "document_text": chunks[0].text,
            "top_k": 3,
            "retry_count": 0,
            "max_retries": 1,
            "resume_final_report": False,
            "human_decision_complete": False,
            "execution_log": [],
        }
    )

    visited_nodes = [entry["node"] for entry in out["execution_log"]]
    assert visited_nodes == [
        "requirement_extraction",
        "document_retrieval",
        "requirement_validation",
        "configuration_recommendation",
        "human_review_preparation",
    ]
    assert out["status"] == "awaiting_approval"
    assert len(out["recommendations"]) == 2
    assert all(r["approval_status"] == "pending" for r in out["recommendations"])

    # Simulate human approval and resume final_report node
    for rec in out["recommendations"]:
        rec["approval_status"] = "approved"

    resumed = workflow.invoke(
        {
            **out,
            "resume_final_report": True,
        }
    )
    assert resumed["status"] == "completed"
    assert resumed["current_node"] == "final_report"
    assert resumed["final_report"]["approved_recommendations"] == 2


def test_langgraph_missing_evidence_conditional_routing(tmp_path):
    embedder = DeterministicHashEmbedder()
    store = VectorStore(chroma_path=str(tmp_path / "lg_missing_chroma"), embedder=embedder)
    chunks = chunk_document_pages(
        pages=[
            ExtractedPage(
                page_number=1,
                text=(
                    "Outpatient therapy visits are covered up to TBD visits. "
                    "Dental implant procedures are covered at 50% coinsurance. "
                    "Dental implant procedures are excluded from standard group plans."
                ),
            )
        ],
        document_id="doc-lg-2",
        filename="gaps.pdf",
    )
    store.index_chunks(chunks)

    workflow = build_insurance_workflow(
        llm_service=MockGeminiService(mode="incomplete"),
        vector_store=store,
    )

    out = workflow.invoke(
        {
            "analysis_id": "an-2",
            "document_id": "doc-lg-2",
            "filename": "gaps.pdf",
            "document_text": chunks[0].text,
            "top_k": 2,
            "retry_count": 0,
            "max_retries": 1,
            "resume_final_report": False,
            "human_decision_complete": False,
            "execution_log": [],
        }
    )

    visited_nodes = [entry["node"] for entry in out["execution_log"]]
    assert "retry_retrieval" in visited_nodes
    assert "mark_missing_information" in visited_nodes
    assert out["retry_count"] == 1
    assert len(out["conflicts"]) == 1
    assert len(out["missing_information"]) >= 1


def test_analysis_api_requires_gemini_key_when_missing(test_env):
    client = test_env["client"]
    test_env["mock_llm"].configured = False

    pdf_bytes = make_pdf_bytes(["Commercial auto coverage requires 2 to 150 vehicles."])
    up = client.post(
        "/api/documents/upload",
        files={"file": ("no_key.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = up.json()["id"]

    resp = client.post(f"/api/analysis/{doc_id}/run")
    assert resp.status_code == 503
    assert "GEMINI_API_KEY" in resp.json()["detail"]
