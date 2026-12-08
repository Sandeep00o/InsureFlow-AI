"""Tests for chunking, embedding interface, ChromaDB persistence, and semantic retrieval."""

from backend.app.rag.chunking import chunk_document_pages, split_text_with_overlap
from backend.app.rag.ingestion import ExtractedPage
from backend.app.rag.retrieval import VectorStore
from backend.tests.conftest import DeterministicHashEmbedder, make_pdf_bytes


def test_chunking_with_overlap_and_metadata():
    long_text = " ".join(f"sentence_{i} policy coverage limit rule." for i in range(60))
    pieces = split_text_with_overlap(long_text, chunk_size=200, chunk_overlap=40)
    assert len(pieces) > 2
    assert all(len(p) <= 200 for p in pieces)

    pages = [
        ExtractedPage(page_number=1, text=long_text),
        ExtractedPage(page_number=2, text="Claims FNOL must be submitted within 72 hours."),
    ]
    chunks = chunk_document_pages(
        pages=pages,
        document_id="doc-123",
        filename="policy.pdf",
        chunk_size=200,
        chunk_overlap=40,
    )
    assert chunks[0].document_id == "doc-123"
    assert chunks[0].filename == "policy.pdf"
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    assert chunks[-1].chunk_id.startswith("doc-123_p2_c")


def test_chromadb_persistence_and_semantic_retrieval(tmp_path):
    chroma_path = str(tmp_path / "persisted_chroma")
    embedder = DeterministicHashEmbedder()

    store_writer = VectorStore(chroma_path=chroma_path, embedder=embedder)
    pages = [
        ExtractedPage(
            page_number=1,
            text="Commercial auto fleet eligibility requires 2 to 150 vehicles and active CDL drivers.",
        ),
        ExtractedPage(
            page_number=2,
            text="Claims FNOL reporting must occur within 72 hours via the digital claims portal.",
        ),
    ]
    chunks = chunk_document_pages(
        pages=pages,
        document_id="doc-persist",
        filename="fleet.pdf",
        chunk_size=300,
        chunk_overlap=50,
    )
    inserted = store_writer.index_chunks(chunks)
    assert inserted == 2

    # Re-open VectorStore from the same disk directory to verify persistence
    store_reader = VectorStore(chroma_path=chroma_path, embedder=embedder)
    assert store_reader.count(document_id="doc-persist") == 2

    results = store_reader.search(
        query="claims portal 72 hours FNOL",
        document_id="doc-persist",
        top_k=2,
    )
    assert len(results) == 2
    assert results[0].page_number == 2
    assert results[0].filename == "fleet.pdf"
    assert results[0].document_id == "doc-persist"


def test_api_ingest_and_search_endpoint(test_env):
    client = test_env["client"]
    pdf_bytes = make_pdf_bytes(
        [
            "Telematics monitoring provides an 8% renewal discount when safety score exceeds 80.",
            "HazMat transportation is excluded unless an endorsement is attached.",
        ]
    )
    up = client.post(
        "/api/documents/upload",
        files={"file": ("telematics.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = up.json()["id"]

    ingest = client.post(f"/api/documents/{doc_id}/ingest")
    assert ingest.status_code == 200
    assert ingest.json()["ingestion_status"] == "ingested"
    assert ingest.json()["chunk_count"] >= 2

    search = client.get(
        f"/api/documents/{doc_id}/search",
        params={"query": "telematics renewal discount", "top_k": 2},
    )
    assert search.status_code == 200
    hits = search.json()["results"]
    assert len(hits) >= 1
    assert "telematics" in hits[0]["text"].lower()
