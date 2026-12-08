"""Unit tests for hybrid retrieval (Dense + BM25 + RRF), deduplication, metadata filtering, and edge cases."""

import logging
from typing import Sequence

import pytest

from backend.app.rag.bm25 import BM25Index, tokenize_insurance_text
from backend.app.rag.ingestion import ExtractedPage
from backend.app.rag.knowledge_rag import KnowledgeVectorStore, reciprocal_rank_fusion
from backend.tests.conftest import DeterministicHashEmbedder


class ParaphraseMockEmbedder:
    """Deterministic embedder mapping semantic paraphrases to shared concept axes."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        q = query.lower()
        # Axis 0: inpatient hospitalization / medical stay paraphrase
        # Axis 1: waiting period / delay paraphrase
        # Axis 2: dental exclusion
        v = [0.05, 0.05, 0.05, 0.05]
        if any(w in q for w in ("hospitalization", "inpatient", "medical stay", "bed admission")):
            v[0] = 1.0
        if any(w in q for w in ("waiting", "cooling", "deferral", "moratorium")):
            v[1] = 1.0
        if any(w in q for w in ("dental", "tooth", "implant")):
            v[2] = 1.0
        if any(w in q for w in ("ambulance", "transport")):
            v[3] = 1.0
        return v


def _seed_store(tmp_path, embedder=None) -> KnowledgeVectorStore:
    store = KnowledgeVectorStore(
        chroma_path=str(tmp_path / "hybrid_chroma"),
        embedder=embedder or DeterministicHashEmbedder(),
    )
    docs = [
        (
            {
                "document_id": "doc-india-v1",
                "source_id": "src-1",
                "filename": "health_v1.pdf",
                "document_type": "Insurance policy wordings",
                "insurer_name": "Insurer Alpha",
                "product_name": "Alpha Care",
                "product_uin": "ALPHLIP26001V012526",
                "jurisdiction": "India",
                "publication_date": "2026-01-01",
                "effective_from": "2026-01-01",
                "document_version": "v1.0",
                "verification_status": "verified",
                "data_origin": "real_official",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(
                    page_number=1,
                    text="Section 2.1 In-patient hospitalization requires 24 consecutive hours bed admission.",
                ),
                ExtractedPage(
                    page_number=2,
                    text="Section 4.3 Permanent Exclusion: Dental implant procedures are excluded unless accidental injury.",
                ),
            ],
        ),
        (
            {
                "document_id": "doc-india-v2",
                "source_id": "src-1",
                "filename": "health_v2.pdf",
                "document_type": "Insurance policy wordings",
                "insurer_name": "Insurer Alpha",
                "product_name": "Alpha Care",
                "product_uin": "ALPHLIP26001V022627",
                "jurisdiction": "India",
                "publication_date": "2026-06-01",
                "effective_from": "2026-06-01",
                "document_version": "v2.0",
                "verification_status": "verified",
                "data_origin": "real_official",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(
                    page_number=1,
                    text="UIN ALPHLIP26001V022627 updates ICU daily sub-limit to INR 15,000/day and reduces PED deferral to 24 months.",
                ),
            ],
        ),
        (
            {
                "document_id": "doc-india-brochure",
                "source_id": "src-1",
                "filename": "alpha_brochure.pdf",
                "document_type": "Product brochures",
                "insurer_name": "Insurer Alpha",
                "product_name": "Alpha Care",
                "product_uin": "ALPHLIP26001V012526",
                "jurisdiction": "India",
                "publication_date": "2026-01-01",
                "effective_from": "2026-01-01",
                "document_version": "v1.0",
                "verification_status": "unverified",
                "data_origin": "real_official",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(
                    page_number=1,
                    text="Marketing brochure highlight ZEBRA_BROCHURE_TOKEN: zero waiting period on all claims.",
                ),
            ],
        ),
        (
            {
                "document_id": "doc-india-synthetic",
                "source_id": "syn",
                "filename": "synthetic_alpha.pdf",
                "document_type": "Insurance policy wordings",
                "insurer_name": "Synthetic Insurer",
                "product_name": "Synthetic Plan",
                "product_uin": "SYN001",
                "jurisdiction": "India",
                "publication_date": "2026-01-01",
                "effective_from": "2026-01-01",
                "document_version": "v1.0",
                "verification_status": "verified",
                "data_origin": "synthetic",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(
                    page_number=1,
                    text="SYNTHETIC_ONLY_TOKEN coverage clause for benchmark testing.",
                ),
            ],
        ),
        (
            {
                "document_id": "doc-us-reg",
                "source_id": "src-us",
                "filename": "us_rule.pdf",
                "document_type": "Regulatory legislation",
                "insurer_name": "US Regulator",
                "product_name": "Federal Health",
                "product_uin": "unknown",
                "jurisdiction": "US",
                "publication_date": "2025-01-01",
                "effective_from": "2025-01-01",
                "document_version": "v1.0",
                "verification_status": "verified",
                "data_origin": "real_official",
                "rag_collection": "regulatory_knowledge",
            },
            [
                ExtractedPage(
                    page_number=1,
                    text="US_HIPAA_PORTABILITY_STATUTE federal statutory compliance clause.",
                ),
            ],
        ),
    ]
    for doc_rec, pages in docs:
        store.index_document_pages(doc_rec, pages)
    return store


def test_bm25_tokenization_and_exact_terminology(tmp_path):
    tokens = tokenize_insurance_text("UIN ALPHLIP26001V022627: free-look INR 5,00,000 2%")
    assert "alphlip26001v022627" in tokens
    assert "free-look" in tokens and "free" in tokens and "look" in tokens
    assert "5,00,000" in tokens and "500000" in tokens
    assert "2%" in tokens and "2" in tokens

    store = _seed_store(tmp_path)
    res = store.search(
        query="ALPHLIP26001V022627",
        collections=["policy_wordings"],
        top_k=3,
        use_hybrid=True,
    )
    assert res["retrieval_mode"] == "hybrid_rrf"
    assert len(res["results"]) >= 1
    top = res["results"][0]
    assert top["document_id"] == "doc-india-v2"
    assert top["chunk_id"] == "doc-india-v2_p1_c0"
    assert top["page_number"] == 1
    assert top["verification_status"] == "verified"
    assert "bm25" in top["retrieval_branches"]


def test_hybrid_semantic_paraphrase_retrieval(tmp_path):
    store = _seed_store(tmp_path, embedder=ParaphraseMockEmbedder())
    # Query uses "medical stay" (zero exact lexical overlap with "24 consecutive hours bed admission" -> wait: "bed admission" overlaps with "medical stay" only via dense axis!)
    res = store.search(
        query="medical stay",
        collections=["policy_wordings"],
        top_k=2,
        use_hybrid=True,
    )
    assert len(res["results"]) >= 1
    assert any(h["chunk_id"] == "doc-india-v1_p1_c0" for h in res["results"])
    hit = next(h for h in res["results"] if h["chunk_id"] == "doc-india-v1_p1_c0")
    assert "dense" in hit["retrieval_branches"]


def test_rrf_formula_deduplication_and_no_raw_score_addition(tmp_path):
    # Direct RRF unit test with duplicate IDs in inputs
    fused = reciprocal_rank_fusion(
        dense_chunk_ids=["c1", "c2", "c1"],
        bm25_chunk_ids=["c2", "c3", "c2"],
        rrf_k=60,
    )
    # c2 appears in both branches (1/62 + 1/61), so it outranks single-branch c1 (1/61) and c3 (1/62)
    assert [f["chunk_id"] for f in fused] == ["c2", "c1", "c3"]
    # Both c1 (dense 1, no bm25) and c2 (dense 2, bm25 1): c2 has two branches so highest RRF
    c2_entry = next(f for f in fused if f["chunk_id"] == "c2")
    expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
    assert abs(c2_entry["rrf_score"] - expected_c2) < 1e-9

    store = _seed_store(tmp_path)
    res = store.search(
        query="Dental implant procedures excluded",
        collections=["policy_wordings"],
        top_k=5,
        use_hybrid=True,
        rrf_k=40,
        dense_candidates=5,
        bm25_candidates=5,
    )
    hits = res["results"]
    chunk_ids = [h["chunk_id"] for h in hits]
    # Deduplicated by stable chunk_id
    assert len(chunk_ids) == len(set(chunk_ids))

    top = hits[0]
    assert top["chunk_id"] == "doc-india-v1_p2_c1"
    assert top["dense_rank"] is not None and top["bm25_rank"] is not None
    expected_rrf = (1.0 / (40 + top["dense_rank"])) + (1.0 / (40 + top["bm25_rank"]))
    assert abs(top["rrf_score"] - expected_rrf) < 1e-6
    # Verify RRF is NOT the sum of raw relevance_score + bm25_score
    assert top["rrf_score"] != pytest.approx(top["relevance_score"] + (top["bm25_score"] or 0.0))


def test_metadata_filtering_applies_to_both_dense_and_bm25_branches(tmp_path):
    store = _seed_store(tmp_path)

    # 1. exclude_synthetic=True must block BM25 from returning SYNTHETIC_ONLY_TOKEN
    res_no_syn = store.search(
        query="SYNTHETIC_ONLY_TOKEN",
        collections=["policy_wordings"],
        exclude_synthetic=True,
        top_k=5,
        use_hybrid=True,
    )
    assert all(h["data_origin"] != "synthetic" for h in res_no_syn["results"])
    assert all(h["chunk_id"] != "doc-india-synthetic_p1_c0" for h in res_no_syn["results"])
    assert all(
        b["chunk_id"] != "doc-india-synthetic_p1_c0"
        for b in res_no_syn["retrieval_logs"]["bm25_branch"]
    )

    # 2. include_brochures=False must block BM25 from returning ZEBRA_BROCHURE_TOKEN
    res_no_broch = store.search(
        query="ZEBRA_BROCHURE_TOKEN",
        collections=["policy_wordings"],
        include_brochures=False,
        top_k=5,
        use_hybrid=True,
    )
    assert all(h["document_type"] != "Product brochures" for h in res_no_broch["results"])

    # 3. Jurisdiction filter must block US_HIPAA_PORTABILITY_STATUTE when searching India
    res_india = store.search(
        query="US_HIPAA_PORTABILITY_STATUTE",
        jurisdiction="India",
        top_k=5,
        use_hybrid=True,
    )
    assert all(h["jurisdiction"] == "India" for h in res_india["results"])
    assert len(res_india["retrieval_logs"]["bm25_branch"]) == 0

    # 4. Product & version filter isolates Alpha Care v2.0
    res_v2 = store.search(
        query="ICU sub-limit",
        product="Alpha Care",
        document_version="v2.0",
        top_k=5,
        use_hybrid=True,
    )
    assert len(res_v2["results"]) == 1
    assert res_v2["results"][0]["document_version"] == "v2.0"


def test_empty_results_and_logging(tmp_path, caplog):
    store = _seed_store(tmp_path)

    assert store.search(query="", top_k=5, use_hybrid=True)["results"] == []
    assert store.search(query="   ", top_k=5, use_hybrid=True)["results"] == []
    assert store.search(query="hospitalization", top_k=0, use_hybrid=True)["results"] == []
    assert (
        store.search(
            query="hospitalization",
            collections=["customer_information_sheets"],
            top_k=5,
            use_hybrid=True,
        )["results"]
        == []
    )
    assert (
        store.search(
            query="hospitalization",
            insurer="NonExistent Insurer",
            top_k=5,
            use_hybrid=True,
        )["results"]
        == []
    )

    with caplog.at_level(logging.INFO, logger="backend.app.rag.knowledge_rag"):
        res = store.search(
            query="Dental implant",
            collections=["policy_wordings"],
            top_k=2,
            use_hybrid=True,
        )
    assert len(res["results"]) == 2
    assert len(res["retrieval_logs"]["dense_branch"]) >= 1
    assert len(res["retrieval_logs"]["bm25_branch"]) >= 1
    assert len(res["retrieval_logs"]["fused_ranking"]) == 2
    assert any("Hybrid RRF retrieval" in rec.message for rec in caplog.records)

    # Empty BM25 corpus directly
    empty_bm25 = BM25Index([])
    assert empty_bm25.rank("anything", top_n=5) == []
