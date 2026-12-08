"""Phase 7 regression tests for classification, conditional brochure priority, context enrichment, query filtering, and diversification."""

from pathlib import Path

from backend.app.rag.ingestion import ExtractedPage, extract_pdf_content
from backend.app.rag.knowledge_rag import KnowledgeVectorStore, build_chunk_context_header
from backend.app.rag.query_understanding import analyze_query_metadata
from backend.app.services.classification_service import classify_document
from backend.tests.conftest import DeterministicHashEmbedder


def test_revised_product_list_classified_as_supporting_material_and_genuine_wordings_preserved():
    # 1. Synthetic test matching RevisedProductList structure (URLs contain 'policy-wordings')
    directory_text = (
        "Previous versions of Policy Wordings of Revised Accident & Health Products\n"
        "Sr. No. Name of the product Name of Product Variant UIN Period of Insurance Link to Policy Wordings Prospectus\n"
        "1 my:health Suraksha Not Applicable HDFHLIP21473V052021 https://www.hdfcergo.com/docs/default-source/downloads/policy-wordings/health/mhs.pdf\n"
        "2 Optima Restore Not Applicable HDFHLIP21016V012122 https://www.hdfcergo.com/docs/default-source/downloads/policy-wordings/health/optima.pdf\n"
        "3 Energy Not Applicable HDHHLIP21345V042021 https://www.hdfcergo.com/docs/default-source/downloads/policy-wordings/health/energy.pdf\n"
    )
    dir_cls = classify_document(
        filename="RevisedProductList_28_10_2026-945920754812.pdf",
        title="Revised Product List",
        full_text=directory_text,
        default_insurer="HDFC ERGO General Insurance",
    )
    assert dir_cls.document_type == "Other supporting material"
    assert dir_cls.rag_collection == "supporting_material"
    assert dir_cls.insurer_name == "HDFC ERGO General Insurance"

    # 2. If the real downloaded RevisedProductList PDF is present in data/knowledge, verify directly on it too
    real_dir_matches = list(Path("data/knowledge").glob("*RevisedProductList*.pdf"))
    if real_dir_matches:
        ext = extract_pdf_content(real_dir_matches[0])
        real_cls = classify_document(
            filename=real_dir_matches[0].name,
            title="Revised Product List",
            full_text=ext.full_text,
            default_insurer="HDFC ERGO General Insurance",
        )
        assert real_cls.document_type == "Other supporting material"
        assert real_cls.rag_collection == "supporting_material"

    # 3. Genuine policy wording remains Insurance policy wordings and extracts real 4-digit UIN
    genuine_text = (
        "HDFC ERGO General Insurance Optima Wellbeing (Add-on) – Policy Wordings\n"
        "UIN: Optima Wellbeing (Add-on) - HDFHLIA2762V022627.\n"
        "SECTION 1 – PREFACE\nA. PREAMBLE\nWe will provide insurance cover subject to waiting period and permanent exclusions."
    )
    gen_cls = classify_document(
        filename="PolicyWordings_OptimaWellbeing_Add-on_-202041347369.pdf",
        title="Optima Wellbeing (Add-on)",
        full_text=genuine_text,
    )
    assert gen_cls.document_type == "Insurance policy wordings"
    assert gen_cls.rag_collection == "policy_wordings"
    assert gen_cls.product_uin == "HDFHLIA2762V022627"


def _seed_phase_test_store(tmp_path) -> KnowledgeVectorStore:
    store = KnowledgeVectorStore(
        chroma_path=str(tmp_path / "phase_chroma"),
        embedder=DeterministicHashEmbedder(),
    )
    docs = [
        (
            {
                "document_id": "syn-v1",
                "source_id": "syn",
                "filename": "synthetic_health_shield_wording_v1.pdf",
                "title": "[SYNTHETIC] Health Shield Policy Wording v1.0",
                "document_type": "Insurance policy wordings",
                "insurer_name": "Synthetic Demo Insurer",
                "product_name": "Synthetic Health Shield",
                "product_uin": "SYNHLIP26001V012526",
                "jurisdiction": "India",
                "publication_date": "2025-12-15",
                "effective_from": "2026-01-01",
                "document_version": "v1.0",
                "verification_status": "verified",
                "data_origin": "synthetic",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(page_number=1, text="Section 2.1 Base Sum Insured of INR 5,00,000. Adults aged 18 to 65."),
                ExtractedPage(page_number=2, text="Section 4.3 Dental implant procedures are excluded unless accidental injury."),
            ],
        ),
        (
            {
                "document_id": "syn-v2",
                "source_id": "syn",
                "filename": "synthetic_health_shield_wording_v2.pdf",
                "title": "[SYNTHETIC] Health Shield Policy Wording v2.0",
                "document_type": "Insurance policy wordings",
                "insurer_name": "Synthetic Demo Insurer",
                "product_name": "Synthetic Health Shield",
                "product_uin": "SYNHLIP26001V022627",
                "jurisdiction": "India",
                "publication_date": "2026-05-10",
                "effective_from": "2026-06-01",
                "document_version": "v2.0",
                "verification_status": "verified",
                "data_origin": "synthetic",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(page_number=1, text="Section 2.1 Base Sum Insured increased to INR 10,00,000. PED waiting reduced from 36 months to 24 months."),
            ],
        ),
        (
            {
                "document_id": "syn-broch",
                "source_id": "syn",
                "filename": "synthetic_health_shield_brochure_v1.pdf",
                "title": "[SYNTHETIC] Health Shield Brochure",
                "document_type": "Product brochures",
                "insurer_name": "Synthetic Demo Insurer",
                "product_name": "Synthetic Health Shield",
                "product_uin": "SYNHLIP26001V012526",
                "jurisdiction": "India",
                "publication_date": "2025-12-15",
                "effective_from": "2026-01-01",
                "document_version": "v1.0",
                "verification_status": "verified",
                "data_origin": "synthetic",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(page_number=1, text="Policy wordings prevail over brochure summaries in all circumstances."),
            ],
        ),
        (
            {
                "document_id": "real-limitless",
                "source_id": "hdfc",
                "filename": "Policywordings_Limitless-727294559278.pdf",
                "title": "Limitless",
                "document_type": "Insurance policy wordings",
                "insurer_name": "HDFC ERGO General Insurance",
                "product_name": "Limitless",
                "product_uin": "HDFHLIA2761V022627",
                "jurisdiction": "India",
                "publication_date": "unknown",
                "effective_from": "unknown",
                "document_version": "unknown",
                "verification_status": "unverified",
                "data_origin": "real_official",
                "rag_collection": "policy_wordings",
            },
            [
                ExtractedPage(page_number=1, text="Base Policy Sum Insured enhancement waiting period rule 1."),
                ExtractedPage(page_number=2, text="Base Policy Sum Insured enhancement waiting period rule 2."),
                ExtractedPage(page_number=3, text="Base Policy Sum Insured enhancement waiting period rule 3."),
            ],
        ),
    ]
    for d, pages in docs:
        store.index_document_pages(d, pages, use_contextual_embeddings=True)
    return store


def test_conditional_brochure_priority_and_exclusion(tmp_path):
    store = _seed_phase_test_store(tmp_path)

    # Default include_brochures=False excludes brochures
    res_excl = store.search(
        query="brochure summaries prevail",
        collections=["policy_wordings"],
        include_brochures=False,
        top_k=5,
    )
    assert all(h["document_type"] != "Product brochures" for h in res_excl["results"])

    # When include_brochures=True, brochure is NOT penalized and appears with exact provenance
    res_incl = store.search(
        query="Which document prevails when brochure and policy wording conflict?",
        collections=["policy_wordings"],
        include_brochures=True,
        top_k=3,
        penalize_brochures_when_included=False,
    )
    assert any(h["document_id"] == "syn-broch" for h in res_incl["results"])
    broch_hit = next(h for h in res_incl["results"] if h["document_id"] == "syn-broch")
    # priority_score >= relevance_score (no -0.05 penalty applied)
    assert broch_hit["priority_score"] >= broch_hit["relevance_score"]


def test_document_context_enrichment_preserves_original_excerpt_and_fixes_eval_009(tmp_path):
    store = _seed_phase_test_store(tmp_path)
    res = store.search(
        query="How are dental implants treated in Synthetic Health Shield v1.0 policy wording?",
        collections=["policy_wordings"],
        top_k=3,
        use_hybrid=True,
        use_contextual_bm25=True,
        use_query_understanding=True,
    )
    assert res["applied_query_filters"]["product"] == "Synthetic Health Shield"
    assert res["applied_query_filters"]["document_version"] == "v1.0"
    assert len(res["results"]) >= 1
    top = res["results"][0]
    assert top["chunk_id"] == "syn-v1_p2_c1"
    # Original PDF excerpt must remain completely untouched (no injected context header text)
    assert top["text"] == "Section 4.3 Dental implant procedures are excluded unless accidental injury."
    assert "Document Context |" in top["context_header"]
    assert "SYNHLIP26001V012526" in top["context_header"]
    assert top["page_number"] == 2


def test_query_understanding_conservative_on_ambiguous_queries_and_version_comparisons(tmp_path):
    # Ambiguous query must NOT guess product or version
    ambig = analyze_query_metadata(
        query="What are the waiting periods and exclusions?",
        known_products=["Synthetic Health Shield", "Limitless"],
        known_insurers=["HDFC ERGO General Insurance"],
    )
    assert ambig.product is None
    assert ambig.insurer is None
    assert ambig.document_version is None
    assert ambig.confidence == 0.0

    # Explicit multi-version comparison query sets versions_requested without locking to a single version
    comp = analyze_query_metadata(
        query="How does Base Sum Insured in Synthetic Health Shield change from v1.0 to v2.0?",
        known_products=["Synthetic Health Shield", "Limitless"],
    )
    assert comp.product == "Synthetic Health Shield"
    assert comp.is_comparison is True
    assert comp.versions_requested == ["v1.0", "v2.0"]
    assert comp.document_version is None


def test_synthetic_isolation_real_world_search_and_diversification(tmp_path):
    store = _seed_phase_test_store(tmp_path)

    # 1. Synthetic isolation
    real_only = store.search(
        query="Sum Insured waiting period",
        collections=["policy_wordings"],
        exclude_synthetic=True,
        top_k=5,
        max_chunks_per_doc=2,
    )
    assert len(real_only["results"]) >= 1
    assert all(h["data_origin"] == "real_official" for h in real_only["results"])

    # 2. Per-document diversity cap (max_chunks_per_doc=1) prevents real-limitless from taking >1 slot when other docs exist,
    #    while backfilling if only 1 document matches!
    diverse = store.search(
        query="Base Sum Insured waiting period",
        collections=["policy_wordings"],
        top_k=3,
        max_chunks_per_doc=1,
        use_query_understanding=False,
    )
    doc_ids = [h["document_id"] for h in diverse["results"]]
    assert len(doc_ids) == len(set(doc_ids))

    # Backfill check when scoped to real-limitless only: returns all 3 chunks instead of discarding
    backfill = store.search(
        query="Base Policy Sum Insured",
        collections=["policy_wordings"],
        data_origin="real_official",
        top_k=3,
        max_chunks_per_doc=1,
        use_query_understanding=False,
    )
    assert len(backfill["results"]) == 3

    # 3. Version-comparison retrieval preserves both v1.0 and v2.0 (EVAL-043 / EVAL-045 pattern)
    ver_comp = store.search(
        query="How does Synthetic Health Shield PED waiting period differ between v1.0 and v2.0?",
        collections=["policy_wordings"],
        top_k=3,
        use_query_understanding=True,
        max_chunks_per_doc=2,
    )
    versions_returned = {h["document_version"] for h in ver_comp["results"]}
    assert {"v1.0", "v2.0"}.issubset(versions_returned)
    # Verify RRF preserves provenance on every hit
    for h in ver_comp["results"]:
        assert h["document_id"] and h["chunk_id"] and h["page_number"] >= 1
        assert h["rrf_score"] is not None
