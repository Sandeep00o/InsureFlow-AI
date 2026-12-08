"""Tests for classification, structured extraction, multi-collection RAG, jurisdiction filtering, conflicts, and verification."""

import hashlib
from pathlib import Path
from backend.app.database.database import db_session, utc_now_iso
from backend.app.services.classification_service import classify_document
from backend.tests.conftest import make_pdf_bytes


def _insert_local_knowledge_doc(
    test_env,
    filename: str,
    title: str,
    pages: list[str],
    jurisdiction: str = "India",
    insurer_name: str = "HDFC ERGO General Insurance",
    product_name: str = "Optima Test",
    version: str = "v1.0",
    data_origin: str = "real_official",
    override_type: str | None = None,
) -> str:
    import uuid

    pdf_bytes = make_pdf_bytes(pages, title=title)
    doc_id = str(uuid.uuid4())
    local_path = Path(test_env["knowledge_dir"]) / f"{doc_id}_{filename}"
    local_path.write_bytes(pdf_bytes)
    checksum = hashlib.sha256(pdf_bytes).hexdigest()

    cls = classify_document(filename=filename, title=title, full_text="\n".join(pages), default_insurer=insurer_name)
    dtype = override_type or cls.document_type
    now = utc_now_iso()

    with db_session(test_env["db_path"]) as conn:
        conn.execute(
            """
            INSERT INTO knowledge_documents (
                document_id, source_id, title, filename, original_url, local_file_path,
                checksum, file_size, page_count, document_type, classification_confidence,
                classification_explanation, classification_verified, jurisdiction,
                insurer_name, product_name, product_uin, effective_from, effective_to,
                publication_date, retrieved_at, document_version, verification_status,
                processing_status, data_origin, rag_collection, chunk_count, error_message,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id, None, title, filename, None, str(local_path),
                checksum, len(pdf_bytes), len(pages), dtype, cls.confidence,
                cls.explanation, 0, jurisdiction,
                insurer_name, product_name, cls.product_uin, cls.effective_from, "unknown",
                cls.publication_date, now, version, "unverified",
                "classified", data_origin, cls.rag_collection, 0, None, now, now,
            ),
        )
    return doc_id


def test_structured_extraction_missing_fields_and_human_verification(test_env):
    client = test_env["client"]
    doc_id = _insert_local_knowledge_doc(
        test_env,
        filename="health_wording.pdf",
        title="Health Policy Wording",
        pages=["Section 2: In-patient hospitalization covered up to INR 5,00,000 for 24+ hours. Waiting period 30 days."],
        override_type="Insurance policy wordings",
    )

    proc = client.post(f"/api/knowledge/documents/{doc_id}/process?extract_with_llm=true")
    assert proc.status_code == 200
    body = proc.json()
    assert body["processing_status"] == "extracted"
    assert body["counts"]["requirements"] == 1
    assert body["counts"]["coverages"] == 1
    assert body["counts"]["exclusions"] == 1

    # Missing info detection reports missing dates/UIN accurately without fabrication
    missing = client.get(f"/api/knowledge/documents/{doc_id}/missing-info").json()
    assert any("Publication date" in g for g in missing["document_metadata_gaps"])
    assert any("Product UIN" in g for g in missing["document_metadata_gaps"])

    # Human classification override
    cls_resp = client.post(
        f"/api/knowledge/documents/{doc_id}/classify",
        json={
            "document_type": "Customer Information Sheets",
            "explanation": "Reviewed layout confirms CIS.",
            "reviewer": "Compliance Officer",
        },
    )
    assert cls_resp.status_code == 200
    assert cls_resp.json()["document_type"] == "Customer Information Sheets"
    assert cls_resp.json()["classification_verified"] is True

    # Human verification of extracted requirement + audit log check
    reqs = client.get("/api/knowledge/requirements").json()["items"]
    assert len(reqs) == 1
    rec_id = reqs[0]["record_id"]
    ver = client.post(
        f"/api/knowledge/{rec_id}/verify",
        json={"record_type": "requirement", "status": "verified", "reviewer": "Lead Analyst", "notes": "Confirmed"},
    )
    assert ver.status_code == 200
    assert ver.json()["verification_status"] == "verified"

    verified_reqs = client.get("/api/knowledge/requirements?verification_status=verified").json()["items"]
    assert len(verified_reqs) == 1


def test_jurisdiction_filtering_synthetic_separation_and_version_conflicts(test_env):
    client = test_env["client"]

    # Real official India wording v1.0 & v2.0
    doc_v1 = _insert_local_knowledge_doc(
        test_env,
        filename="optima_v1.pdf",
        title="Optima Policy Wording v1.0",
        pages=["India health policy: Free-look period 30 days. Base Sum Insured INR 5,00,000."],
        jurisdiction="India",
        product_name="Optima Restore",
        version="v1.0",
        data_origin="real_official",
        override_type="Insurance policy wordings",
    )
    doc_v2 = _insert_local_knowledge_doc(
        test_env,
        filename="optima_v2.pdf",
        title="Optima Policy Wording v2.0",
        pages=["India health policy: Base Sum Insured increased to INR 10,00,000."],
        jurisdiction="India",
        product_name="Optima Restore",
        version="v2.0",
        data_origin="real_official",
        override_type="Insurance policy wordings",
    )
    # US regulatory document (different jurisdiction!)
    doc_us = _insert_local_knowledge_doc(
        test_env,
        filename="us_hipaa_rule.pdf",
        title="US Health Rule",
        pages=["United States federal health regulation rule regarding portability."],
        jurisdiction="US",
        insurer_name="US Regulator",
        product_name="Federal Rule",
        version="v1.0",
        data_origin="real_official",
        override_type="Regulatory legislation",
    )
    # Synthetic document
    doc_syn = _insert_local_knowledge_doc(
        test_env,
        filename="synthetic_optima.pdf",
        title="[SYNTHETIC] Optima Demo",
        pages=["India health policy free-look period demonstration synthetic text."],
        jurisdiction="India",
        product_name="Optima Synthetic",
        version="v1.0",
        data_origin="synthetic",
        override_type="Insurance policy wordings",
    )

    for did in (doc_v1, doc_v2, doc_us, doc_syn):
        assert client.post(f"/api/knowledge/documents/{did}/process?extract_with_llm=false").status_code == 200

    # 1. Jurisdiction filtering: US query must NOT return India documents
    us_res = client.post(
        "/api/knowledge/search",
        json={"query": "health policy free-look", "jurisdiction": "US", "top_k": 5},
    ).json()
    assert all(hit["jurisdiction"] == "US" for hit in us_res["results"])

    # 2. Synthetic separation: exclude_synthetic=True must NOT return synthetic documents
    real_only = client.post(
        "/api/knowledge/search",
        json={"query": "health policy free-look", "jurisdiction": "India", "exclude_synthetic": True, "top_k": 5},
    ).json()
    assert all(hit["data_origin"] != "synthetic" for hit in real_only["results"])
    assert any(hit["filename"] == "optima_v1.pdf" for hit in real_only["results"])

    # 3. Version conflict warning when both v1.0 and v2.0 of Optima Restore are retrieved
    ver_res = client.post(
        "/api/knowledge/search",
        json={"query": "Optima Base Sum Insured", "product": "Optima Restore", "top_k": 5},
    ).json()
    assert any("Multiple document versions retrieved" in w for w in ver_res["warnings"])

    # 4. Data quality detects version mismatch conflict
    test_env["knowledge_service"].detect_conflicts()
    conflicts = client.get("/api/knowledge/conflicts").json()["items"]
    assert any(c["conflict_type"] == "version_mismatch" for c in conflicts)


def test_regulatory_check_handles_insufficient_evidence_conservatively(test_env):
    client = test_env["client"]
    doc_id = _insert_local_knowledge_doc(
        test_env,
        filename="uk_policy.pdf",
        title="UK Motor Policy",
        pages=["UK motor liability coverage terms."],
        jurisdiction="UK",
        override_type="Insurance policy wordings",
    )
    client.post(f"/api/knowledge/documents/{doc_id}/process?extract_with_llm=true")
    reg_chk = client.get(f"/api/knowledge/documents/{doc_id}/regulatory-check").json()
    assert reg_chk["findings"][0]["classification"] == "Insufficient evidence"
