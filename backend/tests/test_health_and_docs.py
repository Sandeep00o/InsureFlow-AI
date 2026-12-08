"""Tests for health endpoint, document upload validation, PDF extraction, and errors."""

from backend.app.rag.ingestion import extract_pdf_content
from backend.tests.conftest import make_empty_pdf_bytes, make_pdf_bytes


def test_health_endpoint(test_env):
    client = test_env["client"]
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ai_configured"] is False
    assert "GEMINI_API_KEY" in body["message"]


def test_frontend_served_at_root(test_env):
    client = test_env["client"]
    resp = client.get("/")
    assert resp.status_code == 200
    assert "InsureFlow AI" in resp.text


def test_invalid_file_upload_rejected(test_env):
    client = test_env["client"]
    # Non-PDF extension
    r1 = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert r1.status_code == 400

    # Fake .pdf extension with non-PDF bytes
    r2 = client.post(
        "/api/documents/upload",
        files={"file": ("spoofed.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert r2.status_code == 400


def test_empty_pdf_rejected(test_env):
    client = test_env["client"]
    empty_pdf = make_empty_pdf_bytes()
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("empty.pdf", empty_pdf, "application/pdf")},
    )
    assert resp.status_code == 400
    assert "extractable text" in resp.json()["detail"].lower()


def test_valid_pdf_upload_extraction_duplicate_and_delete(test_env, tmp_path):
    client = test_env["client"]
    pdf_bytes = make_pdf_bytes(
        [
            "Page 1: Commercial auto coverage is eligible only for fleets of 2 to 150 vehicles.",
            "Page 2: Combined Single Limit liability coverage must default to $1,000,000 per occurrence.",
        ],
        title="Auto Policy Spec",
    )

    # Verify direct PyMuPDF extraction
    local_pdf = tmp_path / "direct.pdf"
    local_pdf.write_bytes(pdf_bytes)
    extracted = extract_pdf_content(local_pdf)
    assert extracted.page_count == 2
    assert extracted.metadata["title"] == "Auto Policy Spec"
    assert "2 to 150 vehicles" in extracted.pages[0].text
    assert "$1,000,000" in extracted.pages[1].text

    # Upload via API
    up = client.post(
        "/api/documents/upload",
        files={"file": ("auto_spec.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc = up.json()
    assert doc["filename"] == "auto_spec.pdf"
    assert doc["page_count"] == 2
    assert doc["ingestion_status"] == "uploaded"

    # Duplicate upload returns 409 Conflict
    dup = client.post(
        "/api/documents/upload",
        files={"file": ("auto_spec_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup.status_code == 409

    # Get & list
    assert client.get(f"/api/documents/{doc['id']}").status_code == 200
    listing = client.get("/api/documents").json()
    assert listing["total"] == 1

    # Delete
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 200
    assert client.get(f"/api/documents/{doc['id']}").status_code == 404
