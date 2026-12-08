"""Tests for official source registration, allowlisting, SSRF, redirects, downloads, and deduplication."""

import httpx
import pytest

from backend.app.services.source_service import (
    SourceDownloadError,
    SourceSecurityError,
    SourceService,
    _is_forbidden_ip,
    validate_url_security,
)
from backend.tests.conftest import make_pdf_bytes


def test_seeded_sources_and_source_registration(test_env):
    client = test_env["client"]
    resp = client.get("/api/sources")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 6
    urls = {s["source_url"] for s in data["sources"]}
    assert "https://irdai.gov.in/handbook-of-indian-insurance" in urls
    assert "https://financialservices.gov.in/act-and-policies/3485" in urls
    assert "https://www.hdfcergo.com/download/policy-wordings/health" in urls

    # Register a valid allowlisted source
    reg = client.post(
        "/api/sources",
        json={
            "source_name": "IRDAI Circulars Subpage",
            "source_url": "https://irdai.gov.in/circulars",
            "source_type": "regulatory",
            "jurisdiction": "India",
        },
    )
    assert reg.status_code == 201
    assert reg.json()["source_domain"] == "irdai.gov.in"

    # Duplicate source URL -> 409
    dup = client.post(
        "/api/sources",
        json={
            "source_name": "Duplicate",
            "source_url": "https://irdai.gov.in/circulars",
        },
    )
    assert dup.status_code == 409


def test_invalid_urls_domain_allowlist_and_ssrf_controls(test_env):
    client = test_env["client"]
    allowed = ["irdai.gov.in", "financialservices.gov.in", "hdfcergo.com"]

    # Invalid schemes, localhost, private IP, unapproved domain
    for bad_url in (
        "file:///etc/passwd",
        "ftp://irdai.gov.in/file.pdf",
        "https://localhost/admin",
        "https://192.168.1.1/policy.pdf",
        "https://127.0.0.1:8000/secret",
        "https://untrusted-site.example.com/policy.pdf",
    ):
        with pytest.raises(SourceSecurityError):
            validate_url_security(bad_url, allowed, resolve_dns=False)

        r = client.post(
            "/api/sources",
            json={"source_name": "Bad", "source_url": bad_url},
        )
        assert r.status_code == 400

    # NAT64 handling: public IPv4 wrapped in 64:ff9b::/96 is allowed, private IPv4 wrapped in 64:ff9b::/96 is blocked
    assert _is_forbidden_ip("64:ff9b::96ab:6e55") is False  # 150.171.110.85
    assert _is_forbidden_ip("64:ff9b::7f00:0001") is True   # 127.0.0.1
    assert _is_forbidden_ip("64:ff9b::0a00:0001") is True   # 10.0.0.1


def test_unsafe_redirect_blocked_and_mocked_acquisition_dedup(test_env):
    pdf_bytes = make_pdf_bytes(
        [
            "Policy Wording Version: 1.0\nEffective Date: 2026-01-01\nUIN: HDFHLIP26001V012526\n"
            "Section 1: Hospitalization covered up to INR 5,00,000. Waiting period 30 days."
        ],
        title="HDFC ERGO Demo Health Policy Wording",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://www.hdfcergo.com/download/policy-wordings/health":
            html = (
                '<html><body>'
                '<a href="https://customer-portal-assets.hdfcergo.com/docs/health-pw.pdf">Health Policy Wording</a>'
                '<a href="https://evil.example.com/malware.exe">Evil Link</a>'
                '</body></html>'
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if url == "https://customer-portal-assets.hdfcergo.com/docs/health-pw.pdf":
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})
        if url == "https://www.hdfcergo.com/unsafe-redirect":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/internal"})
        if url == "https://www.hdfcergo.com/bad-pdf":
            return httpx.Response(200, content=b"<html>Login Required</html>", headers={"content-type": "text/html"})
        if url == "https://www.hdfcergo.com/server-error":
            return httpx.Response(503)
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    svc = SourceService(
        settings=test_env["settings"],
        db_path=test_env["db_path"],
        http_client=mock_client,
        resolve_dns=False,
    )
    sources = svc.list_sources()
    hdfc_src = next(s for s in sources if s["source_url"] == "https://www.hdfcergo.com/download/policy-wordings/health")

    # Unsafe redirect must raise SourceSecurityError
    with pytest.raises(SourceSecurityError):
        svc.acquire_document_from_url("https://www.hdfcergo.com/unsafe-redirect", source_id=hdfc_src["source_id"])

    # Invalid PDF signature (HTML disguised as PDF) must fail
    with pytest.raises(SourceDownloadError):
        svc.acquire_document_from_url("https://www.hdfcergo.com/bad-pdf", source_id=hdfc_src["source_id"])

    # HTTP 503 failure handled cleanly
    with pytest.raises(SourceDownloadError):
        svc.acquire_document_from_url("https://www.hdfcergo.com/server-error", source_id=hdfc_src["source_id"])

    # Discovery filters out evil.example.com and finds valid PDF link
    disc = svc.discover_source_documents(hdfc_src["source_id"])
    assert len(disc["candidates"]) == 1
    assert disc["candidates"][0]["url"] == "https://customer-portal-assets.hdfcergo.com/docs/health-pw.pdf"

    # Sync acquires and classifies the PDF
    sync_res = svc.sync_source(hdfc_src["source_id"], max_documents=2)
    assert sync_res["acquired_count"] == 1
    doc = sync_res["acquired"][0]
    assert doc["document_type"] == "Insurance policy wordings"
    assert doc["product_uin"] == "HDFHLIP26001V012526"
    assert doc["effective_from"] == "2026-01-01"
    assert doc["document_version"] == "v1.0"

    # Re-downloading identical PDF triggers SHA-256 duplicate skip
    dup_res = svc.acquire_document_from_url(
        "https://customer-portal-assets.hdfcergo.com/docs/health-pw.pdf",
        source_id=hdfc_src["source_id"],
    )
    assert dup_res["status"] == "duplicate_skipped"
