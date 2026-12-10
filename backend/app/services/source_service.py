"""Official insurance source registry, safe discovery, SSRF-protected download, and provenance service."""

from dataclasses import dataclass
import hashlib
from html.parser import HTMLParser
import ipaddress
import json
import logging
from pathlib import Path
import re
import socket
import time
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
import uuid

import httpx

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.rag.ingestion import extract_pdf_content
from backend.app.services.classification_service import classify_document
from backend.app.services.document_service import sanitize_filename

logger = logging.getLogger(__name__)


class SourceSecurityError(ValueError):
    """Raised when a URL violates allowlist, scheme, SSRF, or redirect rules."""


class SourceNotFoundError(LookupError):
    """Raised when a source or knowledge document ID does not exist."""


class SourceDownloadError(RuntimeError):
    """Raised when downloading or validating a remote document fails."""


SEED_OFFICIAL_SOURCES: list[dict[str, Any]] = [
    {
        "source_name": "IRDAI Handbook on Indian Insurance Statistics",
        "source_url": "https://irdai.gov.in/handbook-of-indian-insurance",
        "source_type": "industry_statistics",
        "jurisdiction": "India",
        "insurer_name": "IRDAI (Regulator)",
        "product_category": "Industry Statistics",
        "retrieval_method": "html_discovery",
        "terms_or_license_notes": "Official public statistical publication by IRDAI. Not a source of individual policy coverage clauses.",
    },
    {
        "source_name": "Department of Financial Services - Acts and Policies",
        "source_url": "https://financialservices.gov.in/act-and-policies/3485",
        "source_type": "regulatory",
        "jurisdiction": "India",
        "insurer_name": "Government of India (DFS)",
        "product_category": "Insurance Legislation",
        "retrieval_method": "html_discovery",
        "terms_or_license_notes": "Official Government of India Ministry of Finance legislative portal.",
    },
    {
        "source_name": "Insurance Act 1938 and IRDAI Act 1999",
        "source_url": "https://financialservices.gov.in/insurance-act-1938-and-insurance-regulatory-and-development-authority-act-1999",
        "source_type": "regulatory",
        "jurisdiction": "India",
        "insurer_name": "Government of India (DFS)",
        "product_category": "Insurance Legislation",
        "retrieval_method": "html_discovery",
        "terms_or_license_notes": "Official Government of India statutory legislation texts.",
    },
    {
        "source_name": "HDFC ERGO Health Policy Wordings",
        "source_url": "https://www.hdfcergo.com/download/policy-wordings/health",
        "source_type": "insurer_policy",
        "jurisdiction": "India",
        "insurer_name": "HDFC ERGO General Insurance",
        "product_category": "Health Insurance",
        "retrieval_method": "html_discovery",
        "terms_or_license_notes": "Official HDFC ERGO public policy wordings repository.",
    },
    {
        "source_name": "HDFC ERGO Download Centre",
        "source_url": "https://www.hdfcergo.com/Download",
        "source_type": "insurer_policy",
        "jurisdiction": "India",
        "insurer_name": "HDFC ERGO General Insurance",
        "product_category": "Multi-line Insurance",
        "retrieval_method": "html_discovery",
        "terms_or_license_notes": "Official HDFC ERGO public download portal (wordings, CIS, brochures).",
    },
    {
        "source_name": "HDFC ERGO Policy Wording Portal",
        "source_url": "https://ams.hdfcergo.com/Documents/Policywording",
        "source_type": "insurer_policy",
        "jurisdiction": "India",
        "insurer_name": "HDFC ERGO General Insurance",
        "product_category": "Multi-line Insurance",
        "retrieval_method": "html_discovery",
        "terms_or_license_notes": "Official HDFC ERGO document archive portal.",
    },
]


class _LinkExtractor(HTMLParser):
    """Minimal safe HTML link extractor ignoring scripts and styles."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._current_href: str | None = None
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        tag_l = tag.lower()
        if tag_l == "a" and attr_map.get("href"):
            self._current_href = attr_map["href"]
            self._text_parts = []
        elif tag_l in {"iframe", "embed"} and attr_map.get("src"):
            self.links.append((attr_map["src"], tag_l))

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._text_parts.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._current_href is not None:
            label = " ".join(p for p in self._text_parts if p)
            self.links.append((self._current_href, label))
            self._current_href = None
            self._text_parts = []


@dataclass
class DiscoveredCandidate:
    url: str
    label: str
    is_pdf_link: bool


NAT64_NETWORK = ipaddress.ip_network("64:ff9b::/96")


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    # Unwrap NAT64 (RFC 6052) addresses on DNS64 networks and validate the underlying IPv4
    if isinstance(ip, ipaddress.IPv6Address) and ip in NAT64_NETWORK:
        embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        return _is_forbidden_ip(str(embedded_v4))
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_url_security(
    raw_url: str,
    allowed_domains: list[str],
    resolve_dns: bool = True,
) -> tuple[str, str]:
    """Validate URL scheme, domain allowlist, and SSRF IP constraints.

    Returns (normalized_url, hostname).
    """
    if not raw_url or not raw_url.strip():
        raise SourceSecurityError("URL cannot be empty.")

    parsed = urlparse(raw_url.strip())
    if parsed.scheme.lower() not in {"https", "http"}:
        raise SourceSecurityError(f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP(S) is allowed.")

    hostname = (parsed.hostname or "").lower().strip(".")
    if not hostname:
        raise SourceSecurityError("URL is missing a valid hostname.")

    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise SourceSecurityError(f"Forbidden local hostname: '{hostname}'.")

    # Reject literal private/loopback IPs
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            raise SourceSecurityError(f"Forbidden private or loopback IP: '{hostname}'.")
    except ValueError:
        pass  # Hostname is a DNS name

    # Enforce allowlist
    normalized_allow = [d.lower().strip(".") for d in allowed_domains if d.strip()]
    domain_allowed = any(
        hostname == allowed or hostname.endswith(f".{allowed}")
        for allowed in normalized_allow
    )
    if not domain_allowed:
        raise SourceSecurityError(
            f"Domain '{hostname}' is not in the approved official source allowlist."
        )

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, None)
            for info in infos:
                ip_addr = info[4][0]
                if _is_forbidden_ip(ip_addr):
                    raise SourceSecurityError(
                        f"Resolved IP '{ip_addr}' for '{hostname}' is in a restricted range (SSRF protection)."
                    )
        except socket.gaierror:
            # DNS resolution failed offline or transient; let HTTP transport report connection error cleanly
            pass

    return raw_url.strip(), hostname


class SourceService:
    """Manages official insurance source registry, discovery, and validated acquisition."""

    USER_AGENT = "InsureFlowAI-KnowledgeBot/1.0 (+https://github.com/insureflow-ai)"

    def __init__(
        self,
        settings: Settings | None = None,
        db_path: str | None = None,
        http_client: httpx.Client | None = None,
        resolve_dns: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.db_path = db_path
        self._http_client = http_client
        self.resolve_dns = resolve_dns
        self._last_request_by_domain: dict[str, float] = {}
        self._robots_cache: dict[str, RobotFileParser | None] = {}

    def _get_client(self) -> tuple[httpx.Client, bool]:
        if self._http_client is not None:
            return self._http_client, False
        client = httpx.Client(
            timeout=self.settings.REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            headers={"User-Agent": self.USER_AGENT},
        )
        return client, True

    def _enforce_rate_limit(self, domain: str) -> None:
        delay = self.settings.SOURCE_RATE_LIMIT_SECONDS
        if delay <= 0:
            return
        last = self._last_request_by_domain.get(domain)
        if last is not None:
            elapsed = time.monotonic() - last
            if elapsed < delay:
                time.sleep(delay - elapsed)
        self._last_request_by_domain[domain] = time.monotonic()

    def _check_robots_txt(self, url: str, domain: str, client: httpx.Client) -> bool:
        """Respect robots.txt rules; returns True if fetching is permitted."""
        if domain not in self._robots_cache:
            parsed = urlparse(url)
            robots_url = f"{parsed.scheme}://{domain}/robots.txt"
            rp = RobotFileParser()
            try:
                self._enforce_rate_limit(domain)
                resp = client.get(robots_url)
                if resp.status_code == 200 and resp.text:
                    rp.parse(resp.text.splitlines())
                    self._robots_cache[domain] = rp
                else:
                    self._robots_cache[domain] = None
            except Exception:
                self._robots_cache[domain] = None

        cached = self._robots_cache.get(domain)
        if cached is None:
            return True
        return cached.can_fetch(self.USER_AGENT, url)

    def _safe_get(self, url: str, max_redirects: int = 5) -> httpx.Response:
        """Perform an allowlist-, SSRF-, robots.txt-, and redirect-validated HTTP GET."""
        client, should_close = self._get_client()
        current_url = url
        try:
            for _ in range(max_redirects + 1):
                validated_url, domain = validate_url_security(
                    current_url,
                    self.settings.ALLOWED_SOURCE_DOMAINS,
                    resolve_dns=self.resolve_dns,
                )
                if not self._check_robots_txt(validated_url, domain, client):
                    raise SourceSecurityError(
                        f"Access to '{validated_url}' is disallowed by {domain}/robots.txt."
                    )

                self._enforce_rate_limit(domain)
                resp = client.get(validated_url)

                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        raise SourceDownloadError(f"Redirect response ({resp.status_code}) missing Location header.")
                    next_url = urljoin(validated_url, location)
                    # Re-validate target on next loop iteration
                    validate_url_security(
                        next_url,
                        self.settings.ALLOWED_SOURCE_DOMAINS,
                        resolve_dns=self.resolve_dns,
                    )
                    current_url = next_url
                    continue

                if resp.status_code >= 400:
                    raise SourceDownloadError(
                        f"HTTP {resp.status_code} returned by '{validated_url}'."
                    )
                return resp

            raise SourceDownloadError(f"Exceeded maximum redirects ({max_redirects}) for '{url}'.")
        except httpx.TimeoutException as exc:
            raise SourceDownloadError(f"Request timed out for '{current_url}': {exc}") from exc
        except httpx.HTTPError as exc:
            raise SourceDownloadError(f"HTTP connection error for '{current_url}': {exc}") from exc
        finally:
            if should_close:
                client.close()

    def seed_official_sources(self) -> list[dict[str, Any]]:
        """Idempotently seed the 6 required official regulatory and insurer sources."""
        now = utc_now_iso()
        with db_session(self.db_path) as conn:
            for item in SEED_OFFICIAL_SOURCES:
                existing = conn.execute(
                    "SELECT source_id FROM sources WHERE source_url = ?",
                    (item["source_url"],),
                ).fetchone()
                if existing:
                    continue
                domain = (urlparse(item["source_url"]).hostname or "").lower()
                sid = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO sources (
                        source_id, source_name, source_url, source_domain, source_type,
                        jurisdiction, insurer_name, product_category, retrieval_method,
                        last_checked_at, status, terms_or_license_notes, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        item["source_name"],
                        item["source_url"],
                        domain,
                        item["source_type"],
                        item["jurisdiction"],
                        item["insurer_name"],
                        item["product_category"],
                        item["retrieval_method"],
                        None,
                        "registered",
                        item["terms_or_license_notes"],
                        now,
                        now,
                    ),
                )
        return self.list_sources()

    def register_source(
        self,
        source_name: str,
        source_url: str,
        source_type: str = "insurer_policy",
        jurisdiction: str = "India",
        insurer_name: str | None = None,
        product_category: str | None = None,
        retrieval_method: str = "html_discovery",
        terms_or_license_notes: str = "",
    ) -> dict[str, Any]:
        """Register a new verified official source after URL & allowlist validation."""
        validated_url, domain = validate_url_security(
            source_url,
            self.settings.ALLOWED_SOURCE_DOMAINS,
            resolve_dns=self.resolve_dns,
        )
        now = utc_now_iso()
        sid = str(uuid.uuid4())

        with db_session(self.db_path) as conn:
            dup = conn.execute(
                "SELECT source_id FROM sources WHERE source_url = ?",
                (validated_url,),
            ).fetchone()
            if dup:
                raise ValueError(f"Source URL already registered (source_id={dup['source_id']}).")

            conn.execute(
                """
                INSERT INTO sources (
                    source_id, source_name, source_url, source_domain, source_type,
                    jurisdiction, insurer_name, product_category, retrieval_method,
                    last_checked_at, status, terms_or_license_notes, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    source_name.strip(),
                    validated_url,
                    domain,
                    source_type,
                    jurisdiction,
                    insurer_name,
                    product_category,
                    retrieval_method,
                    None,
                    "registered",
                    terms_or_license_notes,
                    now,
                    now,
                ),
            )
            record_audit_event(
                conn,
                event_type="source_registered",
                entity_type="source",
                entity_id=sid,
                actor="user",
                details={"source_name": source_name, "source_url": validated_url},
            )
        return self.get_source(sid)

    def list_sources(self) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM sources ORDER BY created_at ASC").fetchall()
        return [dict(r) for r in rows]

    def get_source(self, source_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM sources WHERE source_id = ?", (source_id,)
            ).fetchone()
        if not row:
            raise SourceNotFoundError(f"Source '{source_id}' not found.")
        return dict(row)

    def discover_source_documents(self, source_id: str) -> dict[str, Any]:
        """Inspect an official source page to discover candidate downloadable PDF URLs."""
        source = self.get_source(source_id)
        job_id = str(uuid.uuid4())
        now = utc_now_iso()

        try:
            resp = self._safe_get(source["source_url"])
        except (SourceSecurityError, SourceDownloadError) as exc:
            status_label = "blocked" if isinstance(exc, SourceSecurityError) else "unavailable"
            with db_session(self.db_path) as conn:
                conn.execute(
                    "UPDATE sources SET status = ?, last_checked_at = ?, updated_at = ? WHERE source_id = ?",
                    (status_label, now, now, source_id),
                )
                conn.execute(
                    """
                    INSERT INTO source_discovery_jobs (
                        job_id, source_id, target_url, job_type, status,
                        discovered_urls_json, acquired_count, error_message, created_at, finished_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (job_id, source_id, source["source_url"], "discover", "failed", "[]", 0, str(exc), now, utc_now_iso()),
                )
            raise

        content_type = (resp.headers.get("content-type") or "").lower()
        candidates: list[DiscoveredCandidate] = []
        seen_urls: set[str] = set()

        if "application/pdf" in content_type or resp.content.lstrip().startswith(b"%PDF-"):
            candidates.append(
                DiscoveredCandidate(
                    url=str(resp.url),
                    label=source["source_name"],
                    is_pdf_link=True,
                )
            )
        else:
            parser = _LinkExtractor()
            parser.feed(resp.text)
            keywords = (".pdf", "policy", "wording", "cis", "handbook", "act", "circular", "regulation", "download", "document", "irdai")
            for href, label in parser.links:
                abs_url = urljoin(str(resp.url), href).split("#")[0]
                if abs_url in seen_urls:
                    continue
                try:
                    _, _ = validate_url_security(
                        abs_url,
                        self.settings.ALLOWED_SOURCE_DOMAINS,
                        resolve_dns=False,
                    )
                except SourceSecurityError:
                    continue

                lower_combo = f"{abs_url} {label}".lower()
                is_pdf = abs_url.lower().endswith(".pdf") or ".pdf?" in abs_url.lower()
                if is_pdf or any(kw in lower_combo for kw in keywords):
                    seen_urls.add(abs_url)
                    candidates.append(
                        DiscoveredCandidate(
                            url=abs_url,
                            label=(label or Path(urlparse(abs_url).path).name or abs_url)[:180],
                            is_pdf_link=is_pdf,
                        )
                    )

        # Rank direct PDF links first
        candidates.sort(key=lambda c: (not c.is_pdf_link, c.url))
        serialized = [
            {"url": c.url, "label": c.label, "is_pdf_link": c.is_pdf_link}
            for c in candidates[:100]
        ]

        with db_session(self.db_path) as conn:
            conn.execute(
                "UPDATE sources SET status = ?, last_checked_at = ?, updated_at = ? WHERE source_id = ?",
                ("active", now, now, source_id),
            )
            conn.execute(
                """
                INSERT INTO source_discovery_jobs (
                    job_id, source_id, target_url, job_type, status,
                    discovered_urls_json, acquired_count, error_message, created_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    source_id,
                    source["source_url"],
                    "discover",
                    "completed",
                    json.dumps(serialized),
                    0,
                    None,
                    now,
                    utc_now_iso(),
                ),
            )
            record_audit_event(
                conn,
                event_type="source_discovered",
                entity_type="source",
                entity_id=source_id,
                actor="system",
                details={"candidates_found": len(serialized)},
            )

        return {
            "job_id": job_id,
            "source_id": source_id,
            "source_url": source["source_url"],
            "status": "completed",
            "candidates": serialized,
        }

    def acquire_document_from_url(
        self,
        document_url: str,
        source_id: str | None = None,
        title: str | None = None,
        insurer_name: str | None = None,
        product_name: str | None = None,
        product_uin: str | None = None,
        document_version: str = "unknown",
        jurisdiction: str = "India",
        data_origin: str = "real_official",
    ) -> dict[str, Any]:
        """Download, validate (%PDF-), deduplicate, classify, and persist an official PDF."""
        source = self.get_source(source_id) if source_id else None
        resp = self._safe_get(document_url)

        max_bytes = self.settings.MAX_DOWNLOAD_SIZE_MB * 1024 * 1024
        raw_bytes = resp.content
        if len(raw_bytes) > max_bytes:
            raise SourceDownloadError(
                f"Remote file exceeds max download limit of {self.settings.MAX_DOWNLOAD_SIZE_MB} MB."
            )

        if not raw_bytes or not raw_bytes.lstrip().startswith(b"%PDF-"):
            ctype = resp.headers.get("content-type", "unknown")
            raise SourceDownloadError(
                f"Remote URL did not return a valid PDF document (Content-Type: {ctype})."
            )

        checksum = hashlib.sha256(raw_bytes).hexdigest()
        with db_session(self.db_path) as conn:
            dup = conn.execute(
                "SELECT document_id, filename, title FROM knowledge_documents WHERE checksum = ?",
                (checksum,),
            ).fetchone()
            if dup:
                record_audit_event(
                    conn,
                    event_type="duplicate_document_skipped",
                    entity_type="knowledge_document",
                    entity_id=dup["document_id"],
                    actor="system",
                    details={"url": document_url, "checksum": checksum},
                )
                return {
                    "status": "duplicate_skipped",
                    "document_id": dup["document_id"],
                    "filename": dup["filename"],
                    "title": dup["title"],
                    "checksum": checksum,
                }

        url_path = Path(urlparse(str(resp.url)).path).name
        if not url_path.lower().endswith(".pdf"):
            url_path = f"{url_path or 'document'}.pdf"
        safe_name = sanitize_filename(url_path)

        doc_id = str(uuid.uuid4())
        knowledge_dir = Path(self.settings.KNOWLEDGE_DIR).resolve()
        knowledge_dir.mkdir(parents=True, exist_ok=True)
        local_path = (knowledge_dir / f"{doc_id}_{safe_name}").resolve()
        if local_path.parent != knowledge_dir:
            raise SourceSecurityError("Unsafe storage path resolved.")

        local_path.write_bytes(raw_bytes)

        try:
            extracted = extract_pdf_content(local_path)
        except MemoryError:
            local_path.unlink(missing_ok=True)
            raise
        except ValueError as exc:
            local_path.unlink(missing_ok=True)
            raise SourceDownloadError(f"Downloaded PDF failed PyMuPDF validation: {exc}") from exc

        resolved_title = (
            (title or "").strip()
            or str(extracted.metadata.get("title") or "").strip()
            or safe_name
        )
        cls = classify_document(
            filename=safe_name,
            title=resolved_title,
            full_text=extracted.full_text,
            source_type=source["source_type"] if source else None,
            default_insurer=insurer_name or (source["insurer_name"] if source else None),
        )

        now = utc_now_iso()
        with db_session(self.db_path) as conn:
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
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    source_id,
                    resolved_title,
                    safe_name,
                    document_url,
                    str(local_path),
                    checksum,
                    len(raw_bytes),
                    extracted.page_count,
                    cls.document_type,
                    cls.confidence,
                    cls.explanation,
                    0,
                    jurisdiction or (source["jurisdiction"] if source else "India"),
                    insurer_name or cls.insurer_name,
                    product_name or cls.product_name,
                    product_uin or cls.product_uin,
                    cls.effective_from,
                    "unknown",
                    cls.publication_date,
                    now,
                    document_version if document_version != "unknown" else cls.document_version,
                    "unverified",
                    "classified",
                    data_origin,
                    cls.rag_collection,
                    0,
                    None,
                    now,
                    now,
                ),
            )
            record_audit_event(
                conn,
                event_type="knowledge_document_acquired",
                entity_type="knowledge_document",
                entity_id=doc_id,
                actor="system",
                details={
                    "filename": safe_name,
                    "original_url": document_url,
                    "document_type": cls.document_type,
                    "checksum": checksum,
                },
            )

        return {"status": "acquired", **self.get_knowledge_document(doc_id)}

    def sync_source(self, source_id: str, max_documents: int = 3) -> dict[str, Any]:
        """Discover candidate PDFs from a source and download up to max_documents valid PDFs."""
        discovery = self.discover_source_documents(source_id)
        candidates = discovery["candidates"]
        pdf_candidates = [c for c in candidates if c["is_pdf_link"]] or candidates

        acquired: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for cand in pdf_candidates:
            if len(acquired) >= max_documents:
                break
            try:
                res = self.acquire_document_from_url(
                    document_url=cand["url"],
                    source_id=source_id,
                    title=cand["label"],
                )
                if res["status"] == "acquired":
                    acquired.append(res)
                else:
                    skipped.append(res)
            except (SourceSecurityError, SourceDownloadError) as exc:
                errors.append({"url": cand["url"], "error": str(exc)})

        job_id = str(uuid.uuid4())
        now = utc_now_iso()
        job_status = "completed" if acquired or not errors else "failed"
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO source_discovery_jobs (
                    job_id, source_id, target_url, job_type, status,
                    discovered_urls_json, acquired_count, error_message, created_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    source_id,
                    discovery["source_url"],
                    "sync",
                    job_status,
                    json.dumps([c["url"] for c in pdf_candidates[:20]]),
                    len(acquired),
                    json.dumps(errors) if errors else None,
                    now,
                    utc_now_iso(),
                ),
            )

        return {
            "job_id": job_id,
            "source_id": source_id,
            "acquired_count": len(acquired),
            "skipped_count": len(skipped),
            "error_count": len(errors),
            "acquired": acquired,
            "skipped": skipped,
            "errors": errors,
        }

    def get_knowledge_document(self, document_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        if not row:
            raise SourceNotFoundError(f"Knowledge document '{document_id}' not found.")
        data = dict(row)
        data["classification_verified"] = bool(data["classification_verified"])
        return data

    def list_knowledge_documents(
        self,
        document_type: str | None = None,
        insurer_name: str | None = None,
        jurisdiction: str | None = None,
        verification_status: str | None = None,
        data_origin: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if document_type:
            clauses.append("document_type = ?")
            params.append(document_type)
        if insurer_name:
            clauses.append("LOWER(insurer_name) LIKE ?")
            params.append(f"%{insurer_name.lower()}%")
        if jurisdiction:
            clauses.append("LOWER(jurisdiction) = ?")
            params.append(jurisdiction.lower())
        if verification_status:
            clauses.append("verification_status = ?")
            params.append(verification_status)
        if data_origin:
            clauses.append("data_origin = ?")
            params.append(data_origin)
        if search:
            clauses.append("(LOWER(title) LIKE ? OR LOWER(product_name) LIKE ? OR LOWER(filename) LIKE ?)")
            q = f"%{search.lower()}%"
            params.extend([q, q, q])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with db_session(self.db_path) as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM knowledge_documents {where_sql}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM knowledge_documents {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

        items = []
        for r in rows:
            d = dict(r)
            d["classification_verified"] = bool(d["classification_verified"])
            items.append(d)
        return items, total
