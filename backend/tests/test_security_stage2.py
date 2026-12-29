"""Stage 2 security tests: PyJWT auth, HttpOnly cookies, RBAC, CSRF, rate limits, headers, and demo safety."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import jwt
import pytest

from backend.app.config import Settings, get_settings
from backend.app.database.database import init_db
from backend.app.main import app
from backend.app.services.auth_service import (
    AuthConfigurationError,
    AuthService,
    UserRole,
)
from backend.app.services.rate_limiter import get_rate_limiter
from backend.tests.conftest import make_pdf_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_unauthenticated_blocked_on_protected_and_destructive_endpoints(test_env):
    anon = test_env["anon_client"]
    pdf_bytes = make_pdf_bytes(["Policy clause 1: Base limit INR 5,00,000."])

    protected_calls = [
        ("POST", "/api/documents/upload", {"files": {"file": ("p.pdf", pdf_bytes, "application/pdf")}}),
        ("POST", "/api/documents/doc-1/ingest", {}),
        ("DELETE", "/api/documents/doc-1", {}),
        ("POST", "/api/analysis/doc-1/run", {}),
        ("POST", "/api/recommendations/rec-1/approve", {"json": {"notes": "ok"}}),
        ("POST", "/api/recommendations/rec-1/reject", {"json": {"notes": "no"}}),
        ("POST", "/api/sources", {"json": {"source_name": "Test", "source_url": "https://irdai.gov.in/test"}}),
        ("POST", "/api/sources/src-1/discover", {}),
        ("POST", "/api/sources/src-1/sync", {}),
        ("POST", "/api/sources/src-1/import-url", {"json": {"document_url": "https://irdai.gov.in/x.pdf"}}),
        ("POST", "/api/knowledge/documents/k-1/process", {}),
        ("POST", "/api/knowledge/documents/k-1/classify", {"json": {"document_type": "Product brochures"}}),
        ("POST", "/api/knowledge/documents/k-1/test-cases", {}),
        ("POST", "/api/knowledge/req-1/verify", {"json": {"record_type": "requirement", "status": "verified"}}),
        ("POST", "/api/knowledge/synthetic/seed", {}),
        ("POST", "/api/evaluation/run", {"json": {"top_k": 3}}),
        ("GET", "/api/auth/me", {}),
        ("POST", "/api/auth/logout", {}),
    ]

    for method, path, kwargs in protected_calls:
        resp = anon.request(method, path, **kwargs)
        assert resp.status_code == 401, f"Expected 401 for unauthenticated {method} {path}, got {resp.status_code}"


def test_public_read_and_demo_qa_accessible_without_leaking_secrets(test_env):
    admin = test_env["client"]
    anon = test_env["anon_client"]

    # Seed synthetic benchmark as admin so demo Q&A & public knowledge GETs have data
    assert admin.post("/api/knowledge/synthetic/seed").status_code == 200

    # Public GET endpoints succeed without authentication
    for path in (
        "/",
        "/health",
        "/api/dashboard/summary",
        "/api/documents",
        "/api/analysis",
        "/api/recommendations",
        "/api/sources",
        "/api/knowledge/documents",
        "/api/evaluation/summary",
        "/api/data-quality/summary",
        "/api/audit",
    ):
        resp = anon.get(path)
        assert resp.status_code == 200, f"Public GET {path} failed with {resp.status_code}"

    # Verify /api/knowledge/documents strips server local_file_path and exposes no secrets
    kdocs = anon.get("/api/knowledge/documents").json()
    assert len(kdocs["items"]) >= 1
    assert all("local_file_path" not in item for item in kdocs["items"])
    first_id = kdocs["items"][0]["document_id"]
    single_doc = anon.get(f"/api/knowledge/documents/{first_id}").json()
    assert "local_file_path" not in single_doc

    # Verify /health does not expose secrets or auth_user when unauthenticated
    health = anon.get("/health").json()
    assert health["auth_user"] is None
    assert health["public_demo_qa_enabled"] is True

    # Public Grounded Q&A works without signing in
    qa = anon.post(
        "/api/knowledge/answer",
        json={
            "question": "What is the Base Sum Insured under Synthetic Health Shield v1.0?",
            "data_origin": "synthetic",
            "top_k": 3,
        },
    )
    assert qa.status_code == 200
    assert qa.json()["overall_status"] == "grounded"


def test_login_logout_httponly_cookie_expiry_and_tampered_tokens(test_env):
    anon = test_env["anon_client"]
    auth_svc = test_env["auth_service"]
    rev = test_env["reviewer_creds"]

    # Wrong password rejected and never leaked in audit events
    bad = anon.post("/api/auth/login", json={"username": rev["username"], "password": "WrongPassword99!"})
    assert bad.status_code == 401

    # Valid login sets HttpOnly cookie and does not return password_hash or raw secret
    good = anon.post("/api/auth/login", json={"username": rev["username"], "password": rev["password"]})
    assert good.status_code == 200
    body = good.json()
    assert body["authenticated"] is True
    assert body["user"]["username"] == rev["username"]
    assert "password" not in body and "password_hash" not in body
    set_cookie_hdr = good.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie_hdr
    assert "samesite=lax" in set_cookie_hdr

    # /api/auth/me and /health reflect authenticated user from HttpOnly cookie
    me = anon.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["user"]["username"] == rev["username"]
    health = anon.get("/health").json()
    assert health["auth_user"]["username"] == rev["username"]

    # Logout revokes session & clears cookie
    out = anon.post("/api/auth/logout")
    assert out.status_code == 200
    assert anon.get("/api/auth/me").status_code == 401

    # Expired PyJWT token rejected with 401
    expired_tok, _ = auth_svc.create_access_token(rev, expires_in_seconds=-5)
    exp_resp = anon.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
    assert exp_resp.status_code == 401
    assert "expired" in exp_resp.json()["detail"].lower()

    # Tampered signature or alg=none rejected with 401
    wrong_sig = jwt.encode(
        {"sub": rev["user_id"], "username": rev["username"], "role": "admin", "jti": "fake", "exp": int(time.time()) + 300},
        "wrong-signing-key-padded-to-32-bytes!",
        algorithm="HS256",
    )
    assert anon.get("/api/auth/me", headers={"Authorization": f"Bearer {wrong_sig}"}).status_code == 401
    none_alg = jwt.encode(
        {"sub": rev["user_id"], "username": rev["username"], "role": "admin", "jti": "fake", "exp": int(time.time()) + 300},
        "",
        algorithm="none",
    )
    assert anon.get("/api/auth/me", headers={"Authorization": f"Bearer {none_alg}"}).status_code == 401

    # Audit log never contains raw passwords
    audits = test_env["client"].get("/api/audit").json()
    audit_blob = str(audits)
    assert "WrongPassword99!" not in audit_blob
    assert rev["password"] not in audit_blob


def test_role_enforcement_csrf_and_server_enforced_reviewer_identity(test_env):
    admin = test_env["client"]
    auth_svc = test_env["auth_service"]
    rev_creds = test_env["reviewer_creds"]
    view_creds = test_env["viewer_creds"]

    # Sign in as reviewer in an isolated client
    rev_client = TestClient(app)
    assert rev_client.post("/api/auth/login", json={"username": rev_creds["username"], "password": rev_creds["password"]}).status_code == 200

    # Sign in as viewer in an isolated client
    view_client = TestClient(app)
    assert view_client.post("/api/auth/login", json={"username": view_creds["username"], "password": view_creds["password"]}).status_code == 200

    # Reviewer CAN upload and ingest PDF
    pdf = make_pdf_bytes(["Commercial auto coverage up to INR 10,00,000 for 2 to 50 vehicles."])
    up = rev_client.post("/api/documents/upload", files={"file": ("rbac_test.pdf", pdf, "application/pdf")})
    assert up.status_code == 201
    doc_id = up.json()["id"]

    # Viewer CANNOT upload or delete (403 Forbidden)
    assert view_client.post("/api/documents/upload", files={"file": ("v.pdf", pdf, "application/pdf")}).status_code == 403
    assert view_client.delete(f"/api/documents/{doc_id}").status_code == 403

    # Reviewer CANNOT invoke admin-only endpoints (403 Forbidden)
    assert rev_client.delete(f"/api/documents/{doc_id}").status_code == 403
    assert rev_client.post("/api/sources", json={"source_name": "X", "source_url": "https://irdai.gov.in/x"}).status_code == 403
    assert rev_client.post("/api/knowledge/synthetic/seed").status_code == 403
    assert rev_client.post("/api/evaluation/run", json={"top_k": 3}).status_code == 403

    # Reviewer runs analysis and approves -> server MUST ignore spoofed "reviewer" field in JSON
    run_resp = rev_client.post(f"/api/analysis/{doc_id}/run")
    assert run_resp.status_code == 200
    recs = rev_client.get(f"/api/analysis/{run_resp.json()['id']}/recommendations").json()
    rec_id = recs[0]["id"]
    appr = rev_client.post(
        f"/api/recommendations/{rec_id}/approve",
        json={"reviewer": "Spoofed CEO Identity", "notes": "Checked"},
    )
    assert appr.status_code == 200
    assert appr.json()["reviewer"] == rev_creds["username"]

    # Cross-origin CSRF attack on cookie-authenticated POST blocked with 403
    csrf = rev_client.post(
        f"/api/documents/{doc_id}/ingest",
        headers={"Origin": "https://attacker.example"},
    )
    assert csrf.status_code == 403

    # Admin CAN delete the document
    assert admin.delete(f"/api/documents/{doc_id}").status_code == 200


def test_rate_limiting_duplicate_qa_cooldown_and_payload_limits(test_env, monkeypatch):
    anon = test_env["anon_client"]
    admin = test_env["client"]
    assert admin.post("/api/knowledge/synthetic/seed").status_code == 200

    # 1. Duplicate Q&A question within cooldown returns 429 + Retry-After
    monkeypatch.setenv("RATE_LIMIT_QA_PER_MINUTE", "10")
    monkeypatch.setenv("RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS", "30")
    get_settings.cache_clear()
    get_rate_limiter().reset()

    r1 = anon.post(
        "/api/knowledge/answer",
        json={"question": "What is the Base Sum Insured under Synthetic Health Shield v1.0?", "data_origin": "synthetic"},
    )
    assert r1.status_code == 200
    r_dup = anon.post(
        "/api/knowledge/answer",
        json={"question": "What is the Base Sum Insured under Synthetic Health Shield v1.0?", "data_origin": "synthetic"},
    )
    assert r_dup.status_code == 429
    assert "Retry-After" in r_dup.headers

    # 2. Tight per-minute rate limit enforces 429 on 3rd distinct query
    monkeypatch.setenv("RATE_LIMIT_QA_PER_MINUTE", "2")
    monkeypatch.setenv("RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("RATE_LIMIT_AUTH_PER_MINUTE", "2")
    get_settings.cache_clear()
    get_rate_limiter().reset()

    assert anon.post(
        "/api/knowledge/answer",
        json={"question": "What is the PED waiting period under Synthetic Health Shield v2.0?", "data_origin": "synthetic"},
    ).status_code == 200
    assert anon.post(
        "/api/knowledge/answer",
        json={"question": "What is the daily ICU sub-limit under Synthetic Health Shield v1.0?", "data_origin": "synthetic"},
    ).status_code == 200
    r3 = anon.post(
        "/api/knowledge/answer",
        json={"question": "Are dental implant procedures covered under Synthetic Health Shield v1.0?", "data_origin": "synthetic"},
    )
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers

    # 3. Auth login brute-force rate limit -> 3rd login gets 429
    assert anon.post("/api/auth/login", json={"username": "bad", "password": "bad"}).status_code == 401
    assert anon.post("/api/auth/login", json={"username": "bad", "password": "bad"}).status_code == 401
    assert anon.post("/api/auth/login", json={"username": "bad", "password": "bad"}).status_code == 429

    # 4. Streaming upload size cap (MAX_UPLOAD_SIZE_MB=1 -> >1 MB rejected with 413)
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    monkeypatch.setattr(test_env["settings"], "MAX_UPLOAD_SIZE_MB", 1)
    get_settings.cache_clear()
    oversized_pdf = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 5000))
    up_big = admin.post("/api/documents/upload", files={"file": ("huge.pdf", oversized_pdf, "application/pdf")})
    assert up_big.status_code == 413

    # 5. Oversized JSON payload (> MAX_JSON_BODY_BYTES) rejected with 413
    monkeypatch.setenv("MAX_JSON_BODY_BYTES", "512")
    get_settings.cache_clear()
    big_json_resp = admin.post(
        "/api/knowledge/search",
        json={"query": "waiting period " + ("x" * 700)},
    )
    assert big_json_resp.status_code == 413


def test_security_headers_cors_production_secret_guard_and_bootstrap(tmp_path, monkeypatch):
    # 1. Production requires explicit AUTH_SECRET_KEY
    prod_db = tmp_path / "prod.db"
    init_db(str(prod_db))
    prod_settings = Settings(APP_ENV="production", AUTH_SECRET_KEY="", DATABASE_URL=f"sqlite:///{prod_db}")
    with pytest.raises(AuthConfigurationError):
        AuthService(settings=prod_settings, db_path=str(prod_db))._signing_secret()

    # 2. Env admin bootstrap creates admin cleanly & idempotently
    boot_settings = Settings(
        APP_ENV="production",
        AUTH_SECRET_KEY="prod-secret-key-with-sufficient-entropy-1234",
        AUTH_BOOTSTRAP_ADMIN_USERNAME="portfolio_admin",
        AUTH_BOOTSTRAP_ADMIN_PASSWORD="StrongPortfolio#Password1",
        DATABASE_URL=f"sqlite:///{prod_db}",
    )
    boot_svc = AuthService(settings=boot_settings, db_path=str(prod_db))
    created = boot_svc.bootstrap_admin_from_env()
    assert created["username"] == "portfolio_admin"
    assert created["role"] == "admin"
    # Second call is idempotent
    again = boot_svc.bootstrap_admin_from_env()
    assert again["username"] == "portfolio_admin"
    authed = boot_svc.authenticate("portfolio_admin", "StrongPortfolio#Password1")
    assert authed["role"] == "admin"

    # 3. Security headers verified on HTTP responses & no localStorage token storage in frontend JS
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "no-store" in resp.headers.get("cache-control", "")
    assert "default-src 'self'" in resp.headers.get("content-security-policy", "")

    app_js = (REPO_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
    assert "localStorage" not in app_js
    assert "sessionStorage" not in app_js


def test_frontend_header_signin_control_login_logout_and_public_qa():
    """Verify visible header Sign In control, modal login/logout, HttpOnly credentials, and public Q&A without login."""
    from backend.tests.test_stage1_performance import _run_frontend_harness

    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (REPO_ROOT / "frontend" / "css" / "style.css").read_text(encoding="utf-8")

    # Visible header controls alongside Refresh Data and non-duplicated modal CSS
    assert 'id="header-auth-status"' in html
    assert 'id="header-auth-btn"' in html
    assert 'id="refresh-all-btn"' in html
    assert 'id="auth-modal"' in html
    assert css.count(".modal-backdrop {") == 1
    assert ".header-auth-controls {" in css

    out = _run_frontend_harness(
        """
        // 1. Initial public state before any login
        const initialHeaderStatus = getEl("header-auth-status").textContent;
        const initialHeaderBtn = getEl("header-auth-btn").textContent;
        const initialSidebarPill = getEl("auth-session-pill").textContent;
        const modalInitiallyHidden = getEl("auth-modal").classList.contains("hidden");

        // 2. Public Grounded Q&A works without logging in
        customFetchHandler = async (url, options) => {
          if (url === "/api/knowledge/answer") {
            return {
              ok: true,
              status: 200,
              headers: { get: () => "application/json" },
              json: async () => ({
                answer_id: "ans-demo-1",
                question: "What is the waiting period for cataract?",
                answer_summary: "24 months waiting period applies.",
                claims: [],
                supporting_evidence: [],
                missing_information: [],
                conflicting_evidence: [],
                related_documents: [],
                limitations: [],
                overall_status: "grounded",
                execution_log: [],
              }),
            };
          }
          if (url === "/api/auth/login") {
            const parsed = JSON.parse(options.body || "{}");
            if (parsed.username === "admin1" && parsed.password === "Secret#123") {
              return {
                ok: true,
                status: 200,
                headers: { get: () => "application/json" },
                json: async () => ({
                  authenticated: true,
                  user: { user_id: "u-1", username: "admin1", role: "admin" },
                  expires_in_seconds: 3600,
                }),
              };
            }
            return {
              ok: false,
              status: 401,
              headers: { get: () => "application/json" },
              json: async () => ({ detail: "Invalid username or password." }),
            };
          }
          if (url === "/api/auth/logout") {
            return {
              ok: true,
              status: 200,
              headers: { get: () => "application/json" },
              json: async () => ({ authenticated: false, logged_out: true }),
            };
          }
          return null;
        };

        getEl("qa-question-input").value = "What is the waiting period for cataract?";
        await runGroundedQA({ preventDefault: () => {} });
        const qaStatusRendered = getEl("qa-result-question").textContent;

        // 3. Click header Sign In button -> opens existing auth modal
        getEl("header-auth-btn").dispatchEvent({ type: "click" });
        const modalOpened = !getEl("auth-modal").classList.contains("hidden");

        // 4. Submit login form -> calls POST /api/auth/login with credentials: "same-origin"
        getEl("auth-username-input").value = "admin1";
        getEl("auth-password-input").value = "Secret#123";
        const submitEv = { preventDefault: () => {} };
        const submitPromise = (getEl("auth-login-form").listeners["submit"] || []).map((fn) => fn(submitEv));
        await Promise.all(submitPromise);

        const loginCall = fetchCalls.find((c) => c.url === "/api/auth/login");
        const headerStatusAfterLogin = getEl("header-auth-status").textContent;
        const headerBtnAfterLogin = getEl("header-auth-btn").textContent;
        const sidebarPillAfterLogin = getEl("auth-session-pill").textContent;
        const sidebarBtnAfterLogin = getEl("auth-toggle-btn").textContent;
        const modalClosedAfterLogin = getEl("auth-modal").classList.contains("hidden");
        const passwordCleared = getEl("auth-password-input").value === "";
        const reviewerLockedValue = getEl("reviewer-name-input").value;

        // 5. Click Sign Out -> calls POST /api/auth/logout and resets UI cleanly
        getEl("header-auth-btn").dispatchEvent({ type: "click" });
        await __flushMicrotasks();
        const logoutCall = fetchCalls.find((c) => c.url === "/api/auth/logout");
        const headerStatusAfterLogout = getEl("header-auth-status").textContent;
        const headerBtnAfterLogout = getEl("header-auth-btn").textContent;
        const sidebarPillAfterLogout = getEl("auth-session-pill").textContent;

        return {
          initialHeaderStatus,
          initialHeaderBtn,
          initialSidebarPill,
          modalInitiallyHidden,
          qaStatusRendered,
          modalOpened,
          loginCall,
          headerStatusAfterLogin,
          headerBtnAfterLogin,
          sidebarPillAfterLogin,
          sidebarBtnAfterLogin,
          modalClosedAfterLogin,
          passwordCleared,
          reviewerLockedValue,
          logoutCall,
          headerStatusAfterLogout,
          headerBtnAfterLogout,
          sidebarPillAfterLogout,
        };
        """
    )

    assert out["initialHeaderStatus"] == "Public Demo"
    assert out["initialHeaderBtn"] == "Sign In"
    assert "Public Demo" in out["initialSidebarPill"]
    assert out["modalInitiallyHidden"] is True
    assert out["qaStatusRendered"] == "What is the waiting period for cataract?"
    assert out["modalOpened"] is True
    assert out["loginCall"]["method"] == "POST"
    assert out["loginCall"]["credentials"] == "same-origin"
    assert out["headerStatusAfterLogin"] == "admin1 (admin)"
    assert out["headerBtnAfterLogin"] == "Sign Out"
    assert out["sidebarPillAfterLogin"] == "Signed in: admin1 (admin)"
    assert out["sidebarBtnAfterLogin"] == "Sign Out"
    assert out["modalClosedAfterLogin"] is True
    assert out["passwordCleared"] is True
    assert out["reviewerLockedValue"] == "admin1"
    assert out["logoutCall"]["method"] == "POST"
    assert out["logoutCall"]["credentials"] == "same-origin"
    assert out["headerStatusAfterLogout"] == "Public Demo"
    assert out["headerBtnAfterLogout"] == "Sign In"
    assert "Public Demo" in out["sidebarPillAfterLogout"]

