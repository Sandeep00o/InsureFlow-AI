"""Stage 1 performance tests: lazy section loading, deduplication, error/stale guards, and concurrency."""

import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import httpx
import pytest

from backend.tests.conftest import make_pdf_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_JS_PATH = REPO_ROOT / "frontend" / "js" / "app.js"
INDEX_HTML_PATH = REPO_ROOT / "frontend" / "index.html"
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"


def _run_frontend_harness(scenario_js: str) -> dict:
    """Execute actual frontend/js/app.js in Node with a minimal DOM & fetch mock."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js runtime not available for frontend JS execution tests.")

    harness = r"""
const fs = require("fs");
const vm = require("vm");

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) set.delete(c);
        else set.add(c);
      } else if (force) set.add(c);
      else set.delete(c);
    },
    contains: (c) => set.has(c),
  };
}

function makeEl(id, extra = {}) {
  return {
    id,
    value: "",
    textContent: "",
    innerHTML: "",
    disabled: false,
    files: [],
    dataset: {},
    className: "",
    classList: makeClassList(extra.classes || []),
    style: {},
    listeners: {},
    addEventListener(ev, fn) {
      this.listeners[ev] = this.listeners[ev] || [];
      this.listeners[ev].push(fn);
    },
    dispatchEvent(ev) {
      (this.listeners[ev.type] || []).forEach((fn) => fn(ev));
    },
    appendChild() {},
    remove() {},
    focus() {},
    reset() {},
    ...extra,
  };
}

const elements = new Map();
function getEl(id) {
  if (!elements.has(id)) {
    const hiddenByDefault = new Set([
      "section-error-banner",
      "section-loading-banner",
      "ai-warning-banner",
      "qa-result-card",
      "qa-error-state",
      "qa-loading-state",
      "auth-modal",
      "auth-login-error",
    ]);
    const extra = hiddenByDefault.has(id) ? { classes: ["hidden"] } : {};
    elements.set(id, makeEl(id, extra));
  }
  return elements.get(id);
}

// Pre-seed critical elements with expected defaults
getEl("knowledge-kind-select").value = "requirements";
getEl("analysis-topk-input").value = "5";
getEl("qa-brochures-select").value = "false";
getEl("qa-origin-select").value = "";
getEl("reviewer-name-input").value = "Reviewer";

const navButtons = [
  "dashboard", "qa", "documents", "analysis", "reviews", "reports",
  "sources", "library", "knowledge", "evaluation", "quality",
].map((sec) => makeEl(`nav-${sec}`, { dataset: { section: sec }, classes: sec === "dashboard" ? ["active"] : [] }));

const pageSections = [
  "dashboard", "qa", "documents", "analysis", "reviews", "reports",
  "sources", "library", "knowledge", "evaluation", "quality",
].map((sec) => makeEl(`section-${sec}`, { classes: sec === "dashboard" ? ["page-section", "active"] : ["page-section"] }));

const docListeners = {};
const documentObj = {
  getElementById: getEl,
  createElement: (tag) => makeEl(`created-${tag}`),
  querySelectorAll: (sel) => {
    if (sel === ".nav-item") return navButtons;
    if (sel === ".page-section") return pageSections;
    if (sel === ".qa-chip") return [];
    return [];
  },
  addEventListener: (ev, fn) => {
    docListeners[ev] = docListeners[ev] || [];
    docListeners[ev].push(fn);
  },
};

const fetchCalls = [];
let customFetchHandler = null;

function defaultPayload(url) {
  if (url === "/health") return { status: "ok", ai_configured: false, gemini_model: "gemini-2.5-flash", message: "Key missing" };
  if (url === "/api/dashboard/summary") return { total_documents: 1, requirements_extracted: 2, pending_approvals: 1, completed_workflows: 1, recent_activity: [] };
  if (url.startsWith("/api/knowledge/documents")) return { items: [], total: 0 };
  if (url === "/api/data-quality/summary") return { real_official_documents: 0, synthetic_documents: 0, duplicate_documents_detected: 0, failed_downloads: 0, failed_extraction_jobs: 0, documents_without_identifiable_dates: 0, unverified_extracted_requirements: 0, conflicting_policy_versions: 0, total_conflicts: 0, docs_without_dates: [], failed_jobs: [], conflicts: [] };
  if (url === "/api/evaluation/summary") return { dataset_cases: 52, has_runs: false, latest_run: null };
  if (url.startsWith("/api/evaluation/results")) return { items: [], total: 0 };
  if (url === "/api/documents") return { documents: [{ id: "doc-1", filename: "test.pdf", page_count: 2, file_size: 1024, ingestion_status: "uploaded", chunk_count: 0, metadata: {} }], total: 1 };
  if (url === "/api/analysis") return { analyses: [] };
  if (url.startsWith("/api/recommendations")) return { recommendations: [] };
  if (url === "/api/sources") return { sources: [] };
  if (url.startsWith("/api/knowledge/")) return { items: [], total: 0 };
  return {};
}

async function mockFetch(url, options = {}) {
  const method = String((options && options.method) || "GET").toUpperCase();
  fetchCalls.push({ url, method, credentials: options ? options.credentials : undefined });
  if (customFetchHandler) {
    const res = await customFetchHandler(url, options);
    if (res) return res;
  }
  const body = defaultPayload(url);
  return {
    ok: true,
    status: 200,
    headers: { get: () => "application/json" },
    json: async () => body,
  };
}

const code = fs.readFileSync(process.env.APP_JS_PATH, "utf8");
const scenarioBlock = [
  "async function __flushMicrotasks() { for (let i = 0; i < 12; i++) await Promise.resolve(); }",
  "(async () => {",
  "  await Promise.all((__docListeners['DOMContentLoaded'] || []).map((fn) => fn()));",
  "  await __flushMicrotasks();",
  "  const fn = async () => {",
  process.env.SCENARIO_JS,
  "  };",
  "  return await fn();",
  "})()",
].join("\n");
const runnerCode = code + "\n" + scenarioBlock;

const ctx = vm.createContext({
  console,
  document: documentObj,
  window: {},
  fetch: mockFetch,
  URLSearchParams,
  Event: class { constructor(type) { this.type = type; } },
  FormData: class { append() {} },
  setTimeout: () => 0,
  confirm: () => true,
  parseInt,
  Number,
  String,
  Boolean,
  Array,
  Object,
  Date,
  Math,
  JSON,
  Promise,
  Set,
  Map,
  Error,
  encodeURIComponent,
  __docListeners: docListeners,
  fetchCalls,
  getEl,
  setCustomFetchHandler: (fn) => { customFetchHandler = fn; },
  get customFetchHandler() { return customFetchHandler; },
  set customFetchHandler(fn) { customFetchHandler = fn; },
});
ctx.window = ctx;

vm.runInContext(runnerCode, ctx, { filename: "app.js" }).then(
  (out) => { console.log(JSON.stringify(out)); },
  (err) => { console.error(err && err.stack ? err.stack : String(err)); process.exit(1); }
);
"""

    env = os.environ.copy()
    env["APP_JS_PATH"] = str(APP_JS_PATH)
    env["SCENARIO_JS"] = scenario_js
    proc = subprocess.run(
        [node_bin, "-e", harness],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node harness failed ({proc.returncode}):\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
    return json.loads(proc.stdout.strip())


def test_stage1_initial_load_request_count_and_no_duplicates():
    """Initial DOMContentLoaded fetches only essential dashboard endpoints (5 calls) with zero duplicates."""
    out = _run_frontend_harness(
        """
        return {
          calls: fetchCalls.map((c) => `${c.method} ${c.url}`),
          loadedSections: Array.from(state.loadedSections),
          activeSection: state.activeSection,
        };
        """
    )
    calls = out["calls"]
    assert len(calls) == 5, f"Expected 5 initial calls, got {len(calls)}: {calls}"
    assert len(set(calls)) == 5, f"Duplicate initial calls found: {calls}"
    assert set(calls) == {
        "GET /health",
        "GET /api/dashboard/summary",
        "GET /api/knowledge/documents?limit=5",
        "GET /api/data-quality/summary",
        "GET /api/evaluation/summary",
    }
    assert out["loadedSections"] == ["dashboard"]
    assert out["activeSection"] == "dashboard"


def test_stage1_lazy_loading_cache_reuse_and_inflight_dedup():
    """Inactive sections load only when opened; shared resources reuse cache; concurrent GETs deduplicate."""
    out = _run_frontend_harness(
        """
        const afterInitCount = fetchCalls.length;

        // 1. Opening quality reuses cached /api/data-quality/summary from dashboard (0 new network calls)
        await switchSection("quality");
        const afterQualityCalls = fetchCalls.slice(afterInitCount).map((c) => c.url);

        // 2. Opening evaluation reuses cached /api/evaluation/summary -> fetches only results (1 call)
        const preEval = fetchCalls.length;
        await switchSection("evaluation");
        const afterEvalCalls = fetchCalls.slice(preEval).map((c) => c.url);

        // 3. Opening qa marks qa loaded without duplicate /health call
        const preQa = fetchCalls.length;
        await switchSection("qa");
        const afterQaCalls = fetchCalls.slice(preQa).map((c) => c.url);

        // 4. Opening documents loads /api/documents once; revisiting documents issues 0 calls
        const preDocs = fetchCalls.length;
        await switchSection("documents");
        const firstDocsCalls = fetchCalls.slice(preDocs).map((c) => c.url);
        await switchSection("dashboard");
        await switchSection("documents");
        const revisitDocsCalls = fetchCalls.slice(preDocs).map((c) => c.url);

        // 5. Concurrent identical GET calls deduplicate to 1 network request
        const preDedup = fetchCalls.length;
        await Promise.all([apiFetch("/api/sources"), apiFetch("/api/sources"), apiFetch("/api/sources")]);
        const dedupCalls = fetchCalls.slice(preDedup).map((c) => c.url);

        return {
          afterQualityCalls,
          afterEvalCalls,
          afterQaCalls,
          firstDocsCalls,
          revisitDocsCalls,
          dedupCalls,
          loadedSections: Array.from(state.loadedSections),
        };
        """
    )
    assert out["afterQualityCalls"] == []
    assert out["afterEvalCalls"] == ["/api/evaluation/results?limit=100"]
    assert out["afterQaCalls"] == []
    assert out["firstDocsCalls"] == ["/api/documents"]
    assert out["revisitDocsCalls"] == ["/api/documents"]
    assert out["dedupCalls"] == ["/api/sources"]
    assert {"dashboard", "quality", "evaluation", "qa", "documents"}.issubset(set(out["loadedSections"]))


def test_stage1_targeted_mutation_refresh_and_manual_refresh_all():
    """Mutations refresh only active affected section; manual Refresh Data refreshes all without duplicates."""
    out = _run_frontend_harness(
        """
        await switchSection("documents");
        const beforeIngest = fetchCalls.length;
        await window.ingestDocument("doc-1");
        const ingestCalls = fetchCalls.slice(beforeIngest).map((c) => `${c.method} ${c.url}`);
        const dirtyAfterIngest = Array.from(state.dirtySections);

        // Switching to previously dirty dashboard now fetches fresh dashboard data
        const beforeDashSwitch = fetchCalls.length;
        await switchSection("dashboard");
        const dashSwitchCalls = fetchCalls.slice(beforeDashSwitch).map((c) => c.url);

        // Manual refreshAll preserves full refresh without duplicate evaluation/quality summary requests
        const beforeRefreshAll = fetchCalls.length;
        await refreshAll();
        const refreshAllCalls = fetchCalls.slice(beforeRefreshAll).map((c) => c.url);

        return { ingestCalls, dirtyAfterIngest, dashSwitchCalls, refreshAllCalls };
        """
    )
    assert out["ingestCalls"] == ["POST /api/documents/doc-1/ingest", "GET /api/documents"]
    assert set(out["dirtyAfterIngest"]) == {"analysis", "dashboard"}
    assert set(out["dashSwitchCalls"]) == {
        "/api/dashboard/summary",
        "/api/knowledge/documents?limit=5",
        "/api/data-quality/summary",
        "/api/evaluation/summary",
    }
    # Manual Refresh Data must have zero duplicate GET URLs
    assert len(out["refreshAllCalls"]) == len(set(out["refreshAllCalls"])), out["refreshAllCalls"]
    assert "/api/sources" in out["refreshAllCalls"]
    assert "/api/recommendations" in out["refreshAllCalls"]
    assert "/api/evaluation/results?limit=100" in out["refreshAllCalls"]


def test_stage1_error_state_and_out_of_order_response_protection():
    """Failed section load surfaces error banner & stays unload-marked; slower stale response cannot overwrite newer UI."""
    out = _run_frontend_harness(
        """
        // 1. Simulate HTTP 500 on /api/sources
        customFetchHandler = async (url) => {
          if (url === "/api/sources") {
            return {
              ok: false,
              status: 500,
              headers: { get: () => "application/json" },
              json: async () => ({ detail: "Upstream registry unavailable" }),
            };
          }
          return null;
        };
        await switchSection("sources");
        const errorBannerHidden = getEl("section-error-banner").classList.contains("hidden");
        const errorText = getEl("section-error-text").textContent;
        const sourcesLoadedAfterFail = state.loadedSections.has("sources");

        // 2. Simulate out-of-order responses on loadAnalysisDetail
        let releaseSlow;
        const slowBarrier = new Promise((res) => { releaseSlow = res; });
        customFetchHandler = async (url) => {
          if (url === "/api/analysis/slow-id") {
            await slowBarrier;
            return {
              ok: true, status: 200, headers: { get: () => "application/json" },
              json: async () => ({ id: "slow-id", document_id: "doc-slow", status: "stale_status", execution_log: [], missing_information: [] }),
            };
          }
          if (url === "/api/analysis/slow-id/requirements") {
            await slowBarrier;
            return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => [] };
          }
          if (url === "/api/analysis/fast-id") {
            return {
              ok: true, status: 200, headers: { get: () => "application/json" },
              json: async () => ({ id: "fast-id", document_id: "doc-fast", status: "completed", execution_log: [], missing_information: [] }),
            };
          }
          if (url === "/api/analysis/fast-id/requirements") {
            return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => [{ requirement_code: "REQ-1", category: "Coverage", priority: "high", source_page: 1, validation_status: "valid", description: "Fast req", supporting_evidence: "Fast ev", validation_notes: "" }] };
          }
          return null;
        };

        const pSlow = loadAnalysisDetail("slow-id");
        const pFast = loadAnalysisDetail("fast-id");
        await pFast;
        const docAfterFast = getEl("analysis-doc-select").value;
        releaseSlow();
        await pSlow;
        const docAfterSlowResolves = getEl("analysis-doc-select").value;

        return {
          errorBannerHidden,
          errorText,
          sourcesLoadedAfterFail,
          docAfterFast,
          docAfterSlowResolves,
        };
        """
    )
    assert out["errorBannerHidden"] is False
    assert "Upstream registry unavailable" in out["errorText"]
    assert out["sourcesLoadedAfterFail"] is False
    assert out["docAfterFast"] == "doc-fast"
    assert out["docAfterSlowResolves"] == "doc-fast"


def test_stage1_concurrent_initial_dashboard_loads_and_workflows(test_env):
    """5 simultaneous initial dashboard visitors against live Uvicorn (--limit-concurrency 25) incur zero 503s."""
    dockerfile_text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert "--limit-concurrency 25" in dockerfile_text

    # Verify index.html & app.js serve cleanly and existing Grounded Q&A + document upload workflows work
    client = test_env["client"]
    assert "--limit-concurrency" in dockerfile_text
    assert 'id="section-loading-banner"' in INDEX_HTML_PATH.read_text(encoding="utf-8")

    # Document upload + Grounded Q&A workflow sanity check
    pdf = make_pdf_bytes(["Section 2 Waiting Period: Cataract surgery waiting period is 24 months."])
    up = client.post("/api/documents/upload", files={"file": ("stage1_cataract.pdf", pdf, "application/pdf")})
    assert up.status_code == 201
    doc_id = up.json()["id"]
    assert client.post(f"/api/documents/{doc_id}/ingest").status_code == 200
    ans = client.post("/api/knowledge/answer", json={"question": "What is the waiting period for cataract surgery?"})
    assert ans.status_code == 200
    assert len(ans.json()["supporting_evidence"]) >= 1

    # Spawn live Uvicorn with Dockerfile concurrency setting on isolated temp paths
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ.copy()
        env["DATABASE_URL"] = f"sqlite:///{Path(tmp) / 'conc.db'}"
        env["CHROMA_PATH"] = str(Path(tmp) / "chroma")
        env["UPLOAD_DIR"] = str(Path(tmp) / "uploads")
        env["KNOWLEDGE_DIR"] = str(Path(tmp) / "knowledge")

        port = 18925
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--limit-concurrency",
                "25",
                "--log-level",
                "warning",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.perf_counter() + 15.0
            while time.perf_counter() < deadline:
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0).status_code == 200:
                        break
                except Exception:
                    if proc.poll() is not None:
                        raise RuntimeError(proc.stderr.read().decode())
                    time.sleep(0.05)
            else:
                raise RuntimeError("Uvicorn test server failed to become ready within 15s")

            dash_paths = [
                "/api/dashboard/summary",
                "/api/knowledge/documents?limit=5",
                "/api/data-quality/summary",
                "/api/evaluation/summary",
            ]

            def load_visitor(_idx: int) -> list[int]:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10.0) as c:
                    h = c.get("/health").status_code
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        codes = list(ex.map(lambda p: c.get(p).status_code, dash_paths))
                    return [h] + codes

            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                all_codes = [code for sub in pool.map(load_visitor, range(5)) for code in sub]

            assert len(all_codes) == 25
            assert all(code == 200 for code in all_codes), f"Unexpected HTTP statuses: {all_codes}"
        finally:
            proc.terminate()
            proc.wait(timeout=5)
