/* InsureFlow AI Frontend Controller */

const state = {
  activeSection: "dashboard",
  documents: [],
  analyses: [],
  currentAnalysisId: null,
  currentTestCases: [],
  loadedSections: new Set(),
  dirtySections: new Set(),
  dirtyResources: new Set(),
  sectionErrors: {},
  loadingSections: new Set(),
  resources: {},
  inflightRequests: new Map(),
  requestTokens: {},
};

function nextRequestToken(scope) {
  const next = (state.requestTokens[scope] || 0) + 1;
  state.requestTokens[scope] = next;
  return next;
}

function isLatestToken(scope, token) {
  return state.requestTokens[scope] === token;
}

function setSectionLoading(sectionId, isLoading, label = "Loading section data...") {
  if (isLoading) state.loadingSections.add(sectionId);
  else state.loadingSections.delete(sectionId);

  if (sectionId !== state.activeSection) return;
  const bar = document.getElementById("section-loading-banner");
  const textEl = document.getElementById("section-loading-text");
  if (!bar) return;
  if (isLoading) {
    if (textEl) textEl.textContent = label;
    bar.classList.remove("hidden");
  } else {
    bar.classList.add("hidden");
  }
}

function clearSectionError(sectionId) {
  delete state.sectionErrors[sectionId];
  if (sectionId !== state.activeSection) return;
  const errBar = document.getElementById("section-error-banner");
  if (errBar) errBar.classList.add("hidden");
}

function setSectionError(sectionId, message) {
  state.sectionErrors[sectionId] = message;
  if (sectionId !== state.activeSection) return;
  const errBar = document.getElementById("section-error-banner");
  const errText = document.getElementById("section-error-text");
  const retryBtn = document.getElementById("section-retry-btn");
  if (!errBar || !errText) return;
  errText.textContent = `Unable to load ${sectionId} data: ${message}`;
  errBar.classList.remove("hidden");
  if (retryBtn) {
    retryBtn.onclick = () => {
      state.dirtySections.add(sectionId);
      ensureSectionLoaded(sectionId, { force: true });
    };
  }
}

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function showToast(message, isError = false) {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

async function apiFetch(url, options = {}) {
  const method = String(options.method || "GET").toUpperCase();
  const canDedup = method === "GET" && !options.signal && !options.skipDedup;
  if (canDedup && state.inflightRequests.has(url)) {
    return state.inflightRequests.get(url);
  }

  const reqPromise = (async () => {
    const response = await fetch(url, { credentials: "same-origin", ...options });
    const contentType = response.headers.get("content-type") || "";
    const data = contentType.includes("application/json") ? await response.json() : null;
    if (!response.ok) {
      const msg = (data && data.detail) || `Request failed (${response.status})`;
      if (response.status === 401 && url !== "/api/auth/login") {
        updateAuthUI(null);
        openAuthModal(msg);
      }
      throw new Error(msg);
    }
    return data;
  })();

  if (!canDedup) {
    return reqPromise;
  }

  state.inflightRequests.set(url, reqPromise);
  try {
    return await reqPromise;
  } finally {
    if (state.inflightRequests.get(url) === reqPromise) {
      state.inflightRequests.delete(url);
    }
  }
}

async function fetchResource(key, url, { force = false } = {}) {
  if (!force && !state.dirtyResources.has(key) && state.resources[key] !== undefined) {
    return state.resources[key];
  }
  const data = await apiFetch(url);
  state.resources[key] = data;
  state.dirtyResources.delete(key);
  return data;
}

function statusBadge(status) {
  const s = String(status || "").toLowerCase();
  let cls = "badge-neutral";
  if (["valid", "approved", "completed", "ingested", "verified", "verified_grounded", "grounded", "real_official"].includes(s)) cls = "badge-success";
  else if (["pending", "awaiting_approval", "needs_clarification", "awaiting_clarification", "uploaded", "unverified", "unverified_source", "unverified_evidence", "grounded_with_warnings"].includes(s)) cls = "badge-warning";
  else if (["rejected", "failed", "conflicting", "conflicting_evidence", "incomplete", "unsupported_claim", "insufficient_evidence"].includes(s)) cls = "badge-danger";
  else if (["running", "synthetic", "version_comparison", "related_documents"].includes(s)) cls = "badge-info";
  return `<span class="badge ${cls}">${escapeHtml(status)}</span>`;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

function formatDate(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? escapeHtml(iso) : d.toLocaleString();
}

async function switchSection(sectionId) {
  state.activeSection = sectionId;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.section === sectionId);
  });
  document.querySelectorAll(".page-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `section-${sectionId}`);
  });
  const titles = {
    dashboard: ["Dashboard", "Live overview of documents, requirements, approvals, and workflow runs"],
    documents: ["Document Management", "Upload, validate, and ingest insurance specification PDFs into ChromaDB"],
    analysis: ["AI Analysis", "LangGraph orchestration, semantic retrieval, and deterministic requirement validation"],
    reviews: ["Recommendation Review", "Human-in-the-loop governance for AI-generated policy configurations"],
    reports: ["Reports & Audit", "Final auditable reports, QA test suites, and compliance history"],
    sources: ["Knowledge Sources", "Official regulatory and insurer source registry with allowlist & SSRF controls"],
    library: ["Document Library", "Acquired and classified insurance knowledge base with provenance metadata"],
    knowledge: ["Extracted Knowledge", "Structured requirements, coverages, exclusions, regulations, and verification"],
    qa: ["Grounded Q&A", "Evidence-grounded question answering with independent claim verification"],
    evaluation: ["Evaluation Dashboard", "Reproducible retrieval and extraction benchmark metrics"],
    quality: ["Data Quality Dashboard", "Duplicates, failed jobs, missing dates, unverified records, and conflicts"],
  };
  const [title, sub] = titles[sectionId] || ["InsureFlow AI", ""];
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;

  setSectionLoading(sectionId, state.loadingSections.has(sectionId));
  if (state.sectionErrors[sectionId]) {
    setSectionError(sectionId, state.sectionErrors[sectionId]);
  } else {
    clearSectionError(sectionId);
  }

  return ensureSectionLoaded(sectionId);
}

async function ensureSectionLoaded(sectionId, { force = false } = {}) {
  const isDirty = state.dirtySections.has(sectionId);
  if (!force && !isDirty && state.loadedSections.has(sectionId)) {
    return;
  }
  return loadSectionData(sectionId, { force: force || isDirty });
}

async function loadSectionData(sectionId, { force = false } = {}) {
  const labels = {
    dashboard: "Loading dashboard overview...",
    documents: "Loading uploaded documents...",
    analysis: "Loading analysis workspace...",
    reviews: "Loading recommendation review queue...",
    reports: "Loading reports and audit options...",
    sources: "Loading official source registry...",
    library: "Loading document library...",
    knowledge: "Loading extracted knowledge...",
    qa: "Preparing Grounded Q&A workspace...",
    evaluation: "Loading benchmark evaluation results...",
    quality: "Loading data quality diagnostics...",
  };
  setSectionLoading(sectionId, true, labels[sectionId] || "Loading section data...");
  clearSectionError(sectionId);
  try {
    let ok = true;
    switch (sectionId) {
      case "dashboard": {
        const res = await Promise.all([
          loadDashboard({ force }),
          loadDashboardSnapshots({ force }),
        ]);
        ok = res.every(Boolean);
        break;
      }
      case "documents":
        ok = await loadDocuments({ force });
        break;
      case "analysis": {
        const res = await Promise.all([
          loadDocuments({ force }),
          loadAnalysesList({ force }),
        ]);
        ok = res.every(Boolean);
        break;
      }
      case "reviews":
        ok = await loadRecommendationsQueue({ force });
        break;
      case "reports":
        ok = await loadAnalysesList({ force });
        break;
      case "sources":
        ok = await loadSources({ force });
        break;
      case "library":
        ok = await loadLibrary({ force });
        break;
      case "knowledge":
        ok = await loadExtractedKnowledge({ force });
        break;
      case "evaluation":
        ok = await loadEvaluation({ force });
        break;
      case "quality":
        ok = await loadDataQuality({ force });
        break;
      case "qa": {
        if (!state.resources.health) {
          await loadHealth({ force: false });
        }
        const lookupVal = document.getElementById("qa-lookup-id-input")?.value.trim();
        if (lookupVal && document.getElementById("qa-result-card")?.classList.contains("hidden")) {
          await loadGroundedAnswerById();
        }
        ok = true;
        break;
      }
      default:
        ok = true;
    }
    if (ok) {
      state.loadedSections.add(sectionId);
      state.dirtySections.delete(sectionId);
    }
  } finally {
    setSectionLoading(sectionId, false);
  }
}

async function invalidateAfterMutation({ resources = [], sections = [], reloadActive = true } = {}) {
  resources.forEach((key) => {
    delete state.resources[key];
    state.dirtyResources.add(key);
  });
  sections.forEach((sec) => state.dirtySections.add(sec));
  if (reloadActive && state.dirtySections.has(state.activeSection)) {
    await ensureSectionLoaded(state.activeSection, { force: true });
  }
}

function updateAuthUI(user) {
  state.currentUser = user || null;
  const pill = document.getElementById("auth-session-pill");
  const toggleBtn = document.getElementById("auth-toggle-btn");
  const headerStatus = document.getElementById("header-auth-status");
  const headerBtn = document.getElementById("header-auth-btn");
  const reviewerInput = document.getElementById("reviewer-name-input");

  if (user && user.username) {
    if (pill) {
      pill.textContent = `Signed in: ${user.username} (${user.role})`;
      pill.className = "health-pill health-ok";
    }
    if (toggleBtn) toggleBtn.textContent = "Sign Out";
    if (headerStatus) {
      headerStatus.textContent = `${user.username} (${user.role})`;
      headerStatus.className = "badge badge-success";
    }
    if (headerBtn) headerBtn.textContent = "Sign Out";
    if (reviewerInput) {
      reviewerInput.value = user.username;
      reviewerInput.readOnly = true;
      reviewerInput.title = "Reviewer identity is enforced server-side from your authenticated session.";
    }
  } else {
    if (pill) {
      pill.textContent = "Public Demo (Read-Only + Q&A)";
      pill.className = "health-pill health-unknown";
    }
    if (toggleBtn) toggleBtn.textContent = "Reviewer / Admin Sign In";
    if (headerStatus) {
      headerStatus.textContent = "Public Demo";
      headerStatus.className = "badge badge-neutral";
    }
    if (headerBtn) headerBtn.textContent = "Sign In";
    if (reviewerInput) {
      reviewerInput.readOnly = false;
      reviewerInput.title = "";
    }
  }
}

function openAuthModal(prefillError = "") {
  const modal = document.getElementById("auth-modal");
  const errEl = document.getElementById("auth-login-error");
  if (!modal) return;
  if (errEl) {
    if (prefillError) {
      errEl.textContent = prefillError;
      errEl.classList.remove("hidden");
    } else {
      errEl.classList.add("hidden");
      errEl.textContent = "";
    }
  }
  modal.classList.remove("hidden");
  document.getElementById("auth-username-input")?.focus();
}

function closeAuthModal() {
  const modal = document.getElementById("auth-modal");
  const pwEl = document.getElementById("auth-password-input");
  if (pwEl) pwEl.value = "";
  if (modal) modal.classList.add("hidden");
}

async function handleLogout() {
  try {
    await apiFetch("/api/auth/logout", { method: "POST" });
  } catch (err) {
    // Clear UI session state even if session already expired
  }
  updateAuthUI(null);
  delete state.resources.health;
  state.dirtyResources.add("health");
  showToast("Signed out cleanly.");
}

async function loadHealth({ force = false } = {}) {
  const token = nextRequestToken("health");
  const pill = document.getElementById("health-indicator");
  const banner = document.getElementById("ai-warning-banner");
  const evalLiveBadge = document.getElementById("eval-live-status-badge");
  const docsLink = document.getElementById("swagger-docs-link");
  try {
    const data = await fetchResource("health", "/health", { force });
    if (!isLatestToken("health", token)) return false;
    updateAuthUI(data.auth_user || null);
    if (docsLink) {
      docsLink.classList.toggle("hidden", data.docs_enabled === false);
    }
    if (data.ai_configured) {
      pill.textContent = `AI Ready (${data.gemini_model})`;
      pill.className = "health-pill health-ok";
      banner.classList.add("hidden");
      if (evalLiveBadge) {
        evalLiveBadge.textContent = `Configured (${data.gemini_model})`;
        evalLiveBadge.className = "badge badge-success";
      }
    } else {
      pill.textContent = "AI Key Missing";
      pill.className = "health-pill health-warn";
      banner.textContent = data.message;
      banner.classList.remove("hidden");
      if (evalLiveBadge) {
        evalLiveBadge.textContent = "Requires GEMINI_API_KEY";
        evalLiveBadge.className = "badge badge-warning";
      }
    }
    return true;
  } catch (err) {
    if (isLatestToken("health", token)) {
      pill.textContent = "Backend Unreachable";
      pill.className = "health-pill health-unknown";
    }
    return false;
  }
}

async function loadDashboardSnapshots({ force = false } = {}) {
  const docsEl = document.getElementById("dashboard-docs-snapshot");
  const kbEl = document.getElementById("dashboard-kb-snapshot");
  if (!docsEl || !kbEl) return true;

  const token = nextRequestToken("dashboardSnapshots");
  try {
    const [kDocs, dq, evalSum] = await Promise.all([
      fetchResource("knowledgePreview", "/api/knowledge/documents?limit=5", { force }),
      fetchResource("dataQuality", "/api/data-quality/summary", { force }),
      fetchResource("evaluationSummary", "/api/evaluation/summary", { force }),
    ]);
    if (!isLatestToken("dashboardSnapshots", token)) return true;

    const items = kDocs.items || [];
    docsEl.innerHTML = items.length
      ? items
          .map(
            (d) => `
          <div class="timeline-item">
            <div class="rec-card-header" style="margin-bottom:4px;">
              <strong>${escapeHtml(d.title || d.filename)}</strong>
              <div>${statusBadge(d.data_origin)} ${statusBadge(d.processing_status)}</div>
            </div>
            <div class="muted">${escapeHtml(d.document_type)} &middot; ${escapeHtml(d.insurer_name)} &middot; ${escapeHtml(d.chunk_count)} chunks</div>
          </div>`
          )
          .join("")
      : `<p class="muted">No knowledge documents indexed yet.</p>`;

    const evalSummaryLine =
      evalSum.has_runs && evalSum.latest_run
        ? `${evalSum.latest_run.metrics.passed_cases}/${evalSum.latest_run.metrics.total_cases} passed (Recall@K ${(evalSum.latest_run.metrics.retrieval_recall_at_k * 100).toFixed(1)}%)`
        : "Not yet evaluated in this database";

    kbEl.innerHTML = `
      <div class="timeline-item">
        <div class="rec-card-header" style="margin-bottom:4px;">
          <strong>Knowledge Provenance</strong>
          <span class="badge badge-info">${escapeHtml(dq.real_official_documents)} real / ${escapeHtml(dq.synthetic_documents)} synthetic</span>
        </div>
        <div class="muted">Unverified extracted records: ${escapeHtml(dq.unverified_extracted_requirements)} &middot; Missing dates: ${escapeHtml(dq.documents_without_identifiable_dates)}</div>
      </div>
      <div class="timeline-item">
        <div class="rec-card-header" style="margin-bottom:4px;">
          <strong>Conflict &amp; Version Monitoring</strong>
          ${statusBadge(dq.total_conflicts > 0 ? "grounded_with_warnings" : "completed")}
        </div>
        <div class="muted">Version conflicts: ${escapeHtml(dq.conflicting_policy_versions)} &middot; Total detected: ${escapeHtml(dq.total_conflicts)}</div>
      </div>
      <div class="timeline-item">
        <div class="rec-card-header" style="margin-bottom:4px;">
          <strong>Latest Retrieval Benchmark (52 Cases)</strong>
          <span class="badge badge-neutral">Hybrid RRF</span>
        </div>
        <div class="muted">${escapeHtml(evalSummaryLine)}</div>
      </div>
    `;
    return true;
  } catch (err) {
    if (!isLatestToken("dashboardSnapshots", token)) return true;
    docsEl.innerHTML = `<p class="muted">Unable to load document status.</p>`;
    kbEl.innerHTML = `<p class="muted">Unable to load knowledge status.</p>`;
    setSectionError("dashboard", err.message);
    return false;
  }
}

async function loadDashboard({ force = false } = {}) {
  const token = nextRequestToken("dashboard");
  try {
    const data = await fetchResource("dashboardSummary", "/api/dashboard/summary", { force });
    if (!isLatestToken("dashboard", token)) return true;
    document.getElementById("kpi-documents").textContent = data.total_documents;
    document.getElementById("kpi-requirements").textContent = data.requirements_extracted;
    document.getElementById("kpi-pending").textContent = data.pending_approvals;
    document.getElementById("kpi-completed").textContent = data.completed_workflows;

    const tbody = document.getElementById("dashboard-activity-body");
    if (!data.recent_activity.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No activity recorded yet.</td></tr>`;
      return true;
    }
    tbody.innerHTML = data.recent_activity
      .map(
        (ev) => `
      <tr>
        <td>${formatDate(ev.created_at)}</td>
        <td>${statusBadge(ev.event_type)}</td>
        <td>${escapeHtml(ev.entity_type)} <code>${escapeHtml(ev.entity_id.slice(0, 8))}</code></td>
        <td>${escapeHtml(ev.actor)}</td>
        <td class="muted">${escapeHtml(JSON.stringify(ev.details))}</td>
      </tr>`
      )
      .join("");
    return true;
  } catch (err) {
    if (!isLatestToken("dashboard", token)) return true;
    setSectionError("dashboard", err.message);
    showToast(err.message, true);
    return false;
  }
}

async function loadDocuments({ force = false } = {}) {
  const token = nextRequestToken("documents");
  try {
    const data = await fetchResource("documents", "/api/documents", { force });
    if (!isLatestToken("documents", token)) return true;
    state.documents = data.documents || [];
    document.getElementById("documents-count-badge").textContent = `${state.documents.length} document(s)`;

    const tbody = document.getElementById("documents-table-body");
    const docSelect = document.getElementById("analysis-doc-select");

    if (!state.documents.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No documents uploaded yet.</td></tr>`;
      docSelect.innerHTML = `<option value="">-- Select a document --</option>`;
      return true;
    }

    tbody.innerHTML = state.documents
      .map((doc) => {
        const title = doc.metadata?.title ? `Title: ${doc.metadata.title}` : "No PDF title";
        return `
        <tr>
          <td><strong>${escapeHtml(doc.filename)}</strong><br><span class="muted">${escapeHtml(doc.id.slice(0, 8))}</span></td>
          <td>${escapeHtml(doc.page_count)}</td>
          <td>${formatBytes(doc.file_size)}</td>
          <td>${statusBadge(doc.ingestion_status)}</td>
          <td>${escapeHtml(doc.chunk_count)}</td>
          <td class="muted">${escapeHtml(title)}</td>
          <td>
            <button class="btn btn-secondary btn-sm" onclick="ingestDocument('${escapeHtml(doc.id)}')">Ingest</button>
            <button class="btn btn-primary btn-sm" onclick="quickAnalyze('${escapeHtml(doc.id)}')">Analyze</button>
            <button class="btn btn-danger btn-sm" onclick="deleteDocument('${escapeHtml(doc.id)}')">Delete</button>
          </td>
        </tr>`;
      })
      .join("");

    const prevDoc = docSelect.value;
    docSelect.innerHTML =
      `<option value="">-- Select a document --</option>` +
      state.documents
        .map((d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.filename)} (${escapeHtml(d.ingestion_status)})</option>`)
        .join("");
    if (prevDoc) docSelect.value = prevDoc;
    return true;
  } catch (err) {
    if (!isLatestToken("documents", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

async function loadAnalysesList({ force = false } = {}) {
  const token = nextRequestToken("analyses");
  try {
    const data = await fetchResource("analyses", "/api/analysis", { force });
    if (!isLatestToken("analyses", token)) return true;
    state.analyses = data.analyses || [];
    const options =
      `<option value="">-- Select analysis --</option>` +
      state.analyses
        .map(
          (a) =>
            `<option value="${escapeHtml(a.id)}">${escapeHtml(a.document_filename)} &middot; ${escapeHtml(a.status)} (${escapeHtml(a.id.slice(0, 8))})</option>`
        )
        .join("");

    const histSelect = document.getElementById("analysis-history-select");
    const repSelect = document.getElementById("report-analysis-select");
    histSelect.innerHTML = options;
    repSelect.innerHTML = options;
    if (state.currentAnalysisId) {
      histSelect.value = state.currentAnalysisId;
      repSelect.value = state.currentAnalysisId;
    }
    return true;
  } catch (err) {
    if (!isLatestToken("analyses", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

window.ingestDocument = async function (docId) {
  try {
    const res = await apiFetch(`/api/documents/${docId}/ingest`, { method: "POST" });
    showToast(res.message);
    await invalidateAfterMutation({
      resources: ["documents", "dashboardSummary"],
      sections: ["documents", "analysis", "dashboard"],
    });
  } catch (err) {
    showToast(err.message, true);
  }
};

window.deleteDocument = async function (docId) {
  if (!confirm("Delete this document, its vector chunks, and linked analyses?")) return;
  try {
    await apiFetch(`/api/documents/${docId}`, { method: "DELETE" });
    state.currentAnalysisId = null;
    showToast("Document deleted.");
    await invalidateAfterMutation({
      resources: ["documents", "analyses", "dashboardSummary"],
      sections: ["documents", "analysis", "reviews", "reports", "dashboard"],
    });
  } catch (err) {
    showToast(err.message, true);
  }
};

window.quickAnalyze = async function (docId) {
  await switchSection("analysis");
  document.getElementById("analysis-doc-select").value = docId;
  await runAnalysisForDoc(docId);
};

async function runAnalysisForDoc(docId) {
  if (!docId) {
    showToast("Please select a document first.", true);
    return;
  }
  const btn = document.getElementById("run-analysis-btn");
  const topK = parseInt(document.getElementById("analysis-topk-input").value || "5", 10);
  btn.disabled = true;
  btn.textContent = "Running LangGraph...";
  try {
    const analysis = await apiFetch(`/api/analysis/${docId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ top_k: topK }),
    });
    state.currentAnalysisId = analysis.id;
    showToast(`Analysis finished with status: ${analysis.status}`);
    await invalidateAfterMutation({
      resources: ["analyses", "documents", "dashboardSummary"],
      sections: ["analysis", "reviews", "reports", "dashboard", "documents"],
    });
    await loadAnalysisDetail(analysis.id);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Start AI Analysis";
  }
}

async function loadAnalysisDetail(analysisId) {
  if (!analysisId) return;
  const token = nextRequestToken("analysisDetail");
  state.currentAnalysisId = analysisId;
  try {
    const [analysis, reqs] = await Promise.all([
      apiFetch(`/api/analysis/${analysisId}`),
      apiFetch(`/api/analysis/${analysisId}/requirements`),
    ]);
    if (!isLatestToken("analysisDetail", token)) return;

    document.getElementById("analysis-doc-select").value = analysis.document_id;
    document.getElementById("analysis-status-badge").outerHTML =
      `<span id="analysis-status-badge">${statusBadge(analysis.status)}</span>`;

    const logList = document.getElementById("workflow-log-list");
    if (!analysis.execution_log.length) {
      logList.innerHTML = `<p class="muted">No execution events.</p>`;
    } else {
      logList.innerHTML = analysis.execution_log
        .map(
          (entry) => `
        <div class="timeline-item">
          <div class="rec-card-header">
            <strong>${escapeHtml(entry.node)}</strong>
            ${statusBadge(entry.status)}
          </div>
          <div>${escapeHtml(entry.message)}</div>
          <div class="muted">${formatDate(entry.timestamp)}</div>
        </div>`
        )
        .join("");
    }

    const missingDiv = document.getElementById("missing-info-container");
    if (!analysis.missing_information.length) {
      missingDiv.innerHTML = `<p class="muted">All extracted requirements passed deterministic validation checks.</p>`;
    } else {
      missingDiv.innerHTML = analysis.missing_information
        .map((m) => {
          if (m.type === "conflict") {
            return `<div class="timeline-item"><strong>Conflict (${escapeHtml((m.requirement_ids || []).join(", "))}):</strong> ${escapeHtml(m.reason)}</div>`;
          }
          return `<div class="timeline-item"><strong>${escapeHtml(m.requirement_id)}</strong> ${statusBadge(m.status)} &mdash; ${escapeHtml((m.issues || []).join("; "))}</div>`;
        })
        .join("");
    }

    document.getElementById("req-count-badge").textContent = `${reqs.length} requirements`;
    const tbody = document.getElementById("requirements-table-body");
    if (!reqs.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No requirements extracted.</td></tr>`;
    } else {
      tbody.innerHTML = reqs
        .map(
          (r) => `
        <tr>
          <td><strong>${escapeHtml(r.requirement_code)}</strong></td>
          <td>${escapeHtml(r.category)}</td>
          <td>${statusBadge(r.priority)}</td>
          <td>p.${escapeHtml(r.source_page)}</td>
          <td>${statusBadge(r.validation_status)}</td>
          <td>
            <div>${escapeHtml(r.description)}</div>
            <div class="evidence-quote">${escapeHtml(r.supporting_evidence)}</div>
            ${r.validation_notes ? `<div class="muted">${escapeHtml(r.validation_notes)}</div>` : ""}
          </td>
        </tr>`
        )
        .join("");
    }
  } catch (err) {
    showToast(err.message, true);
  }
}

async function runRagSearch() {
  const docId = document.getElementById("analysis-doc-select").value;
  const query = document.getElementById("rag-search-input").value.trim();
  const topK = parseInt(document.getElementById("analysis-topk-input").value || "5", 10);
  if (!docId || !query) {
    showToast("Select a document and enter a search query.", true);
    return;
  }
  try {
    const data = await apiFetch(
      `/api/documents/${docId}/search?query=${encodeURIComponent(query)}&top_k=${topK}`
    );
    const list = document.getElementById("rag-results-list");
    if (!data.results.length) {
      list.innerHTML = `<p class="muted">No matching chunks found. Ensure document is ingested.</p>`;
      return;
    }
    list.innerHTML = data.results
      .map(
        (c) => `
      <div class="evidence-item">
        <div class="rec-card-header">
          <strong>${escapeHtml(c.filename)} &middot; Page ${escapeHtml(c.page_number)}</strong>
          <span class="badge badge-info">Score ${escapeHtml(c.relevance_score)}</span>
        </div>
        <div>${escapeHtml(c.text)}</div>
      </div>`
      )
      .join("");
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadRecommendationsQueue({ force = false } = {}) {
  const token = nextRequestToken("reviews");
  const filter = document.getElementById("review-filter-select").value;
  const container = document.getElementById("recommendations-list");
  try {
    const url = filter ? `/api/recommendations?status=${encodeURIComponent(filter)}` : "/api/recommendations";
    const data = force
      ? await apiFetch(url, { skipDedup: false })
      : await apiFetch(url);
    if (!isLatestToken("reviews", token)) return true;
    const recs = data.recommendations || [];
    if (!recs.length) {
      container.innerHTML = `<p class="muted">No recommendations match this filter.</p>`;
      return;
    }

    container.innerHTML = recs
      .map((rec) => {
        const refs = (rec.source_references || [])
          .map((sr) => `${escapeHtml(sr.filename)} (p.${escapeHtml(sr.page_number)}, score ${escapeHtml(sr.relevance_score)})`)
          .join(" | ");
        const isPending = rec.approval_status === "pending";
        return `
        <div class="rec-card">
          <div class="rec-card-header">
            <div class="rec-meta">
              <strong>${escapeHtml(rec.requirement_code)}</strong>
              <span class="muted">${escapeHtml(rec.document_filename || "")}</span>
              ${statusBadge(rec.approval_status)}
              ${statusBadge(rec.validation_status)}
              <span class="badge badge-info">Confidence: ${(rec.confidence_indicator * 100).toFixed(0)}%</span>
            </div>
          </div>
          <div class="rec-disclaimer">${escapeHtml(rec.disclaimer)}</div>
          <div class="rec-block"><strong>Proposed Configuration:</strong> ${escapeHtml(rec.proposed_configuration)}</div>
          <div class="rec-block"><strong>Business Justification:</strong> ${escapeHtml(rec.business_justification)}</div>
          <div class="evidence-quote"><strong>Supporting Evidence:</strong> ${escapeHtml(rec.supporting_evidence)}</div>
          ${refs ? `<div class="muted" style="margin-top:6px;">References: ${refs}</div>` : ""}
          ${
            isPending
              ? `<div class="rec-actions">
                  <input type="text" id="notes-${escapeHtml(rec.id)}" placeholder="Reviewer notes (optional)" style="flex:1; min-width:200px;" />
                  <button class="btn btn-success btn-sm" onclick="decideRecommendation('${escapeHtml(rec.id)}', 'approve')">Approve</button>
                  <button class="btn btn-danger btn-sm" onclick="decideRecommendation('${escapeHtml(rec.id)}', 'reject')">Reject</button>
                 </div>`
              : `<div class="muted" style="margin-top:8px;">Reviewed by <strong>${escapeHtml(rec.reviewer)}</strong> on ${formatDate(rec.reviewed_at)}${rec.reviewer_notes ? ` — "${escapeHtml(rec.reviewer_notes)}"` : ""}</div>`
          }
        </div>`;
      })
      .join("");
    return true;
  } catch (err) {
    if (!isLatestToken("reviews", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

window.decideRecommendation = async function (recId, action) {
  const reviewer = document.getElementById("reviewer-name-input").value.trim() || "Implementation Reviewer";
  const notesEl = document.getElementById(`notes-${recId}`);
  const notes = notesEl ? notesEl.value.trim() : "";
  try {
    const res = await apiFetch(`/api/recommendations/${recId}/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reviewer, notes }),
    });
    showToast(res.message);
    await invalidateAfterMutation({
      resources: ["dashboardSummary"],
      sections: ["reviews", "reports", "dashboard"],
    });
  } catch (err) {
    showToast(err.message, true);
  }
};

function renderTestCasesTable() {
  const filter = document.getElementById("testcase-filter-select").value;
  const tbody = document.getElementById("testcases-table-body");
  const filtered = filter
    ? state.currentTestCases.filter((tc) => tc.scenario_type === filter)
    : state.currentTestCases;
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No test cases match this filter.</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered
    .map(
      (tc) => `
    <tr>
      <td><strong>${escapeHtml(tc.test_case_code)}</strong></td>
      <td>${escapeHtml(tc.requirement_id)}</td>
      <td>${statusBadge(tc.scenario_type)}</td>
      <td>${statusBadge(tc.priority)}</td>
      <td>
        <div>${escapeHtml(tc.description)}</div>
        <div class="muted">Pre: ${escapeHtml(tc.preconditions)}</div>
      </td>
      <td>
        <div><strong>In:</strong> ${escapeHtml(tc.input_data)}</div>
        <div><strong>Out:</strong> ${escapeHtml(tc.expected_output)}</div>
      </td>
    </tr>`
    )
    .join("");
}

async function loadReport(analysisId) {
  if (!analysisId) {
    showToast("Select an analysis to load its report.", true);
    return;
  }
  const token = nextRequestToken("report");
  try {
    const report = await apiFetch(`/api/reports/${analysisId}`);
    if (!isLatestToken("report", token)) return;
    const s = report.summary || {};
    const summaryGrid = document.getElementById("report-summary-grid");
    summaryGrid.classList.remove("hidden");
    summaryGrid.innerHTML = `
      <div class="card kpi-card"><span class="kpi-label">Status</span><strong class="kpi-value" style="font-size:18px;">${escapeHtml(report.status)}</strong></div>
      <div class="card kpi-card"><span class="kpi-label">Requirements</span><strong class="kpi-value">${escapeHtml(s.total_requirements ?? report.requirements.length)}</strong></div>
      <div class="card kpi-card"><span class="kpi-label">Approved / Rejected</span><strong class="kpi-value">${escapeHtml(s.approved_recommendations ?? 0)} / ${escapeHtml(s.rejected_recommendations ?? 0)}</strong></div>
      <div class="card kpi-card"><span class="kpi-label">QA Test Cases</span><strong class="kpi-value">${escapeHtml(s.total_test_cases ?? report.test_cases.length)}</strong></div>
    `;

    state.currentTestCases = report.test_cases || [];
    renderTestCasesTable();

    const unresolvedEl = document.getElementById("unresolved-reqs-list");
    if (!report.unresolved_requirements.length) {
      unresolvedEl.innerHTML = `<p class="muted">No unresolved requirements.</p>`;
    } else {
      unresolvedEl.innerHTML = report.unresolved_requirements
        .map(
          (u) => `
        <div class="timeline-item">
          <strong>${escapeHtml(u.requirement_code)} (p.${escapeHtml(u.source_page)})</strong> ${statusBadge(u.validation_status)}
          <div>${escapeHtml(u.description)}</div>
          <div class="muted">${escapeHtml(u.validation_notes)}</div>
        </div>`
        )
        .join("");
    }

    const histEl = document.getElementById("report-approval-history");
    if (!report.approval_history.length) {
      histEl.innerHTML = `<p class="muted">No approval actions recorded yet for this analysis.</p>`;
    } else {
      histEl.innerHTML = report.approval_history
        .map(
          (h) => `
        <div class="timeline-item">
          <div class="rec-card-header">
            ${statusBadge(h.event_type)}
            <span class="muted">${formatDate(h.created_at)}</span>
          </div>
          <div>Actor: <strong>${escapeHtml(h.actor)}</strong> &middot; Req: ${escapeHtml(h.details?.requirement_code || "")}</div>
          ${h.details?.notes ? `<div class="muted">Notes: ${escapeHtml(h.details.notes)}</div>` : ""}
        </div>`
        )
        .join("");
    }
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadSources({ force = false } = {}) {
  const token = nextRequestToken("sources");
  try {
    const data = await fetchResource("sources", "/api/sources", { force });
    if (!isLatestToken("sources", token)) return true;
    const sources = data.sources || [];
    document.getElementById("sources-count-badge").textContent = `${sources.length} sources`;
    const tbody = document.getElementById("sources-table-body");
    const manualSelect = document.getElementById("manual-source-select");

    if (!sources.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No sources registered.</td></tr>`;
      return true;
    }

    tbody.innerHTML = sources
      .map(
        (s) => `
      <tr>
        <td>
          <strong>${escapeHtml(s.source_name)}</strong><br>
          <a href="${escapeHtml(s.source_url)}" target="_blank" rel="noopener noreferrer" class="swagger-link">${escapeHtml(s.source_url)}</a>
        </td>
        <td>${statusBadge(s.source_type)}</td>
        <td>${escapeHtml(s.jurisdiction)}</td>
        <td>${statusBadge(s.status)}</td>
        <td class="muted">${formatDate(s.last_checked_at)}</td>
        <td>
          <button class="btn btn-secondary btn-sm" onclick="discoverSource('${escapeHtml(s.source_id)}')">Discover</button>
          <button class="btn btn-primary btn-sm" onclick="syncSource('${escapeHtml(s.source_id)}')">Refresh / Sync</button>
        </td>
      </tr>`
      )
      .join("");

    const prev = manualSelect.value;
    manualSelect.innerHTML = sources
      .map((s) => `<option value="${escapeHtml(s.source_id)}">${escapeHtml(s.source_name)}</option>`)
      .join("");
    if (prev) manualSelect.value = prev;
    return true;
  } catch (err) {
    if (!isLatestToken("sources", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

window.discoverSource = async function (sourceId) {
  try {
    const res = await apiFetch(`/api/sources/${sourceId}/discover`, { method: "POST" });
    showToast(`Discovered ${res.candidates.length} candidate links.`);
    await invalidateAfterMutation({
      resources: ["sources", "dashboardSummary", "dataQuality"],
      sections: ["sources", "quality", "dashboard"],
    });
  } catch (err) {
    showToast(err.message, true);
  }
};

window.syncSource = async function (sourceId) {
  showToast("Syncing official source...");
  try {
    const res = await apiFetch(`/api/sources/${sourceId}/sync?max_documents=2`, { method: "POST" });
    showToast(`Sync complete: ${res.acquired_count} acquired, ${res.skipped_count} skipped, ${res.error_count} errors.`);
    await invalidateAfterMutation({
      resources: ["sources", "knowledgePreview", "dashboardSummary", "dataQuality"],
      sections: ["sources", "library", "quality", "dashboard"],
    });
  } catch (err) {
    showToast(err.message, true);
  }
};

async function loadLibrary() {
  const token = nextRequestToken("library");
  const search = document.getElementById("lib-search-input").value.trim();
  const origin = document.getElementById("lib-origin-filter").value;
  const dtype = document.getElementById("lib-type-filter").value;
  const params = new URLSearchParams();
  if (search) params.set("search", search);
  if (origin) params.set("data_origin", origin);
  if (dtype) params.set("document_type", dtype);

  try {
    const data = await apiFetch(`/api/knowledge/documents?${params.toString()}`);
    if (!isLatestToken("library", token)) return true;
    const docs = data.items || [];
    const tbody = document.getElementById("library-table-body");
    if (!docs.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No knowledge documents match this filter.</td></tr>`;
      return true;
    }
    tbody.innerHTML = docs
      .map(
        (d) => `
      <tr>
        <td>
          <strong>${escapeHtml(d.title)}</strong><br>
          <span class="muted">${escapeHtml(d.filename)}</span><br>
          ${statusBadge(d.data_origin)}
          ${d.original_url ? `<a href="${escapeHtml(d.original_url)}" target="_blank" rel="noopener noreferrer" class="swagger-link">Source URL</a>` : ""}
        </td>
        <td>
          ${statusBadge(d.document_type)}<br>
          <span class="muted">Conf: ${(d.classification_confidence * 100).toFixed(0)}%</span>
        </td>
        <td>
          <div>${escapeHtml(d.insurer_name)}</div>
          <div class="muted">${escapeHtml(d.product_name)}${d.product_uin ? ` (${escapeHtml(d.product_uin)})` : ""}</div>
          <div class="muted">${escapeHtml(d.jurisdiction)}</div>
        </td>
        <td>
          <div>Ver: <strong>${escapeHtml(d.document_version)}</strong></div>
          <div class="muted">Pub: ${escapeHtml(d.publication_date)}</div>
          <div class="muted">Eff: ${escapeHtml(d.effective_from)}</div>
        </td>
        <td>
          ${statusBadge(d.processing_status)}<br>
          ${statusBadge(d.verification_status)}<br>
          <span class="muted">${escapeHtml(d.chunk_count)} chunks</span>
        </td>
        <td>
          <button class="btn btn-secondary btn-sm" onclick="processKnowledgeDoc('${escapeHtml(d.document_id)}', false)">Index RAG</button>
          <button class="btn btn-primary btn-sm" onclick="processKnowledgeDoc('${escapeHtml(d.document_id)}', true)">AI Extract</button>
          <button class="btn btn-success btn-sm" onclick="verifyKnowledgeItem('${escapeHtml(d.document_id)}', 'document', 'verified')">Verify</button>
        </td>
      </tr>`
      )
      .join("");
    return true;
  } catch (err) {
    if (!isLatestToken("library", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

window.processKnowledgeDoc = async function (docId, withLlm) {
  try {
    const res = await apiFetch(`/api/knowledge/documents/${docId}/process?extract_with_llm=${withLlm}`, {
      method: "POST",
    });
    showToast(`Document ${res.processing_status} (${res.chunk_count} chunks in ${res.rag_collection}).`);
    await invalidateAfterMutation({
      resources: ["knowledgePreview", "dashboardSummary", "dataQuality"],
      sections: ["library", "knowledge", "quality", "dashboard"],
    });
  } catch (err) {
    showToast(err.message, true);
  }
};

window.verifyKnowledgeItem = async function (recordId, recordType, decision) {
  try {
    await apiFetch(`/api/knowledge/${recordId}/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        record_type: recordType,
        status: decision,
        reviewer: document.getElementById("reviewer-name-input")?.value || "Insurance Analyst",
        notes: "Verified via InsureFlow Dashboard",
      }),
    });
    showToast(`Marked ${recordType} as ${decision}.`);
    await invalidateAfterMutation({
      resources: ["knowledgePreview", "dashboardSummary", "dataQuality"],
      sections: ["library", "knowledge", "quality", "dashboard"],
    });
  } catch (err) {
    showToast(err.message, true);
  }
};

async function runKnowledgeRagSearch() {
  const query = document.getElementById("krag-query-input").value.trim();
  const jurisdiction = document.getElementById("krag-jurisdiction-input").value.trim();
  const excludeSynthetic = document.getElementById("krag-exclude-synthetic").value === "true";
  if (!query) {
    showToast("Enter a search query.", true);
    return;
  }
  try {
    const data = await apiFetch("/api/knowledge/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        jurisdiction: jurisdiction || null,
        exclude_synthetic: excludeSynthetic,
        top_k: 5,
      }),
    });
    const list = document.getElementById("krag-results-list");
    if (!data.results.length) {
      list.innerHTML = `<p class="muted">No matching chunks found for these filters.</p>`;
      return;
    }
    const warningsHtml = (data.warnings || [])
      .map((w) => `<div class="alert alert-warning">${escapeHtml(w)}</div>`)
      .join("");
    list.innerHTML =
      warningsHtml +
      data.results
        .map(
          (r) => `
        <div class="evidence-item">
          <div class="rec-card-header">
            <strong>${escapeHtml(r.filename)} &middot; p.${escapeHtml(r.page_number)} (${escapeHtml(r.section)})</strong>
            <div>
              ${statusBadge(r.collection)}
              ${statusBadge(r.data_origin)}
              <span class="badge badge-info">Priority ${escapeHtml(r.priority_score)}</span>
            </div>
          </div>
          <div>${escapeHtml(r.text)}</div>
        </div>`
        )
        .join("");
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadExtractedKnowledge() {
  const token = nextRequestToken("knowledge");
  const kind = document.getElementById("knowledge-kind-select").value;
  const origin = document.getElementById("knowledge-origin-select").value;
  const container = document.getElementById("knowledge-records-container");
  const params = new URLSearchParams({ limit: "30" });
  if (origin) params.set("data_origin", origin);

  try {
    const url = kind === "conflicts" ? "/api/knowledge/conflicts" : `/api/knowledge/${kind}?${params.toString()}`;
    const data = await apiFetch(url);
    if (!isLatestToken("knowledge", token)) return true;
    const items = data.items || [];
    if (!items.length) {
      container.innerHTML = `<p class="muted">No ${escapeHtml(kind)} records available.</p>`;
      return true;
    }

    if (kind === "conflicts") {
      container.innerHTML = items
        .map(
          (c) => `
        <div class="rec-card">
          <div class="rec-card-header">
            <strong>${escapeHtml(c.conflict_type)}</strong>
            <div>${statusBadge(c.severity)} ${statusBadge(c.data_origin)}</div>
          </div>
          <div>${escapeHtml(c.summary)}</div>
          <div class="evidence-quote"><strong>Source A:</strong> ${escapeHtml(c.evidence_a)}</div>
          <div class="evidence-quote"><strong>Source B:</strong> ${escapeHtml(c.evidence_b)}</div>
        </div>`
        )
        .join("");
      return true;
    }

    const verifyTypeMap = {
      requirements: "requirement",
      coverage: "coverage",
      exclusions: "exclusion",
      regulations: "regulation",
    };
    const vType = verifyTypeMap[kind];

    container.innerHTML = items
      .map((item) => {
        const title = item.requirement_id || item.coverage_name || item.exclusion_name || item.regulation_name || "Record";
        const body = item.requirement_text || item.description || item.exclusion_description || item.obligation || "";
        const excerpt = item.exact_source_excerpt || item.source_reference || "";
        return `
        <div class="rec-card">
          <div class="rec-card-header">
            <div class="rec-meta">
              <strong>${escapeHtml(title)}</strong>
              <span class="muted">${escapeHtml(item.source_filename || "")} (p.${escapeHtml(item.source_page)})</span>
              ${statusBadge(item.human_verification_status)}
              ${statusBadge(item.data_origin)}
            </div>
            <div>
              <button class="btn btn-success btn-sm" onclick="verifyKnowledgeItem('${escapeHtml(item.record_id)}', '${vType}', 'verified')">Verify</button>
              <button class="btn btn-danger btn-sm" onclick="verifyKnowledgeItem('${escapeHtml(item.record_id)}', '${vType}', 'rejected')">Reject</button>
            </div>
          </div>
          <div>${escapeHtml(body)}</div>
          ${item.coverage_limit ? `<div class="muted">Limit: ${escapeHtml(item.coverage_limit)} | Sub-limit: ${escapeHtml(item.sub_limit || "N/A")} | Waiting: ${escapeHtml(item.waiting_period || "N/A")}</div>` : ""}
          <div class="evidence-quote">${escapeHtml(excerpt)}</div>
        </div>`;
      })
      .join("");
    return true;
  } catch (err) {
    if (!isLatestToken("knowledge", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

async function loadEvaluation({ force = false } = {}) {
  const token = nextRequestToken("evaluation");
  try {
    const cat = document.getElementById("eval-category-filter").value;
    const params = new URLSearchParams({ limit: "100" });
    if (cat) params.set("category", cat);
    const [summary, res] = await Promise.all([
      fetchResource("evaluationSummary", "/api/evaluation/summary", { force }),
      apiFetch(`/api/evaluation/results?${params.toString()}`),
    ]);
    if (!isLatestToken("evaluation", token)) return true;
    document.getElementById("eval-total").textContent = summary.dataset_cases;
    if (summary.has_runs && summary.latest_run) {
      const m = summary.latest_run.metrics;
      document.getElementById("eval-pass-fail").textContent = `${m.passed_cases} / ${m.failed_cases}`;
      document.getElementById("eval-prec-rec").textContent = `${(m.retrieval_precision_at_k * 100).toFixed(1)}% / ${(m.retrieval_recall_at_k * 100).toFixed(1)}%`;
      document.getElementById("eval-attribution").textContent = `${(m.evidence_attribution_accuracy * 100).toFixed(1)}%`;
      document.getElementById("eval-unsupported").textContent = `${(m.unsupported_claim_rate * 100).toFixed(1)}%`;
      document.getElementById("eval-missing-conflict").textContent = `${(m.missing_information_detection_rate * 100).toFixed(0)}% / ${(m.conflict_detection_rate * 100).toFixed(0)}%`;

      const barsEl = document.getElementById("eval-bars-container");
      if (barsEl) {
        const pct = (v) => Math.max(0, Math.min(100, (Number(v) || 0) * 100));
        const bar = (label, val, fillCls = "") => `
          <div class="metric-bar-card">
            <div class="metric-bar-head"><span>${escapeHtml(label)}</span><span>${pct(val).toFixed(1)}%</span></div>
            <div class="progress-track"><div class="progress-fill ${fillCls}" style="width:${pct(val).toFixed(1)}%"></div></div>
          </div>`;
        barsEl.innerHTML = [
          bar("Retrieval Precision@K", m.retrieval_precision_at_k, ""),
          bar("Retrieval Recall@K", m.retrieval_recall_at_k, "success"),
          bar("Evidence Attribution", m.evidence_attribution_accuracy, "success"),
          bar("Unsupported Claim Rate", m.unsupported_claim_rate, m.unsupported_claim_rate > 0 ? "danger" : "success"),
          bar("Missing Info Detection", m.missing_information_detection_rate, "success"),
          bar("Conflict Detection", m.conflict_detection_rate, "success"),
        ].join("");
      }
    } else {
      const barsEl = document.getElementById("eval-bars-container");
      if (barsEl) barsEl.innerHTML = `<p class="muted">Click "Run Evaluation Suite" to compute live 52-case retrieval metrics.</p>`;
    }

    const tbody = document.getElementById("eval-results-body");
    if (!res.items.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No evaluation runs recorded yet. Click "Run Evaluation Suite".</td></tr>`;
      return true;
    }
    tbody.innerHTML = res.items
      .map(
        (r) => `
      <tr>
        <td><strong>${escapeHtml(r.question_id)}</strong></td>
        <td>${escapeHtml(r.category)}</td>
        <td>${escapeHtml(r.question)}</td>
        <td class="muted">${escapeHtml(r.expected_source_document)} (${escapeHtml(r.expected_page_or_section)})</td>
        <td>${statusBadge(r.passed ? "completed" : "failed")}</td>
        <td class="muted">P@K=${escapeHtml(r.retrieval_precision)} | Top=${escapeHtml(r.details?.top_hit_filename || "-")}</td>
      </tr>`
      )
      .join("");
    return true;
  } catch (err) {
    if (!isLatestToken("evaluation", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

async function loadDataQuality({ force = false } = {}) {
  const token = nextRequestToken("quality");
  try {
    const dq = await fetchResource("dataQuality", "/api/data-quality/summary", { force });
    if (!isLatestToken("quality", token)) return true;
    document.getElementById("dq-real-synth").textContent = `${dq.real_official_documents} / ${dq.synthetic_documents}`;
    document.getElementById("dq-duplicates").textContent = dq.duplicate_documents_detected;
    document.getElementById("dq-failed-jobs").textContent = `${dq.failed_downloads} / ${dq.failed_extraction_jobs}`;
    document.getElementById("dq-missing-dates").textContent = dq.documents_without_identifiable_dates;
    document.getElementById("dq-unverified").textContent = dq.unverified_extracted_requirements;
    document.getElementById("dq-conflicts").textContent = `${dq.conflicting_policy_versions} / ${dq.total_conflicts}`;

    const datesEl = document.getElementById("dq-missing-dates-list");
    datesEl.innerHTML = dq.docs_without_dates.length
      ? dq.docs_without_dates.map((d) => `<div class="timeline-item"><strong>${escapeHtml(d.filename)}</strong> ${statusBadge(d.data_origin)}<div class="muted">Pub: ${escapeHtml(d.publication_date)} | Eff: ${escapeHtml(d.effective_from)}</div></div>`).join("")
      : `<p class="muted">All documents have verifiable dates.</p>`;

    const jobsEl = document.getElementById("dq-failed-jobs-list");
    jobsEl.innerHTML = dq.failed_jobs.length
      ? dq.failed_jobs.map((j) => `<div class="timeline-item"><strong>${escapeHtml(j.job_type)}</strong><div class="muted">${escapeHtml(j.target_url)}</div><div>${escapeHtml(j.error_message || "")}</div></div>`).join("")
      : `<p class="muted">No failed jobs recorded.</p>`;

    const confEl = document.getElementById("dq-conflicts-list");
    confEl.innerHTML = dq.conflicts.length
      ? dq.conflicts.map((c) => `<div class="timeline-item">${statusBadge(c.conflict_type)} <strong>${escapeHtml(c.summary)}</strong><div class="muted">${escapeHtml(c.evidence_a)} vs ${escapeHtml(c.evidence_b)}</div></div>`).join("")
      : `<p class="muted">No conflicts detected.</p>`;
    return true;
  } catch (err) {
    if (!isLatestToken("quality", token)) return true;
    setSectionError(state.activeSection, err.message);
    showToast(err.message, true);
    return false;
  }
}

async function runGroundedQA(e) {
  e.preventDefault();
  const token = nextRequestToken("qa");
  const btn = document.getElementById("qa-submit-btn");
  const loadingEl = document.getElementById("qa-loading-state");
  const errorEl = document.getElementById("qa-error-state");
  const resultCard = document.getElementById("qa-result-card");

  btn.disabled = true;
  btn.textContent = "Verifying Evidence...";
  if (loadingEl) loadingEl.classList.remove("hidden");
  if (errorEl) {
    errorEl.classList.add("hidden");
    errorEl.textContent = "";
  }

  try {
    const payload = {
      question: document.getElementById("qa-question-input").value.trim(),
      jurisdiction: document.getElementById("qa-jurisdiction-input").value.trim() || null,
      product: document.getElementById("qa-product-input").value.trim() || null,
      document_version: document.getElementById("qa-version-input").value.trim() || null,
      data_origin: document.getElementById("qa-origin-select").value || null,
      include_brochures: document.getElementById("qa-brochures-select").value === "true",
      top_k: 5,
    };
    const ans = await apiFetch("/api/knowledge/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!isLatestToken("qa", token)) return;
    const lookupInput = document.getElementById("qa-lookup-id-input");
    if (lookupInput && ans.answer_id) lookupInput.value = ans.answer_id;
    renderGroundedAnswer(ans);
    showToast(`Grounded answer status: ${ans.overall_status}`);
  } catch (err) {
    if (!isLatestToken("qa", token)) return;
    if (errorEl) {
      errorEl.textContent = `Grounded Q&A Error: ${err.message}`;
      errorEl.classList.remove("hidden");
    }
    if (resultCard) resultCard.classList.add("hidden");
    showToast(err.message, true);
  } finally {
    if (isLatestToken("qa", token)) {
      if (loadingEl) loadingEl.classList.add("hidden");
      btn.disabled = false;
      btn.textContent = "Ask Grounded AI";
    }
  }
}

async function loadGroundedAnswerById() {
  const input = document.getElementById("qa-lookup-id-input");
  const errorEl = document.getElementById("qa-error-state");
  const answerId = (input ? input.value : "").trim();
  if (!answerId) {
    showToast("Enter a persisted Answer ID (UUID).", true);
    return;
  }
  const token = nextRequestToken("qa");
  if (errorEl) errorEl.classList.add("hidden");
  try {
    const ans = await apiFetch(`/api/knowledge/answers/${encodeURIComponent(answerId)}`);
    if (!isLatestToken("qa", token)) return;
    renderGroundedAnswer(ans);
    showToast(`Loaded persisted answer (${ans.overall_status}).`);
  } catch (err) {
    if (!isLatestToken("qa", token)) return;
    if (errorEl) {
      errorEl.textContent = `Lookup Error: ${err.message}`;
      errorEl.classList.remove("hidden");
    }
    showToast(err.message, true);
  }
}

function renderGroundedAnswer(ans) {
  const card = document.getElementById("qa-result-card");
  card.classList.remove("hidden");
  document.getElementById("qa-result-question").textContent = ans.question;
  document.getElementById("qa-answer-id-label").textContent = ans.answer_id ? `Persisted Answer ID: ${ans.answer_id}` : "";
  document.getElementById("qa-overall-status-badge").innerHTML = statusBadge(ans.overall_status);
  const claimsCountBadge = document.getElementById("qa-claims-count-badge");
  if (claimsCountBadge) claimsCountBadge.textContent = `${(ans.claims || []).length} claim(s)`;

  const statusMeta = {
    grounded: ["alert-success", "Verified Grounded Answer", "All factual claims verified against retrieved source citations."],
    grounded_with_warnings: ["alert-warning", "Grounded Answer with Disclosures", "Supported by retrieved evidence; review version comparison scope or limitations below."],
    conflicting_evidence: ["alert-danger", "Unresolved Conflicting Evidence", "Retrieved sources contain unresolved contradictions requiring review or precedence checking."],
    unverified_evidence: ["alert-warning", "Unverified Official Source", "Supported by retrieved excerpts whose document extraction has not yet been human-verified."],
    insufficient_evidence: ["alert-danger", "Insufficient Supporting Evidence", "Knowledge base lacked verified passages to answer reliably without speculation."],
  };
  const [bannerCls, headline, subtext] = statusMeta[ans.overall_status] || ["alert-info", "Grounded Answer", ""];
  const bannerEl = document.getElementById("qa-status-banner");
  if (bannerEl) bannerEl.className = `qa-status-banner alert ${bannerCls}`;
  const headEl = document.getElementById("qa-status-headline");
  if (headEl) headEl.textContent = headline;
  const subEl = document.getElementById("qa-status-subtext");
  if (subEl) subEl.textContent = subtext;

  document.getElementById("qa-summary-box").innerHTML = `<strong>Answer Summary:</strong> ${escapeHtml(ans.answer_summary)}`;

  const insuffBox = document.getElementById("qa-insufficient-box");
  if (insuffBox) {
    if (ans.overall_status === "insufficient_evidence") {
      insuffBox.className = "alert alert-warning";
      insuffBox.innerHTML = `<strong>No Verified Answer Synthesized:</strong> Insufficient supporting evidence was retrieved for this query. Missing information is listed below.`;
    } else {
      insuffBox.className = "hidden";
      insuffBox.innerHTML = "";
    }
  }

  const evMap = {};
  (ans.supporting_evidence || []).forEach((ev) => {
    evMap[ev.evidence_id] = ev;
  });

  const confBox = document.getElementById("qa-conflicts-box");
  if ((ans.conflicting_evidence || []).length) {
    confBox.innerHTML = ans.conflicting_evidence
      .map((c) => {
        const isComparison = c.conflict_classification === "version_comparison";
        const isPrecedence = c.conflict_classification === "precedence_rule";
        const heading = isComparison
          ? "Version Comparison"
          : isPrecedence
            ? "Policy vs. Brochure Precedence"
            : "Unresolved Conflict Detected";
        const alertClass = isComparison ? "alert alert-info" : "alert alert-warning";
        const formatPassageMeta = (p) => {
          const metaParts = [
            p && p.document_title ? escapeHtml(p.document_title) : "",
            p && p.document_version ? escapeHtml(p.document_version) : "",
            p && p.page_number ? `p.${escapeHtml(p.page_number)}` : "",
          ].filter(Boolean);
          return metaParts.length ? ` (${metaParts.join(" &middot; ")})` : "";
        };
        return `
      <div class="${alertClass}" style="margin:0;">
        <div class="rec-card-header" style="margin-bottom:6px;">
          <strong>${heading}${c.provision_topic ? ` &middot; ${escapeHtml(c.provision_topic)}` : ""}</strong>
          <div>${statusBadge(c.conflict_classification || "confirmed_conflict")} ${statusBadge(c.conflict_type)}</div>
        </div>
        <div>${escapeHtml(c.summary)}</div>
        <div class="qa-passages-grid">
          <div class="evidence-quote"><strong>Passage A${formatPassageMeta(c.passage_a)}:</strong> ${escapeHtml((c.passage_a && c.passage_a.excerpt) || "")}</div>
          <div class="evidence-quote"><strong>Passage B${formatPassageMeta(c.passage_b)}:</strong> ${escapeHtml((c.passage_b && c.passage_b.excerpt) || "")}</div>
        </div>
        <div class="muted" style="margin-top:8px;">${c.precedence_rule ? escapeHtml(c.precedence_rule) : "Human review required: no verified precedence rule resolves this contradiction."}</div>
      </div>`;
      })
      .join("");
  } else {
    confBox.innerHTML = "";
  }

  const missBox = document.getElementById("qa-missing-box");
  const missingCards = [
    ...(ans.related_documents || []).map(
      (r) => `<div class="alert alert-info" style="margin:0;"><strong>Related Document (${escapeHtml(r.relationship)}):</strong> ${escapeHtml(r.document_title)}${r.filename ? ` (<code>${escapeHtml(r.filename)}</code>)` : ""}</div>`
    ),
    ...(ans.missing_information || []).map(
      (m) => `<div class="timeline-item"><strong>Missing Information:</strong> ${escapeHtml(m)}</div>`
    ),
    ...(ans.limitations || []).map(
      (l) => `<div class="timeline-item"><strong>Disclosure / Limitation:</strong> ${escapeHtml(l)}</div>`
    ),
  ];
  missBox.innerHTML = missingCards.join("");

  const claimsEl = document.getElementById("qa-claims-list");
  if (!(ans.claims || []).length) {
    claimsEl.innerHTML = `<p class="muted">No claims returned.</p>`;
    return;
  }
  claimsEl.innerHTML = ans.claims
    .map((cl) => {
      const evHtml = (cl.supporting_evidence_ids || [])
        .map((eid) => {
          const ev = evMap[eid];
          if (!ev) return `<div class="muted">Missing evidence ID: ${escapeHtml(eid)}</div>`;
          const fnMeta = ev.filename && ev.filename !== ev.document_title ? ` (${escapeHtml(ev.filename)})` : "";
          return `
          <div class="evidence-item" style="margin-top:8px;">
            <div class="rec-card-header">
              <strong>[${escapeHtml(ev.evidence_id)}] ${escapeHtml(ev.document_title)}${fnMeta} &middot; p.${escapeHtml(ev.page_number)} &middot; ${escapeHtml(ev.section)}</strong>
              <div>
                ${statusBadge(ev.verification_status)}
                ${statusBadge(ev.data_origin)}
                <span class="badge badge-neutral">Ver: ${escapeHtml(ev.document_version)}</span>
              </div>
            </div>
            <div class="evidence-quote">${escapeHtml(ev.original_excerpt)}</div>
          </div>`;
        })
        .join("");

      return `
      <div class="rec-card">
        <div class="rec-card-header">
          <div class="rec-meta">
            <strong>${escapeHtml(cl.claim_id)}</strong>
            <span class="badge badge-neutral">${escapeHtml(cl.claim_type)}</span>
            ${statusBadge(cl.verification_status)}
          </div>
        </div>
        <div style="font-size:14px; color:var(--navy-900);">${escapeHtml(cl.claim_text)}</div>
        <div class="muted" style="margin-top:5px;">${escapeHtml(cl.verification_notes)}</div>
        ${
          evHtml
            ? `<details class="evidence-accordion"><summary>Inspect Supporting Evidence (${escapeHtml((cl.supporting_evidence_ids || []).length)})</summary>${evHtml}</details>`
            : ""
        }
      </div>`;
    })
    .join("");
}

async function initializeApp() {
  await loadHealth();
  await ensureSectionLoaded(state.activeSection || "dashboard");
}

async function refreshAll() {
  const btn = document.getElementById("refresh-all-btn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Refreshing...";
  }
  try {
    state.resources = {};
    state.dirtyResources.clear();
    const allSections = [
      "dashboard",
      "documents",
      "analysis",
      "reviews",
      "reports",
      "sources",
      "library",
      "knowledge",
      "evaluation",
      "quality",
    ];
    allSections.forEach((sec) => state.dirtySections.add(sec));

    await loadHealth({ force: true });
    // Refresh active section immediately, then refresh remaining sections in bounded waves (<=3 parallel)
    const active = state.activeSection || "dashboard";
    await ensureSectionLoaded(active, { force: true });

    const remaining = allSections.filter((sec) => sec !== active);
    const waveSize = 3;
    for (let i = 0; i < remaining.length; i += waveSize) {
      const batch = remaining.slice(i, i + waveSize);
      await Promise.all(batch.map((sec) => loadSectionData(sec, { force: false })));
      batch.forEach((sec) => {
        if (!state.sectionErrors[sec]) {
          state.loadedSections.add(sec);
          state.dirtySections.delete(sec);
        }
      });
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Refresh Data";
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });

  document.getElementById("refresh-all-btn").addEventListener("click", refreshAll);

  const handleAuthAction = () => {
    if (state.currentUser) handleLogout();
    else openAuthModal();
  };
  document.getElementById("auth-toggle-btn")?.addEventListener("click", handleAuthAction);
  document.getElementById("header-auth-btn")?.addEventListener("click", handleAuthAction);
  document.getElementById("auth-modal-close-btn")?.addEventListener("click", closeAuthModal);
  document.getElementById("auth-cancel-btn")?.addEventListener("click", closeAuthModal);
  document.getElementById("auth-modal")?.addEventListener("click", (ev) => {
    if (ev.target && ev.target.id === "auth-modal") closeAuthModal();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeAuthModal();
  });
  document.getElementById("auth-login-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const uEl = document.getElementById("auth-username-input");
    const pEl = document.getElementById("auth-password-input");
    const errEl = document.getElementById("auth-login-error");
    const submitBtn = document.getElementById("auth-submit-btn");
    if (errEl) {
      errEl.classList.add("hidden");
      errEl.textContent = "";
    }
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Signing in...";
    }
    try {
      const res = await apiFetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: (uEl ? uEl.value : "").trim(),
          password: pEl ? pEl.value : "",
        }),
      });
      updateAuthUI(res.user);
      delete state.resources.health;
      state.dirtyResources.add("health");
      closeAuthModal();
      showToast(`Signed in as ${res.user.username} (${res.user.role}).`);
    } catch (err) {
      if (errEl) {
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      }
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Sign In";
      }
    }
  });

  document.getElementById("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("pdf-file-input");
    if (!input.files.length) return;
    const btn = document.getElementById("upload-submit-btn");
    btn.disabled = true;
    btn.textContent = "Uploading...";
    try {
      const formData = new FormData();
      formData.append("file", input.files[0]);
      const doc = await apiFetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      showToast(`Uploaded '${doc.filename}' (${doc.page_count} pages).`);
      input.value = "";
      await invalidateAfterMutation({
        resources: ["documents", "dashboardSummary"],
        sections: ["documents", "analysis", "dashboard"],
      });
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Upload PDF";
    }
  });

  document.getElementById("run-analysis-btn").addEventListener("click", () => {
    const docId = document.getElementById("analysis-doc-select").value;
    runAnalysisForDoc(docId);
  });

  document.getElementById("analysis-history-select").addEventListener("change", (e) => {
    loadAnalysisDetail(e.target.value);
  });

  document.getElementById("rag-search-btn").addEventListener("click", runRagSearch);
  document.getElementById("review-filter-select").addEventListener("change", loadRecommendationsQueue);
  document.getElementById("load-report-btn").addEventListener("click", () => {
    loadReport(document.getElementById("report-analysis-select").value);
  });
  document.getElementById("testcase-filter-select").addEventListener("change", renderTestCasesTable);
  document.getElementById("qa-form").addEventListener("submit", runGroundedQA);

  const qaLookupBtn = document.getElementById("qa-lookup-btn");
  if (qaLookupBtn) qaLookupBtn.addEventListener("click", loadGroundedAnswerById);

  document.querySelectorAll(".qa-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("qa-question-input").value = chip.dataset.qaQuestion || "";
      if (chip.dataset.qaOrigin !== undefined) {
        document.getElementById("qa-origin-select").value = chip.dataset.qaOrigin;
      }
      if (chip.dataset.qaBrochures !== undefined) {
        document.getElementById("qa-brochures-select").value = chip.dataset.qaBrochures;
      }
      document.getElementById("qa-question-input").focus();
    });
  });

  const pdfInput = document.getElementById("pdf-file-input");
  const dropzone = document.getElementById("upload-dropzone");
  const filePreview = document.getElementById("upload-file-preview");
  if (pdfInput && filePreview) {
    pdfInput.addEventListener("change", () => {
      const f = pdfInput.files && pdfInput.files[0];
      filePreview.textContent = f
        ? `Selected: ${f.name} (${formatBytes(f.size)})`
        : "Ready for PDF upload. Uploaded documents can be indexed into ChromaDB and analyzed via LangGraph.";
    });
  }
  if (dropzone && pdfInput) {
    dropzone.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dropzone.classList.remove("drag-over");
      if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files.length) {
        pdfInput.files = ev.dataTransfer.files;
        pdfInput.dispatchEvent(new Event("change"));
      }
    });
  }

  document.getElementById("register-source-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/sources", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_name: document.getElementById("src-name-input").value.trim(),
          source_url: document.getElementById("src-url-input").value.trim(),
          source_type: document.getElementById("src-type-select").value,
          jurisdiction: document.getElementById("src-jurisdiction-input").value.trim() || "India",
          insurer_name: document.getElementById("src-insurer-input").value.trim() || null,
        }),
      });
      showToast("Official source registered.");
      e.target.reset();
      await loadSources();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("manual-import-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const sid = document.getElementById("manual-source-select").value;
    try {
      const res = await apiFetch(`/api/sources/${sid}/import-url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_url: document.getElementById("manual-url-input").value.trim(),
          title: document.getElementById("manual-title-input").value.trim() || null,
        }),
      });
      showToast(`Document ${res.status}: ${res.filename || ""}`);
      e.target.reset();
      await invalidateAfterMutation({
        resources: ["sources", "knowledgePreview", "dashboardSummary", "dataQuality"],
        sections: ["sources", "library", "quality", "dashboard"],
      });
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("lib-filter-btn").addEventListener("click", loadLibrary);
  document.getElementById("krag-search-btn").addEventListener("click", runKnowledgeRagSearch);
  document.getElementById("load-knowledge-btn").addEventListener("click", loadExtractedKnowledge);
  document.getElementById("knowledge-kind-select").addEventListener("change", loadExtractedKnowledge);
  document.getElementById("eval-category-filter").addEventListener("change", () => loadEvaluation({ force: false }));

  document.getElementById("seed-synthetic-btn").addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/knowledge/synthetic/seed", { method: "POST" });
      showToast(`Seeded ${res.documents.length} synthetic benchmark docs.`);
      await invalidateAfterMutation({
        resources: ["knowledgePreview", "dashboardSummary", "dataQuality", "evaluationSummary"],
        sections: ["evaluation", "library", "knowledge", "quality", "dashboard"],
      });
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("run-eval-btn").addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/evaluation/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ top_k: 3 }) });
      showToast(`Evaluation complete: ${res.metrics.passed_cases}/${res.metrics.total_cases} passed.`);
      await invalidateAfterMutation({
        resources: ["evaluationSummary", "dashboardSummary"],
        sections: ["evaluation", "dashboard"],
      });
    } catch (err) {
      showToast(err.message, true);
    }
  });

  initializeApp();
});
