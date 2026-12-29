# InsureFlow AI — Agentic Insurance Requirements Analysis Platform

**InsureFlow AI** is an enterprise-ready Agentic AI and RAG platform built with **FastAPI**, **LangGraph**, **Google Gemini (`google-genai`)**, **ChromaDB**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **PyMuPDF**, and **SQLite**. It automates insurance business requirement ingestion, semantic retrieval, structured requirement extraction, deterministic rule validation, configuration recommendation, human-in-the-loop approval, QA test case generation, and auditable reporting.

---

## Key Features

- **Document Management**: Secure PDF upload, extension & `%PDF-` signature validation, size limits, SHA-256 deduplication, PyMuPDF page-level text & metadata extraction, rejection of empty/unreadable PDFs, and deletion.
- **Official Insurance Source Registry & Acquisition**: Allowlist-enforced, SSRF-protected (`64:ff9b::/96` NAT64-aware), `robots.txt`-compliant discovery and acquisition of official regulatory and insurer PDFs with SHA-256 deduplication and manual URL import fallback.
- **11-Class Document Classification & Provenance**: Classifies acquired PDFs (`Regulatory legislation`, `IRDAI regulations`, `IRDAI circulars`, `Insurance policy wordings`, `Customer Information Sheets`, `Product brochures`, `Policy schedules`, `Claims forms`, `Annual reports`, `Industry statistics`, `Other supporting material`) with confidence scores, explanations, human override, and `"unknown"` defaults when dates cannot be verified.
- **Multi-Collection RAG Architecture**: 5 logically separated ChromaDB collections (`regulatory_knowledge`, `policy_wordings`, `customer_information_sheets`, `insurance_requirements`, `industry_statistics`) supporting metadata filtering (`jurisdiction`, `insurer`, `product`, `document_version`, `exclude_synthetic`), source-priority ranking, and version-mismatch warnings.
- **Domain Knowledge, Conflict & Regulatory Services**: Structured Gemini extraction for requirements, coverages, exclusions, policy conditions, and regulatory obligations; missing-info detection; conservative regulatory alignment checks (`Potential concern`, `Requires verification`, `Insufficient evidence`); conflict detection (`policy_vs_cis`, `policy_vs_brochure`, `version_mismatch`, `internal_contradiction`); and human verification audit trails.
- **Evidence-Grounded Q&A & Claim Verification**: LangGraph Q&A workflow (`understand_query -> retrieve_evidence -> validate_evidence -> [retry_retrieval] -> check_missing_information -> check_conflicts -> [insufficient_evidence | generate_structured_answer -> validate_claims -> finalize_answer]`) with pre-LLM evidence checks, conflict precedence preservation, prompt-injection delimiting, independent post-generation claim verification (supporting evidence IDs, numeric consistency, polarity, product/version alignment, verified/unverified source distinction), SQLite persistence (`grounded_answers`, `grounded_answer_evidence`), and interactive UI (`Grounded Q&A` tab with expandable evidence citations).
- **Controlled Synthetic, 52-Case Retrieval & 32-Case Claim Evaluation Suites**: Strictly separated `data_origin="synthetic"` benchmark generator (`sample_data/generate_synthetic_dataset.py`), a 52-case retrieval evaluation dataset (`Evaluation Dashboard`), a 32-case claim-level answer evaluation suite (`backend/app/evaluation/answer_eval_dataset.py`), and live `Data Quality Dashboard`.
- **RAG Pipeline**: Configurable chunking (`CHUNK_SIZE`, `CHUNK_OVERLAP`), `all-MiniLM-L6-v2` embeddings, persistent ChromaDB vector storage with document/page/chunk provenance metadata, and semantic similarity retrieval.
- **Structured Requirement Extraction**: Uses Google Gemini structured JSON outputs validated via Pydantic (`ExtractedRequirementsBatch`) with prompt-injection delimiting (`<untrusted_document_content>`).
- **LangGraph StateGraph Orchestration**: Genuine typed `StateGraph` with conditional routing, retry budget (`retry_retrieval`), missing-information detection (`mark_missing_information`), and SQLite-backed pause/resume for human approvals.
- **Deterministic & RAG Agent Tools**:
  1. `search_requirements`
  2. `retrieve_document_evidence`
  3. `validate_requirement`
  4. `identify_missing_information`
  5. `generate_test_cases`
- **Human-in-the-Loop Governance**: Pending recommendation queue, explicit approve/reject endpoints, duplicate decision prevention (`409 Conflict`), immutable SQLite audit trail, and automatic LangGraph final report compilation once all decisions are recorded.
- **Enterprise SaaS Dashboard**: Clean HTML5/CSS3/Vanilla JS dashboard served directly by FastAPI, displaying live backend metrics, documents, workflow timelines, RAG search, approvals, test cases, audit logs, Knowledge Sources, Document Library, Extracted Knowledge, Evaluation Dashboard, and Data Quality Dashboard.

---

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entrypoint & static UI serving
│   │   ├── config.py            # Pydantic Settings configuration
│   │   ├── api/                 # REST API routers (documents, analysis, approvals, reports)
│   │   ├── agents/              # LangGraph StateGraph, state, and nodes
│   │   ├── rag/                 # PyMuPDF ingestion, chunking, embeddings, ChromaDB retrieval
│   │   ├── tools/               # Insurance validation, search, and test-case tools
│   │   ├── models/              # Pydantic request/response & LLM schemas
│   │   ├── services/            # Document, Gemini LLM, analysis, approval, and report services
│   │   └── database/            # SQLite schema, connections, and audit logging
│   └── tests/                   # Pytest unit, workflow, persistence & optional live Gemini tests
├── frontend/                    # Enterprise SaaS web dashboard
├── sample_data/                 # Synthetic insurance PDF generator
├── docs/                        # Architecture and LangGraph workflow documentation
├── .env.example                 # Environment variable template
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/WORKFLOW.md](docs/WORKFLOW.md), [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md), [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md), [docs/DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md), and [docs/EVALUATION.md](docs/EVALUATION.md) for detailed specifications.

---

## Local Installation & Setup

### 1. Create Virtual Environment & Install Dependencies

Requires **Python 3.12+** (verified on Python 3.13.7):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:

```ini
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
APP_ENV=development
DATABASE_URL=sqlite:///./data/insureflow.db
CHROMA_PATH=./data/chroma
UPLOAD_DIR=./data/uploads
```

> **Note on Missing API Key**: If `GEMINI_API_KEY` is omitted, the application still starts cleanly, serves the dashboard, uploads/ingests PDFs into ChromaDB, and runs RAG searches. Attempting AI analysis returns HTTP `503` with a clear configuration message rather than faking AI output.

### 3. Selecting a Supported Gemini Model

Set `GEMINI_MODEL` in `.env` to a model enabled for your Google AI Studio / Gemini API account (e.g., `gemini-2.5-flash`, `gemini-2.5-pro`, or `gemini-2.0-flash`). To list models supported by your key:

```bash
.venv/bin/python -c "import os; from google import genai; c = genai.Client(api_key=os.environ['GEMINI_API_KEY']); print([m.name for m in c.models.list()])"
```

### 4. Generate Synthetic Sample Insurance PDFs

```bash
.venv/bin/python sample_data/generate_sample_pdfs.py
```

This creates:
- `sample_data/commercial_auto_requirements.pdf`
- `sample_data/health_benefits_draft_gaps.pdf`

---

## Running the Application

Start FastAPI with Uvicorn:

```bash
.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open in your browser:
- **Dashboard UI**: `http://localhost:8000/`
- **Swagger / OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`

---

## Running Tests

### Controlled Synthetic Dataset Generator

```bash
.venv/bin/python sample_data/generate_synthetic_dataset.py
```

### Automated Unit & Workflow Tests (Offline / Mocked LLM)

```bash
.venv/bin/pytest -v
```

### Optional Live Source & Gemini Integration Tests

```bash
# Live official source acquisition test (requires internet access)
RUN_LIVE_SOURCE_TESTS=1 .venv/bin/pytest -v backend/tests/test_integration_sources.py

# Live Gemini API extraction & 8-scenario grounded Q&A integration tests (requires GEMINI_API_KEY)
GEMINI_API_KEY="your_key" .venv/bin/pytest -v backend/tests/test_integration_gemini.py backend/tests/test_integration_grounded_gemini.py

# Grounded answer unit tests, adversarial reliability tests & 32-case claim-level evaluation (Mock LLM)
.venv/bin/pytest -v backend/tests/test_grounded_answers.py backend/tests/test_adversarial_grounded_qa.py backend/tests/test_answer_evaluation.py
```

### Browser End-to-End Verification (Manual / Optional Playwright)

`playwright` / `selenium` are not installed by default in `.venv`. To run manual browser verification:

```bash
GEMINI_API_KEY="your_key" .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

1. Open `http://127.0.0.1:8000/` and verify dashboard metrics, backend health badge, and navigation tabs render without console errors.
2. Upload a PDF under **Documents** (`sample_data/commercial_auto_requirements.pdf`) and confirm upload status + table entry.
3. Navigate to **Grounded Q&A** (`section-qa`), submit `"Are dental implant procedures covered under Synthetic Health Shield v1.0?"` with **Include Brochures** enabled (`true`), and verify:
   - Overall status badge renders (`conflicting_evidence`).
   - Precedence notice (`Policy wordings prevail over brochure summaries`) and conflict card display Passage A/B titles & pages.
   - Expanding **Inspect Supporting Evidence** reveals `[EV-00N] Document Title (filename) · p.N` and verbatim excerpts.
   - Note the displayed `Answer ID` and verify persistence via `GET /api/knowledge/answers/{answer_id}` and `GET /api/knowledge/answers/{answer_id}/evidence`.
4. To enable automated Playwright browser tests later: `.venv/bin/pip install playwright && .venv/bin/playwright install chromium`.

---

## Docker Deployment

Build and run with Docker Compose:

```bash
cp .env.example .env
# Add your GEMINI_API_KEY to .env
docker compose up --build
```

Data directories (`./data`) are mounted as a persistent volume so uploaded PDFs, SQLite records, and ChromaDB vectors survive container restarts.

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health & AI readiness |
| `POST` | `/api/documents/upload` | Upload & validate PDF |
| `GET` | `/api/documents` | List uploaded documents |
| `GET` | `/api/documents/{document_id}` | Get document metadata |
| `DELETE` | `/api/documents/{document_id}` | Delete document & chunks |
| `POST` | `/api/documents/{document_id}/ingest` | Chunk, embed & store in ChromaDB |
| `GET` | `/api/documents/{document_id}/search` | Semantic RAG search |
| `POST` | `/api/analysis/{document_id}/run` | Run LangGraph workflow |
| `GET` | `/api/analysis` | List workflow analyses |
| `GET` | `/api/analysis/{analysis_id}` | Get workflow state & logs |
| `GET` | `/api/analysis/{analysis_id}/requirements` | Get extracted requirements |
| `GET` | `/api/analysis/{analysis_id}/recommendations` | Get configuration recommendations |
| `GET` | `/api/recommendations` | List all recommendations |
| `POST` | `/api/recommendations/{recommendation_id}/approve` | Approve recommendation |
| `POST` | `/api/recommendations/{recommendation_id}/reject` | Reject recommendation |
| `GET` | `/api/reports/{analysis_id}` | Get final auditable report |
| `GET` | `/api/audit` | List immutable audit events |
| `GET` | `/api/dashboard/summary` | Live dashboard KPIs |
| `GET` | `/api/sources` | List registered official insurance sources |
| `POST` | `/api/sources` | Register a new allowlisted official source |
| `POST` | `/api/sources/{source_id}/discover` | Discover candidate PDFs from official source |
| `POST` | `/api/sources/{source_id}/sync` | Download & classify official PDFs |
| `POST` | `/api/sources/{source_id}/import-url` | Manual official PDF URL import |
| `GET` | `/api/knowledge/documents` | List classified knowledge documents (paginated/filtered) |
| `POST` | `/api/knowledge/documents/{document_id}/process` | Index into ChromaDB & optionally extract with Gemini |
| `POST` | `/api/knowledge/documents/{document_id}/classify` | Human classification override |
| `POST` | `/api/knowledge/search` | Metadata-filtered multi-collection RAG search |
| `GET` | `/api/knowledge/requirements` | List extracted structured requirements |
| `GET` | `/api/knowledge/coverage` | List extracted coverages |
| `GET` | `/api/knowledge/exclusions` | List extracted exclusions |
| `GET` | `/api/knowledge/regulations` | List extracted regulatory obligations |
| `GET` | `/api/knowledge/conflicts` | List detected policy/version/brochure conflicts |
| `POST` | `/api/knowledge/{record_id}/verify` | Human verification of extracted record or document |
| `POST` | `/api/knowledge/answer` | Execute evidence-grounded LangGraph Q&A & persist claims |
| `GET` | `/api/knowledge/answers/{answer_id}` | Fetch persisted grounded answer, claims, conflicts & status |
| `GET` | `/api/knowledge/answers/{answer_id}/evidence` | Fetch supporting evidence items & provenance for an answer |
| `GET` | `/api/evaluation/summary` | Latest evaluation metrics summary |
| `POST` | `/api/evaluation/run` | Execute 52-case evaluation benchmark |
| `GET` | `/api/evaluation/results` | Paginated per-question evaluation results |
| `GET` | `/api/data-quality/summary` | Data quality & governance metrics |

---

## End-to-End Demonstration Script

With the server running on `http://localhost:8000` and `GEMINI_API_KEY` configured:

```bash
# 1. Check health (public) and bootstrap an admin account if needed
.venv/bin/python -m backend.app.services.auth_service --username admin --role admin
curl -s http://localhost:8000/health | python3 -m json.tool

# 2. Authenticate (stores HttpOnly PyJWT session cookie in cookies.txt)
curl -s -c cookies.txt -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"YOUR_ADMIN_PASSWORD"}' | python3 -m json.tool

# 3. Generate and upload synthetic insurance PDF
.venv/bin/python sample_data/generate_sample_pdfs.py
DOC_ID=$(curl -s -b cookies.txt -F "file=@sample_data/commercial_auto_requirements.pdf" http://localhost:8000/api/documents/upload | python3 -c "import sys, json; print(json.load(sys.stdin)['id'])")
echo "Uploaded Document ID: $DOC_ID"

# 4. Ingest into ChromaDB and test semantic RAG search
curl -s -b cookies.txt -X POST "http://localhost:8000/api/documents/$DOC_ID/ingest" | python3 -m json.tool
curl -s "http://localhost:8000/api/documents/$DOC_ID/search?query=telematics+discount&top_k=2" | python3 -m json.tool

# 5. Run LangGraph AI Analysis
ANALYSIS_ID=$(curl -s -b cookies.txt -X POST "http://localhost:8000/api/analysis/$DOC_ID/run" | python3 -c "import sys, json; print(json.load(sys.stdin)['id'])")
echo "Analysis ID: $ANALYSIS_ID"

# 6. Review and approve recommendations (reviewer identity enforced by session)
REC_ID=$(curl -s "http://localhost:8000/api/analysis/$ANALYSIS_ID/recommendations" | python3 -c "import sys, json; print(json.load(sys.stdin)[0]['id'])")
curl -s -b cookies.txt -X POST "http://localhost:8000/api/recommendations/$REC_ID/approve" \
  -H "Content-Type: application/json" \
  -d '{"notes":"Verified against underwriting guide"}' | python3 -m json.tool

# 7. Fetch Final Report & Audit Trail
curl -s "http://localhost:8000/api/reports/$ANALYSIS_ID" | python3 -m json.tool
curl -s "http://localhost:8000/api/audit" | python3 -m json.tool
```

---

## Security, Authentication & Rate Limiting

- **Public Portfolio Demo**: All read-only endpoints and `POST /api/knowledge/answer` (`ALLOW_PUBLIC_DEMO_QA=true`) work without sign-in so visitors/recruiters can explore the dashboard and run Grounded Q&A immediately, bounded by strict per-IP rate limits (`RATE_LIMIT_QA_PER_MINUTE=6`, `RATE_LIMIT_QA_PER_HOUR=30`, `RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS=10`).
- **PyJWT + `HttpOnly` Cookies**: Authentication uses `PyJWT` (`HS256`) stored in `HttpOnly` cookies (never persisted in `localStorage`) with `SameSite`, `Secure` (auto-enabled when `APP_ENV=production`), CSRF origin validation, scrypt password hashing, and SQLite `revoked_tokens` revocation on `/api/auth/logout`.
- **Admin Bootstrap**:
  - **Option A (CLI, recommended locally/Render shell)**: `.venv/bin/python -m backend.app.services.auth_service --username admin --role admin` (prompts interactively via `getpass`).
  - **Option B (Startup Env Vars)**: Set `AUTH_SECRET_KEY`, `AUTH_BOOTSTRAP_ADMIN_USERNAME`, and `AUTH_BOOTSTRAP_ADMIN_PASSWORD` before boot, then clear `AUTH_BOOTSTRAP_ADMIN_PASSWORD` once provisioned.
- **Rate Limiter Scope**: Uses a bounded LRU in-memory sliding-window limiter (`RATE_LIMIT_MAX_TRACKED_KEYS=10000`) tailored for single-worker Render Free deployment (`--workers 1`). Rate-limit counters reset on container restart and are not shared across multiple processes/instances (a multi-worker or horizontally scaled deployment requires Redis or another shared backend).
