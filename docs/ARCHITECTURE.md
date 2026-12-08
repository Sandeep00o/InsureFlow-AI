# InsureFlow AI Architecture

InsureFlow AI is structured as a **modular monolith** backed by FastAPI, SQLite, ChromaDB, Sentence Transformers, LangGraph, and Google Gemini.

## Layered Architecture

```mermaid
flowchart TD
    UI["Frontend Dashboard (HTML5 / CSS3 / Vanilla JS)"] --> API["FastAPI REST API Layer"]
    API --> DocSvc["Document Service (PyMuPDF + Validation + SHA-256)"]
    API --> AnalysisSvc["Analysis Service"]
    API --> ApprovalSvc["Human Approval Service"]
    API --> ReportSvc["Reporting & Audit Service"]

    DocSvc --> RAG["RAG Pipeline (Chunking + all-MiniLM-L6-v2 + ChromaDB)"]
    SourceSvc["Source Registry & Safe Acquisition"] --> DocClassify["11-Class Document Classifier"]
    DocClassify --> KnowledgeSvc["Insurance Knowledge & Conflict Services"]
    KnowledgeSvc --> KRAG["Multi-Collection Hybrid Knowledge RAG (Dense + BM25 + RRF)"]
    EvalSvc["52-Case Retrieval + 32-Case Claim Eval"] --> KRAG
    AnswerSvc["Grounded Answer & Claim Verification Service"] --> KRAG
    AnswerSvc --> AnswerGraph["LangGraph Grounded Q&A Workflow"]
    AnswerGraph --> LLM["Google Gen AI SDK (Gemini Structured Outputs)"]
    AnalysisSvc --> Graph["LangGraph StateGraph Orchestrator"]
    ApprovalSvc --> Graph
    Graph --> Tools["Agent Tools (search, retrieve, validate, missing_info, test_cases)"]
    Graph --> LLM
    Tools --> RAG
    KnowledgeSvc --> LLM

    DocSvc --> DB["SQLite Persistence + Local PDF Uploads"]
    SourceSvc --> DB
    KnowledgeSvc --> DB
    AnswerSvc --> DB
    EvalSvc --> DB
    AnalysisSvc --> DB
    ApprovalSvc --> DB
    ReportSvc --> DB
    RAG --> Chroma["ChromaDB Persistent Vector Store"]
    KRAG --> Chroma
```

## Module Responsibilities

1. **API Layer (`backend/app/api/`)**: Request validation, safe HTTP error mapping, Swagger documentation, and dependency injection.
2. **Document Processing (`backend/app/services/document_service.py`, `backend/app/rag/ingestion.py`)**: Validates PDF extensions, magic bytes (`%PDF-`), file sizes, SHA-256 deduplication, and extracts page-level text/metadata via PyMuPDF. Empty or unreadable PDFs are rejected.
3. **RAG Layer (`backend/app/rag/`)**: Normalizes whitespace, splits text into configurable overlapping chunks (`CHUNK_SIZE`, `CHUNK_OVERLAP`), generates normalized embeddings with `all-MiniLM-L6-v2`, and persists vectors with provenance metadata (`document_id`, `filename`, `page_number`, `chunk_id`) in ChromaDB.
4. **Agent Orchestration (`backend/app/agents/`)**: Typed `AnalysisState` and compiled LangGraph `StateGraph` orchestrating extraction, retrieval, deterministic validation, retry loops, missing-information handling, recommendation generation, human review preparation, and final reporting.
5. **Tool Execution (`backend/app/tools/insurance_tools.py`)**: Five typed tools (`search_requirements`, `retrieve_document_evidence`, `validate_requirement`, `identify_missing_information`, `generate_test_cases`) combining deterministic rule checks with semantic retrieval and structured QA generation.
6. **Evidence-Grounded Answer Generation & Claim Verification (`backend/app/services/grounding_service.py`, `backend/app/services/answer_service.py`, `backend/app/agents/answer_graph.py`)**: Hybrid RRF retrieval coupled with pre-LLM evidence validation (`validate_retrieved_evidence`, `detect_passage_conflicts`), short-circuiting on insufficient evidence before calling Gemini, strict Pydantic `GroundedAnswer` / `GroundedClaim` / `RetrievedEvidence` schemas, and independent post-generation claim verification (`verify_claims_against_evidence`) enforcing evidence ID provenance, numeric consistency, polarity agreement, product/version alignment, and `verified` vs `unverified` source status.
7. **Persistence (`backend/app/database/database.py`)**: SQLite tables for `documents`, `analyses`, `requirements`, `recommendations`, `test_cases`, `grounded_answers`, `grounded_answer_evidence`, and `audit_events`.
8. **Human Approval (`backend/app/services/approval_service.py`)**: Atomic approval/rejection with duplicate-action prevention (`409 Conflict`), immutable audit trail, and automatic LangGraph finalization upon completion.
9. **Frontend (`frontend/`)**: Single-page enterprise SaaS dashboard served directly by FastAPI with strict HTML escaping against XSS, including a dedicated Grounded Q&A section (`section-qa`) with expandable evidence provenance per claim and status badges.

## Security & Trust Boundaries

- **Prompt Injection Defense**: Uploaded PDFs are treated as untrusted data. Document text is sanitized and enclosed in `<untrusted_document_content>` delimiters with explicit system instructions forbidding instruction overrides.
- **Path Traversal Prevention**: Uploaded filenames are stripped to safe basenames and resolved strictly inside `UPLOAD_DIR`.
- **Governance Guardrail**: AI-generated recommendations always start with `approval_status = "pending"`, carry explicit AI-generated disclaimers, and cannot be auto-approved by the agent.
- **Secret Protection**: API keys are loaded solely via `.env` / environment variables and never returned in API responses or stack traces.
