# InsureFlow AI LangGraph Workflow

## StateGraph Topology

```mermaid
flowchart TD
    START([START]) --> Entry{resume_final_report?}
    Entry -- No --> Extract[requirement_extraction]
    Entry -- Yes --> Final[final_report]

    Extract --> Retrieve[document_retrieval]
    Retrieve --> Validate[requirement_validation]

    Validate --> Support{Sufficient support?}
    Support -- Yes --> Recommend[configuration_recommendation]
    Support -- Retry < max_retries --> Retry[retry_retrieval]
    Retry --> Retrieve
    Support -- No / Retries exhausted --> Missing[mark_missing_information]

    Missing --> HasReqs{Requirements > 0?}
    HasReqs -- Yes --> Recommend
    HasReqs -- No --> Prep[human_review_preparation]

    Recommend --> Prep
    Prep --> Decided{All decisions made?}
    Decided -- No: awaiting_approval --> PAUSE([END / Await Human API])
    Decided -- Yes --> Final
    Final --> DONE([END])
```

## Execution Lifecycle

1. **Requirement Extraction Node**: Calls Gemini with a strict Pydantic `ExtractedRequirementsBatch` schema to extract requirements, categories, priorities, 1-based page numbers, and verbatim supporting quotes.
2. **Document Retrieval Node**: Invokes `retrieve_document_evidence` against ChromaDB for each extracted requirement. On retries (`retry_count > 0`), widens `top_k` dynamically.
3. **Requirement Validation Node**: Runs deterministic business rules (`validate_requirement`) and conflict/gap detection (`identify_missing_information`), checking description completeness, numeric rules for quantitative categories, ambiguous terms (`TBD`, `pending clarification`), lexical evidence grounding, and contradicting directives.
4. **Conditional Routing**:
   - Sufficient support routes directly to `configuration_recommendation`.
   - Insufficient support retries retrieval once (`max_retries = 1`) before routing to `mark_missing_information`.
5. **Configuration Recommendation & Test Case Generation Node**: Uses Gemini structured outputs to propose grounded policy configurations (with confidence scores and chunk citations) and QA test scenarios across `valid_input`, `invalid_input`, `boundary_condition`, `missing_information`, and `conflicting_rules`.
6. **Human Review Preparation Node**: Sets `approval_status = "pending"` and pauses the analysis in `awaiting_approval` state in SQLite.
7. **Human Decision & Final Report Node**: When a reviewer calls `/api/recommendations/{id}/approve` or `/reject` on the last pending item, `ApprovalService` hydrates the persisted state from SQLite and invokes the LangGraph `StateGraph` with `resume_final_report=True`, executing `final_report` and marking the workflow `completed`.

## Knowledge Base Acquisition & Verification Workflow

1. **Source Registration & Discovery**: Official regulatory and insurer portals are registered in `sources` and checked against `ALLOWED_SOURCE_DOMAINS`, SSRF IP checks (with RFC 6052 NAT64 unwrapping), `robots.txt`, rate limits, and safe redirects.
2. **Acquisition & Classification**: Validated PDFs (`%PDF-` signature, PyMuPDF text check, SHA-256 deduplication) are stored under `KNOWLEDGE_DIR` and classified into 11 domain categories with confidence scores and explanations.
3. **Namespace Indexing & Extraction**: Chunks are indexed into one of 5 ChromaDB collections (`regulatory_knowledge`, `policy_wordings`, `customer_information_sheets`, `insurance_requirements`, `industry_statistics`). When `GEMINI_API_KEY` is configured, structured requirements, coverages, exclusions, policy conditions, and regulatory obligations are extracted with page-level provenance.
4. **Conflict, Missing Info & Human Verification**: `KnowledgeService` detects version mismatches, policy-vs-brochure conflicts, policy-vs-CIS conflicts, metadata gaps, and regulatory alignment status (`Potential concern`, `Requires verification`, `Insufficient evidence`) while preserving human verification audit trails.

## Evidence-Grounded Q&A Workflow (`backend/app/agents/answer_graph.py`)

```mermaid
flowchart TD
    QSTART([START]) --> UQ[understand_query]
    UQ --> RE[retrieve_evidence]
    RE --> VE[validate_evidence]
    VE --> RetryCond{Empty & retries < 1?}
    RetryCond -- Yes --> RRet[retry_retrieval]
    RRet --> RE
    RetryCond -- No --> Miss[check_missing_information]
    Miss --> Conf[check_conflicts]
    Conf --> Suff{Valid evidence exists?}
    Suff -- No --> Insuff[insufficient_evidence]
    Suff -- Yes --> Gen[generate_structured_answer]
    Gen --> VClaims[validate_claims]
    VClaims --> Fin[finalize_answer]
    Insuff --> Fin
    Fin --> QEND([END])
```

1. **Query Understanding (`understand_query`)**: Extracts conservative explicit filters (`insurer`, `product`, `product_uin`, `document_version`, `jurisdiction`, `document_type`) via `analyze_query_metadata`; routes pure regulatory queries to `regulatory_knowledge` on pass 0.
2. **Evidence Retrieval (`retrieve_evidence`)**: Calls hybrid dense + BM25 + RRF retrieval and falls back once (`retry_retrieval`, relaxing inferred query filters) if zero hits return.
3. **Pre-LLM Evidence Validation (`validate_evidence`, `check_missing_information`, `check_conflicts`)**: Enforces 1-based page numbers, deduplicates identical excerpts, flags jurisdiction mismatches, version mismatches, unresolved placeholders (`TBD`, `pending clarification`), unverified source origin, and detects pairwise `policy_vs_brochure`, `policy_vs_cis`, `version_mismatch`, and `clause_contradiction` conflicts while preserving precedence rules.
4. **Short-Circuit vs. Grounded Generation (`insufficient_evidence` vs `generate_structured_answer`)**: Skips Gemini completely when no valid evidence exists; otherwise encloses raw excerpts in `<untrusted_document_content>` delimiters and enforces `GroundedAnswerLLM`.
5. **Independent Claim Verification (`validate_claims`, `finalize_answer`)**: Verifies every claim against its cited `supporting_evidence_ids` (dropping/marking hallucinated IDs, wrong-product/wrong-version citations, numeric mismatches, and opposite polarity as `unsupported_claim`) before persisting to `grounded_answers` and `grounded_answer_evidence`.
