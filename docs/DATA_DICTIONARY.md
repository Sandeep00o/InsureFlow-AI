# InsureFlow AI Data Dictionary

## SQLite Tables

### `sources`
- `source_id`: UUID primary key
- `source_name`: Human-readable name of the official portal
- `source_url`: Unique registered discovery URL
- `source_domain`: Normalized hostname
- `source_type`: `regulatory`, `insurer_policy`, `industry_statistics`, etc.
- `jurisdiction`: Regulatory jurisdiction (`India`, `US`, `UK`, etc.)
- `insurer_name`: Authority or insurer name
- `product_category`: Insurance line (e.g., `Health Insurance`)
- `retrieval_method`: `html_discovery`, `direct_pdf`, or `manual_import`
- `last_checked_at`: ISO-8601 UTC timestamp of last network check
- `status`: `registered`, `active`, `unavailable`, `blocked`
- `terms_or_license_notes`: Licensing/usage notes

### `knowledge_documents`
- `document_id`: UUID primary key
- `source_id`: Foreign key to `sources.source_id`
- `title`, `filename`, `original_url`, `local_file_path`
- `checksum`: Unique SHA-256 hex digest preventing duplicate ingestion
- `file_size`, `page_count`
- `document_type`: One of the 11 domain classifications (`Regulatory legislation`, `IRDAI regulations`, `IRDAI circulars`, `Insurance policy wordings`, `Customer Information Sheets`, `Product brochures`, `Policy schedules`, `Claims forms`, `Annual reports`, `Industry statistics`, `Other supporting material`)
- `classification_confidence`, `classification_explanation`, `classification_verified`
- `jurisdiction`, `insurer_name`, `product_name`, `product_uin`
- `effective_from`, `effective_to`, `publication_date`: ISO date or `"unknown"` when unverifiable
- `retrieved_at`, `document_version`
- `verification_status`: `unverified`, `verified`, `rejected`
- `processing_status`: `acquired`, `classified`, `indexed`, `extracted`, `failed`
- `data_origin`: `real_official`, `user_upload`, or `synthetic`
- `rag_collection`: Target ChromaDB collection (`regulatory_knowledge`, `policy_wordings`, `customer_information_sheets`, `insurance_requirements`, `industry_statistics`)
- `chunk_count`, `error_message`

### Structured Knowledge Tables
- `knowledge_requirements`: `requirement_id`, `requirement_text`, `requirement_category`, `requirement_type`, `jurisdiction`, `product_category`, `insurer`, `product_name`, `applicable_conditions`, `mandatory_or_optional`, `source_document_id`, `source_page`, `source_section`, `exact_source_excerpt`, `effective_date`, `extraction_confidence`, `human_verification_status`, `verified_by`, `verification_notes`, `verified_at`, `data_origin`.
- `knowledge_coverages`: `coverage_name`, `description`, `coverage_limit`, `sub_limit`, `eligibility_conditions`, `waiting_period`, `applicable_exceptions`, `source_page`, `source_section`, `source_reference`, `human_verification_status`, `data_origin`.
- `knowledge_exclusions`: `exclusion_name`, `exclusion_description`, `exclusion_scope` (`standard`, `product_specific`, `unspecified`), `applicability_conditions`, `waiver_or_add_on_information`, `source_page`, `source_section`, `source_reference`, `human_verification_status`, `data_origin`.
- `knowledge_policy_conditions`: `conditions_before_policy_issuance`, `conditions_during_policy_period`, `conditions_at_claim_time`, `renewal_conditions`, `cancellation_conditions`, `grievance_conditions`, `source_page`, `source_reference`, `data_origin`.
- `knowledge_regulations`: `regulation_name`, `section_or_regulation_number`, `obligation`, `regulated_entity`, `applicability`, `jurisdiction`, `publication_date`, `effective_date`, `source_page`, `source_reference`, `human_verification_status`, `data_origin`.
- `knowledge_conflicts`: `conflict_id`, `conflict_type` (`policy_vs_cis`, `policy_vs_brochure`, `policy_vs_regulation`, `version_mismatch`, `internal_contradiction`), `severity`, `document_a_id`, `document_b_id`, `summary`, `evidence_a`, `evidence_b`, `regulatory_status`, `data_origin`.

### Evaluation & Audit Tables
- `evaluation_runs`, `evaluation_results`: Stores reproducible benchmark runs and per-question metrics.
- `source_discovery_jobs`: Logs discovery/sync runs and errors.
- `audit_events`: Immutable log of uploads, acquisitions, classifications, extractions, human verifications, and approvals.
