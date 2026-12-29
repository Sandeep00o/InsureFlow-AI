"""SQLite persistence layer for documents, analyses, approvals, and audit trails."""

from contextlib import contextmanager
import json
import sqlite3
from typing import Any, Generator
import uuid
from datetime import datetime, timezone

from backend.app.config import get_settings


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with row factory and foreign keys enabled."""
    resolved_path = db_path or get_settings().sqlite_path
    conn = sqlite3.connect(resolved_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager that commits on success and rolls back on exception."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | None = None) -> None:
    """Initialize SQLite schema tables if they do not exist."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                file_hash TEXT UNIQUE NOT NULL,
                file_size INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                ingestion_status TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                status TEXT NOT NULL,
                current_node TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0,
                execution_log_json TEXT NOT NULL,
                missing_info_json TEXT NOT NULL,
                final_report_json TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS requirements (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                requirement_code TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                source_document TEXT NOT NULL,
                source_page INTEGER NOT NULL,
                supporting_evidence TEXT NOT NULL,
                validation_status TEXT NOT NULL,
                validation_notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS recommendations (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                requirement_id TEXT NOT NULL,
                requirement_code TEXT NOT NULL,
                proposed_configuration TEXT NOT NULL,
                business_justification TEXT NOT NULL,
                supporting_evidence TEXT NOT NULL,
                source_references_json TEXT NOT NULL,
                confidence_indicator REAL NOT NULL,
                validation_status TEXT NOT NULL,
                approval_status TEXT NOT NULL DEFAULT 'pending',
                reviewer TEXT,
                reviewer_notes TEXT,
                reviewed_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS test_cases (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                test_case_code TEXT NOT NULL,
                requirement_id TEXT NOT NULL,
                scenario_type TEXT NOT NULL,
                description TEXT NOT NULL,
                preconditions TEXT NOT NULL,
                input_data TEXT NOT NULL,
                expected_output TEXT NOT NULL,
                priority TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_events (
                id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sources (
                source_id TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                source_url TEXT UNIQUE NOT NULL,
                source_domain TEXT NOT NULL,
                source_type TEXT NOT NULL,
                jurisdiction TEXT NOT NULL,
                insurer_name TEXT,
                product_category TEXT,
                retrieval_method TEXT NOT NULL,
                last_checked_at TEXT,
                status TEXT NOT NULL DEFAULT 'registered',
                terms_or_license_notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS knowledge_documents (
                document_id TEXT PRIMARY KEY,
                source_id TEXT,
                title TEXT NOT NULL,
                filename TEXT NOT NULL,
                original_url TEXT,
                local_file_path TEXT NOT NULL,
                checksum TEXT UNIQUE NOT NULL,
                file_size INTEGER NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                document_type TEXT NOT NULL,
                classification_confidence REAL NOT NULL DEFAULT 0.0,
                classification_explanation TEXT NOT NULL DEFAULT '',
                classification_verified INTEGER NOT NULL DEFAULT 0,
                jurisdiction TEXT NOT NULL DEFAULT 'India',
                insurer_name TEXT NOT NULL DEFAULT 'Unknown',
                product_name TEXT NOT NULL DEFAULT 'Not specified',
                product_uin TEXT,
                effective_from TEXT NOT NULL DEFAULT 'unknown',
                effective_to TEXT NOT NULL DEFAULT 'unknown',
                publication_date TEXT NOT NULL DEFAULT 'unknown',
                retrieved_at TEXT NOT NULL,
                document_version TEXT NOT NULL DEFAULT 'unknown',
                verification_status TEXT NOT NULL DEFAULT 'unverified',
                processing_status TEXT NOT NULL DEFAULT 'acquired',
                data_origin TEXT NOT NULL DEFAULT 'real_official',
                rag_collection TEXT,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (source_id) REFERENCES sources(source_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS source_discovery_jobs (
                job_id TEXT PRIMARY KEY,
                source_id TEXT,
                target_url TEXT NOT NULL,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                discovered_urls_json TEXT NOT NULL DEFAULT '[]',
                acquired_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                FOREIGN KEY (source_id) REFERENCES sources(source_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS knowledge_requirements (
                record_id TEXT PRIMARY KEY,
                requirement_id TEXT NOT NULL,
                requirement_text TEXT NOT NULL,
                requirement_category TEXT NOT NULL,
                requirement_type TEXT NOT NULL,
                jurisdiction TEXT NOT NULL,
                product_category TEXT NOT NULL,
                insurer TEXT NOT NULL,
                product_name TEXT NOT NULL,
                applicable_conditions TEXT,
                mandatory_or_optional TEXT NOT NULL,
                source_document_id TEXT NOT NULL,
                source_page INTEGER NOT NULL,
                source_section TEXT,
                exact_source_excerpt TEXT NOT NULL,
                effective_date TEXT NOT NULL DEFAULT 'unknown',
                extraction_confidence REAL NOT NULL,
                human_verification_status TEXT NOT NULL DEFAULT 'unverified',
                verified_by TEXT,
                verification_notes TEXT,
                verified_at TEXT,
                data_origin TEXT NOT NULL DEFAULT 'real_official',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_document_id) REFERENCES knowledge_documents(document_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_coverages (
                record_id TEXT PRIMARY KEY,
                source_document_id TEXT NOT NULL,
                coverage_name TEXT NOT NULL,
                description TEXT NOT NULL,
                coverage_limit TEXT,
                sub_limit TEXT,
                eligibility_conditions TEXT,
                waiting_period TEXT,
                applicable_exceptions TEXT,
                source_page INTEGER NOT NULL,
                source_section TEXT,
                source_reference TEXT NOT NULL,
                extraction_confidence REAL NOT NULL DEFAULT 0.8,
                human_verification_status TEXT NOT NULL DEFAULT 'unverified',
                verified_by TEXT,
                verification_notes TEXT,
                verified_at TEXT,
                data_origin TEXT NOT NULL DEFAULT 'real_official',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_document_id) REFERENCES knowledge_documents(document_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_exclusions (
                record_id TEXT PRIMARY KEY,
                source_document_id TEXT NOT NULL,
                exclusion_name TEXT NOT NULL,
                exclusion_description TEXT NOT NULL,
                exclusion_scope TEXT NOT NULL DEFAULT 'unspecified',
                applicability_conditions TEXT,
                waiver_or_add_on_information TEXT,
                source_page INTEGER NOT NULL,
                source_section TEXT,
                source_reference TEXT NOT NULL,
                extraction_confidence REAL NOT NULL DEFAULT 0.8,
                human_verification_status TEXT NOT NULL DEFAULT 'unverified',
                verified_by TEXT,
                verification_notes TEXT,
                verified_at TEXT,
                data_origin TEXT NOT NULL DEFAULT 'real_official',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_document_id) REFERENCES knowledge_documents(document_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_policy_conditions (
                record_id TEXT PRIMARY KEY,
                source_document_id TEXT NOT NULL,
                conditions_before_policy_issuance TEXT,
                conditions_during_policy_period TEXT,
                conditions_at_claim_time TEXT,
                renewal_conditions TEXT,
                cancellation_conditions TEXT,
                grievance_conditions TEXT,
                source_page INTEGER NOT NULL,
                source_reference TEXT NOT NULL,
                human_verification_status TEXT NOT NULL DEFAULT 'unverified',
                verified_by TEXT,
                verification_notes TEXT,
                verified_at TEXT,
                data_origin TEXT NOT NULL DEFAULT 'real_official',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_document_id) REFERENCES knowledge_documents(document_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_regulations (
                record_id TEXT PRIMARY KEY,
                source_document_id TEXT NOT NULL,
                regulation_name TEXT NOT NULL,
                section_or_regulation_number TEXT,
                obligation TEXT NOT NULL,
                regulated_entity TEXT,
                applicability TEXT,
                jurisdiction TEXT NOT NULL DEFAULT 'India',
                publication_date TEXT NOT NULL DEFAULT 'unknown',
                effective_date TEXT NOT NULL DEFAULT 'unknown',
                source_page INTEGER NOT NULL,
                source_reference TEXT NOT NULL,
                human_verification_status TEXT NOT NULL DEFAULT 'unverified',
                verified_by TEXT,
                verification_notes TEXT,
                verified_at TEXT,
                data_origin TEXT NOT NULL DEFAULT 'real_official',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_document_id) REFERENCES knowledge_documents(document_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_conflicts (
                conflict_id TEXT PRIMARY KEY,
                conflict_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                document_a_id TEXT NOT NULL,
                document_b_id TEXT,
                summary TEXT NOT NULL,
                evidence_a TEXT NOT NULL,
                evidence_b TEXT NOT NULL,
                regulatory_status TEXT,
                data_origin TEXT NOT NULL DEFAULT 'real_official',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evaluation_runs (
                run_id TEXT PRIMARY KEY,
                dataset_version TEXT NOT NULL,
                total_cases INTEGER NOT NULL,
                passed_cases INTEGER NOT NULL,
                failed_cases INTEGER NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evaluation_results (
                result_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                category TEXT NOT NULL,
                question TEXT NOT NULL,
                expected_source_document TEXT NOT NULL,
                expected_page_or_section TEXT,
                passed INTEGER NOT NULL,
                retrieval_precision REAL NOT NULL,
                retrieval_recall REAL,
                evidence_attributed INTEGER NOT NULL,
                unsupported_claim INTEGER NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS grounded_answers (
                answer_id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                answer_summary TEXT NOT NULL,
                claims_json TEXT NOT NULL,
                missing_info_json TEXT NOT NULL,
                conflicting_evidence_json TEXT NOT NULL,
                limitations_json TEXT NOT NULL,
                overall_status TEXT NOT NULL,
                execution_log_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS grounded_answer_evidence (
                row_id TEXT PRIMARY KEY,
                answer_id TEXT NOT NULL,
                evidence_id TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                FOREIGN KEY (answer_id) REFERENCES grounded_answers(answer_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS revoked_tokens (
                jti TEXT PRIMARY KEY,
                expires_at INTEGER NOT NULL,
                revoked_at TEXT NOT NULL
            );
            """
        )


def record_audit_event(
    conn: sqlite3.Connection,
    event_type: str,
    entity_type: str,
    entity_id: str,
    actor: str = "system",
    details: dict[str, Any] | None = None,
) -> str:
    """Insert an immutable audit event record inside an active transaction."""
    event_id = str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO audit_events (id, event_type, entity_type, entity_id, actor, details_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event_id,
            event_type,
            entity_type,
            entity_id,
            actor,
            json.dumps(details or {}),
            utc_now_iso(),
        ),
    )
    return event_id
