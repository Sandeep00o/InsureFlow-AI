"""LangGraph analysis execution and persistence service."""

import json
import logging
import uuid
from typing import Any

from backend.app.agents.graph import build_insurance_workflow
from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.rag.ingestion import extract_pdf_content
from backend.app.rag.retrieval import VectorStore
from backend.app.services.document_service import DocumentService
from backend.app.services.llm_service import AIConfigurationError, GeminiService

logger = logging.getLogger(__name__)


class AnalysisNotFoundError(LookupError):
    """Raised when an analysis ID does not exist."""


class AnalysisService:
    """Coordinates document ingestion, LangGraph execution, and SQLite persistence."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_service: GeminiService | None = None,
        vector_store: VectorStore | None = None,
        document_service: DocumentService | None = None,
        db_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_service = llm_service or GeminiService(settings=self.settings)
        self._vector_store = vector_store
        self._document_service = document_service
        self.db_path = db_path

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore(chroma_path=self.settings.CHROMA_PATH)
        return self._vector_store

    @property
    def document_service(self) -> DocumentService:
        if self._document_service is None:
            self._document_service = DocumentService(
                settings=self.settings,
                vector_store=self._vector_store,
                db_path=self.db_path,
            )
        return self._document_service

    def run_analysis(self, document_id: str, top_k: int | None = None) -> dict[str, Any]:
        """Run the LangGraph multi-step analysis workflow on an uploaded document."""
        # Fail fast if AI is not configured before creating analysis artifacts
        self.llm_service.ensure_configured()

        doc_row = self.document_service.get_document_raw(document_id)
        if doc_row["ingestion_status"] != "ingested":
            self.document_service.ingest_document(document_id)

        extracted_pdf = extract_pdf_content(doc_row["stored_path"])
        analysis_id = str(uuid.uuid4())
        now = utc_now_iso()

        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO analyses (
                    id, document_id, status, current_node, retry_count,
                    execution_log_json, missing_info_json, final_report_json,
                    error_message, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    document_id,
                    "running",
                    "start",
                    0,
                    json.dumps([]),
                    json.dumps([]),
                    None,
                    None,
                    now,
                    now,
                ),
            )
            record_audit_event(
                conn,
                event_type="analysis_started",
                entity_type="analysis",
                entity_id=analysis_id,
                actor="user",
                details={"document_id": document_id, "filename": doc_row["filename"]},
            )

        workflow = build_insurance_workflow(
            llm_service=self.llm_service,
            vector_store=self.vector_store,
        )

        initial_state = {
            "analysis_id": analysis_id,
            "document_id": document_id,
            "filename": doc_row["filename"],
            "document_text": extracted_pdf.full_text,
            "top_k": top_k or self.settings.RETRIEVAL_TOP_K,
            "retry_count": 0,
            "max_retries": 1,
            "resume_final_report": False,
            "human_decision_complete": False,
            "execution_log": [],
        }

        try:
            final_state = workflow.invoke(initial_state)
        except AIConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Workflow execution failed for analysis %s", analysis_id)
            with db_session(self.db_path) as conn:
                conn.execute(
                    """
                    UPDATE analyses
                    SET status = ?, error_message = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    ("failed", str(exc), utc_now_iso(), analysis_id),
                )
                record_audit_event(
                    conn,
                    event_type="analysis_failed",
                    entity_type="analysis",
                    entity_id=analysis_id,
                    actor="system",
                    details={"error": str(exc)},
                )
            raise

        self._persist_workflow_outputs(analysis_id, document_id, final_state)
        return self.get_analysis(analysis_id)

    def _persist_workflow_outputs(
        self,
        analysis_id: str,
        document_id: str,
        state: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        reqs = state.get("requirements", [])
        recs = state.get("recommendations", [])
        test_cases = state.get("test_cases", [])
        missing_info = state.get("missing_information", [])
        conflicts = state.get("conflicts", [])
        exec_log = state.get("execution_log", [])
        status = state.get("status", "awaiting_approval")
        current_node = state.get("current_node", "human_review_preparation")
        retry_count = int(state.get("retry_count", 0))
        final_report = state.get("final_report")

        combined_missing = list(missing_info) + [
            {"type": "conflict", **c} for c in conflicts
        ]

        req_id_by_code: dict[str, str] = {}
        with db_session(self.db_path) as conn:
            for req in reqs:
                req_uuid = str(uuid.uuid4())
                code = str(req.get("requirement_code") or req.get("requirement_id"))
                req_id_by_code[code] = req_uuid
                conn.execute(
                    """
                    INSERT INTO requirements (
                        id, analysis_id, document_id, requirement_code, description,
                        category, priority, source_document, source_page,
                        supporting_evidence, validation_status, validation_notes, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        req_uuid,
                        analysis_id,
                        document_id,
                        code,
                        str(req.get("description", "")),
                        str(req.get("category", "Other")),
                        str(req.get("priority", "Medium")),
                        str(req.get("source_document", "")),
                        int(req.get("source_page", 1)),
                        str(req.get("supporting_evidence", "")),
                        str(req.get("validation_status", "pending")),
                        str(req.get("validation_notes", "")),
                        now,
                    ),
                )

            for rec in recs:
                rec_uuid = str(uuid.uuid4())
                code = str(rec.get("requirement_code"))
                req_uuid = req_id_by_code.get(code, code)
                conn.execute(
                    """
                    INSERT INTO recommendations (
                        id, analysis_id, requirement_id, requirement_code,
                        proposed_configuration, business_justification,
                        supporting_evidence, source_references_json,
                        confidence_indicator, validation_status, approval_status, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec_uuid,
                        analysis_id,
                        req_uuid,
                        code,
                        str(rec.get("proposed_configuration", "")),
                        str(rec.get("business_justification", "")),
                        str(rec.get("supporting_evidence", "")),
                        json.dumps(rec.get("source_references", [])),
                        float(rec.get("confidence_indicator", 0.5)),
                        str(rec.get("validation_status", "valid")),
                        str(rec.get("approval_status", "pending")),
                        now,
                    ),
                )

            for tc in test_cases:
                tc_uuid = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO test_cases (
                        id, analysis_id, test_case_code, requirement_id,
                        scenario_type, description, preconditions, input_data,
                        expected_output, priority, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tc_uuid,
                        analysis_id,
                        str(tc.get("test_case_id", "")),
                        str(tc.get("requirement_id", "")),
                        str(tc.get("scenario_type", "valid_input")),
                        str(tc.get("description", "")),
                        str(tc.get("preconditions", "")),
                        str(tc.get("input_data", "")),
                        str(tc.get("expected_output", "")),
                        str(tc.get("priority", "Medium")),
                        now,
                    ),
                )

            conn.execute(
                """
                UPDATE analyses
                SET status = ?, current_node = ?, retry_count = ?,
                    execution_log_json = ?, missing_info_json = ?,
                    final_report_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    current_node,
                    retry_count,
                    json.dumps(exec_log),
                    json.dumps(combined_missing),
                    json.dumps(final_report) if final_report else None,
                    now,
                    analysis_id,
                ),
            )
            record_audit_event(
                conn,
                event_type=f"analysis_{status}",
                entity_type="analysis",
                entity_id=analysis_id,
                actor="langgraph_agent",
                details={
                    "requirements_count": len(reqs),
                    "recommendations_count": len(recs),
                    "test_cases_count": len(test_cases),
                    "missing_or_conflicts": len(combined_missing),
                },
            )

    def get_analysis(self, analysis_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM analyses WHERE id = ?",
                (analysis_id,),
            ).fetchone()
        if not row:
            raise AnalysisNotFoundError(f"Analysis '{analysis_id}' not found.")
        return {
            "id": row["id"],
            "document_id": row["document_id"],
            "status": row["status"],
            "current_node": row["current_node"],
            "retry_count": row["retry_count"],
            "execution_log": json.loads(row["execution_log_json"]),
            "missing_information": json.loads(row["missing_info_json"]),
            "final_report": json.loads(row["final_report_json"]) if row["final_report_json"] else None,
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_analyses(self) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT a.*, d.filename AS document_filename
                FROM analyses a
                JOIN documents d ON a.document_id = d.id
                ORDER BY a.created_at DESC
                """
            ).fetchall()
        return [
            {
                "id": r["id"],
                "document_id": r["document_id"],
                "document_filename": r["document_filename"],
                "status": r["status"],
                "current_node": r["current_node"],
                "retry_count": r["retry_count"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def get_requirements(self, analysis_id: str) -> list[dict[str, Any]]:
        self.get_analysis(analysis_id)
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM requirements WHERE analysis_id = ? ORDER BY requirement_code ASC",
                (analysis_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recommendations(self, analysis_id: str) -> list[dict[str, Any]]:
        self.get_analysis(analysis_id)
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM recommendations WHERE analysis_id = ? ORDER BY requirement_code ASC",
                (analysis_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "analysis_id": r["analysis_id"],
                "requirement_id": r["requirement_id"],
                "requirement_code": r["requirement_code"],
                "proposed_configuration": r["proposed_configuration"],
                "business_justification": r["business_justification"],
                "supporting_evidence": r["supporting_evidence"],
                "source_references": json.loads(r["source_references_json"]),
                "confidence_indicator": r["confidence_indicator"],
                "validation_status": r["validation_status"],
                "approval_status": r["approval_status"],
                "is_ai_generated": True,
                "disclaimer": "AI-generated recommendation requiring human approval before production configuration.",
                "reviewer": r["reviewer"],
                "reviewer_notes": r["reviewer_notes"],
                "reviewed_at": r["reviewed_at"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
