"""Reporting, dashboard statistics, and audit trail service."""

import json
from typing import Any

from backend.app.database.database import db_session, utc_now_iso
from backend.app.services.analysis_service import AnalysisNotFoundError


class ReportService:
    """Aggregates real SQLite records for reports, dashboard metrics, and audit logs."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path

    def get_dashboard_summary(self) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            total_documents = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            requirements_extracted = conn.execute("SELECT COUNT(*) FROM requirements").fetchone()[0]
            pending_approvals = conn.execute(
                "SELECT COUNT(*) FROM recommendations WHERE approval_status = 'pending'"
            ).fetchone()[0]
            completed_workflows = conn.execute(
                "SELECT COUNT(*) FROM analyses WHERE status = 'completed'"
            ).fetchone()[0]
            audit_rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT 15"
            ).fetchall()

        recent_activity = [
            {
                "id": r["id"],
                "event_type": r["event_type"],
                "entity_type": r["entity_type"],
                "entity_id": r["entity_id"],
                "actor": r["actor"],
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in audit_rows
        ]
        return {
            "total_documents": total_documents,
            "requirements_extracted": requirements_extracted,
            "pending_approvals": pending_approvals,
            "completed_workflows": completed_workflows,
            "recent_activity": recent_activity,
        }

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "event_type": r["event_type"],
                "entity_type": r["entity_type"],
                "entity_id": r["entity_id"],
                "actor": r["actor"],
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_report(self, analysis_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            analysis = conn.execute(
                "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
            if not analysis:
                raise AnalysisNotFoundError(f"Analysis '{analysis_id}' not found.")

            doc = conn.execute(
                "SELECT filename FROM documents WHERE id = ?",
                (analysis["document_id"],),
            ).fetchone()
            reqs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM requirements WHERE analysis_id = ? ORDER BY requirement_code ASC",
                    (analysis_id,),
                ).fetchall()
            ]
            rec_rows = conn.execute(
                "SELECT * FROM recommendations WHERE analysis_id = ? ORDER BY requirement_code ASC",
                (analysis_id,),
            ).fetchall()
            test_cases = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM test_cases WHERE analysis_id = ? ORDER BY test_case_code ASC",
                    (analysis_id,),
                ).fetchall()
            ]
            audit_rows = conn.execute(
                """
                SELECT * FROM audit_events
                WHERE (entity_type = 'analysis' AND entity_id = ?)
                   OR (event_type IN ('recommendation_approved', 'recommendation_rejected')
                       AND details_json LIKE ?)
                ORDER BY created_at DESC
                """,
                (analysis_id, f"%{analysis_id}%"),
            ).fetchall()

        recommendations = [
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
            for r in rec_rows
        ]

        unresolved = [
            {
                "requirement_code": r["requirement_code"],
                "description": r["description"],
                "validation_status": r["validation_status"],
                "validation_notes": r["validation_notes"],
                "source_page": r["source_page"],
            }
            for r in reqs
            if r["validation_status"] != "valid"
        ]

        approval_history = [
            {
                "event_type": r["event_type"],
                "entity_id": r["entity_id"],
                "actor": r["actor"],
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in audit_rows
            if r["event_type"] in ("recommendation_approved", "recommendation_rejected")
        ]

        stored_summary = (
            json.loads(analysis["final_report_json"])
            if analysis["final_report_json"]
            else {
                "total_requirements": len(reqs),
                "total_recommendations": len(recommendations),
                "approved_recommendations": sum(
                    1 for rec in recommendations if rec["approval_status"] == "approved"
                ),
                "rejected_recommendations": sum(
                    1 for rec in recommendations if rec["approval_status"] == "rejected"
                ),
                "pending_recommendations": sum(
                    1 for rec in recommendations if rec["approval_status"] == "pending"
                ),
                "total_test_cases": len(test_cases),
                "unresolved_count": len(unresolved),
            }
        )

        return {
            "analysis_id": analysis_id,
            "document_id": analysis["document_id"],
            "document_filename": doc["filename"] if doc else "",
            "status": analysis["status"],
            "summary": stored_summary,
            "requirements": reqs,
            "recommendations": recommendations,
            "test_cases": test_cases,
            "unresolved_requirements": unresolved,
            "approval_history": approval_history,
            "generated_at": stored_summary.get("generated_at", utc_now_iso()),
        }
