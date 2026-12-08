"""Human-in-the-loop approval service with duplicate protection and persistent audit trail."""

import json
from typing import Any

from backend.app.agents.graph import build_insurance_workflow
from backend.app.database.database import db_session, record_audit_event, utc_now_iso


class RecommendationNotFoundError(LookupError):
    """Raised when a recommendation ID does not exist."""


class DuplicateApprovalError(ValueError):
    """Raised when a recommendation has already been approved or rejected."""


class ApprovalService:
    """Handles explicit human approval/rejection and LangGraph finalization."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path

    def list_recommendations(self, status_filter: str | None = None) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            if status_filter:
                rows = conn.execute(
                    """
                    SELECT r.*, d.filename AS document_filename
                    FROM recommendations r
                    JOIN analyses a ON r.analysis_id = a.id
                    JOIN documents d ON a.document_id = d.id
                    WHERE r.approval_status = ?
                    ORDER BY r.created_at DESC
                    """,
                    (status_filter,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT r.*, d.filename AS document_filename
                    FROM recommendations r
                    JOIN analyses a ON r.analysis_id = a.id
                    JOIN documents d ON a.document_id = d.id
                    ORDER BY r.created_at DESC
                    """
                ).fetchall()
        return [
            {
                "id": r["id"],
                "analysis_id": r["analysis_id"],
                "document_filename": r["document_filename"],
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

    def decide(
        self,
        recommendation_id: str,
        decision: str,
        reviewer: str,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record an explicit approve or reject decision and finalize analysis if complete."""
        if decision not in {"approved", "rejected"}:
            raise ValueError("Decision must be 'approved' or 'rejected'.")

        now = utc_now_iso()
        analysis_id: str

        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM recommendations WHERE id = ?",
                (recommendation_id,),
            ).fetchone()
            if not row:
                raise RecommendationNotFoundError(
                    f"Recommendation '{recommendation_id}' not found."
                )

            if row["approval_status"] != "pending":
                raise DuplicateApprovalError(
                    f"Recommendation '{recommendation_id}' was already '{row['approval_status']}' "
                    f"by {row['reviewer']} at {row['reviewed_at']}."
                )

            analysis_id = row["analysis_id"]
            conn.execute(
                """
                UPDATE recommendations
                SET approval_status = ?, reviewer = ?, reviewer_notes = ?, reviewed_at = ?
                WHERE id = ? AND approval_status = 'pending'
                """,
                (decision, reviewer, notes, now, recommendation_id),
            )
            record_audit_event(
                conn,
                event_type=f"recommendation_{decision}",
                entity_type="recommendation",
                entity_id=recommendation_id,
                actor=reviewer,
                details={
                    "analysis_id": analysis_id,
                    "requirement_code": row["requirement_code"],
                    "notes": notes,
                },
            )

            remaining = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM recommendations
                WHERE analysis_id = ? AND approval_status = 'pending'
                """,
                (analysis_id,),
            ).fetchone()["cnt"]

        if remaining == 0:
            self._finalize_analysis_via_langgraph(analysis_id)

        return {
            "recommendation_id": recommendation_id,
            "approval_status": decision,
            "reviewer": reviewer,
            "reviewer_notes": notes,
            "reviewed_at": now,
            "message": f"Recommendation {decision} successfully.",
        }

    def _finalize_analysis_via_langgraph(self, analysis_id: str) -> None:
        """Resume LangGraph final_report node once all human decisions are recorded."""
        with db_session(self.db_path) as conn:
            analysis = conn.execute(
                "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
            if not analysis:
                return
            doc = conn.execute(
                "SELECT filename FROM documents WHERE id = ?", (analysis["document_id"],)
            ).fetchone()
            reqs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM requirements WHERE analysis_id = ?", (analysis_id,)
                ).fetchall()
            ]
            recs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM recommendations WHERE analysis_id = ?", (analysis_id,)
                ).fetchall()
            ]
            test_cases = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM test_cases WHERE analysis_id = ?", (analysis_id,)
                ).fetchall()
            ]

        workflow = build_insurance_workflow()
        resume_state = {
            "analysis_id": analysis_id,
            "document_id": analysis["document_id"],
            "filename": doc["filename"] if doc else "",
            "resume_final_report": True,
            "requirements": reqs,
            "recommendations": recs,
            "test_cases": test_cases,
            "missing_information": json.loads(analysis["missing_info_json"]),
            "conflicts": [],
            "execution_log": json.loads(analysis["execution_log_json"]),
        }
        final_state = workflow.invoke(resume_state)

        with db_session(self.db_path) as conn:
            conn.execute(
                """
                UPDATE analyses
                SET status = ?, current_node = ?, execution_log_json = ?,
                    final_report_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    "completed",
                    "final_report",
                    json.dumps(final_state.get("execution_log", [])),
                    json.dumps(final_state.get("final_report")),
                    utc_now_iso(),
                    analysis_id,
                ),
            )
            record_audit_event(
                conn,
                event_type="analysis_completed",
                entity_type="analysis",
                entity_id=analysis_id,
                actor="langgraph_agent",
                details=final_state.get("final_report") or {},
            )
