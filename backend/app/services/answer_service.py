"""Service orchestrating the LangGraph grounded answer workflow and SQLite persistence."""

import json
import uuid
from typing import Any

from backend.app.agents.answer_graph import build_grounded_answer_workflow
from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.models.answer_schemas import AnswerQuestionRequest, ConflictingEvidenceRecord, RetrievedEvidence
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.services.grounding_service import classify_document_relationships
from backend.app.services.llm_service import GeminiService


class AnswerNotFoundError(LookupError):
    """Raised when a grounded answer ID does not exist."""


class AnswerService:
    """Runs grounded Q&A via LangGraph and persists answers & evidence provenance."""

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: KnowledgeVectorStore | None = None,
        llm_service: GeminiService | None = None,
        db_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._vector_store = vector_store
        self.llm_service = llm_service or GeminiService(settings=self.settings)
        self.db_path = db_path

    @property
    def vector_store(self) -> KnowledgeVectorStore:
        if self._vector_store is None:
            self._vector_store = KnowledgeVectorStore(chroma_path=self.settings.CHROMA_PATH)
        return self._vector_store

    def answer_question(self, request: AnswerQuestionRequest) -> dict[str, Any]:
        """Execute LangGraph grounded answer workflow, persist answer & evidence, and return response."""
        workflow = build_grounded_answer_workflow(
            vector_store=self.vector_store,
            llm_service=self.llm_service,
            db_path=self.db_path,
        )
        initial_state = {
            "question": request.question,
            "insurer": request.insurer,
            "product": request.product,
            "product_uin": request.product_uin,
            "document_version": request.document_version,
            "jurisdiction": request.jurisdiction,
            "document_type": request.document_type,
            "data_origin": request.data_origin,
            "include_brochures": request.include_brochures,
            "top_k": request.top_k,
            "retry_count": 0,
            "max_retries": 1,
            "execution_log": [],
        }

        final_state = workflow.invoke(initial_state)
        ans = dict(final_state["final_answer"])
        answer_id = str(uuid.uuid4())
        now = utc_now_iso()
        ans["answer_id"] = answer_id
        ans["created_at"] = now

        filters_used = {
            k: v
            for k, v in {
                "insurer": request.insurer,
                "product": request.product,
                "product_uin": request.product_uin,
                "document_version": request.document_version,
                "jurisdiction": request.jurisdiction,
                "document_type": request.document_type,
                "data_origin": request.data_origin,
                "include_brochures": request.include_brochures,
            }.items()
            if v is not None and v is not False
        }

        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO grounded_answers (
                    answer_id, question, filters_json, answer_summary, claims_json,
                    missing_info_json, conflicting_evidence_json, limitations_json,
                    overall_status, execution_log_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    answer_id,
                    ans["question"],
                    json.dumps(filters_used),
                    ans["answer_summary"],
                    json.dumps(ans.get("claims", [])),
                    json.dumps(ans.get("missing_information", [])),
                    json.dumps(ans.get("conflicting_evidence", [])),
                    json.dumps(ans.get("limitations", [])),
                    ans["overall_status"],
                    json.dumps(ans.get("execution_log", [])),
                    now,
                ),
            )
            for ev in ans.get("supporting_evidence", []):
                conn.execute(
                    """
                    INSERT INTO grounded_answer_evidence (row_id, answer_id, evidence_id, evidence_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (str(uuid.uuid4()), answer_id, ev["evidence_id"], json.dumps(ev)),
                )
            record_audit_event(
                conn,
                event_type="grounded_answer_generated",
                entity_type="grounded_answer",
                entity_id=answer_id,
                actor="langgraph_qa",
                details={
                    "overall_status": ans["overall_status"],
                    "claims_count": len(ans.get("claims", [])),
                    "evidence_count": len(ans.get("supporting_evidence", [])),
                    "conflicts_count": len(ans.get("conflicting_evidence", [])),
                },
            )

        return ans

    def get_answer(self, answer_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM grounded_answers WHERE answer_id = ?", (answer_id,)
            ).fetchone()
            if not row:
                raise AnswerNotFoundError(f"Grounded answer '{answer_id}' not found.")
            ev_rows = conn.execute(
                "SELECT evidence_json FROM grounded_answer_evidence WHERE answer_id = ? ORDER BY evidence_id ASC",
                (answer_id,),
            ).fetchall()

        ev_list = [json.loads(r["evidence_json"]) for r in ev_rows]
        conf_list = json.loads(row["conflicting_evidence_json"])
        related_docs = classify_document_relationships(
            [RetrievedEvidence.model_validate(e) for e in ev_list],
            [ConflictingEvidenceRecord.model_validate(c) for c in conf_list],
        )

        return {
            "answer_id": row["answer_id"],
            "question": row["question"],
            "answer_summary": row["answer_summary"],
            "claims": json.loads(row["claims_json"]),
            "supporting_evidence": ev_list,
            "missing_information": json.loads(row["missing_info_json"]),
            "conflicting_evidence": conf_list,
            "related_documents": related_docs,
            "limitations": json.loads(row["limitations_json"]),
            "overall_status": row["overall_status"],
            "execution_log": json.loads(row["execution_log_json"]),
            "created_at": row["created_at"],
        }

    def get_answer_evidence(self, answer_id: str) -> dict[str, Any]:
        ans = self.get_answer(answer_id)
        return {
            "answer_id": answer_id,
            "question": ans["question"],
            "supporting_evidence": ans["supporting_evidence"],
            "total": len(ans["supporting_evidence"]),
        }
