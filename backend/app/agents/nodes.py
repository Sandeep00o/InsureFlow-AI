"""LangGraph workflow nodes for InsureFlow AI."""

from datetime import datetime, timezone
import logging
from typing import Any

from backend.app.agents.state import AnalysisState
from backend.app.rag.retrieval import VectorStore
from backend.app.services.llm_service import GeminiService
from backend.app.tools.insurance_tools import (
    generate_test_cases,
    identify_missing_information,
    retrieve_document_evidence,
    search_requirements,
    validate_requirement,
)

logger = logging.getLogger(__name__)


def _log_entry(node: str, status: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "node": node,
        "status": status,
        "message": message,
        "details": details or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class InsuranceWorkflowNodes:
    """Container binding dependencies (LLM service, VectorStore) into LangGraph node callables."""

    def __init__(
        self,
        llm_service: GeminiService | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.llm_service = llm_service or GeminiService()
        self.vector_store = vector_store or VectorStore()

    def requirement_extraction_node(self, state: AnalysisState) -> dict[str, Any]:
        """Node 1: Extract structured insurance requirements using Gemini."""
        logs = list(state.get("execution_log", []))
        filename = state["filename"]
        doc_text = state["document_text"]

        batch = self.llm_service.extract_requirements(
            document_text=doc_text,
            filename=filename,
        )
        extracted: list[dict[str, Any]] = []
        for idx, req in enumerate(batch.requirements, start=1):
            item = req.model_dump(mode="json")
            item["requirement_code"] = item.get("requirement_id") or f"REQ-{idx:03d}"
            item["source_document"] = filename
            item["validation_status"] = "pending"
            extracted.append(item)

        logs.append(
            _log_entry(
                "requirement_extraction",
                "completed",
                f"Extracted {len(extracted)} structured requirements from {filename}.",
                {"count": len(extracted)},
            )
        )
        return {
            "current_node": "requirement_extraction",
            "status": "running",
            "requirements": extracted,
            "execution_log": logs,
        }

    def document_retrieval_node(self, state: AnalysisState) -> dict[str, Any]:
        """Node 2: Retrieve semantic evidence chunks from ChromaDB for each requirement."""
        logs = list(state.get("execution_log", []))
        doc_id = state["document_id"]
        top_k = int(state.get("top_k", 5))
        retry_count = int(state.get("retry_count", 0))
        effective_k = top_k + (retry_count * 3)

        evidence_map: dict[str, list[dict[str, Any]]] = {}
        total_chunks = 0

        for req in state.get("requirements", []):
            req_code = str(req.get("requirement_code") or req.get("requirement_id"))
            query = f"{req.get('category', '')}: {req.get('description', '')}"
            chunks = retrieve_document_evidence(
                query=query,
                document_id=doc_id,
                top_k=effective_k,
                vector_store=self.vector_store,
            )
            evidence_map[req_code] = chunks
            total_chunks += len(chunks)

        logs.append(
            _log_entry(
                "document_retrieval",
                "completed",
                f"Retrieved {total_chunks} supporting passages across {len(evidence_map)} requirements.",
                {"top_k": effective_k, "retry_count": retry_count},
            )
        )
        return {
            "current_node": "document_retrieval",
            "evidence_map": evidence_map,
            "execution_log": logs,
        }

    def requirement_validation_node(self, state: AnalysisState) -> dict[str, Any]:
        """Node 3: Validate requirements deterministically and check for missing info/conflicts."""
        logs = list(state.get("execution_log", []))
        reqs = list(state.get("requirements", []))
        evidence_map = state.get("evidence_map", {})

        updated_reqs: list[dict[str, Any]] = []
        for req in reqs:
            req_code = str(req.get("requirement_code") or req.get("requirement_id"))
            chunks = evidence_map.get(req_code, [])
            val = validate_requirement(req, evidence_chunks=chunks)
            enriched = dict(req)
            enriched["validation_status"] = val["validation_status"]
            enriched["validation_notes"] = val["notes"]
            updated_reqs.append(enriched)

        summary = identify_missing_information(updated_reqs, evidence_map=evidence_map)
        # Also exercise search_requirements tool to confirm high-priority items are indexed
        critical_matches = search_requirements(
            query="policy coverage premium claim",
            requirements=updated_reqs,
        )

        # Mark conflicting requirements explicitly
        conflict_ids = {
            rid
            for conflict in summary.get("conflicts", [])
            for rid in conflict.get("requirement_ids", [])
        }
        for req in updated_reqs:
            if req.get("requirement_code") in conflict_ids:
                req["validation_status"] = "conflicting"
                req["validation_notes"] = (
                    (req.get("validation_notes", "") + "; Rule conflict detected.").strip("; ")
                )

        logs.append(
            _log_entry(
                "requirement_validation",
                "completed",
                (
                    f"Validated {len(updated_reqs)} requirements: "
                    f"{summary['supported_count']} supported, "
                    f"{len(summary['missing_items'])} needing clarification, "
                    f"{len(summary['conflicts'])} conflicts."
                ),
                {
                    "sufficient_support": summary["sufficient_support"],
                    "critical_search_hits": len(critical_matches),
                },
            )
        )
        return {
            "current_node": "requirement_validation",
            "requirements": updated_reqs,
            "validation_summary": summary,
            "missing_information": summary["missing_items"],
            "conflicts": summary["conflicts"],
            "sufficient_support": summary["sufficient_support"],
            "execution_log": logs,
        }

    def retry_retrieval_prep_node(self, state: AnalysisState) -> dict[str, Any]:
        """Increment retry counter before re-running document retrieval with broader top_k."""
        logs = list(state.get("execution_log", []))
        next_retry = int(state.get("retry_count", 0)) + 1
        logs.append(
            _log_entry(
                "retry_retrieval",
                "retrying",
                f"Insufficient evidence detected; broadening RAG retrieval (attempt {next_retry}).",
                {"retry_count": next_retry},
            )
        )
        return {
            "current_node": "retry_retrieval",
            "retry_count": next_retry,
            "execution_log": logs,
        }

    def mark_missing_information_node(self, state: AnalysisState) -> dict[str, Any]:
        """Handle insufficient-support branch by logging clarification requests."""
        logs = list(state.get("execution_log", []))
        missing = state.get("missing_information", [])
        conflicts = state.get("conflicts", [])

        logs.append(
            _log_entry(
                "mark_missing_information",
                "needs_clarification",
                f"Flagged {len(missing)} incomplete/unclear items and {len(conflicts)} conflicts for clarification.",
                {"missing_count": len(missing), "conflict_count": len(conflicts)},
            )
        )
        return {
            "current_node": "mark_missing_information",
            "status": "needs_clarification",
            "execution_log": logs,
        }

    def configuration_recommendation_node(self, state: AnalysisState) -> dict[str, Any]:
        """Node 4: Generate grounded configuration recommendations and test cases via Gemini."""
        logs = list(state.get("execution_log", []))
        filename = state["filename"]
        reqs = state.get("requirements", [])
        evidence_map = state.get("evidence_map", {})

        payload: list[dict[str, Any]] = []
        req_lookup: dict[str, dict[str, Any]] = {}
        for req in reqs:
            code = str(req.get("requirement_code") or req.get("requirement_id"))
            req_lookup[code] = req
            chunks = evidence_map.get(code, [])
            payload.append(
                {
                    "requirement_id": code,
                    "description": req.get("description"),
                    "category": req.get("category"),
                    "validation_status": req.get("validation_status"),
                    "source_page": req.get("source_page"),
                    "retrieved_chunks": [
                        {
                            "chunk_id": c["chunk_id"],
                            "page_number": c["page_number"],
                            "text": c["text"],
                        }
                        for c in chunks[:3]
                    ],
                }
            )

        recommendations: list[dict[str, Any]] = []
        if payload:
            rec_batch = self.llm_service.generate_recommendations(
                requirements_with_evidence=payload,
                filename=filename,
            )
            for rec in rec_batch.recommendations:
                req_meta = req_lookup.get(rec.requirement_id, {})
                chunks = evidence_map.get(rec.requirement_id, [])
                source_refs = [
                    {
                        "filename": c["filename"],
                        "page_number": c["page_number"],
                        "chunk_id": c["chunk_id"],
                        "relevance_score": c["relevance_score"],
                    }
                    for c in chunks[:3]
                ]
                recommendations.append(
                    {
                        "requirement_code": rec.requirement_id,
                        "proposed_configuration": rec.proposed_configuration,
                        "business_justification": rec.business_justification,
                        "supporting_evidence": rec.supporting_evidence,
                        "source_references": source_refs,
                        "confidence_indicator": rec.confidence_indicator,
                        "validation_status": req_meta.get("validation_status", "valid"),
                        "approval_status": "pending",
                    }
                )

        test_cases = generate_test_cases(reqs, llm_service=self.llm_service) if reqs else []

        logs.append(
            _log_entry(
                "configuration_recommendation",
                "completed",
                f"Generated {len(recommendations)} recommendations and {len(test_cases)} test cases.",
                {
                    "recommendation_count": len(recommendations),
                    "test_case_count": len(test_cases),
                },
            )
        )
        return {
            "current_node": "configuration_recommendation",
            "recommendations": recommendations,
            "test_cases": test_cases,
            "execution_log": logs,
        }

    def human_review_preparation_node(self, state: AnalysisState) -> dict[str, Any]:
        """Node 5: Prepare human-in-the-loop approval queue."""
        logs = list(state.get("execution_log", []))
        recs = state.get("recommendations", [])
        pending_count = sum(1 for r in recs if r.get("approval_status", "pending") == "pending")
        all_decided = len(recs) == 0 or pending_count == 0

        next_status = "completed" if all_decided else "awaiting_approval"
        if not recs and (state.get("missing_information") or state.get("conflicts")):
            next_status = "awaiting_clarification"

        logs.append(
            _log_entry(
                "human_review_preparation",
                next_status,
                f"Prepared {pending_count} recommendations for explicit human approval.",
                {"pending_approvals": pending_count},
            )
        )
        return {
            "current_node": "human_review_preparation",
            "status": next_status,
            "human_decision_complete": all_decided and next_status == "completed",
            "execution_log": logs,
        }

    def final_report_node(self, state: AnalysisState) -> dict[str, Any]:
        """Node 6: Compile the final auditable analysis report."""
        logs = list(state.get("execution_log", []))
        reqs = state.get("requirements", [])
        recs = state.get("recommendations", [])
        test_cases = state.get("test_cases", [])
        missing = state.get("missing_information", [])
        conflicts = state.get("conflicts", [])

        approved_count = sum(1 for r in recs if r.get("approval_status") == "approved")
        rejected_count = sum(1 for r in recs if r.get("approval_status") == "rejected")
        pending_count = sum(1 for r in recs if r.get("approval_status") == "pending")

        unresolved = [
            r
            for r in reqs
            if r.get("validation_status") != "valid"
        ]

        report = {
            "analysis_id": state.get("analysis_id"),
            "document_id": state.get("document_id"),
            "document_filename": state.get("filename"),
            "total_requirements": len(reqs),
            "total_recommendations": len(recs),
            "approved_recommendations": approved_count,
            "rejected_recommendations": rejected_count,
            "pending_recommendations": pending_count,
            "total_test_cases": len(test_cases),
            "unresolved_count": len(unresolved),
            "missing_information_count": len(missing),
            "conflict_count": len(conflicts),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        logs.append(
            _log_entry(
                "final_report",
                "completed",
                "Final auditable report compiled.",
                report,
            )
        )
        return {
            "current_node": "final_report",
            "status": "completed",
            "final_report": report,
            "execution_log": logs,
        }
