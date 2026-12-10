"""LangGraph StateGraph workflow for evidence-grounded insurance Q&A and claim verification."""

from datetime import datetime, timezone
import logging
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.app.models.answer_schemas import (
    AnswerOverallStatus,
    ClaimVerificationStatus,
    ConflictClassification,
    GroundedAnswer,
    GroundedClaim,
)
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.rag.query_understanding import QueryFilterPlan, analyze_query_metadata
from backend.app.rag.retrieval import COLLECTION_NAME
from backend.app.services.grounding_service import (
    classify_document_relationships,
    detect_passage_conflicts,
    validate_retrieved_evidence,
    verify_claims_against_evidence,
)
from backend.app.services.llm_service import GeminiService

logger = logging.getLogger(__name__)


def _node_log(node: str, status: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "node": node,
        "status": status,
        "message": message,
        "details": details or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class AnswerWorkflowState(TypedDict, total=False):
    question: str
    insurer: str | None
    product: str | None
    product_uin: str | None
    document_version: str | None
    jurisdiction: str | None
    document_type: str | None
    data_origin: str | None
    include_brochures: bool
    top_k: int

    # Internal workflow tracking
    retry_count: int
    max_retries: int
    query_plan: dict[str, Any]
    raw_hits: list[dict[str, Any]]
    retrieval_warnings: list[str]
    validated_evidence: list[dict[str, Any]]
    missing_information: list[str]
    limitations: list[str]
    conflicting_evidence: list[dict[str, Any]]
    related_documents: list[dict[str, Any]]
    incompatible_versions: list[str]
    jurisdiction_mismatches: list[str]
    llm_answer: dict[str, Any] | None
    verified_claims: list[dict[str, Any]]
    final_answer: dict[str, Any]
    execution_log: list[dict[str, Any]]


class GroundedAnswerNodes:
    """LangGraph nodes orchestrating retrieval, evidence checks, grounded generation, and claim verification."""

    def __init__(
        self,
        vector_store: KnowledgeVectorStore | None = None,
        llm_service: GeminiService | None = None,
        db_path: str | None = None,
    ) -> None:
        self.vector_store = vector_store or KnowledgeVectorStore()
        self.llm_service = llm_service or GeminiService()
        self.db_path = db_path

    def understand_query_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        logs = list(state.get("execution_log", []))
        known_products, known_insurers, known_juris = self.vector_store._collect_known_vocab(
            [
                "regulatory_knowledge",
                "policy_wordings",
                "customer_information_sheets",
                "insurance_requirements",
                COLLECTION_NAME,
            ]
        )
        plan: QueryFilterPlan = analyze_query_metadata(
            query=state["question"],
            known_products=known_products,
            known_insurers=known_insurers,
            known_jurisdictions=known_juris,
        )
        plan_dict = {
            "insurer": state.get("insurer") or plan.insurer,
            "product": state.get("product") or plan.product,
            "product_uin": state.get("product_uin") or plan.product_uin,
            "document_version": state.get("document_version") or plan.document_version,
            "versions_requested": plan.versions_requested,
            "is_comparison": plan.is_comparison,
            "jurisdiction": state.get("jurisdiction") or plan.jurisdiction,
            "document_type": state.get("document_type") or plan.document_type,
            "confidence": plan.confidence,
            "explanation": plan.explanation,
        }
        logs.append(
            _node_log(
                "understand_query",
                "completed",
                plan.explanation,
                {"filters": {k: v for k, v in plan_dict.items() if v and k not in {"explanation", "confidence"}}},
            )
        )
        return {"query_plan": plan_dict, "execution_log": logs}

    def retrieve_evidence_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        logs = list(state.get("execution_log", []))
        plan = state.get("query_plan", {})
        retry_count = int(state.get("retry_count", 0))
        top_k = int(state.get("top_k", 5))

        # On bounded retry, relax inferred query filters (keeping explicit caller filters)
        use_qu = retry_count == 0
        caller_only = retry_count > 0

        all_collections = [
            "regulatory_knowledge",
            "policy_wordings",
            "customer_information_sheets",
            "insurance_requirements",
            COLLECTION_NAME,
        ]
        target_collections = all_collections
        is_pure_reg_query = (
            retry_count == 0
            and not plan.get("product")
            and not plan.get("product_uin")
            and not plan.get("insurer")
            and not state.get("include_brochures")
            and bool(
                re.search(
                    r"\b(irdai|regulation\s+\d+|circulars?|regulatory\s+(?:benchmark|sandbox|framework))\b",
                    state["question"].lower(),
                )
            )
        )
        if is_pure_reg_query:
            target_collections = ["regulatory_knowledge"]

        res = self.vector_store.search(
            query=state["question"],
            collections=target_collections,
            jurisdiction=state.get("jurisdiction") if caller_only else plan.get("jurisdiction"),
            insurer=state.get("insurer") if caller_only else plan.get("insurer"),
            product=state.get("product") if caller_only else plan.get("product"),
            product_uin=state.get("product_uin") if caller_only else plan.get("product_uin"),
            document_version=state.get("document_version") if caller_only else plan.get("document_version"),
            document_type=state.get("document_type") if caller_only else plan.get("document_type"),
            data_origin=state.get("data_origin"),
            include_brochures=bool(state.get("include_brochures", False)),
            top_k=top_k,
            use_query_understanding=use_qu,
        )
        hits = res.get("results", [])
        logs.append(
            _node_log(
                "retrieve_evidence",
                "completed",
                f"Retrieved {len(hits)} candidate passage(s) (attempt {retry_count + 1}).",
                {"hit_count": len(hits), "retry_count": retry_count},
            )
        )
        return {
            "raw_hits": hits,
            "retrieval_warnings": res.get("warnings", []),
            "execution_log": logs,
        }

    def validate_evidence_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        logs = list(state.get("execution_log", []))
        plan = state.get("query_plan", {})
        report = validate_retrieved_evidence(
            raw_hits=state.get("raw_hits", []),
            target_jurisdiction=plan.get("jurisdiction"),
            target_version=plan.get("document_version"),
            is_version_comparison=bool(plan.get("is_comparison")),
        )
        valid_dicts = [ev.model_dump(mode="json") for ev in report.valid_evidence]
        logs.append(
            _node_log(
                "validate_evidence",
                "completed",
                f"Validated {len(valid_dicts)} unique evidence item(s); rejected {len(report.rejected_hits)}; deduped {report.duplicates_removed}.",
                {
                    "valid_count": len(valid_dicts),
                    "unverified_count": len(report.unverified_evidence_ids),
                    "incompatible_versions": len(report.incompatible_versions),
                    "jurisdiction_mismatches": len(report.jurisdiction_mismatches),
                },
            )
        )
        return {
            "validated_evidence": valid_dicts,
            "missing_information": list(dict.fromkeys(report.missing_information)),
            "limitations": list(dict.fromkeys(report.limitations + state.get("retrieval_warnings", []))),
            "incompatible_versions": report.incompatible_versions,
            "jurisdiction_mismatches": report.jurisdiction_mismatches,
            "execution_log": logs,
        }

    def retry_retrieval_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        logs = list(state.get("execution_log", []))
        next_retry = int(state.get("retry_count", 0)) + 1
        logs.append(
            _node_log(
                "retry_retrieval",
                "retrying",
                f"Zero validated evidence found; broadening retrieval filters (retry {next_retry}).",
            )
        )
        return {"retry_count": next_retry, "execution_log": logs}

    def check_missing_information_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        logs = list(state.get("execution_log", []))
        missing = list(state.get("missing_information", []))
        limits = list(state.get("limitations", []))
        plan = state.get("query_plan", {})
        evidence = state.get("validated_evidence", [])

        if not evidence:
            missing.append("No relevant, metadata-valid evidence passages were retrieved for this question.")
        elif plan.get("document_version") and not any(
            e.get("document_version") == plan["document_version"] for e in evidence
        ):
            missing.append(
                f"Requested document version '{plan['document_version']}' was not found in retrieved evidence."
            )

        missing = list(dict.fromkeys(missing))
        logs.append(
            _node_log(
                "check_missing_information",
                "completed",
                f"Identified {len(missing)} missing-information finding(s).",
                {"missing_information": missing},
            )
        )
        return {"missing_information": missing, "limitations": limits, "execution_log": logs}

    def check_conflicts_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        logs = list(state.get("execution_log", []))
        from backend.app.models.answer_schemas import RetrievedEvidence

        ev_objs = [RetrievedEvidence.model_validate(d) for d in state.get("validated_evidence", [])]
        plan = state.get("query_plan", {})
        conflicts = detect_passage_conflicts(
            ev_objs,
            db_path=self.db_path,
            is_version_comparison=bool(plan.get("is_comparison")),
        )
        related_docs = classify_document_relationships(ev_objs, conflicts)
        serialized = [c.model_dump(mode="json") for c in conflicts]
        logs.append(
            _node_log(
                "check_conflicts",
                "completed",
                f"Detected {len(serialized)} conflict(s) and {len(related_docs)} non-conflicting related document(s).",
                {"conflict_count": len(serialized), "related_document_count": len(related_docs)},
            )
        )
        return {
            "conflicting_evidence": serialized,
            "related_documents": related_docs,
            "execution_log": logs,
        }

    def insufficient_evidence_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        """Short-circuit cleanly without calling Gemini when evidence is fundamentally unavailable."""
        logs = list(state.get("execution_log", []))
        missing = list(state.get("missing_information", []))
        limits = list(state.get("limitations", []))
        if not missing:
            missing.append("Insufficient supporting document evidence retrieved to answer this question.")

        summary = (
            "Insufficient evidence in the retrieved knowledge base to answer this question reliably. "
            + " ".join(missing[:2])
        ).strip()

        answer = GroundedAnswer(
            question=state["question"],
            answer_summary=summary,
            claims=[
                GroundedClaim(
                    claim_id="CLM-001",
                    claim_text=summary,
                    claim_type="insufficient_evidence",
                    supporting_evidence_ids=[],
                    confidence=1.0,
                    verification_status=ClaimVerificationStatus.INSUFFICIENT_EVIDENCE,
                    verification_notes="Short-circuited before LLM call due to unavailable supporting evidence.",
                )
            ],
            supporting_evidence=[],
            missing_information=missing,
            conflicting_evidence=[],
            limitations=limits,
            overall_status=AnswerOverallStatus.INSUFFICIENT_EVIDENCE,
            execution_log=logs
            + [
                _node_log(
                    "insufficient_evidence_response",
                    "insufficient_evidence",
                    "Returned explicit insufficient-evidence response without invoking Gemini.",
                )
            ],
        )
        return {
            "final_answer": answer.model_dump(mode="json"),
            "execution_log": answer.execution_log,
        }

    def generate_structured_answer_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        logs = list(state.get("execution_log", []))
        evidence = state.get("validated_evidence", [])
        payload_for_llm = [
            {
                "evidence_id": e["evidence_id"],
                "document_title": e["document_title"],
                "insurer": e["insurer"],
                "product_name": e["product_name"],
                "product_uin": e["product_uin"],
                "document_version": e["document_version"],
                "document_type": e["document_type"],
                "jurisdiction": e["jurisdiction"],
                "page_number": e["page_number"],
                "section": e["section"],
                "verification_status": e["verification_status"],
                "data_origin": e["data_origin"],
                "source_excerpt": e["original_excerpt"],
            }
            for e in evidence
        ]

        llm_out = self.llm_service.generate_grounded_answer(
            question=state["question"],
            evidence_payload=payload_for_llm,
            conflicts=state.get("conflicting_evidence", []),
            missing_info=state.get("missing_information", []),
            limitations=state.get("limitations", []),
        )
        logs.append(
            _node_log(
                "generate_structured_answer",
                "completed",
                f"Gemini generated {len(llm_out.claims)} claim(s) (insufficient_evidence={llm_out.insufficient_evidence}).",
                {"claim_count": len(llm_out.claims)},
            )
        )
        return {
            "llm_answer": llm_out.model_dump(mode="json"),
            "execution_log": logs,
        }

    def validate_claims_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        from backend.app.models.answer_schemas import (
            ConflictingEvidenceRecord,
            GroundedAnswerLLM,
            RetrievedEvidence,
        )

        logs = list(state.get("execution_log", []))
        ev_objs = [RetrievedEvidence.model_validate(d) for d in state.get("validated_evidence", [])]
        conf_objs = [ConflictingEvidenceRecord.model_validate(c) for c in state.get("conflicting_evidence", [])]
        llm_ans = GroundedAnswerLLM.model_validate(state["llm_answer"])
        plan = state.get("query_plan", {})

        verified = verify_claims_against_evidence(
            claims_llm=llm_ans.claims,
            evidence_list=ev_objs,
            target_product=plan.get("product"),
            target_version=plan.get("document_version"),
            is_version_comparison=bool(plan.get("is_comparison")),
            conflicts=conf_objs,
        )
        serialized = [v.model_dump(mode="json") for v in verified]
        unsupported_cnt = sum(
            1 for v in verified if v.verification_status == ClaimVerificationStatus.UNSUPPORTED_CLAIM
        )
        logs.append(
            _node_log(
                "validate_claims",
                "completed",
                f"Verified {len(serialized)} claim(s); rejected {unsupported_cnt} unsupported claim(s).",
                {"total_claims": len(serialized), "unsupported_claims": unsupported_cnt},
            )
        )
        return {"verified_claims": serialized, "execution_log": logs}

    def finalize_answer_node(self, state: AnswerWorkflowState) -> dict[str, Any]:
        from backend.app.models.answer_schemas import (
            ConflictingEvidenceRecord,
            GroundedAnswerLLM,
            RetrievedEvidence,
        )

        logs = list(state.get("execution_log", []))
        ev_objs = [RetrievedEvidence.model_validate(d) for d in state.get("validated_evidence", [])]
        conf_objs = [ConflictingEvidenceRecord.model_validate(c) for c in state.get("conflicting_evidence", [])]
        claim_objs = [GroundedClaim.model_validate(c) for c in state.get("verified_claims", [])]
        llm_ans = GroundedAnswerLLM.model_validate(state["llm_answer"])

        missing = list(dict.fromkeys(state.get("missing_information", []) + llm_ans.missing_information))
        limits = list(dict.fromkeys(state.get("limitations", []) + llm_ans.limitations))

        verified_cnt = sum(
            1 for c in claim_objs if c.verification_status == ClaimVerificationStatus.VERIFIED_GROUNDED
        )
        unverified_src_cnt = sum(
            1 for c in claim_objs if c.verification_status == ClaimVerificationStatus.UNVERIFIED_SOURCE
        )
        unsupported_cnt = sum(
            1 for c in claim_objs if c.verification_status == ClaimVerificationStatus.UNSUPPORTED_CLAIM
        )
        usable_claims = verified_cnt + unverified_src_cnt + sum(
            1 for c in claim_objs if c.verification_status == ClaimVerificationStatus.CONFLICTING
        )

        final_conflicts = conf_objs
        version_comparisons = [
            c for c in conf_objs if c.conflict_classification == ConflictClassification.VERSION_COMPARISON.value
        ]
        unresolved_conflicts = [
            c for c in conf_objs if c.conflict_classification != ConflictClassification.VERSION_COMPARISON.value
        ]
        version_applicability_notice = (
            "Explicit multi-version comparison requested: observed differences reflect updates across compared "
            "versions and do not automatically establish which version applies to a specific policyholder."
        )

        # Conservative status determination
        if llm_ans.insufficient_evidence or usable_claims == 0:
            overall = AnswerOverallStatus.INSUFFICIENT_EVIDENCE
            final_conflicts = []
            summary = llm_ans.answer_summary
            if usable_claims == 0 and unsupported_cnt > 0:
                limits.append(
                    "All generated claims failed independent evidence verification; returning insufficient_evidence."
                )
                summary = (
                    "Insufficient verified evidence: generated claims could not be verified against the retrieved source excerpts."
                )
        else:
            if version_comparisons and version_applicability_notice not in limits:
                limits.append(version_applicability_notice)
            if unresolved_conflicts:
                overall = AnswerOverallStatus.CONFLICTING_EVIDENCE
                summary = llm_ans.answer_summary
            elif unverified_src_cnt > 0 and verified_cnt == 0:
                overall = AnswerOverallStatus.UNVERIFIED_EVIDENCE
                summary = llm_ans.answer_summary
            elif version_comparisons or missing or limits or unsupported_cnt > 0 or unverified_src_cnt > 0:
                overall = AnswerOverallStatus.GROUNDED_WITH_WARNINGS
                summary = llm_ans.answer_summary
            else:
                overall = AnswerOverallStatus.GROUNDED
                summary = llm_ans.answer_summary

        logs.append(
            _node_log(
                "finalize_answer",
                overall.value,
                f"Finalized grounded answer with status={overall.value}.",
                {
                    "verified_claims": verified_cnt,
                    "unverified_source_claims": unverified_src_cnt,
                    "unsupported_claims": unsupported_cnt,
                    "conflicts": len(conf_objs),
                },
            )
        )

        final_obj = GroundedAnswer(
            question=state["question"],
            answer_summary=summary,
            claims=claim_objs,
            supporting_evidence=ev_objs,
            missing_information=missing,
            conflicting_evidence=final_conflicts,
            related_documents=list(state.get("related_documents", [])),
            limitations=limits,
            overall_status=overall,
            execution_log=logs,
        )
        return {"final_answer": final_obj.model_dump(mode="json"), "execution_log": logs}


def route_after_evidence_validation(state: AnswerWorkflowState) -> str:
    evidence = state.get("validated_evidence", [])
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 1))
    plan = state.get("query_plan", {})
    had_inferred_filters = any(
        [
            state.get("product") is None and plan.get("product") is not None,
            state.get("document_version") is None and plan.get("document_version") is not None,
            state.get("insurer") is None and plan.get("insurer") is not None,
        ]
    )
    if not evidence and retry_count < max_retries and had_inferred_filters:
        return "retry_retrieval"
    return "check_missing_information"


def route_before_generation(state: AnswerWorkflowState) -> str:
    evidence = state.get("validated_evidence", [])
    plan = state.get("query_plan", {})
    if not evidence:
        return "insufficient_evidence"
    if plan.get("document_version") and not any(
        e.get("document_version") == plan["document_version"] for e in evidence
    ):
        return "insufficient_evidence"
    return "generate_structured_answer"


def build_grounded_answer_workflow(
    vector_store: KnowledgeVectorStore | None = None,
    llm_service: GeminiService | None = None,
    db_path: str | None = None,
):
    """Build and compile the LangGraph workflow for evidence-grounded Q&A."""
    nodes = GroundedAnswerNodes(
        vector_store=vector_store,
        llm_service=llm_service,
        db_path=db_path,
    )

    graph = StateGraph(AnswerWorkflowState)
    graph.add_node("understand_query", nodes.understand_query_node)
    graph.add_node("retrieve_evidence", nodes.retrieve_evidence_node)
    graph.add_node("validate_evidence", nodes.validate_evidence_node)
    graph.add_node("retry_retrieval", nodes.retry_retrieval_node)
    graph.add_node("check_missing_information", nodes.check_missing_information_node)
    graph.add_node("check_conflicts", nodes.check_conflicts_node)
    graph.add_node("insufficient_evidence", nodes.insufficient_evidence_node)
    graph.add_node("generate_structured_answer", nodes.generate_structured_answer_node)
    graph.add_node("validate_claims", nodes.validate_claims_node)
    graph.add_node("finalize_answer", nodes.finalize_answer_node)

    graph.add_edge(START, "understand_query")
    graph.add_edge("understand_query", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "validate_evidence")

    graph.add_conditional_edges(
        "validate_evidence",
        route_after_evidence_validation,
        {
            "retry_retrieval": "retry_retrieval",
            "check_missing_information": "check_missing_information",
        },
    )
    graph.add_edge("retry_retrieval", "retrieve_evidence")
    graph.add_edge("check_missing_information", "check_conflicts")

    graph.add_conditional_edges(
        "check_conflicts",
        route_before_generation,
        {
            "insufficient_evidence": "insufficient_evidence",
            "generate_structured_answer": "generate_structured_answer",
        },
    )

    graph.add_edge("insufficient_evidence", END)
    graph.add_edge("generate_structured_answer", "validate_claims")
    graph.add_edge("validate_claims", "finalize_answer")
    graph.add_edge("finalize_answer", END)

    return graph.compile()
