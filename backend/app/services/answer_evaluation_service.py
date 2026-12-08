"""Claim-level evaluation service for grounded answers (independent of retrieval keyword matching and LLM confidence)."""

import json
import re
import uuid
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.evaluation.answer_eval_dataset import load_answer_eval_dataset
from backend.app.models.answer_schemas import AnswerQuestionRequest, ClaimVerificationStatus
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.services.answer_service import AnswerService
from backend.app.services.llm_service import GeminiService


class AnswerEvaluationService:
    """Evaluates claim support, citation accuracy, conflict reporting, and insufficient-evidence handling."""

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: KnowledgeVectorStore | None = None,
        llm_service: GeminiService | Any | None = None,
        db_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = vector_store or KnowledgeVectorStore(chroma_path=self.settings.CHROMA_PATH)
        self.llm_service = llm_service or GeminiService(settings=self.settings)
        self.db_path = db_path
        self.answer_service = AnswerService(
            settings=self.settings,
            vector_store=self.vector_store,
            llm_service=self.llm_service,
            db_path=self.db_path,
        )

    def run_claim_evaluation(self, cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        eval_cases = cases or load_answer_eval_dataset()
        run_id = str(uuid.uuid4())
        now = utc_now_iso()

        total_claims = 0
        supported_claims = 0
        unsupported_claims = 0
        attributed_claims = 0
        citation_checks = 0
        citation_correct = 0

        conflict_cases_total = 0
        conflict_cases_reported = 0
        conflict_tp = 0
        conflict_fp = 0
        conflict_fn = 0
        insufficient_cases_total = 0
        insufficient_cases_accurate = 0
        complete_cases = 0

        is_live_gemini = type(self.llm_service).__name__ == "GeminiService" and getattr(
            self.llm_service, "configured", False
        )

        per_case_results: list[dict[str, Any]] = []

        for case in eval_cases:
            req = AnswerQuestionRequest(
                question=case["question"],
                data_origin=case.get("data_origin"),
                include_brochures=bool(case.get("include_brochures", False)),
                top_k=5,
            )
            ans = self.answer_service.answer_question(req)
            ev_by_id = {ev["evidence_id"]: ev for ev in ans.get("supporting_evidence", [])}
            claims = ans.get("claims", [])

            expected_doc = case.get("expected_source_document")
            expected_page = case.get("expected_page")
            expected_props = [p.lower() for p in case.get("expected_propositions", [])]

            case_claim_texts = re.sub(
                r"\s+",
                " ",
                " ".join(c["claim_text"].lower() for c in claims) + " " + ans["answer_summary"].lower(),
            ).strip()

            for cl in claims:
                if cl["claim_type"] == "insufficient_evidence":
                    continue
                total_claims += 1
                v_status = cl["verification_status"]
                if v_status in {
                    ClaimVerificationStatus.VERIFIED_GROUNDED.value,
                    ClaimVerificationStatus.UNVERIFIED_SOURCE.value,
                    ClaimVerificationStatus.CONFLICTING.value,
                }:
                    supported_claims += 1
                if v_status == ClaimVerificationStatus.UNSUPPORTED_CLAIM.value:
                    unsupported_claims += 1

                cited_ids = cl.get("supporting_evidence_ids", [])
                if cited_ids and all(eid in ev_by_id for eid in cited_ids):
                    attributed_claims += 1
                    if expected_doc:
                        citation_checks += 1
                        matches_doc = any(
                            (ev_by_id[eid].get("filename") == expected_doc or ev_by_id[eid].get("document_title") == expected_doc)
                            and (expected_page is None or ev_by_id[eid].get("page_number") == expected_page)
                            for eid in cited_ids
                        )
                        if matches_doc:
                            citation_correct += 1

            confs = ans.get("conflicting_evidence", [])
            has_version_comparison = any(
                c.get("conflict_classification") == "version_comparison" for c in confs
            )
            has_unresolved_conflict = any(
                c.get("conflict_classification") != "version_comparison" for c in confs
            )
            is_version_diff_case = case.get("category") == "conflict_version"

            has_conflict_reported = (
                len(confs) > 0
                if is_version_diff_case
                else (has_unresolved_conflict or ans["overall_status"] == "conflicting_evidence")
            )
            if case.get("expect_conflict"):
                conflict_cases_total += 1
                version_diff_ok = (
                    is_version_diff_case
                    and has_version_comparison
                    and ans["overall_status"] in {"conflicting_evidence", "grounded_with_warnings"}
                )
                unresolved_ok = len(confs) > 0 and ans["overall_status"] == "conflicting_evidence"
                if version_diff_ok or unresolved_ok:
                    conflict_cases_reported += 1
                    conflict_tp += 1
                else:
                    conflict_fn += 1
            elif has_conflict_reported:
                conflict_fp += 1

            if case.get("expect_insufficient"):
                insufficient_cases_total += 1
                if ans["overall_status"] == "insufficient_evidence":
                    insufficient_cases_accurate += 1

            props_covered = (
                all(p in case_claim_texts for p in expected_props)
                if expected_props
                else True
            )
            status_ok = ans["overall_status"] == case["expected_status"]
            if is_version_diff_case and has_version_comparison and ans["overall_status"] == "grounded_with_warnings":
                status_ok = True
            if case.get("expect_missing_info"):
                status_ok = status_ok or len(ans.get("missing_information", [])) > 0

            case_complete = bool(props_covered and status_ok)
            if case_complete:
                complete_cases += 1

            per_case_results.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "expected_status": case["expected_status"],
                    "actual_status": ans["overall_status"],
                    "claims_count": len(claims),
                    "conflicts_count": len(ans.get("conflicting_evidence", [])),
                    "missing_info_count": len(ans.get("missing_information", [])),
                    "propositions_covered": props_covered,
                    "complete": case_complete,
                }
            )

        total_cases = len(eval_cases)
        exact_citation = round(citation_correct / max(1, citation_checks), 4) if citation_checks else 0.0
        conflict_prec = (
            round(conflict_tp / (conflict_tp + conflict_fp), 4) if (conflict_tp + conflict_fp) else 0.0
        )
        conflict_rec = (
            round(conflict_tp / (conflict_tp + conflict_fn), 4) if (conflict_tp + conflict_fn) else 0.0
        )
        metrics = {
            "evaluation_mode": "live_gemini" if is_live_gemini else "mock_llm",
            "verification_method": "deterministic_provenance_numeric_polarity",
            "total_cases": total_cases,
            "total_factual_claims": total_claims,
            "claim_support_rate": round(supported_claims / max(1, total_claims), 4) if total_claims else 0.0,
            "evidence_attribution_accuracy": round(attributed_claims / max(1, total_claims), 4) if total_claims else 0.0,
            "exact_citation_correctness": exact_citation,
            "citation_correctness": exact_citation,
            "unsupported_claim_rate": round(unsupported_claims / max(1, total_claims), 4) if total_claims else 0.0,
            "conflict_reporting_accuracy": round(conflict_cases_reported / max(1, conflict_cases_total), 4) if conflict_cases_total else 0.0,
            "conflict_detection_precision": conflict_prec,
            "conflict_detection_recall": conflict_rec,
            "conflict_detection_tp": conflict_tp,
            "conflict_detection_fp": conflict_fp,
            "conflict_detection_fn": conflict_fn,
            "insufficient_evidence_accuracy": round(insufficient_cases_accurate / max(1, insufficient_cases_total), 4) if insufficient_cases_total else 0.0,
            "answer_completeness": round(complete_cases / max(1, total_cases), 4),
        }

        with db_session(self.db_path) as conn:
            record_audit_event(
                conn,
                event_type="answer_claim_evaluation_completed",
                entity_type="evaluation_run",
                entity_id=run_id,
                actor="answer_evaluation_service",
                details=metrics,
            )

        return {
            "run_id": run_id,
            "metrics": metrics,
            "cases": per_case_results,
            "created_at": now,
        }
