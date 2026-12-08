"""Tests for the 32-case claim-level answer evaluation suite."""

import re

from backend.app.evaluation.answer_eval_dataset import load_answer_eval_dataset
from backend.app.models.answer_schemas import GroundedAnswerLLM, GroundedClaimLLM
from backend.app.rag.ingestion import ExtractedPage
from backend.app.services.answer_evaluation_service import AnswerEvaluationService

_MOCK_Q_STOPWORDS = frozenset(
    {
        "what", "when", "where", "which", "who", "how", "are", "the", "and", "for",
        "from", "under", "does", "differ", "between", "change", "within", "many",
        "must", "why", "with", "into", "that", "this", "brochures", "included",
        "synthetic", "health", "shield", "group", "care", "draft", "irdai",
        "reference", "benchmark", "hdfc", "ergo", "provide", "benefit", "rules",
        "eligibility", "waiting", "period", "limit", "sub", "covered", "policy",
    }
)


class EvalGroundedMockLLM:
    """Deterministic mocked LLM that generates concise grounded claims directly from retrieved evidence."""

    def ensure_configured(self) -> None:
        return None

    def generate_grounded_answer(
        self,
        question: str,
        evidence_payload: list[dict],
        conflicts: list[dict],
        missing_info: list[str],
        limitations: list[str],
    ) -> GroundedAnswerLLM:
        q_low = question.lower()
        # Simulate LLM recognizing when evidence does not match question topic (out-of-corpus questions)
        out_of_corpus_topics = ("marine cargo", "cyber extortion", "aviation", "pet vaccination")
        if any(t in q_low for t in out_of_corpus_topics) or not evidence_payload:
            return GroundedAnswerLLM(
                answer_summary="Insufficient evidence in the retrieved documents to answer this question.",
                claims=[],
                missing_information=list(missing_info) or ["No matching policy clauses found."],
                insufficient_evidence=True,
            )

        q_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", q_low) if t not in _MOCK_Q_STOPWORDS}
        ev_by_id = {ev["evidence_id"]: ev for ev in evidence_payload}
        claims: list[GroundedClaimLLM] = []

        if conflicts:
            used_pairs: set[tuple[str, str]] = set()
            for conf in conflicts:
                ev_a_id = conf.get("passage_a", {}).get("evidence_id")
                ev_b_id = conf.get("passage_b", {}).get("evidence_id")
                if not ev_a_id or not ev_b_id or ev_a_id not in ev_by_id or ev_b_id not in ev_by_id:
                    continue
                pair = tuple(sorted((ev_a_id, ev_b_id)))
                if pair in used_pairs:
                    continue
                used_pairs.add(pair)
                combined_low = (
                    ev_by_id[ev_a_id]["source_excerpt"] + " " + ev_by_id[ev_b_id]["source_excerpt"]
                ).lower()
                if q_tokens and not (q_tokens & set(re.findall(r"[a-z0-9]{3,}", combined_low))):
                    continue
                claims.append(
                    GroundedClaimLLM(
                        claim_id=f"CLM-{len(claims) + 1:03d}",
                        claim_text=(
                            f"{ev_by_id[ev_a_id]['source_excerpt']} "
                            f"| Conflicting provision: {ev_by_id[ev_b_id]['source_excerpt']}"
                        ),
                        claim_type="conflict_notice",
                        supporting_evidence_ids=[ev_a_id, ev_b_id],
                        confidence=0.9,
                    )
                )

        if not claims:
            scored: list[tuple[int, int, dict]] = []
            for rank_idx, ev in enumerate(evidence_payload):
                ev_toks = set(re.findall(r"[a-z0-9]{3,}", ev["source_excerpt"].lower()))
                overlap_cnt = len(q_tokens & ev_toks)
                scored.append((overlap_cnt, -rank_idx, ev))
            scored.sort(reverse=True)
            best_score = scored[0][0] if scored else 0
            selected_evidence = (
                [ev for sc, _nr, ev in scored if sc == best_score][:2]
                if best_score > 0
                else [evidence_payload[0]]
            )
            for idx, ev in enumerate(selected_evidence, start=1):
                claims.append(
                    GroundedClaimLLM(
                        claim_id=f"CLM-{idx:03d}",
                        claim_text=ev["source_excerpt"],
                        claim_type="factual_policy",
                        supporting_evidence_ids=[ev["evidence_id"]],
                        confidence=0.9,
                    )
                )
        summary = " ".join(c.claim_text for c in claims)
        return GroundedAnswerLLM(
            answer_summary=summary,
            claims=claims,
            missing_information=list(missing_info),
            limitations=list(limitations),
            insufficient_evidence=False,
        )


def test_32_case_claim_level_answer_evaluation(test_env):
    assert test_env["client"].post("/api/knowledge/synthetic/seed").status_code == 200

    # Also seed 2 real_official unverified docs matching ANS-031 and ANS-032
    real_docs = [
        (
            {
                "document_id": "real-limitless-eval",
                "source_id": "hdfc",
                "filename": "Policywordings_Limitless-727294559278.pdf",
                "title": "Limitless – Policy Wording",
                "document_type": "Insurance policy wordings",
                "insurer_name": "HDFC ERGO General Insurance",
                "product_name": "Limitless",
                "product_uin": "HDFHLIA2761V022627",
                "jurisdiction": "India",
                "publication_date": "unknown",
                "effective_from": "unknown",
                "document_version": "unknown",
                "verification_status": "unverified",
                "data_origin": "real_official",
                "rag_collection": "policy_wordings",
            },
            "Limitless add-on waiting period applies for new insured persons added to Base Policy.",
        ),
        (
            {
                "document_id": "real-unlimited-eval",
                "source_id": "hdfc",
                "filename": "PolicyWordings_UnlimitedRestore_Addon_-220558092606.pdf",
                "title": "Unlimited Restore (Add on)",
                "document_type": "Insurance policy wordings",
                "insurer_name": "HDFC ERGO General Insurance",
                "product_name": "Unlimited Restore (Add on)",
                "product_uin": "HDFHLIA2760V022627",
                "jurisdiction": "India",
                "publication_date": "unknown",
                "effective_from": "unknown",
                "document_version": "unknown",
                "verification_status": "unverified",
                "data_origin": "real_official",
                "rag_collection": "policy_wordings",
            },
            "Unlimited Restore add-on provides instant addition of 100% Basic Sum Insured on complete exhaustion.",
        ),
    ]
    for drec, txt in real_docs:
        test_env["knowledge_vs"].index_document_pages(drec, [ExtractedPage(page_number=1, text=txt)])

    dataset = load_answer_eval_dataset()
    assert len(dataset) == 32

    svc = AnswerEvaluationService(
        settings=test_env["settings"],
        vector_store=test_env["knowledge_vs"],
        llm_service=EvalGroundedMockLLM(),
        db_path=test_env["db_path"],
    )
    res = svc.run_claim_evaluation()
    m = res["metrics"]
    assert m["total_cases"] == 32
    assert m["evaluation_mode"] == "mock_llm"
    assert m["claim_support_rate"] == 1.0
    assert m["evidence_attribution_accuracy"] == 1.0
    assert m["exact_citation_correctness"] >= 0.90
    assert m["unsupported_claim_rate"] == 0.0
    assert m["conflict_reporting_accuracy"] == 1.0
    assert m["conflict_detection_precision"] == 1.0
    assert m["conflict_detection_recall"] == 1.0
    assert m["insufficient_evidence_accuracy"] == 1.0
    assert m["answer_completeness"] >= 0.90
