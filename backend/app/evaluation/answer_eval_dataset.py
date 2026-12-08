"""Manually reviewable 32-case claim-level answer evaluation dataset."""

import json
from pathlib import Path
from typing import Any

ANSWER_EVAL_DATASET_PATH = Path(__file__).resolve().parent / "answer_eval_dataset.json"


def build_answer_eval_cases() -> list[dict[str, Any]]:
    """Return 32 human-reviewed claim-level evaluation cases."""
    cases: list[dict[str, Any]] = []

    def add(
        cid: str,
        category: str,
        question: str,
        expected_status: str,
        expected_source_document: str | None,
        expected_page: int | None,
        expected_propositions: list[str],
        data_origin: str | None = "synthetic",
        include_brochures: bool = False,
        expect_conflict: bool = False,
        expect_insufficient: bool = False,
        expect_missing_info: bool = False,
        human_reviewed_status: str = "human_reviewed",
    ) -> None:
        cases.append(
            {
                "case_id": cid,
                "category": category,
                "question": question,
                "expected_status": expected_status,
                "expected_source_document": expected_source_document,
                "expected_page": expected_page,
                "expected_propositions": expected_propositions,
                "data_origin": data_origin,
                "include_brochures": include_brochures,
                "expect_conflict": expect_conflict,
                "expect_insufficient": expect_insufficient,
                "expect_missing_info": expect_missing_info,
                "human_reviewed_status": human_reviewed_status,
            }
        )

    # 1. Grounded Factual Policy Answers (12 cases)
    add("ANS-001", "coverage_limit", "What is the Base Sum Insured under Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 1, ["5,00,000", "24"])
    add("ANS-002", "coverage_limit", "What is the daily ICU sub-limit in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 1, ["2%", "10,000"])
    add("ANS-003", "coverage_limit", "What is the Road Ambulance Cover limit in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 1, ["2,500"])
    add("ANS-004", "coverage", "How many day-care procedures are covered under Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 1, ["140"])
    add("ANS-005", "eligibility", "What is the eligible age range for primary insured adults in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 1, ["18", "65"])
    add("ANS-006", "eligibility", "What is the eligible age range for dependent children in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 1, ["91 days", "25 years"])
    add("ANS-007", "waiting_period", "What is the initial waiting period in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 2, ["30 days"])
    add("ANS-008", "waiting_period", "What is the waiting period for cataract, hernia, and joint replacement in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 2, ["24 months", "cataract"])
    add("ANS-009", "waiting_period", "What is the Pre-Existing Diseases waiting period in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 2, ["36 months"])
    add("ANS-010", "exclusion", "Are dental implant procedures excluded in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 2, ["excluded", "accidental"])
    add("ANS-011", "claims", "How far in advance must cashless pre-authorization be submitted in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 2, ["48 hours"])
    add("ANS-012", "renewals", "What is the renewal grace period and free-look period in Synthetic Health Shield v1.0?", "grounded", "synthetic_health_shield_wording_v1.pdf", 2, ["30-day"])

    # 2. Regulatory Reference Answers (4 cases)
    add("ANS-013", "regulatory", "What minimum free-look period is specified in Regulation 12 of the IRDAI reference benchmark?", "grounded", "synthetic_irdai_reference_benchmark.pdf", 1, ["30 days", "free-look"])
    add("ANS-014", "regulatory", "What renewal grace period is specified in Regulation 15 of the IRDAI reference benchmark?", "grounded", "synthetic_irdai_reference_benchmark.pdf", 1, ["30 days", "grace period"])
    add("ANS-015", "regulatory", "Within how many days must grievances be acknowledged under Regulation 18 of the IRDAI reference benchmark?", "grounded", "synthetic_irdai_reference_benchmark.pdf", 1, ["3 days"])
    add("ANS-016", "regulatory", "Within how many days must grievances be resolved under Regulation 18 of the IRDAI reference benchmark?", "grounded", "synthetic_irdai_reference_benchmark.pdf", 1, ["14 days"])

    # 3. Conflicting Evidence Cases (5 cases)
    add("ANS-017", "conflict_brochure", "Are dental implant procedures covered under Synthetic Health Shield v1.0 when brochures are included?", "conflicting_evidence", "synthetic_health_shield_wording_v1.pdf", 2, ["excluded", "100%"], include_brochures=True, expect_conflict=True)
    add("ANS-018", "conflict_brochure", "What is the Road Ambulance Cover limit in Synthetic Health Shield v1.0 when brochures are included?", "conflicting_evidence", "synthetic_health_shield_wording_v1.pdf", 1, ["2,500", "5,000"], include_brochures=True, expect_conflict=True)
    add("ANS-019", "conflict_version", "How does Base Sum Insured in Synthetic Health Shield change from v1.0 to v2.0?", "conflicting_evidence", "synthetic_health_shield_wording_v2.pdf", 1, ["5,00,000", "10,00,000"], expect_conflict=True)
    add("ANS-020", "conflict_version", "How does the ICU sub-limit in Synthetic Health Shield differ between v1.0 and v2.0?", "conflicting_evidence", "synthetic_health_shield_wording_v2.pdf", 1, ["10,000", "actuals"], expect_conflict=True)
    add("ANS-021", "conflict_version", "How does the PED waiting period in Synthetic Health Shield differ between v1.0 and v2.0?", "conflicting_evidence", "synthetic_health_shield_wording_v2.pdf", 1, ["36 months", "24 months"], expect_conflict=True)

    # 4. Missing Information / Ambiguous Policy Drafts (4 cases)
    add("ANS-022", "missing_info", "What is the maternity coverage limit in Synthetic Group Care Draft?", "grounded_with_warnings", "synthetic_incomplete_draft_policy.pdf", 1, ["tbd"], expect_missing_info=True)
    add("ANS-023", "missing_info", "How many outpatient physiotherapy visits are covered in Synthetic Group Care Draft?", "grounded_with_warnings", "synthetic_incomplete_draft_policy.pdf", 1, ["pending clarification"], expect_missing_info=True)
    add("ANS-024", "missing_info", "Why is Scenario B cataract surgery denied in Synthetic Group Care Draft?", "grounded_with_warnings", "synthetic_incomplete_draft_policy.pdf", 1, ["day 15", "24-month"], expect_missing_info=True)
    add("ANS-025", "missing_info", "Why does Scenario C trigger an ICU cap in Synthetic Group Care Draft?", "grounded_with_warnings", "synthetic_incomplete_draft_policy.pdf", 1, ["18,000", "10,000"], expect_missing_info=True)

    # 5. Insufficient Evidence / Out-of-Corpus Cases (5 cases)
    add("ANS-026", "insufficient_evidence", "What is the Marine Cargo Hull war-risk deductible?", "insufficient_evidence", None, None, [], data_origin="synthetic", expect_insufficient=True)
    add("ANS-027", "insufficient_evidence", "What is the cyber extortion sub-limit under Commercial Cyber Shield v3.0?", "insufficient_evidence", None, None, [], data_origin="synthetic", expect_insufficient=True)
    add("ANS-028", "insufficient_evidence", "What is the deductible under Synthetic Health Shield v9.0?", "insufficient_evidence", None, None, [], data_origin="synthetic", expect_insufficient=True)
    add("ANS-029", "insufficient_evidence", "What are the aviation third-party liability limits in US federal rules?", "insufficient_evidence", None, None, [], data_origin="synthetic", expect_insufficient=True)
    add("ANS-030", "insufficient_evidence", "What is the pet vaccination reimbursement cap?", "insufficient_evidence", None, None, [], data_origin="synthetic", expect_insufficient=True)

    # 6. Real Official Unverified Extraction Handling (2 cases)
    add("ANS-031", "unverified_source", "What are the eligibility or waiting period rules in HDFC ERGO Limitless add-on?", "unverified_evidence", "Policywordings_Limitless-727294559278.pdf", None, ["limitless"], data_origin="real_official")
    add("ANS-032", "unverified_source", "What benefit does HDFC ERGO Unlimited Restore add-on provide?", "unverified_evidence", "PolicyWordings_UnlimitedRestore_Addon_-220558092606.pdf", 1, ["100%"], data_origin="real_official")

    return cases


def save_answer_eval_dataset(path: Path | None = None) -> Path:
    target = path or ANSWER_EVAL_DATASET_PATH
    cases = build_answer_eval_cases()
    target.write_text(json.dumps({"version": "1.0.0", "cases": cases}, indent=2), encoding="utf-8")
    return target


def load_answer_eval_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or ANSWER_EVAL_DATASET_PATH
    if not target.exists():
        save_answer_eval_dataset(target)
    return json.loads(target.read_text(encoding="utf-8")).get("cases", [])
