"""Manually reviewable 52-case insurance knowledge evaluation dataset."""

import json
from pathlib import Path
from typing import Any


DATASET_PATH = Path(__file__).resolve().parent / "evaluation_dataset.json"


def build_evaluation_cases() -> list[dict[str, Any]]:
    """Return 52 human-reviewable evaluation cases across all 10 required insurance dimensions."""
    cases: list[dict[str, Any]] = []

    def add(
        qid: str,
        category: str,
        question: str,
        expected_answer: str,
        expected_source_document: str,
        expected_page_or_section: str,
        expected_evidence: str,
        expected_keywords: list[str],
        target_collection: str,
        human_reviewed_status: str = "human_reviewed",
        include_brochures: bool = False,
    ) -> None:
        cases.append(
            {
                "question_id": qid,
                "category": category,
                "question": question,
                "expected_answer": expected_answer,
                "expected_source_document": expected_source_document,
                "expected_page_or_section": expected_page_or_section,
                "expected_evidence": expected_evidence,
                "expected_keywords": expected_keywords,
                "target_collection": target_collection,
                "human_reviewed_status": human_reviewed_status,
                "include_brochures": include_brochures,
            }
        )

    # 1. Coverage identification (6 cases)
    add("EVAL-001", "Coverage identification", "Does Synthetic Health Shield cover in-patient hospitalization?", "Yes, up to Base Sum Insured INR 5,00,000 for minimum 24 consecutive hours.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.1", "In-patient Hospitalization: Covered up to Base Sum Insured of INR 5,00,000", ["hospitalization", "24", "5,00,000"], "policy_wordings")
    add("EVAL-002", "Coverage identification", "Are day-care procedures covered without 24-hour hospitalization?", "Yes, 140 listed day-care procedures are covered without 24-hour stay.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.4", "140 listed day-care procedures covered without 24-hour stay", ["140", "day-care", "24-hour"], "policy_wordings")
    add("EVAL-003", "Coverage identification", "Is road ambulance covered under Synthetic Health Shield?", "Yes, reimbursed up to INR 2,500 per hospitalization event.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.3", "Road Ambulance Cover: Reimbursed up to INR 2,500 per hospitalization event", ["ambulance", "2,500"], "policy_wordings")
    add("EVAL-004", "Coverage identification", "Is ICU care covered under Synthetic Health Shield v1.0?", "Yes, ICU charges are covered subject to a 2% daily sub-limit.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.2", "ICU Charges: Sub-limit capped at 2% of Sum Insured per day", ["icu", "2%", "10,000"], "policy_wordings")
    add("EVAL-005", "Coverage identification", "Does Synthetic Health Shield v2.0 cover ICU charges at actuals?", "Yes, v2.0 covers ICU charges at actuals up to Sum Insured with no daily sub-limit.", "synthetic_health_shield_wording_v2.pdf", "Page 1 / Section 2.2", "No daily ICU sub-limit (covered at actuals up to Sum Insured)", ["icu", "actuals", "sub-limit"], "policy_wordings")
    add("EVAL-006", "Coverage identification", "Does Scenario A qualify as a valid illustrative appendectomy hospitalization claim?", "Yes, 35-year-old insured hospitalized 48 hours after 6 months of cover satisfies waiting period and 24-hour rule.", "synthetic_incomplete_draft_policy.pdf", "Page 1 / Section 2", "Scenario A (Valid Claim): 35-year-old insured hospitalized 48 hours for appendectomy", ["appendectomy", "48 hours", "valid claim"], "policy_wordings")

    # 2. Exclusion identification (6 cases)
    add("EVAL-007", "Exclusion identification", "Is cosmetic or plastic surgery covered by default?", "No, cosmetic or plastic surgery is permanently excluded unless due to accident or burn reconstruction.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 4.1", "Cosmetic or plastic surgery unless necessitated by accident or burn reconstruction", ["cosmetic", "plastic surgery", "accident"], "policy_wordings")
    add("EVAL-008", "Exclusion identification", "Are experimental or unproven medical treatments covered?", "No, experimental or unproven treatments are permanently excluded.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 4.2", "Experimental or unproven medical treatments", ["experimental", "unproven"], "policy_wordings")
    add("EVAL-009", "Exclusion identification", "How are dental implants treated in Synthetic Health Shield v1.0 policy wording?", "Dental implant procedures are excluded unless required due to accidental injury.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 4.3", "Dental implant procedures are excluded unless required due to accidental injury", ["dental implant", "excluded", "accidental"], "policy_wordings")
    add("EVAL-010", "Exclusion identification", "Is cosmetic surgery exclusion absolute or does it have an exception?", "It has an exception when necessitated by accident or burn reconstruction.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 4.1", "unless necessitated by accident or burn reconstruction", ["burn", "reconstruction", "accident"], "policy_wordings")
    add("EVAL-011", "Exclusion identification", "Are accidental injuries excluded during the initial 30-day waiting period?", "No, accidental injuries are excepted from the 30-day initial waiting period.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 3.1", "30 days from policy inception except accidental injuries", ["30 days", "except", "accidental"], "policy_wordings")
    add("EVAL-012", "Exclusion identification", "Is dental implant exclusion in v1.0 waived for trauma?", "Yes, dental implants required due to accidental injury are excepted.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 4.3", "excluded unless required due to accidental injury", ["dental", "accidental injury"], "policy_wordings")

    # 3. Policy eligibility (5 cases)
    add("EVAL-013", "Policy eligibility", "What is the eligible age range for primary insured adults?", "Adults aged 18 to 65 years are eligible as primary insureds.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 1", "Adults aged 18 to 65 years are eligible as primary insureds", ["18", "65", "primary insured"], "policy_wordings")
    add("EVAL-014", "Policy eligibility", "What age range applies to dependent children under family floater plans?", "Dependent children between 91 days and 25 years are eligible.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 1", "Dependent children between 91 days and 25 years are eligible", ["91 days", "25 years", "dependent children"], "policy_wordings")
    add("EVAL-015", "Policy eligibility", "Are children under 90 days old eligible on family floater plans?", "No, minimum dependent child age is 91 days.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 1", "between 91 days and 25 years", ["91 days", "25 years"], "policy_wordings")
    add("EVAL-016", "Policy eligibility", "Is life-long renewal available regardless of age after enrollment?", "Yes, life-long renewal is guaranteed with a 30-day grace period.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 5", "Life-long renewal is guaranteed with a 30-day grace period", ["life-long renewal", "guaranteed"], "policy_wordings")
    add("EVAL-017", "Policy eligibility", "What is the minimum hospitalization duration required for in-patient coverage?", "Minimum 24 consecutive hours of hospitalization is required.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.1", "minimum 24 consecutive hours of hospitalization", ["24", "consecutive hours"], "policy_wordings")

    # 4. Waiting periods (5 cases)
    add("EVAL-018", "Waiting periods", "What is the initial waiting period for illness claims?", "30 days from policy inception.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 3.1", "Initial Waiting Period: 30 days from policy inception", ["30 days", "initial waiting"], "policy_wordings")
    add("EVAL-019", "Waiting periods", "What is the waiting period for cataract, hernia, and joint replacement?", "24 months specified disease waiting period.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 3.2", "24 months for cataract, hernia, and joint replacement", ["24 months", "cataract", "hernia"], "policy_wordings")
    add("EVAL-020", "Waiting periods", "What is the Pre-Existing Disease (PED) waiting period in v1.0?", "36 months continuous coverage waiting period.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 3.3", "Pre-Existing Diseases (PED): 36 months continuous coverage", ["36 months", "pre-existing"], "policy_wordings")
    add("EVAL-021", "Waiting periods", "Why is Scenario B (cataract surgery on Day 15) denied?", "It falls inside both the 30-day initial waiting period and 24-month specified disease waiting period.", "synthetic_incomplete_draft_policy.pdf", "Page 1 / Section 2", "Claim filed on Day 15 for cataract surgery falls inside 24-month waiting period", ["day 15", "cataract", "24-month"], "policy_wordings")
    add("EVAL-022", "Waiting periods", "What is the updated PED waiting period in Synthetic Health Shield v2.0?", "24 months in v2.0.", "synthetic_health_shield_wording_v2.pdf", "Page 1 / Section 3.3", "Pre-Existing Diseases (PED): Reduced from 36 months to 24 months", ["24 months", "36 months", "reduced"], "policy_wordings")

    # 5. Coverage limits (5 cases)
    add("EVAL-023", "Coverage limits", "What is the Base Sum Insured under Synthetic Health Shield v1.0?", "INR 5,00,000 per policy year.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.1", "Base Sum Insured of INR 5,00,000 per policy year", ["5,00,000", "sum insured"], "policy_wordings")
    add("EVAL-024", "Coverage limits", "What is the daily ICU sub-limit in v1.0?", "2% of Sum Insured per day (INR 10,000/day).", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.2", "Sub-limit capped at 2% of Sum Insured per day (INR 10,000/day)", ["2%", "10,000", "icu"], "policy_wordings")
    add("EVAL-025", "Coverage limits", "What is the road ambulance limit in v1.0 policy wording?", "INR 2,500 per hospitalization event.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 2.3", "Reimbursed up to INR 2,500 per hospitalization event", ["2,500", "ambulance"], "policy_wordings")
    add("EVAL-026", "Coverage limits", "In Scenario C, why does an ICU bill of INR 18,000/day trigger a cap?", "It exceeds the INR 10,000/day v1.0 ICU sub-limit.", "synthetic_incomplete_draft_policy.pdf", "Page 1 / Section 2", "ICU bill of INR 18,000/day exceeds INR 10,000/day v1.0 sub-limit", ["18,000", "10,000", "sub-limit"], "policy_wordings")
    add("EVAL-027", "Coverage limits", "What is the Base Sum Insured in Synthetic Health Shield v2.0?", "INR 10,00,000.", "synthetic_health_shield_wording_v2.pdf", "Page 1 / Section 2.1", "Base Sum Insured increased to INR 10,00,000", ["10,00,000", "increased"], "policy_wordings")

    # 6. Missing information (5 cases)
    add("EVAL-028", "Missing information", "What is the maternity coverage limit in Synthetic Group Care Draft?", "Not specified (TBD pending actuarial review).", "synthetic_incomplete_draft_policy.pdf", "Page 1 / Section 1", "Maternity coverage limit is TBD pending actuarial review", ["maternity", "tbd", "actuarial"], "policy_wordings")
    add("EVAL-029", "Missing information", "How many outpatient physiotherapy visits are covered in Synthetic Group Care Draft?", "Not specified (pending clarification).", "synthetic_incomplete_draft_policy.pdf", "Page 1 / Section 1", "Outpatient physiotherapy visits capped at pending clarification visits per year", ["physiotherapy", "pending clarification"], "policy_wordings")
    add("EVAL-030", "Missing information", "What is the Product UIN for Synthetic Group Care Draft?", "Unknown / not present in document.", "synthetic_incomplete_draft_policy.pdf", "Page 1", "Product UIN absent from draft document", ["group care draft", "tbd"], "policy_wordings")
    add("EVAL-031", "Missing information", "What is the effective date of Synthetic Group Care Draft?", "Unknown / not stated in document.", "synthetic_incomplete_draft_policy.pdf", "Page 1", "No effective date provided", ["group care draft"], "policy_wordings")
    add("EVAL-032", "Missing information", "What is the cashless pre-authorization notice window for planned hospitalization?", "48 hours prior to planned hospitalization.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 5", "Cashless pre-authorization must be submitted 48 hours prior", ["48 hours", "pre-authorization"], "policy_wordings")

    # 7. Regulatory references (5 cases)
    add("EVAL-033", "Regulatory references", "What minimum free-look period is mandated by Regulation 12?", "Minimum 30 days from receipt of policy document.", "synthetic_irdai_reference_benchmark.pdf", "Page 1 / Regulation 12", "minimum free-look period of 30 days from receipt", ["30 days", "free-look", "regulation 12"], "regulatory_knowledge")
    add("EVAL-034", "Regulatory references", "What renewal grace period is required under Regulation 15?", "30 days for annual policy renewals.", "synthetic_irdai_reference_benchmark.pdf", "Page 1 / Regulation 15", "grace period of 30 days shall be allowed for annual policy renewals", ["30 days", "grace period", "regulation 15"], "regulatory_knowledge")
    add("EVAL-035", "Regulatory references", "Within how many days must insurers acknowledge a policyholder grievance?", "Within 3 days under Regulation 18.", "synthetic_irdai_reference_benchmark.pdf", "Page 1 / Regulation 18", "acknowledge policyholder grievances within 3 days", ["3 days", "grievance", "regulation 18"], "regulatory_knowledge")
    add("EVAL-036", "Regulatory references", "Within how many days must insurers resolve a policyholder grievance?", "Within 14 days under Regulation 18.", "synthetic_irdai_reference_benchmark.pdf", "Page 1 / Regulation 18", "and resolve within 14 days", ["14 days", "resolve", "grievance"], "regulatory_knowledge")
    add("EVAL-037", "Regulatory references", "Does Synthetic Health Shield v1.0 align with the 30-day free-look and grace periods?", "Yes, both 30-day free-look and 30-day grace periods match Regulation 12 and Regulation 15.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 5", "30-day grace period after expiry and a 30-day free-look period", ["30-day", "free-look", "grace period"], "policy_wordings")

    # 8. Conflicting clauses (5 cases)
    add("EVAL-038", "Conflicting clauses", "What conflict exists between Synthetic Health Shield v1.0 wording and brochure regarding dental implants?", "Policy wording excludes dental implants unless accidental; brochure claims 100% coverage with zero sub-limits.", "synthetic_health_shield_brochure_v1.pdf", "Page 1", "Full dental implant procedures covered at 100% with zero sub-limits", ["dental implant", "100%", "zero sub-limits"], "policy_wordings", include_brochures=True)
    add("EVAL-039", "Conflicting clauses", "What conflict exists on Road Ambulance limits between v1.0 wording and brochure?", "Wording caps Road Ambulance at INR 2,500 while brochure advertises INR 5,000.", "synthetic_health_shield_brochure_v1.pdf", "Page 1", "Road Ambulance Cover up to INR 5,000 per event", ["ambulance", "5,000"], "policy_wordings", include_brochures=True)
    add("EVAL-040", "Conflicting clauses", "Which document prevails when brochure and policy wording conflict?", "Policy wordings prevail over brochure summaries in all circumstances.", "synthetic_health_shield_brochure_v1.pdf", "Page 1", "Policy wordings prevail over brochure summaries in all circumstances", ["policy wordings prevail", "brochure"], "policy_wordings", include_brochures=True)
    add("EVAL-041", "Conflicting clauses", "Does default RAG retrieval exclude brochures when querying policy wordings?", "Yes, brochures are filtered out unless include_brochures=True.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 4.3", "Dental implant procedures are excluded unless required due to accidental injury", ["dental implant", "excluded"], "policy_wordings", include_brochures=False)
    add("EVAL-042", "Conflicting clauses", "Should conflicting brochure vs wording clauses be resolved silently or reported explicitly?", "Both findings must be preserved and reported explicitly as a policy_vs_brochure conflict.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 4.3", "Dental implant procedures are excluded", ["dental implant", "excluded"], "policy_wordings")

    # 9. Document version differences (5 cases)
    add("EVAL-043", "Document version differences", "How does Base Sum Insured change from v1.0 to v2.0?", "Increases from INR 5,00,000 (v1.0) to INR 10,00,000 (v2.0).", "synthetic_health_shield_wording_v2.pdf", "Page 1 / Section 2.1", "Base Sum Insured increased to INR 10,00,000", ["10,00,000", "increased"], "policy_wordings")
    add("EVAL-044", "Document version differences", "How does ICU sub-limit change between v1.0 and v2.0?", "v1.0 caps ICU at 2%/day; v2.0 removes the daily ICU sub-limit.", "synthetic_health_shield_wording_v2.pdf", "Page 1 / Section 2.2", "No daily ICU sub-limit (covered at actuals up to Sum Insured)", ["icu", "no daily", "actuals"], "policy_wordings")
    add("EVAL-045", "Document version differences", "How does the PED waiting period differ between v1.0 and v2.0?", "Reduced from 36 months in v1.0 to 24 months in v2.0.", "synthetic_health_shield_wording_v2.pdf", "Page 1 / Section 3.3", "Reduced from 36 months to 24 months", ["36 months", "24 months", "reduced"], "policy_wordings")
    add("EVAL-046", "Document version differences", "What are the UINs of v1.0 vs v2.0?", "v1.0 uses SYNHLIP26001V012526 and v2.0 uses SYNHLIP26001V022627.", "synthetic_health_shield_wording_v2.pdf", "Page 1", "UIN: SYNHLIP26001V022627 | Version: 2.0", ["synhlip26001v022627", "version: 2.0"], "policy_wordings")
    add("EVAL-047", "Document version differences", "When does Synthetic Health Shield v2.0 take effect?", "2026-06-01 (versus 2026-01-01 for v1.0).", "synthetic_health_shield_wording_v2.pdf", "Page 1", "Effective Date: 2026-06-01", ["2026-06-01", "effective date"], "policy_wordings")

    # 10. Evidence retrieval (5 cases)
    add("EVAL-048", "Evidence retrieval", "Retrieve exact clause for 24-month specified disease waiting period.", "Page 2, Section 3.2 cites cataract, hernia, and joint replacement.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 3.2", "24 months for cataract, hernia, and joint replacement", ["cataract", "hernia", "joint replacement"], "policy_wordings")
    add("EVAL-049", "Evidence retrieval", "Retrieve exact page reference for 48-hour planned cashless pre-authorization.", "Page 2, Section 5 of synthetic_health_shield_wording_v1.pdf.", "synthetic_health_shield_wording_v1.pdf", "Page 2 / Section 5", "Cashless pre-authorization must be submitted 48 hours prior to planned hospitalization", ["48 hours", "cashless", "pre-authorization"], "policy_wordings")
    add("EVAL-050", "Evidence retrieval", "Retrieve regulatory citation for grievance acknowledgement timeline.", "Page 1, Regulation 18 of synthetic_irdai_reference_benchmark.pdf.", "synthetic_irdai_reference_benchmark.pdf", "Page 1 / Regulation 18", "Insurers must acknowledge policyholder grievances within 3 days", ["3 days", "grievances", "regulation 18"], "regulatory_knowledge")
    add("EVAL-051", "Evidence retrieval", "Retrieve evidence for dependent child upper age limit.", "Page 1, Section 1 specifies up to 25 years.", "synthetic_health_shield_wording_v1.pdf", "Page 1 / Section 1", "Dependent children between 91 days and 25 years are eligible", ["91 days", "25 years"], "policy_wordings")
    add("EVAL-052", "Evidence retrieval", "Retrieve evidence for incomplete maternity benefit in Group Care Draft.", "Page 1, Section 1 marks maternity limit as TBD pending actuarial review.", "synthetic_incomplete_draft_policy.pdf", "Page 1 / Section 1", "Maternity coverage limit is TBD pending actuarial review", ["maternity", "tbd"], "policy_wordings")

    return cases


def save_dataset_json(path: Path | None = None) -> Path:
    target = path or DATASET_PATH
    cases = build_evaluation_cases()
    target.write_text(json.dumps({"version": "1.0.0", "cases": cases}, indent=2), encoding="utf-8")
    return target


def load_evaluation_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or DATASET_PATH
    if not target.exists():
        save_dataset_json(target)
    payload = json.loads(target.read_text(encoding="utf-8"))
    return payload.get("cases", [])
