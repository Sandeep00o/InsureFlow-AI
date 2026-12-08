"""Generate synthetic insurance requirement PDFs for demonstration and testing."""

from pathlib import Path
import pymupdf


SAMPLE_DOCS = {
    "commercial_auto_requirements.pdf": {
        "title": "Commercial Auto Policy Administration Requirements v2.1",
        "author": "InsureFlow Synthetic Product Team",
        "pages": [
            (
                "COMMERCIAL AUTO POLICY ADMINISTRATION - BUSINESS REQUIREMENTS\n"
                "Document Version: 2.1 | Effective Date: 2026-01-01\n\n"
                "1. POLICY ELIGIBILITY RULES\n"
                "REQ-001 (Policy Eligibility): Commercial auto coverage is eligible only for "
                "registered businesses operating fleets between 2 and 150 commercial vehicles "
                "with valid USDOT numbers where applicable.\n\n"
                "REQ-002 (Driver Qualification): All listed drivers must be at least 21 years of age, "
                "hold an active commercial driver license (CDL) for Class A/B vehicles, and have fewer "
                "than 2 at-fault accidents in the preceding 36 months.\n\n"
                "2. COVERAGE AND LIMITS\n"
                "REQ-003 (Liability Coverage): Combined Single Limit (CSL) bodily injury and property "
                "damage liability coverage must default to $1,000,000 per occurrence, with optional "
                "tiers of $750,000 and $2,000,000.\n"
            ),
            (
                "3. PREMIUM CALCULATION & DISCOUNTS\n"
                "REQ-004 (Base Premium Calculation): Base annual premium per power unit shall be "
                "calculated using territory factor multiplied by vehicle gross weight class rate, "
                "adjusted by fleet size discount (5% for 10-25 vehicles, 10% for 26+ vehicles).\n\n"
                "REQ-005 (Telematics Discount): Policies enrolled in continuous GPS telematics monitoring "
                "receive an 8% renewal premium credit provided safety score remains above 80 out of 100.\n\n"
                "4. CLAIMS, EXCLUSIONS & RENEWALS\n"
                "REQ-006 (Claims First Notice of Loss): Policyholders must report collision or liability "
                "incidents within 72 hours via the digital FNOL portal or 24/7 claims hotline.\n\n"
                "REQ-007 (Exclusions): Coverage explicitly excludes intentional acts, racing events, "
                "and transportation of hazardous materials unless a specific HazMat endorsement is attached.\n\n"
                "REQ-008 (Renewal Notice): Automated renewal quotes must be generated 45 days prior to "
                "policy expiration and transmitted to the broker and insured.\n\n"
                "REQ-009 (Compliance & PII): Customer tax IDs and driver license numbers must be "
                "encrypted at rest using AES-256 and masked in all audit logs."
            ),
        ],
    },
    "health_benefits_draft_gaps.pdf": {
        "title": "Group Health Benefits Draft Specification (Contains Gaps)",
        "author": "InsureFlow Synthetic Product Team",
        "pages": [
            (
                "GROUP HEALTH POLICY CONFIGURATION DRAFT\n\n"
                "REQ-101 (Policy Eligibility): Full-time employees working at least 30 hours per week "
                "are eligible for enrollment on the first day of the month following 30 days of hire.\n\n"
                "REQ-102 (Coverage): Outpatient physical therapy visits are covered up to TBD visits per "
                "calendar year, pending clarification from actuarial underwriting.\n\n"
                "REQ-103 (Claims): Dental implant procedures are covered at 50% coinsurance after deductible.\n\n"
                "REQ-104 (Claims): Dental implant procedures are excluded from standard group plans.\n"
            ),
        ],
    },
}


def generate_samples(output_dir: str | Path | None = None) -> list[Path]:
    out = Path(output_dir) if output_dir else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for filename, spec in SAMPLE_DOCS.items():
        pdf_path = out / filename
        doc = pymupdf.open()
        doc.set_metadata({"title": spec["title"], "author": spec["author"]})
        for page_text in spec["pages"]:
            page = doc.new_page()
            rect = pymupdf.Rect(50, 50, 545, 790)
            page.insert_textbox(rect, page_text, fontsize=11, fontname="helv")
        doc.save(str(pdf_path))
        doc.close()
        created.append(pdf_path)

    return created


if __name__ == "__main__":
    paths = generate_samples()
    for p in paths:
        print(f"Generated sample PDF: {p}")
