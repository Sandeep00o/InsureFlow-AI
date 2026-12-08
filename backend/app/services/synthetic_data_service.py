"""Controlled synthetic insurance dataset generator (strictly labeled data_origin='synthetic')."""

import hashlib
from pathlib import Path
from typing import Any
import uuid
import pymupdf

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.rag.ingestion import extract_pdf_content
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.services.classification_service import map_document_type_to_collection

SYNTHETIC_SCENARIO_DOCS: list[dict[str, Any]] = [
    {
        "filename": "synthetic_health_shield_wording_v1.pdf",
        "title": "[SYNTHETIC] Health Shield Policy Wording v1.0",
        "document_type": "Insurance policy wordings",
        "insurer_name": "Synthetic Demo Insurer",
        "product_name": "Synthetic Health Shield",
        "product_uin": "SYNHLIP26001V012526",
        "document_version": "v1.0",
        "jurisdiction": "India",
        "effective_from": "2026-01-01",
        "publication_date": "2025-12-15",
        "pages": [
            (
                "[SYNTHETIC DEMONSTRATION DATA - NOT AN ACTUAL INSURER POLICY]\n"
                "Product Name: Synthetic Health Shield | UIN: SYNHLIP26001V012526 | Version: 1.0\n"
                "Effective Date: 2026-01-01 | Publication Date: 2025-12-15\n\n"
                "Section 1. Policy Eligibility\n"
                "Adults aged 18 to 65 years are eligible as primary insureds. Dependent children "
                "between 91 days and 25 years are eligible under family floater plans.\n\n"
                "Section 2. Coverage & Limits\n"
                "2.1 In-patient Hospitalization: Covered up to Base Sum Insured of INR 5,00,000 per policy year "
                "for minimum 24 consecutive hours of hospitalization.\n"
                "2.2 ICU Charges: Sub-limit capped at 2% of Sum Insured per day (INR 10,000/day).\n"
                "2.3 Road Ambulance Cover: Reimbursed up to INR 2,500 per hospitalization event.\n"
                "2.4 Day Care Procedures: 140 listed day-care procedures covered without 24-hour stay."
            ),
            (
                "Section 3. Waiting Periods\n"
                "3.1 Initial Waiting Period: 30 days from policy inception except accidental injuries.\n"
                "3.2 Specified Disease Waiting Period: 24 months for cataract, hernia, and joint replacement.\n"
                "3.3 Pre-Existing Diseases (PED): 36 months continuous coverage waiting period.\n\n"
                "Section 4. Permanent Exclusions\n"
                "4.1 Cosmetic or plastic surgery unless necessitated by accident or burn reconstruction.\n"
                "4.2 Experimental or unproven medical treatments.\n"
                "4.3 Dental implant procedures are excluded unless required due to accidental injury.\n\n"
                "Section 5. Claims & Renewals\n"
                "Cashless pre-authorization must be submitted 48 hours prior to planned hospitalization. "
                "Life-long renewal is guaranteed with a 30-day grace period after expiry and a 30-day free-look period."
            ),
        ],
        "structured": {
            "requirements": [
                ("SREQ-001", "Primary insured entry age must be between 18 and 65 years.", "Policy eligibility", 1, "Section 1. Policy Eligibility", "Adults aged 18 to 65 years are eligible as primary insureds."),
                ("SREQ-002", "Pre-authorization for planned cashless claims must be filed 48 hours in advance.", "Claims", 2, "Section 5. Claims & Renewals", "Cashless pre-authorization must be submitted 48 hours prior to planned hospitalization."),
                ("SREQ-003", "Policy provides a 30-day free-look period and 30-day renewal grace period.", "Renewals", 2, "Section 5. Claims & Renewals", "Life-long renewal is guaranteed with a 30-day grace period after expiry and a 30-day free-look period."),
            ],
            "coverages": [
                ("In-patient Hospitalization", "Hospitalization expenses for minimum 24 hours stay", "INR 5,00,000", "ICU capped at 2% per day (INR 10,000)", "Age 18-65; min 24h stay", "30 days initial", "Non-medical consumables excluded", 1, "Section 2. Coverage & Limits", "Section 2.1 In-patient Hospitalization: Covered up to Base Sum Insured of INR 5,00,000"),
                ("Road Ambulance Cover", "Emergency ambulance transport to nearest hospital", "INR 2,500 per event", None, "Valid hospitalization claim", "30 days initial", None, 1, "Section 2. Coverage & Limits", "Section 2.3 Road Ambulance Cover: Reimbursed up to INR 2,500 per hospitalization event."),
            ],
            "exclusions": [
                ("Cosmetic Surgery Exclusion", "Cosmetic or plastic surgery is excluded except accidental or burn reconstruction.", "standard", "Applies to all plans", "Covered if accident reconstruction", 2, "Section 4. Permanent Exclusions", "4.1 Cosmetic or plastic surgery unless necessitated by accident"),
                ("Dental Implant Exclusion", "Dental implant procedures are excluded unless required due to accidental injury.", "product_specific", "Standard plan exclusion", "Waived for accidental trauma", 2, "Section 4. Permanent Exclusions", "4.3 Dental implant procedures are excluded unless required due to accidental injury."),
            ],
        },
    },
    {
        "filename": "synthetic_health_shield_brochure_v1.pdf",
        "title": "[SYNTHETIC] Health Shield Marketing Brochure (Conflicting Clause)",
        "document_type": "Product brochures",
        "insurer_name": "Synthetic Demo Insurer",
        "product_name": "Synthetic Health Shield",
        "product_uin": "SYNHLIP26001V012526",
        "document_version": "v1.0",
        "jurisdiction": "India",
        "effective_from": "2026-01-01",
        "publication_date": "2025-12-15",
        "pages": [
            (
                "[SYNTHETIC DEMONSTRATION DATA - BROCHURE ONLY]\n"
                "Product Name: Synthetic Health Shield | UIN: SYNHLIP26001V012526\n\n"
                "Salient Features Brochure:\n"
                "- Full dental implant procedures covered at 100% with zero sub-limits!\n"
                "- Road Ambulance Cover up to INR 5,000 per event.\n"
                "Note: Policy wordings prevail over brochure summaries in all circumstances."
            ),
        ],
        "structured": {
            "requirements": [
                ("SREQ-101", "Brochure claims dental implant procedures are covered at 100%.", "Coverage", 1, "Salient Features", "Full dental implant procedures covered at 100% with zero sub-limits!"),
            ],
            "coverages": [
                ("Dental Implant Coverage (Brochure Claim)", "Brochure claims dental implant procedures are covered without sub-limits.", "100% of sum insured", "Zero sub-limits", "None stated", None, None, 1, "Salient Features", "Full dental implant procedures covered at 100% with zero sub-limits!"),
            ],
            "exclusions": [],
        },
    },
    {
        "filename": "synthetic_health_shield_wording_v2.pdf",
        "title": "[SYNTHETIC] Health Shield Policy Wording v2.0 (Version Difference)",
        "document_type": "Insurance policy wordings",
        "insurer_name": "Synthetic Demo Insurer",
        "product_name": "Synthetic Health Shield",
        "product_uin": "SYNHLIP26001V022627",
        "document_version": "v2.0",
        "jurisdiction": "India",
        "effective_from": "2026-06-01",
        "publication_date": "2026-05-10",
        "pages": [
            (
                "[SYNTHETIC DEMONSTRATION DATA - VERSION 2.0]\n"
                "Product Name: Synthetic Health Shield | UIN: SYNHLIP26001V022627 | Version: 2.0\n"
                "Effective Date: 2026-06-01\n\n"
                "Section 2. Updated Coverage Limits\n"
                "2.1 In-patient Hospitalization: Base Sum Insured increased to INR 10,00,000.\n"
                "2.2 ICU Charges: No daily ICU sub-limit (covered at actuals up to Sum Insured).\n"
                "Section 3. Updated Waiting Periods\n"
                "3.3 Pre-Existing Diseases (PED): Reduced from 36 months to 24 months."
            ),
        ],
        "structured": {
            "requirements": [
                ("SREQ-201", "Version 2.0 reduces PED waiting period to 24 months and removes ICU daily sub-limit.", "Coverage", 1, "Section 3", "Pre-Existing Diseases (PED): Reduced from 36 months to 24 months."),
            ],
            "coverages": [
                ("In-patient Hospitalization v2", "Updated hospitalization cover at actual ICU cost", "INR 10,00,000", "No ICU daily sub-limit", "Age 18-65", "24 months PED", None, 1, "Section 2", "Base Sum Insured increased to INR 10,00,000"),
            ],
            "exclusions": [],
        },
    },
    {
        "filename": "synthetic_incomplete_draft_policy.pdf",
        "title": "[SYNTHETIC] Incomplete Group Policy Draft (Missing Info & Claims Scenarios)",
        "document_type": "Insurance policy wordings",
        "insurer_name": "Synthetic Demo Insurer",
        "product_name": "Synthetic Group Care Draft",
        "product_uin": None,
        "document_version": "unknown",
        "jurisdiction": "India",
        "effective_from": "unknown",
        "publication_date": "unknown",
        "pages": [
            (
                "[SYNTHETIC DEMONSTRATION DATA - INCOMPLETE DRAFT]\n"
                "Product Name: Synthetic Group Care Draft\n\n"
                "Section 1. Missing Information Scenarios\n"
                "Maternity coverage limit is TBD pending actuarial review.\n"
                "Outpatient physiotherapy visits capped at pending clarification visits per year.\n\n"
                "Section 2. Synthetic Illustrative Claims Scenarios (NOT ACTUAL CUSTOMER CLAIMS)\n"
                "Scenario A (Valid Claim): 35-year-old insured hospitalized 48 hours for appendectomy after 6 months of cover.\n"
                "Scenario B (Waiting Period Denial): Claim filed on Day 15 for cataract surgery falls inside 24-month waiting period.\n"
                "Scenario C (Sub-limit Trigger): ICU bill of INR 18,000/day exceeds INR 10,000/day v1.0 sub-limit."
            ),
        ],
        "structured": {
            "requirements": [
                ("SREQ-301", "Maternity coverage limit is TBD pending actuarial review.", "Coverage", 1, "Section 1", "Maternity coverage limit is TBD pending actuarial review."),
            ],
            "coverages": [
                ("Maternity Coverage (Incomplete)", "Maternity benefit with unspecified limit", None, None, None, None, None, 1, "Section 1", "Maternity coverage limit is TBD pending actuarial review."),
            ],
            "exclusions": [],
        },
    },
    {
        "filename": "synthetic_irdai_reference_benchmark.pdf",
        "title": "[SYNTHETIC] Illustrative Regulatory Reference Benchmark",
        "document_type": "IRDAI regulations",
        "insurer_name": "Synthetic Regulatory Benchmark",
        "product_name": "Regulatory Benchmark",
        "product_uin": None,
        "document_version": "v1.0",
        "jurisdiction": "India",
        "effective_from": "2024-04-01",
        "publication_date": "2024-03-20",
        "pages": [
            (
                "[SYNTHETIC BENCHMARK DOCUMENT FOR EVALUATION ONLY]\n"
                "Regulation 12. Free-Look Period: Every health insurance policy with a term of 1 year or more "
                "shall provide a minimum free-look period of 30 days from receipt of policy document.\n"
                "Regulation 15. Grace Period: A grace period of 30 days shall be allowed for annual policy renewals.\n"
                "Regulation 18. Grievance Redressal: Insurers must acknowledge policyholder grievances within 3 days "
                "and resolve within 14 days."
            ),
        ],
        "structured": {
            "requirements": [
                ("SREQ-401", "Minimum 30-day free-look period required for health policies of 1+ year.", "Compliance", 1, "Regulation 12", "shall provide a minimum free-look period of 30 days"),
            ],
            "coverages": [],
            "exclusions": [],
        },
    },
]


class SyntheticDataService:
    """Generates clearly labeled synthetic insurance documents and structured records for evaluation."""

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: KnowledgeVectorStore | None = None,
        db_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = vector_store or KnowledgeVectorStore(chroma_path=self.settings.CHROMA_PATH)
        self.db_path = db_path

    def generate_and_seed(self, output_dir: str | Path | None = None) -> dict[str, Any]:
        """Generate synthetic PDFs, store them with data_origin='synthetic', and index in ChromaDB."""
        out_dir = Path(output_dir or self.settings.KNOWLEDGE_DIR) / "synthetic"
        out_dir.mkdir(parents=True, exist_ok=True)

        created_docs: list[dict[str, Any]] = []
        total_records = 0

        for spec in SYNTHETIC_SCENARIO_DOCS:
            pdf_path = out_dir / spec["filename"]
            pdf = pymupdf.open()
            pdf.set_metadata({"title": spec["title"], "author": "InsureFlow Synthetic Generator"})
            for ptext in spec["pages"]:
                page = pdf.new_page()
                page.insert_textbox(pymupdf.Rect(45, 45, 550, 795), ptext, fontsize=10.5, fontname="helv")
            raw_bytes = pdf.tobytes()
            pdf.close()
            pdf_path.write_bytes(raw_bytes)

            checksum = hashlib.sha256(raw_bytes).hexdigest()
            with db_session(self.db_path) as conn:
                existing = conn.execute(
                    "SELECT document_id FROM knowledge_documents WHERE checksum = ?",
                    (checksum,),
                ).fetchone()
                if existing:
                    doc_id = existing["document_id"]
                    created_docs.append({"document_id": doc_id, "filename": spec["filename"], "status": "already_exists"})
                    continue

                doc_id = str(uuid.uuid4())
                now = utc_now_iso()
                rag_col = map_document_type_to_collection(spec["document_type"])
                conn.execute(
                    """
                    INSERT INTO knowledge_documents (
                        document_id, source_id, title, filename, original_url, local_file_path,
                        checksum, file_size, page_count, document_type, classification_confidence,
                        classification_explanation, classification_verified, jurisdiction,
                        insurer_name, product_name, product_uin, effective_from, effective_to,
                        publication_date, retrieved_at, document_version, verification_status,
                        processing_status, data_origin, rag_collection, chunk_count, error_message,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        None,
                        spec["title"],
                        spec["filename"],
                        None,
                        str(pdf_path),
                        checksum,
                        len(raw_bytes),
                        len(spec["pages"]),
                        spec["document_type"],
                        1.0,
                        "Controlled synthetic benchmark document (data_origin=synthetic).",
                        1,
                        spec["jurisdiction"],
                        spec["insurer_name"],
                        spec["product_name"],
                        spec["product_uin"],
                        spec["effective_from"],
                        "unknown",
                        spec["publication_date"],
                        now,
                        spec["document_version"],
                        "verified",
                        "extracted",
                        "synthetic",
                        rag_col,
                        0,
                        None,
                        now,
                        now,
                    ),
                )

                structured = spec["structured"]
                for rid, rtext, rcat, rpage, rsec, rexc in structured.get("requirements", []):
                    conn.execute(
                        """
                        INSERT INTO knowledge_requirements (
                            record_id, requirement_id, requirement_text, requirement_category,
                            requirement_type, jurisdiction, product_category, insurer, product_name,
                            applicable_conditions, mandatory_or_optional, source_document_id,
                            source_page, source_section, exact_source_excerpt, effective_date,
                            extraction_confidence, human_verification_status, data_origin, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            rid,
                            rtext,
                            rcat,
                            "synthetic_rule",
                            spec["jurisdiction"],
                            spec["document_type"],
                            spec["insurer_name"],
                            spec["product_name"],
                            None,
                            "mandatory",
                            doc_id,
                            rpage,
                            rsec,
                            rexc,
                            spec["effective_from"],
                            1.0,
                            "verified",
                            "synthetic",
                            now,
                        ),
                    )
                    total_records += 1

                for cname, cdesc, climit, csub, celig, cwait, cexc, cpage, csec, cref in structured.get("coverages", []):
                    conn.execute(
                        """
                        INSERT INTO knowledge_coverages (
                            record_id, source_document_id, coverage_name, description,
                            coverage_limit, sub_limit, eligibility_conditions, waiting_period,
                            applicable_exceptions, source_page, source_section, source_reference,
                            human_verification_status, data_origin, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            doc_id,
                            cname,
                            cdesc,
                            climit,
                            csub,
                            celig,
                            cwait,
                            cexc,
                            cpage,
                            csec,
                            cref,
                            "verified",
                            "synthetic",
                            now,
                        ),
                    )
                    total_records += 1

                for ename, edesc, escope, econd, ewaiv, epage, esec, eref in structured.get("exclusions", []):
                    conn.execute(
                        """
                        INSERT INTO knowledge_exclusions (
                            record_id, source_document_id, exclusion_name, exclusion_description,
                            exclusion_scope, applicability_conditions, waiver_or_add_on_information,
                            source_page, source_section, source_reference,
                            human_verification_status, data_origin, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            doc_id,
                            ename,
                            edesc,
                            escope,
                            econd,
                            ewaiv,
                            epage,
                            esec,
                            eref,
                            "verified",
                            "synthetic",
                            now,
                        ),
                    )
                    total_records += 1

                record_audit_event(
                    conn,
                    event_type="synthetic_dataset_seeded",
                    entity_type="knowledge_document",
                    entity_id=doc_id,
                    actor="synthetic_generator",
                    details={"filename": spec["filename"], "data_origin": "synthetic"},
                )

            extracted_pdf = extract_pdf_content(pdf_path)
            doc_rec = {
                "document_id": doc_id,
                "source_id": "synthetic_generator",
                "filename": spec["filename"],
                "document_type": spec["document_type"],
                "insurer_name": spec["insurer_name"],
                "product_name": spec["product_name"],
                "product_uin": spec["product_uin"] or "unknown",
                "jurisdiction": spec["jurisdiction"],
                "publication_date": spec["publication_date"],
                "effective_from": spec["effective_from"],
                "document_version": spec["document_version"],
                "verification_status": "verified",
                "data_origin": "synthetic",
                "rag_collection": map_document_type_to_collection(spec["document_type"]),
            }
            _, chunk_cnt = self.vector_store.index_document_pages(doc_rec, extracted_pdf.pages)
            with db_session(self.db_path) as conn:
                conn.execute(
                    "UPDATE knowledge_documents SET chunk_count = ? WHERE document_id = ?",
                    (chunk_cnt, doc_id),
                )
            created_docs.append(
                {
                    "document_id": doc_id,
                    "filename": spec["filename"],
                    "status": "created",
                    "chunk_count": chunk_cnt,
                    "data_origin": "synthetic",
                }
            )

        return {
            "documents": created_docs,
            "synthetic_records_created": total_records,
            "data_origin": "synthetic",
        }
