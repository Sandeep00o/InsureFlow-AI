"""Controlled synthetic insurance dataset generator (strictly labeled data_origin='synthetic')."""

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any
import uuid
import pymupdf

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.rag.chunking import split_text_with_overlap
from backend.app.rag.embeddings import SentenceTransformerEmbedder
from backend.app.rag.ingestion import extract_pdf_content
from backend.app.rag.knowledge_rag import KnowledgeVectorStore, build_chunk_context_header
from backend.app.services.classification_service import map_document_type_to_collection

logger = logging.getLogger(__name__)
_SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "synthetic_seed_vectors.json"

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

    def _deterministic_doc_id(self, filename: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"insureflow:synthetic:{filename}"))

    def _deterministic_content_checksum(self, spec: dict[str, Any]) -> str:
        payload = json.dumps(
            {
                "filename": spec["filename"],
                "title": spec["title"],
                "document_version": spec["document_version"],
                "pages": spec["pages"],
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _render_pdf_if_needed(self, pdf_path: Path, spec: dict[str, Any]) -> bytes:
        if pdf_path.is_file() and pdf_path.stat().st_size > 0:
            try:
                return pdf_path.read_bytes()
            except OSError:
                pass
        pdf = pymupdf.open()
        pdf.set_metadata({"title": spec["title"], "author": "InsureFlow Synthetic Generator"})
        for ptext in spec["pages"]:
            page = pdf.new_page()
            page.insert_textbox(pymupdf.Rect(45, 45, 550, 795), ptext, fontsize=10.5, fontname="helv")
        raw_bytes = pdf.tobytes()
        pdf.close()
        pdf_path.write_bytes(raw_bytes)
        return raw_bytes

    def _load_validated_seed_vectors(self) -> dict[str, list[dict[str, Any]]] | None:
        """Load precomputed ONNX vectors only if model, dimensions, and chunk settings match exactly."""
        if not isinstance(self.vector_store.embedder, SentenceTransformerEmbedder):
            return None
        embedder_model = self.vector_store.embedder.model_name
        if embedder_model not in {"all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"}:
            return None
        if not _SNAPSHOT_PATH.is_file():
            return None
        try:
            snapshot = json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed reading synthetic seed vector snapshot (%s); will compute live.", exc)
            return None

        if (
            snapshot.get("schema_version") != 1
            or snapshot.get("model_name") != "all-MiniLM-L6-v2"
            or snapshot.get("dimension") != 384
            or snapshot.get("chunk_size") != self.settings.CHUNK_SIZE
            or snapshot.get("chunk_overlap") != self.settings.CHUNK_OVERLAP
            or bool(snapshot.get("use_contextual_embeddings")) != bool(self.settings.RETRIEVAL_USE_CONTEXTUAL_EMBEDDINGS)
        ):
            logger.info(
                "Synthetic seed vector snapshot settings differ from active RAG configuration; falling back to live indexing."
            )
            return None

        grouped: dict[str, list[dict[str, Any]]] = {}
        for chunk in snapshot.get("chunks", []):
            vec = chunk.get("embedding")
            if not isinstance(vec, list) or len(vec) != 384:
                return None
            norm = math.sqrt(sum(float(x) * float(x) for x in vec))
            if not (0.99 <= norm <= 1.01):
                return None
            grouped.setdefault(str(chunk["document_id"]), []).append(chunk)
        return grouped

    def _try_index_from_snapshot(
        self,
        doc_rec: dict[str, Any],
        pages: list[Any],
        snapshot_by_doc: dict[str, list[dict[str, Any]]] | None,
    ) -> tuple[str, int] | None:
        if not snapshot_by_doc:
            return None
        doc_id = doc_rec["document_id"]
        expected_chunks = snapshot_by_doc.get(doc_id)
        if not expected_chunks:
            return None

        c_size = self.settings.CHUNK_SIZE
        c_overlap = self.settings.CHUNK_OVERLAP
        context_header = build_chunk_context_header(doc_rec)

        computed_ids: list[str] = []
        computed_shas: list[str] = []
        for page in pages:
            for piece in split_text_with_overlap(page.text, chunk_size=c_size, chunk_overlap=c_overlap):
                cid = f"{doc_id}_p{page.page_number}_c{len(computed_ids)}"
                embed_input = f"{context_header}\n{piece}"
                computed_ids.append(cid)
                computed_shas.append(hashlib.sha256(embed_input.encode("utf-8")).hexdigest())

        if len(computed_ids) != len(expected_chunks):
            return None
        for cid, sha, item in zip(computed_ids, computed_shas, expected_chunks):
            if item.get("chunk_id") != cid or item.get("embed_input_sha256") != sha:
                return None

        target_collection = doc_rec.get("rag_collection") or map_document_type_to_collection(
            doc_rec["document_type"]
        )
        col = self.vector_store.collections.get(target_collection)
        if col is None:
            return None

        self.vector_store.delete_document(doc_id)
        col.upsert(
            ids=[item["chunk_id"] for item in expected_chunks],
            documents=[item["document_text"] for item in expected_chunks],
            embeddings=[[float(x) for x in item["embedding"]] for item in expected_chunks],
            metadatas=[item["metadata"] for item in expected_chunks],
        )
        return target_collection, len(expected_chunks)

    def _chroma_doc_chunk_count(self, rag_collection: str, doc_id: str) -> int:
        col = self.vector_store.collections.get(rag_collection)
        if col is None:
            return 0
        try:
            existing = col.get(where={"document_id": doc_id}, include=[])
            return len(existing.get("ids") or [])
        except Exception:
            return 0

    def _insert_structured_records(
        self,
        conn: Any,
        doc_id: str,
        spec: dict[str, Any],
        now: str,
    ) -> int:
        inserted = 0
        structured = spec["structured"]
        existing_req = conn.execute(
            "SELECT COUNT(*) FROM knowledge_requirements WHERE source_document_id = ?",
            (doc_id,),
        ).fetchone()[0]
        if existing_req == 0:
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
                inserted += 1

        existing_cov = conn.execute(
            "SELECT COUNT(*) FROM knowledge_coverages WHERE source_document_id = ?",
            (doc_id,),
        ).fetchone()[0]
        if existing_cov == 0:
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
                inserted += 1

        existing_excl = conn.execute(
            "SELECT COUNT(*) FROM knowledge_exclusions WHERE source_document_id = ?",
            (doc_id,),
        ).fetchone()[0]
        if existing_excl == 0:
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
                inserted += 1
        return inserted

    def generate_and_seed(self, output_dir: str | Path | None = None) -> dict[str, Any]:
        """Deterministically and idempotently generate synthetic PDFs and seed SQLite + ChromaDB."""
        out_dir = Path(output_dir or self.settings.KNOWLEDGE_DIR) / "synthetic"
        out_dir.mkdir(parents=True, exist_ok=True)
        snapshot_by_doc = self._load_validated_seed_vectors()

        created_docs: list[dict[str, Any]] = []
        total_records = 0

        for spec in SYNTHETIC_SCENARIO_DOCS:
            doc_id = self._deterministic_doc_id(spec["filename"])
            pdf_path = out_dir / spec["filename"]
            raw_bytes = self._render_pdf_if_needed(pdf_path, spec)
            checksum = self._deterministic_content_checksum(spec)
            rag_col = map_document_type_to_collection(spec["document_type"])
            now = utc_now_iso()

            with db_session(self.db_path) as conn:
                existing = conn.execute(
                    """
                    SELECT document_id, rag_collection, chunk_count, local_file_path
                    FROM knowledge_documents
                    WHERE document_id = ?
                       OR (filename = ? AND data_origin = 'synthetic')
                       OR checksum = ?
                    """,
                    (doc_id, spec["filename"], checksum),
                ).fetchone()

                if existing:
                    doc_id = existing["document_id"]
                    rag_col = existing["rag_collection"] or rag_col
                    chroma_cnt = self._chroma_doc_chunk_count(rag_col, doc_id)
                    total_records += self._insert_structured_records(conn, doc_id, spec, now)
                    if existing["chunk_count"] and chroma_cnt > 0:
                        created_docs.append(
                            {
                                "document_id": doc_id,
                                "filename": spec["filename"],
                                "status": "already_exists",
                                "chunk_count": chroma_cnt,
                                "data_origin": "synthetic",
                            }
                        )
                        continue
                    needs_reindex = True
                    row_status = "repaired"
                else:
                    needs_reindex = True
                    row_status = "created"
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
                    total_records += self._insert_structured_records(conn, doc_id, spec, now)
                    record_audit_event(
                        conn,
                        event_type="synthetic_dataset_seeded",
                        entity_type="knowledge_document",
                        entity_id=doc_id,
                        actor="synthetic_generator",
                        details={"filename": spec["filename"], "data_origin": "synthetic"},
                    )

            if needs_reindex:
                extracted_pdf = extract_pdf_content(pdf_path)
                doc_rec = {
                    "document_id": doc_id,
                    "source_id": "synthetic_generator",
                    "title": spec["title"],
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
                    "rag_collection": rag_col,
                }
                snap_res = self._try_index_from_snapshot(doc_rec, extracted_pdf.pages, snapshot_by_doc)
                if snap_res is not None:
                    _, chunk_cnt = snap_res
                else:
                    _, chunk_cnt = self.vector_store.index_document_pages(doc_rec, extracted_pdf.pages)
                with db_session(self.db_path) as conn:
                    conn.execute(
                        "UPDATE knowledge_documents SET chunk_count = ?, local_file_path = ?, updated_at = ? WHERE document_id = ?",
                        (chunk_cnt, str(pdf_path), utc_now_iso(), doc_id),
                    )
                created_docs.append(
                    {
                        "document_id": doc_id,
                        "filename": spec["filename"],
                        "status": row_status,
                        "chunk_count": chunk_cnt,
                        "data_origin": "synthetic",
                    }
                )

        # Populate deterministic conflicts idempotently without Gemini calls
        try:
            from backend.app.services.knowledge_service import KnowledgeService

            KnowledgeService(
                settings=self.settings,
                vector_store=self.vector_store,
                db_path=self.db_path,
            ).detect_conflicts()
        except Exception as exc:
            logger.warning("Deterministic conflict detection during seeding failed cleanly: %s", exc)

        return {
            "documents": created_docs,
            "synthetic_records_created": total_records,
            "data_origin": "synthetic",
        }
