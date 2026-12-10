"""Insurance-domain knowledge processing, verification, regulatory checking, and conflict detection."""

import json
import logging
import re
import uuid
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.models.knowledge_schemas import (
    ClassificationOverrideRequest,
    DocumentClassificationType,
    KnowledgeVerifyRequest,
    RegulatoryCheckClassification,
)
from backend.app.rag.ingestion import extract_pdf_content
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.services.classification_service import (
    classify_document,
    map_document_type_to_collection,
)
from backend.app.services.llm_service import AIConfigurationError, GeminiService
from backend.app.services.source_service import SourceNotFoundError, SourceService

logger = logging.getLogger(__name__)


class KnowledgeService:
    """Modular services for insurance knowledge processing, verification, conflicts, and compliance checks."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_service: GeminiService | None = None,
        vector_store: KnowledgeVectorStore | None = None,
        source_service: SourceService | None = None,
        db_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_service = llm_service or GeminiService(settings=self.settings)
        self._vector_store = vector_store
        self.source_service = source_service or SourceService(settings=self.settings, db_path=db_path)
        self.db_path = db_path

    @property
    def vector_store(self) -> KnowledgeVectorStore:
        if self._vector_store is None:
            self._vector_store = KnowledgeVectorStore(chroma_path=self.settings.CHROMA_PATH)
        return self._vector_store

    def override_classification(
        self,
        document_id: str,
        req: ClassificationOverrideRequest,
    ) -> dict[str, Any]:
        """Allow explicit human correction of an automated document classification."""
        self.source_service.get_knowledge_document(document_id)
        new_collection = map_document_type_to_collection(req.document_type.value)
        now = utc_now_iso()

        with db_session(self.db_path) as conn:
            conn.execute(
                """
                UPDATE knowledge_documents
                SET document_type = ?, classification_confidence = 1.0,
                    classification_explanation = ?, classification_verified = 1,
                    rag_collection = ?, updated_at = ?
                WHERE document_id = ?
                """,
                (
                    req.document_type.value,
                    f"Human override by {req.reviewer}: {req.explanation}",
                    new_collection,
                    now,
                    document_id,
                ),
            )
            record_audit_event(
                conn,
                event_type="classification_overridden",
                entity_type="knowledge_document",
                entity_id=document_id,
                actor=req.reviewer,
                details={"document_type": req.document_type.value, "explanation": req.explanation},
            )
        return self.source_service.get_knowledge_document(document_id)

    def migrate_classifications_and_reindex(self, reindex_all: bool = True) -> dict[str, Any]:
        """Safely migrate classifications for unverified docs (e.g. directories) and re-index chunks with context."""
        with db_session(self.db_path) as conn:
            docs = [dict(r) for r in conn.execute("SELECT * FROM knowledge_documents").fetchall()]

        reclassified: list[dict[str, str]] = []
        reindexed: list[dict[str, Any]] = []
        now = utc_now_iso()

        for doc in docs:
            doc_id = doc["document_id"]
            extracted_pdf = extract_pdf_content(doc["local_file_path"])
            updated_doc = dict(doc)

            # Only auto-reclassify documents whose classification was NOT manually verified by a human
            if not doc.get("classification_verified"):
                cls = classify_document(
                    filename=doc["filename"],
                    title=doc["title"],
                    full_text=extracted_pdf.full_text,
                    default_insurer=doc["insurer_name"],
                )
                new_uin = doc.get("product_uin") or cls.product_uin
                changed = (
                    cls.document_type != doc["document_type"]
                    or cls.rag_collection != doc["rag_collection"]
                    or new_uin != doc.get("product_uin")
                )
                if changed:
                    with db_session(self.db_path) as conn:
                        conn.execute(
                            """
                            UPDATE knowledge_documents
                            SET document_type = ?, classification_confidence = ?,
                                classification_explanation = ?, rag_collection = ?,
                                product_uin = COALESCE(product_uin, ?), updated_at = ?
                            WHERE document_id = ?
                            """,
                            (
                                cls.document_type,
                                cls.confidence,
                                cls.explanation,
                                cls.rag_collection,
                                new_uin,
                                now,
                                doc_id,
                            ),
                        )
                        record_audit_event(
                            conn,
                            event_type="knowledge_classification_migrated",
                            entity_type="knowledge_document",
                            entity_id=doc_id,
                            actor="migration_service",
                            details={
                                "filename": doc["filename"],
                                "old_type": doc["document_type"],
                                "new_type": cls.document_type,
                                "old_collection": doc["rag_collection"],
                                "new_collection": cls.rag_collection,
                                "product_uin": new_uin,
                            },
                        )
                    reclassified.append(
                        {
                            "document_id": doc_id,
                            "filename": doc["filename"],
                            "old_type": doc["document_type"],
                            "new_type": cls.document_type,
                            "new_collection": cls.rag_collection,
                        }
                    )
                    updated_doc["document_type"] = cls.document_type
                    updated_doc["rag_collection"] = cls.rag_collection
                    updated_doc["product_uin"] = new_uin

            if reindex_all or updated_doc["document_id"] in {r["document_id"] for r in reclassified}:
                target_col, chunk_cnt = self.vector_store.index_document_pages(
                    updated_doc, extracted_pdf.pages
                )
                with db_session(self.db_path) as conn:
                    conn.execute(
                        "UPDATE knowledge_documents SET rag_collection = ?, chunk_count = ?, updated_at = ? WHERE document_id = ?",
                        (target_col, chunk_cnt, now, doc_id),
                    )
                reindexed.append(
                    {
                        "document_id": doc_id,
                        "filename": updated_doc["filename"],
                        "rag_collection": target_col,
                        "chunk_count": chunk_cnt,
                    }
                )

        return {
            "total_documents_checked": len(docs),
            "reclassified_count": len(reclassified),
            "reindexed_count": len(reindexed),
            "reclassified": reclassified,
            "reindexed": reindexed,
        }

    def process_document(
        self,
        document_id: str,
        extract_with_llm: bool = True,
    ) -> dict[str, Any]:
        """Index document into multi-collection ChromaDB and optionally run Gemini structured extraction."""
        doc = self.source_service.get_knowledge_document(document_id)
        extracted_pdf = extract_pdf_content(doc["local_file_path"])
        target_col, chunk_count = self.vector_store.index_document_pages(doc, extracted_pdf.pages)

        now = utc_now_iso()
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                UPDATE knowledge_documents
                SET rag_collection = ?, chunk_count = ?, processing_status = ?, updated_at = ?
                WHERE document_id = ?
                """,
                (target_col, chunk_count, "indexed", now, document_id),
            )

        if not extract_with_llm:
            return {
                "document_id": document_id,
                "processing_status": "indexed",
                "rag_collection": target_col,
                "chunk_count": chunk_count,
                "extracted": False,
            }

        try:
            self.llm_service.ensure_configured()
        except AIConfigurationError:
            with db_session(self.db_path) as conn:
                conn.execute(
                    "UPDATE knowledge_documents SET error_message = ?, updated_at = ? WHERE document_id = ?",
                    ("Indexed in ChromaDB; Gemini API key required for structured extraction.", utc_now_iso(), document_id),
                )
            raise

        try:
            batch = self.llm_service.extract_structured_insurance_knowledge(
                document_text=extracted_pdf.full_text,
                filename=doc["filename"],
                document_type=doc["document_type"],
                jurisdiction=doc["jurisdiction"],
            )
        except Exception as exc:
            with db_session(self.db_path) as conn:
                conn.execute(
                    "UPDATE knowledge_documents SET processing_status = ?, error_message = ?, updated_at = ? WHERE document_id = ?",
                    ("failed", str(exc), utc_now_iso(), document_id),
                )
            raise

        counts = self._persist_extracted_knowledge(doc, batch, extracted_pdf.page_count)
        conflicts = self.detect_conflicts(document_id=document_id)

        return {
            "document_id": document_id,
            "processing_status": "extracted",
            "rag_collection": target_col,
            "chunk_count": chunk_count,
            "extracted": True,
            "counts": counts,
            "conflicts_detected": len(conflicts),
        }

    def _persist_extracted_knowledge(
        self,
        doc: dict[str, Any],
        batch: Any,
        max_page: int,
    ) -> dict[str, int]:
        doc_id = doc["document_id"]
        now = utc_now_iso()
        is_stats_doc = doc["document_type"] in {
            DocumentClassificationType.INDUSTRY_STATISTICS.value,
            DocumentClassificationType.ANNUAL_REPORTS.value,
        }

        with db_session(self.db_path) as conn:
            # Idempotent re-extraction: replace prior unverified extracted records for this document
            for tbl in (
                "knowledge_requirements",
                "knowledge_coverages",
                "knowledge_exclusions",
                "knowledge_policy_conditions",
                "knowledge_regulations",
            ):
                conn.execute(f"DELETE FROM {tbl} WHERE source_document_id = ?", (doc_id,))

            req_cnt = 0
            for idx, r in enumerate(batch.requirements, start=1):
                page_no = max(1, min(int(r.source_page), max_page))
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
                        r.requirement_id or f"KREQ-{idx:03d}",
                        r.requirement_text,
                        r.requirement_category,
                        r.requirement_type,
                        doc["jurisdiction"],
                        doc["document_type"],
                        doc["insurer_name"],
                        batch.detected_product_name or doc["product_name"],
                        r.applicable_conditions,
                        r.mandatory_or_optional,
                        doc_id,
                        page_no,
                        r.source_section,
                        r.exact_source_excerpt,
                        r.effective_date or doc["effective_from"] or "unknown",
                        float(r.extraction_confidence),
                        "unverified",
                        doc["data_origin"],
                        now,
                    ),
                )
                req_cnt += 1

            cov_cnt = 0
            excl_cnt = 0
            cond_cnt = 0
            # Guardrail: Never populate policy coverage/exclusion clauses from industry statistics handbooks
            if not is_stats_doc:
                for c in batch.coverages:
                    page_no = max(1, min(int(c.source_page), max_page))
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
                            c.coverage_name,
                            c.description,
                            c.coverage_limit,
                            c.sub_limit,
                            c.eligibility_conditions,
                            c.waiting_period,
                            c.applicable_exceptions,
                            page_no,
                            c.source_section,
                            c.source_reference,
                            "unverified",
                            doc["data_origin"],
                            now,
                        ),
                    )
                    cov_cnt += 1

                for ex in batch.exclusions:
                    page_no = max(1, min(int(ex.source_page), max_page))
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
                            ex.exclusion_name,
                            ex.exclusion_description,
                            ex.exclusion_scope,
                            ex.applicability_conditions,
                            ex.waiver_or_add_on_information,
                            page_no,
                            ex.source_section,
                            ex.source_reference,
                            "unverified",
                            doc["data_origin"],
                            now,
                        ),
                    )
                    excl_cnt += 1

                for pc in batch.policy_conditions:
                    page_no = max(1, min(int(pc.source_page), max_page))
                    conn.execute(
                        """
                        INSERT INTO knowledge_policy_conditions (
                            record_id, source_document_id, conditions_before_policy_issuance,
                            conditions_during_policy_period, conditions_at_claim_time,
                            renewal_conditions, cancellation_conditions, grievance_conditions,
                            source_page, source_reference, human_verification_status, data_origin, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            doc_id,
                            pc.conditions_before_policy_issuance,
                            pc.conditions_during_policy_period,
                            pc.conditions_at_claim_time,
                            pc.renewal_conditions,
                            pc.cancellation_conditions,
                            pc.grievance_conditions,
                            page_no,
                            pc.source_reference,
                            "unverified",
                            doc["data_origin"],
                            now,
                        ),
                    )
                    cond_cnt += 1

            reg_cnt = 0
            for reg in batch.regulatory_obligations:
                page_no = max(1, min(int(reg.source_page), max_page))
                conn.execute(
                    """
                    INSERT INTO knowledge_regulations (
                        record_id, source_document_id, regulation_name,
                        section_or_regulation_number, obligation, regulated_entity,
                        applicability, jurisdiction, publication_date, effective_date,
                        source_page, source_reference, human_verification_status,
                        data_origin, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        doc_id,
                        reg.regulation_name,
                        reg.section_or_regulation_number,
                        reg.obligation,
                        reg.regulated_entity,
                        reg.applicability,
                        doc["jurisdiction"],
                        reg.publication_date or doc["publication_date"] or "unknown",
                        reg.effective_date or doc["effective_from"] or "unknown",
                        page_no,
                        reg.source_reference,
                        "unverified",
                        doc["data_origin"],
                        now,
                    ),
                )
                reg_cnt += 1

            # Enrich unknown document metadata only if missing and explicitly detected
            conn.execute(
                """
                UPDATE knowledge_documents
                SET product_name = CASE WHEN product_name = 'Not specified' AND ? IS NOT NULL THEN ? ELSE product_name END,
                    product_uin = COALESCE(product_uin, ?),
                    insurer_name = CASE WHEN insurer_name = 'Unknown' AND ? IS NOT NULL THEN ? ELSE insurer_name END,
                    document_version = CASE WHEN document_version = 'unknown' AND ? IS NOT NULL THEN ? ELSE document_version END,
                    publication_date = CASE WHEN publication_date = 'unknown' AND ? IS NOT NULL THEN ? ELSE publication_date END,
                    effective_from = CASE WHEN effective_from = 'unknown' AND ? IS NOT NULL THEN ? ELSE effective_from END,
                    processing_status = 'extracted',
                    error_message = NULL,
                    updated_at = ?
                WHERE document_id = ?
                """,
                (
                    batch.detected_product_name,
                    batch.detected_product_name,
                    batch.detected_product_uin,
                    batch.detected_insurer_name,
                    batch.detected_insurer_name,
                    batch.detected_document_version,
                    batch.detected_document_version,
                    batch.detected_publication_date,
                    batch.detected_publication_date,
                    batch.detected_effective_from,
                    batch.detected_effective_from,
                    now,
                    doc_id,
                ),
            )
            record_audit_event(
                conn,
                event_type="knowledge_extracted",
                entity_type="knowledge_document",
                entity_id=doc_id,
                actor="gemini_llm",
                details={
                    "requirements": req_cnt,
                    "coverages": cov_cnt,
                    "exclusions": excl_cnt,
                    "conditions": cond_cnt,
                    "regulations": reg_cnt,
                },
            )

        return {
            "requirements": req_cnt,
            "coverages": cov_cnt,
            "exclusions": excl_cnt,
            "policy_conditions": cond_cnt,
            "regulatory_obligations": reg_cnt,
        }

    def list_table_records(
        self,
        table: str,
        source_document_id: str | None = None,
        verification_status: str | None = None,
        data_origin: str | None = None,
        jurisdiction: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        allowed_tables = {
            "knowledge_requirements",
            "knowledge_coverages",
            "knowledge_exclusions",
            "knowledge_policy_conditions",
            "knowledge_regulations",
        }
        if table not in allowed_tables:
            raise ValueError(f"Unsupported table: {table}")

        clauses: list[str] = []
        params: list[Any] = []
        if source_document_id:
            clauses.append("t.source_document_id = ?")
            params.append(source_document_id)
        if verification_status:
            clauses.append("t.human_verification_status = ?")
            params.append(verification_status)
        if data_origin:
            clauses.append("t.data_origin = ?")
            params.append(data_origin)
        if jurisdiction and table in {"knowledge_requirements", "knowledge_regulations"}:
            clauses.append("LOWER(t.jurisdiction) = ?")
            params.append(jurisdiction.lower())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with db_session(self.db_path) as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM {table} t {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT t.*, d.filename AS source_filename, d.title AS source_title, d.document_type AS source_document_type
                FROM {table} t
                JOIN knowledge_documents d ON t.source_document_id = d.document_id
                {where_sql}
                ORDER BY t.created_at DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
        return [dict(r) for r in rows], total

    def verify_record(
        self,
        record_id: str,
        req: KnowledgeVerifyRequest,
    ) -> dict[str, Any]:
        """Record human verification decision on an extracted knowledge record or document."""
        table_map = {
            "requirement": ("knowledge_requirements", "record_id", "human_verification_status"),
            "coverage": ("knowledge_coverages", "record_id", "human_verification_status"),
            "exclusion": ("knowledge_exclusions", "record_id", "human_verification_status"),
            "regulation": ("knowledge_regulations", "record_id", "human_verification_status"),
            "document": ("knowledge_documents", "document_id", "verification_status"),
        }
        if req.record_type not in table_map:
            raise ValueError(f"Invalid record_type '{req.record_type}'.")

        table, id_col, status_col = table_map[req.record_type]
        now = utc_now_iso()

        with db_session(self.db_path) as conn:
            row = conn.execute(
                f"SELECT * FROM {table} WHERE {id_col} = ?", (record_id,)
            ).fetchone()
            if not row:
                raise SourceNotFoundError(f"{req.record_type} '{record_id}' not found.")

            if req.record_type == "document":
                conn.execute(
                    f"UPDATE {table} SET {status_col} = ?, updated_at = ? WHERE {id_col} = ?",
                    (req.status.value, now, record_id),
                )
            else:
                conn.execute(
                    f"""
                    UPDATE {table}
                    SET {status_col} = ?, verified_by = ?, verification_notes = ?, verified_at = ?
                    WHERE {id_col} = ?
                    """,
                    (req.status.value, req.reviewer, req.notes, now, record_id),
                )

            record_audit_event(
                conn,
                event_type=f"{req.record_type}_verification_{req.status.value}",
                entity_type=req.record_type,
                entity_id=record_id,
                actor=req.reviewer,
                details={"notes": req.notes},
            )

        if req.record_type == "document":
            self.vector_store.update_verification_status(record_id, req.status.value)

        return {
            "record_id": record_id,
            "record_type": req.record_type,
            "verification_status": req.status.value,
            "verified_by": req.reviewer,
            "verified_at": now,
        }

    def analyze_missing_knowledge(self, document_id: str) -> dict[str, Any]:
        """Service D: Identify absent, incomplete, or unknown policy/document fields."""
        doc = self.source_service.get_knowledge_document(document_id)
        gaps: list[str] = []
        if doc["publication_date"] == "unknown":
            gaps.append("Publication date could not be verified from the source.")
        if doc["effective_from"] == "unknown":
            gaps.append("Effective date could not be verified from the source.")
        if doc["document_type"] in {
            DocumentClassificationType.POLICY_WORDINGS.value,
            DocumentClassificationType.CUSTOMER_INFO_SHEET.value,
        } and not doc.get("product_uin"):
            gaps.append("Product UIN is missing or could not be extracted.")

        with db_session(self.db_path) as conn:
            covs = conn.execute(
                "SELECT * FROM knowledge_coverages WHERE source_document_id = ?", (document_id,)
            ).fetchall()
            excls = conn.execute(
                "SELECT * FROM knowledge_exclusions WHERE source_document_id = ?", (document_id,)
            ).fetchall()

        missing_cov_fields = []
        for c in covs:
            absent = [f for f in ("coverage_limit", "waiting_period", "eligibility_conditions") if not c[f]]
            if absent:
                missing_cov_fields.append({"coverage_name": c["coverage_name"], "missing_fields": absent})

        return {
            "document_id": document_id,
            "document_type": doc["document_type"],
            "document_metadata_gaps": gaps,
            "coverage_field_gaps": missing_cov_fields,
            "total_coverages": len(covs),
            "total_exclusions": len(excls),
        }

    def check_regulatory_alignment(self, document_id: str) -> list[dict[str, Any]]:
        """Service E: Compare policy statements with retrieved regulatory knowledge in the same jurisdiction."""
        doc = self.source_service.get_knowledge_document(document_id)
        jurisdiction = doc["jurisdiction"]

        with db_session(self.db_path) as conn:
            reqs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM knowledge_requirements WHERE source_document_id = ?",
                    (document_id,),
                ).fetchall()
            ]
            regs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM knowledge_regulations WHERE LOWER(jurisdiction) = ? AND source_document_id != ?",
                    (jurisdiction.lower(), document_id),
                ).fetchall()
            ]

        findings: list[dict[str, Any]] = []
        for req in reqs:
            rag_hits = self.vector_store.search(
                query=req["requirement_text"],
                collections=["regulatory_knowledge"],
                jurisdiction=jurisdiction,
                top_k=3,
            )["results"]

            if not rag_hits and not regs:
                findings.append(
                    {
                        "requirement_id": req["requirement_id"],
                        "classification": RegulatoryCheckClassification.INSUFFICIENT_EVIDENCE.value,
                        "reason": f"No regulatory documents indexed for jurisdiction '{jurisdiction}'.",
                        "regulatory_references": [],
                    }
                )
                continue

            # Check for explicit numeric or mandatory/prohibited contradiction
            req_lower = req["requirement_text"].lower()
            matched_refs = rag_hits[:2]
            classification = RegulatoryCheckClassification.REQUIRES_VERIFICATION.value
            reason = "Related regulatory passages retrieved; human compliance sign-off required."

            for hit in matched_refs:
                hit_lower = hit["text"].lower()
                # Example deterministic check: free-look period or grace period or grievance timeline numbers
                nums_req = set(re.findall(r"\b(\d+)\s*(?:days?|months?|years?)\b", req_lower))
                nums_reg = set(re.findall(r"\b(\d+)\s*(?:days?|months?|years?)\b", hit_lower))
                if nums_req and nums_reg and nums_req != nums_reg:
                    classification = RegulatoryCheckClassification.POTENTIAL_CONCERN.value
                    reason = (
                        f"Numeric timeframe difference detected between policy requirement "
                        f"({', '.join(sorted(nums_req))}) and regulatory passage ({', '.join(sorted(nums_reg))})."
                    )
                    break

            findings.append(
                {
                    "requirement_id": req["requirement_id"],
                    "classification": classification,
                    "reason": reason,
                    "regulatory_references": [
                        {
                            "filename": h["filename"],
                            "page_number": h["page_number"],
                            "relevance_score": h["relevance_score"],
                        }
                        for h in matched_refs
                    ],
                }
            )
        return findings

    def detect_conflicts(self, document_id: str | None = None) -> list[dict[str, Any]]:
        """Service F: Detect conflicts across policy wordings, CIS, brochures, versions, and regulations."""
        with db_session(self.db_path) as conn:
            docs = [dict(r) for r in conn.execute("SELECT * FROM knowledge_documents").fetchall()]
            covs = [dict(r) for r in conn.execute("SELECT * FROM knowledge_coverages").fetchall()]
            excls = [dict(r) for r in conn.execute("SELECT * FROM knowledge_exclusions").fetchall()]

        doc_map = {d["document_id"]: d for d in docs}
        detected: list[dict[str, Any]] = []
        now = utc_now_iso()

        # 1. Detect conflicting versions of the same product
        by_product: dict[str, list[dict[str, Any]]] = {}
        for d in docs:
            if d["product_name"] not in {"", "Not specified"}:
                key = f"{d['insurer_name']}::{d['product_name']}::{d['document_type']}"
                by_product.setdefault(key, []).append(d)

        for key, group in by_product.items():
            versions = {g["document_version"] for g in group if g["document_version"] != "unknown"}
            if len(group) > 1 and len(versions) > 1:
                d_a, d_b = group[0], group[1]
                detected.append(
                    {
                        "conflict_id": str(uuid.uuid4()),
                        "conflict_type": "version_mismatch",
                        "severity": "medium",
                        "document_a_id": d_a["document_id"],
                        "document_b_id": d_b["document_id"],
                        "summary": f"Multiple document versions exist for {d_a['product_name']}: {d_a['document_version']} vs {d_b['document_version']}.",
                        "evidence_a": f"{d_a['filename']} (version={d_a['document_version']}, effective={d_a['effective_from']})",
                        "evidence_b": f"{d_b['filename']} (version={d_b['document_version']}, effective={d_b['effective_from']})",
                        "regulatory_status": "requires_verification",
                        "data_origin": d_a["data_origin"],
                    }
                )

        # 2. Coverage vs Exclusion overlap (both within a document and across Policy Wording / CIS / Brochure)
        for cov in covs:
            if document_id and cov["source_document_id"] != document_id:
                continue
            cov_tokens = set(re.findall(r"[a-z]{4,}", f"{cov['coverage_name']} {cov['description']}".lower()))
            doc_a = doc_map.get(cov["source_document_id"], {})
            for ex in excls:
                ex_tokens = set(re.findall(r"[a-z]{4,}", f"{ex['exclusion_name']} {ex['exclusion_description']}".lower()))
                shared = cov_tokens & ex_tokens
                if len(shared) < 2:
                    continue
                doc_b = doc_map.get(ex["source_document_id"], {})
                # Keep synthetic separate from real_official unless same origin
                if doc_a.get("data_origin") != doc_b.get("data_origin"):
                    continue

                if cov["source_document_id"] == ex["source_document_id"]:
                    ctype = "internal_contradiction"
                elif {doc_a.get("document_type"), doc_b.get("document_type")} == {
                    DocumentClassificationType.POLICY_WORDINGS.value,
                    DocumentClassificationType.CUSTOMER_INFO_SHEET.value,
                }:
                    ctype = "policy_vs_cis"
                elif DocumentClassificationType.PRODUCT_BROCHURES.value in {
                    doc_a.get("document_type"),
                    doc_b.get("document_type"),
                }:
                    ctype = "policy_vs_brochure"
                else:
                    ctype = "internal_contradiction"

                detected.append(
                    {
                        "conflict_id": str(uuid.uuid4()),
                        "conflict_type": ctype,
                        "severity": "high",
                        "document_a_id": cov["source_document_id"],
                        "document_b_id": ex["source_document_id"],
                        "summary": f"Coverage '{cov['coverage_name']}' overlaps with Exclusion '{ex['exclusion_name']}' on terms ({', '.join(sorted(shared)[:4])}).",
                        "evidence_a": f"{doc_a.get('filename', '')} p.{cov['source_page']}: {cov['source_reference']}",
                        "evidence_b": f"{doc_b.get('filename', '')} p.{ex['source_page']}: {ex['source_reference']}",
                        "regulatory_status": "potential_concern",
                        "data_origin": doc_a.get("data_origin", "real_official"),
                    }
                )

        if detected:
            with db_session(self.db_path) as conn:
                for c in detected:
                    existing = conn.execute(
                        "SELECT conflict_id FROM knowledge_conflicts WHERE summary = ? AND document_a_id = ?",
                        (c["summary"], c["document_a_id"]),
                    ).fetchone()
                    if not existing:
                        conn.execute(
                            """
                            INSERT INTO knowledge_conflicts (
                                conflict_id, conflict_type, severity, document_a_id, document_b_id,
                                summary, evidence_a, evidence_b, regulatory_status, data_origin, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                c["conflict_id"],
                                c["conflict_type"],
                                c["severity"],
                                c["document_a_id"],
                                c["document_b_id"],
                                c["summary"],
                                c["evidence_a"],
                                c["evidence_b"],
                                c["regulatory_status"],
                                c["data_origin"],
                                now,
                            ),
                        )
        return detected

    def generate_knowledge_test_cases(self, document_id: str) -> list[dict[str, Any]]:
        """Service G: Generate grounded test cases from extracted knowledge requirements."""
        reqs, _ = self.list_table_records("knowledge_requirements", source_document_id=document_id, limit=25)
        if not reqs:
            return []

        self.llm_service.ensure_configured()
        formatted = [
            {
                "requirement_code": r["requirement_id"],
                "description": r["requirement_text"],
                "category": r["requirement_category"],
                "source_page": r["source_page"],
                "supporting_evidence": r["exact_source_excerpt"],
            }
            for r in reqs
        ]
        batch = self.llm_service.generate_test_cases(formatted)
        req_evidence_map = {r["requirement_id"]: r["exact_source_excerpt"] for r in reqs}

        results: list[dict[str, Any]] = []
        for tc in batch.test_cases:
            results.append(
                {
                    "test_case_id": tc.test_case_id,
                    "requirement_id": tc.requirement_id,
                    "scenario": tc.scenario_type.value,
                    "description": tc.description,
                    "preconditions": tc.preconditions,
                    "input": tc.input_data,
                    "expected_outcome": tc.expected_output,
                    "actual_outcome": None,
                    "source_evidence": req_evidence_map.get(tc.requirement_id, "Derived from document requirements"),
                    "validation_status": "pending_execution",
                }
            )
        return results

    def get_data_quality_summary(self) -> dict[str, Any]:
        """Compute live Data Quality metrics for the Data Quality Dashboard."""
        with db_session(self.db_path) as conn:
            total_docs = conn.execute("SELECT COUNT(*) FROM knowledge_documents").fetchone()[0]
            real_docs = conn.execute(
                "SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'real_official'"
            ).fetchone()[0]
            synthetic_docs = conn.execute(
                "SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'synthetic'"
            ).fetchone()[0]
            missing_dates = conn.execute(
                """
                SELECT COUNT(*) FROM knowledge_documents
                WHERE publication_date = 'unknown' OR effective_from = 'unknown'
                """
            ).fetchone()[0]
            failed_extractions = conn.execute(
                "SELECT COUNT(*) FROM knowledge_documents WHERE processing_status = 'failed'"
            ).fetchone()[0]
            failed_downloads = conn.execute(
                "SELECT COUNT(*) FROM source_discovery_jobs WHERE status = 'failed'"
            ).fetchone()[0]
            unverified_reqs = conn.execute(
                "SELECT COUNT(*) FROM knowledge_requirements WHERE human_verification_status = 'unverified'"
            ).fetchone()[0]
            verified_reqs = conn.execute(
                "SELECT COUNT(*) FROM knowledge_requirements WHERE human_verification_status = 'verified'"
            ).fetchone()[0]
            conflicts = [
                dict(r)
                for r in conn.execute("SELECT * FROM knowledge_conflicts ORDER BY created_at DESC").fetchall()
            ]
            duplicate_events = conn.execute(
                "SELECT COUNT(*) FROM audit_events WHERE event_type = 'duplicate_document_skipped'"
            ).fetchone()[0]
            failed_jobs = [
                dict(r)
                for r in conn.execute(
                    "SELECT job_id, target_url, job_type, error_message, created_at FROM source_discovery_jobs WHERE status = 'failed' ORDER BY created_at DESC LIMIT 10"
                ).fetchall()
            ]
            docs_without_dates = [
                dict(r)
                for r in conn.execute(
                    "SELECT document_id, filename, title, publication_date, effective_from, data_origin FROM knowledge_documents WHERE publication_date = 'unknown' OR effective_from = 'unknown' LIMIT 20"
                ).fetchall()
            ]

        version_conflicts = [c for c in conflicts if c["conflict_type"] == "version_mismatch"]
        return {
            "total_knowledge_documents": total_docs,
            "real_official_documents": real_docs,
            "synthetic_documents": synthetic_docs,
            "duplicate_documents_detected": duplicate_events,
            "failed_downloads": failed_downloads,
            "failed_extraction_jobs": failed_extractions,
            "documents_without_identifiable_dates": missing_dates,
            "unverified_extracted_requirements": unverified_reqs,
            "verified_extracted_requirements": verified_reqs,
            "conflicting_policy_versions": len(version_conflicts),
            "total_conflicts": len(conflicts),
            "conflicts": conflicts,
            "failed_jobs": failed_jobs,
            "docs_without_dates": docs_without_dates,
        }
