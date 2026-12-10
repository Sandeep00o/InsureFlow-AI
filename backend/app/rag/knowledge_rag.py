"""Multi-collection ChromaDB + BM25 hybrid RAG with context enrichment, query filtering, RRF fusion, and diversification."""

from dataclasses import dataclass, field
import logging
import re
from typing import Any

import chromadb

from backend.app.config import get_settings
from backend.app.models.knowledge_schemas import DocumentClassificationType
from backend.app.rag.bm25 import BM25Index, tokenize_insurance_text
from backend.app.rag.chunking import split_text_with_overlap
from backend.app.rag.embeddings import EmbeddingProvider, get_embedding_provider
from backend.app.rag.ingestion import ExtractedPage
from backend.app.rag.query_understanding import QueryFilterPlan, analyze_query_metadata
from backend.app.rag.retrieval import COLLECTION_NAME, get_chroma_client
from backend.app.services.classification_service import map_document_type_to_collection

logger = logging.getLogger(__name__)

KNOWLEDGE_COLLECTIONS: tuple[str, ...] = (
    "regulatory_knowledge",
    "policy_wordings",
    "customer_information_sheets",
    "insurance_requirements",
    "industry_statistics",
    "supporting_material",
)
UPLOADED_DOCUMENTS_COLLECTION: str = COLLECTION_NAME
SEARCHABLE_COLLECTIONS: tuple[str, ...] = KNOWLEDGE_COLLECTIONS + (UPLOADED_DOCUMENTS_COLLECTION,)

SOURCE_PRIORITY_BOOST: dict[str, float] = {
    DocumentClassificationType.REGULATORY_LEGISLATION.value: 0.08,
    DocumentClassificationType.IRDAI_REGULATIONS.value: 0.08,
    DocumentClassificationType.IRDAI_CIRCULARS.value: 0.06,
    DocumentClassificationType.POLICY_WORDINGS.value: 0.06,
    DocumentClassificationType.CUSTOMER_INFO_SHEET.value: 0.04,
    DocumentClassificationType.POLICY_SCHEDULES.value: 0.03,
    DocumentClassificationType.CLAIMS_FORMS.value: 0.01,
    DocumentClassificationType.PRODUCT_BROCHURES.value: -0.05,
    DocumentClassificationType.INDUSTRY_STATISTICS.value: -0.04,
    DocumentClassificationType.ANNUAL_REPORTS.value: -0.04,
    DocumentClassificationType.OTHER_SUPPORTING.value: 0.0,
}


def detect_section_label(text: str) -> str:
    """Extract a leading section/clause/regulation heading if present in chunk text."""
    for line in text.splitlines()[:4]:
        stripped = line.strip()
        if re.match(
            r"^(?:Section|Regulation|Clause|Article|Part|Chapter|Rule|REQ-\d+)\b.{0,70}$",
            stripped,
            re.IGNORECASE,
        ):
            return stripped[:80]
    return "General"


def build_chunk_context_header(doc_record: dict[str, Any]) -> str:
    """Build a structured document-level context representation without altering the original chunk text."""
    title = str(doc_record.get("title") or doc_record.get("filename") or "Unknown")
    insurer = str(doc_record.get("insurer_name") or doc_record.get("insurer") or "Unknown")
    product = str(doc_record.get("product_name") or doc_record.get("product") or "Not specified")
    uin = str(doc_record.get("product_uin") or "unknown")
    version = str(doc_record.get("document_version") or "unknown")
    jurisdiction = str(doc_record.get("jurisdiction") or "India")
    doc_type = str(doc_record.get("document_type") or "Other supporting material")
    return (
        f"Document Context | Title: {title} | Insurer: {insurer} | Product: {product} | "
        f"UIN: {uin} | Version: {version} | Jurisdiction: {jurisdiction} | Type: {doc_type}"
    )


def build_deduplicated_bm25_context(meta: dict[str, Any]) -> str:
    """Emit each informative document-metadata token at most once to enrich BM25 without TF bloat."""
    raw_fields = [
        str(meta.get("title") or ""),
        str(meta.get("insurer") or ""),
        str(meta.get("product") or ""),
        str(meta.get("product_uin") or ""),
        str(meta.get("document_version") or ""),
        str(meta.get("jurisdiction") or ""),
        str(meta.get("document_type") or ""),
    ]
    ignored = {"unknown", "not", "specified", "synthetic", "demonstration", "data"}
    unique_tokens: list[str] = []
    seen: set[str] = set()
    for field_val in raw_fields:
        for tok in tokenize_insurance_text(field_val):
            if tok in ignored or tok in seen:
                continue
            seen.add(tok)
            unique_tokens.append(tok)
    return " ".join(unique_tokens)


def reciprocal_rank_fusion(
    dense_chunk_ids: list[str],
    bm25_chunk_ids: list[str],
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Combine two ranked chunk ID lists using Reciprocal Rank Fusion without adding raw scores."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    dense_ranks: dict[str, int] = {}
    for rank_idx, cid in enumerate(dense_chunk_ids, start=1):
        if cid not in dense_ranks:
            dense_ranks[cid] = rank_idx

    bm25_ranks: dict[str, int] = {}
    for rank_idx, cid in enumerate(bm25_chunk_ids, start=1):
        if cid not in bm25_ranks:
            bm25_ranks[cid] = rank_idx

    all_ids = list(dict.fromkeys([*dense_ranks.keys(), *bm25_ranks.keys()]))
    fused: list[dict[str, Any]] = []

    for cid in all_ids:
        d_rank = dense_ranks.get(cid)
        b_rank = bm25_ranks.get(cid)
        rrf_score = (1.0 / (rrf_k + d_rank) if d_rank is not None else 0.0) + (
            1.0 / (rrf_k + b_rank) if b_rank is not None else 0.0
        )
        fused.append(
            {
                "chunk_id": cid,
                "rrf_score": rrf_score,
                "dense_rank": d_rank,
                "bm25_rank": b_rank,
            }
        )

    fused.sort(
        key=lambda item: (
            -item["rrf_score"],
            -(1 if (item["dense_rank"] is not None and item["bm25_rank"] is not None) else 0),
            item["dense_rank"] if item["dense_rank"] is not None else 10**9,
            item["bm25_rank"] if item["bm25_rank"] is not None else 10**9,
            item["chunk_id"],
        )
    )
    return fused


@dataclass
class KnowledgeChunkHit:
    collection: str
    chunk_id: str
    document_id: str
    source_id: str
    filename: str
    title: str
    document_type: str
    insurer: str
    product: str
    product_uin: str
    jurisdiction: str
    publication_date: str
    effective_date: str
    document_version: str
    page_number: int
    section: str
    verification_status: str
    data_origin: str
    text: str
    context_header: str
    relevance_score: float
    priority_score: float
    bm25_score: float | None = None
    rrf_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    retrieval_branches: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection": self.collection,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_id": self.source_id,
            "filename": self.filename,
            "title": self.title,
            "document_type": self.document_type,
            "insurer": self.insurer,
            "product": self.product,
            "product_uin": self.product_uin,
            "jurisdiction": self.jurisdiction,
            "publication_date": self.publication_date,
            "effective_date": self.effective_date,
            "document_version": self.document_version,
            "page_number": self.page_number,
            "section": self.section,
            "verification_status": self.verification_status,
            "data_origin": self.data_origin,
            "text": self.text,
            "context_header": self.context_header,
            "relevance_score": round(self.relevance_score, 4),
            "priority_score": round(self.priority_score, 4),
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else None,
            "rrf_score": round(self.rrf_score, 6) if self.rrf_score is not None else None,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "retrieval_branches": list(self.retrieval_branches),
        }


class KnowledgeVectorStore:
    """Manages ChromaDB collections with context enrichment, query filtering, hybrid RRF, and diversification."""

    def __init__(
        self,
        chroma_path: str | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.chroma_path = chroma_path or get_settings().CHROMA_PATH
        self.embedder = embedder or get_embedding_provider()
        self.client = get_chroma_client(self.chroma_path)
        self.collections = {
            name: self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
            for name in KNOWLEDGE_COLLECTIONS
        }

    def _get_collection(self, col_name: str):
        col = self.collections.get(col_name)
        if col is not None:
            return col
        if col_name == UPLOADED_DOCUMENTS_COLLECTION:
            return self.client.get_or_create_collection(
                name=UPLOADED_DOCUMENTS_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
        return None

    def index_document_pages(
        self,
        doc_record: dict[str, Any],
        pages: list[ExtractedPage],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        use_contextual_embeddings: bool | None = None,
    ) -> tuple[str, int]:
        """Chunk pages, store original text, and embed contextualized representations."""
        cfg = get_settings()
        c_size = chunk_size or cfg.CHUNK_SIZE
        c_overlap = chunk_overlap or cfg.CHUNK_OVERLAP
        contextual_embed = (
            cfg.RETRIEVAL_USE_CONTEXTUAL_EMBEDDINGS
            if use_contextual_embeddings is None
            else use_contextual_embeddings
        )

        target_collection = doc_record.get("rag_collection") or map_document_type_to_collection(
            doc_record["document_type"]
        )
        if target_collection not in self.collections:
            target_collection = "supporting_material"
        collection = self.collections[target_collection]

        doc_id = doc_record["document_id"]
        self.delete_document(doc_id)

        context_header = build_chunk_context_header(doc_record)
        title = str(doc_record.get("title") or doc_record.get("filename") or "")

        ids: list[str] = []
        original_texts: list[str] = []
        embed_inputs: list[str] = []
        metadatas: list[dict[str, Any]] = []
        global_idx = 0

        for page in pages:
            pieces = split_text_with_overlap(page.text, chunk_size=c_size, chunk_overlap=c_overlap)
            for piece in pieces:
                chunk_id = f"{doc_id}_p{page.page_number}_c{global_idx}"
                section = detect_section_label(piece)
                ids.append(chunk_id)
                original_texts.append(piece)
                embed_inputs.append(f"{context_header}\n{piece}" if contextual_embed else piece)
                metadatas.append(
                    {
                        "source_id": str(doc_record.get("source_id") or "manual"),
                        "document_id": doc_id,
                        "filename": str(doc_record.get("filename") or ""),
                        "title": title,
                        "document_type": str(doc_record.get("document_type") or ""),
                        "insurer": str(doc_record.get("insurer_name") or "Unknown"),
                        "product": str(doc_record.get("product_name") or "Not specified"),
                        "product_uin": str(doc_record.get("product_uin") or "unknown"),
                        "jurisdiction": str(doc_record.get("jurisdiction") or "India"),
                        "publication_date": str(doc_record.get("publication_date") or "unknown"),
                        "effective_date": str(doc_record.get("effective_from") or "unknown"),
                        "document_version": str(doc_record.get("document_version") or "unknown"),
                        "page_number": int(page.page_number),
                        "section": section,
                        "chunk_id": chunk_id,
                        "verification_status": str(doc_record.get("verification_status") or "unverified"),
                        "data_origin": str(doc_record.get("data_origin") or "real_official"),
                        "context_header": context_header,
                    }
                )
                global_idx += 1

        if not original_texts:
            return target_collection, 0

        if cfg.MAX_CHUNKS_PER_DOCUMENT > 0 and len(original_texts) > cfg.MAX_CHUNKS_PER_DOCUMENT:
            raise ValueError(
                f"Document produced {len(original_texts)} chunks, exceeding the memory-safe limit of {cfg.MAX_CHUNKS_PER_DOCUMENT} chunks."
            )

        embeddings = self.embedder.embed_texts(embed_inputs)
        collection.upsert(
            ids=ids,
            documents=original_texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return target_collection, len(original_texts)

    def delete_document(self, document_id: str) -> None:
        """Delete a document's chunks from all knowledge collections."""
        for col in self.collections.values():
            try:
                col.delete(where={"document_id": document_id})
            except Exception:
                pass

    def update_verification_status(self, document_id: str, verification_status: str) -> None:
        """Propagate human verification status into stored Chroma metadata."""
        for col in self.collections.values():
            res = col.get(where={"document_id": document_id}, include=["metadatas"])
            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            if ids:
                updated_metas = [{**m, "verification_status": verification_status} for m in metas]
                col.update(ids=ids, metadatas=updated_metas)

    def count_by_collection(self) -> dict[str, int]:
        return {name: col.count() for name, col in self.collections.items()}

    def _collect_known_vocab(self, target_names: list[str]) -> tuple[list[str], list[str], list[str]]:
        """Collect known products, insurers, and jurisdictions from indexed metadata for query matching."""
        products: set[str] = set()
        insurers: set[str] = set()
        jurisdictions: set[str] = set()
        ignored = {"", "unknown", "not specified"}
        for col_name in target_names:
            col = self._get_collection(col_name)
            if col is None or col.count() == 0:
                continue
            raw = col.get(include=["metadatas"])
            for meta in raw.get("metadatas") or []:
                if not meta:
                    continue
                prod = str(meta.get("product") or "").strip()
                if prod.lower() not in ignored:
                    products.add(prod)
                ins = str(meta.get("insurer") or "").strip()
                if ins.lower() not in ignored:
                    insurers.add(ins)
                juris = str(meta.get("jurisdiction") or "").strip()
                if juris.lower() not in ignored:
                    jurisdictions.add(juris)
        return sorted(products), sorted(insurers), sorted(jurisdictions)

    @staticmethod
    def _build_where_filter(
        jurisdiction: str | None = None,
        insurer: str | None = None,
        product: str | None = None,
        product_uin: str | None = None,
        document_version: str | None = None,
        versions_requested: list[str] | None = None,
        document_type: str | None = None,
        document_id: str | None = None,
        data_origin: str | None = None,
        exclude_synthetic: bool = False,
        include_brochures: bool = False,
    ) -> dict[str, Any] | None:
        where_clauses: list[dict[str, Any]] = []
        if jurisdiction:
            where_clauses.append({"jurisdiction": jurisdiction})
        if insurer:
            where_clauses.append({"insurer": insurer})
        if product:
            where_clauses.append({"product": product})
        if product_uin:
            where_clauses.append({"product_uin": product_uin})
        if document_version:
            where_clauses.append({"document_version": document_version})
        elif versions_requested and len(versions_requested) > 1:
            where_clauses.append({"document_version": {"$in": versions_requested}})
        if document_type:
            where_clauses.append({"document_type": document_type})
        if document_id:
            where_clauses.append({"document_id": document_id})
        if data_origin:
            where_clauses.append({"data_origin": data_origin})
        elif exclude_synthetic:
            where_clauses.append({"data_origin": {"$ne": "synthetic"}})

        if not include_brochures and not document_type:
            where_clauses.append(
                {"document_type": {"$ne": DocumentClassificationType.PRODUCT_BROCHURES.value}}
            )

        if len(where_clauses) == 1:
            return where_clauses[0]
        if len(where_clauses) > 1:
            return {"$and": where_clauses}
        return None

    @staticmethod
    def _make_hit(
        col_name: str,
        cid: str,
        text: str,
        meta: dict[str, Any],
        relevance_score: float,
        bm25_score: float | None = None,
        include_brochures: bool = False,
        penalize_brochures_when_included: bool = False,
    ) -> KnowledgeChunkHit:
        is_uploaded_col = col_name == UPLOADED_DOCUMENTS_COLLECTION
        dtype = str(meta.get("document_type") or ("Uploaded insurance document" if is_uploaded_col else ""))
        ver_status = str(meta.get("verification_status") or "unverified")
        default_source = "uploaded" if is_uploaded_col else ""
        default_juris = "unknown" if is_uploaded_col else "India"
        default_origin = "uploaded" if is_uploaded_col else "real_official"
        boost = SOURCE_PRIORITY_BOOST.get(dtype, 0.0)
        # Conditional brochure priority: when explicitly included, do not artificially penalize brochures
        if (
            dtype == DocumentClassificationType.PRODUCT_BROCHURES.value
            and include_brochures
            and not penalize_brochures_when_included
        ):
            boost = 0.0
        if ver_status == "verified":
            boost += 0.05
        elif ver_status == "rejected":
            boost -= 0.25
        priority = max(0.0, min(1.0, relevance_score + boost))

        return KnowledgeChunkHit(
            collection=col_name,
            chunk_id=str(meta.get("chunk_id", cid)),
            document_id=str(meta.get("document_id", "")),
            source_id=str(meta.get("source_id") or default_source),
            filename=str(meta.get("filename", "")),
            title=str(meta.get("title") or meta.get("filename") or ""),
            document_type=dtype,
            insurer=str(meta.get("insurer") or "Unknown"),
            product=str(meta.get("product") or "Not specified"),
            product_uin=str(meta.get("product_uin") or "unknown"),
            jurisdiction=str(meta.get("jurisdiction") or default_juris),
            publication_date=str(meta.get("publication_date") or "unknown"),
            effective_date=str(meta.get("effective_date") or "unknown"),
            document_version=str(meta.get("document_version") or "unknown"),
            page_number=int(meta.get("page_number", 1)),
            section=str(meta.get("section") or "General"),
            verification_status=ver_status,
            data_origin=str(meta.get("data_origin") or default_origin),
            text=str(text),
            context_header=str(meta.get("context_header") or build_chunk_context_header(meta)),
            relevance_score=relevance_score,
            priority_score=priority,
            bm25_score=bm25_score,
        )

    @staticmethod
    def _passes_negative_filters(
        hit: KnowledgeChunkHit,
        include_brochures: bool,
        exclude_synthetic: bool,
    ) -> bool:
        if not include_brochures and hit.document_type == DocumentClassificationType.PRODUCT_BROCHURES.value:
            return False
        if exclude_synthetic and hit.data_origin == "synthetic":
            return False
        return True

    def _run_dense_branch(
        self,
        query: str,
        target_names: list[str],
        where_filter: dict[str, Any] | None,
        dense_candidates: int,
        include_brochures: bool,
        penalize_brochures_when_included: bool,
        uploaded_where_filter: dict[str, Any] | None = None,
        exclude_synthetic: bool = False,
    ) -> list[KnowledgeChunkHit]:
        """Execute ChromaDB dense semantic retrieval over eligible chunks."""
        if dense_candidates <= 0:
            return []
        query_embedding = self.embedder.embed_query(query.strip())
        by_chunk_id: dict[str, KnowledgeChunkHit] = {}

        for col_name in target_names:
            col = self._get_collection(col_name)
            if col is None:
                continue
            total_in_col = col.count()
            if total_in_col == 0:
                continue

            fetch_n = min(dense_candidates, total_in_col)
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": fetch_n,
                "include": ["documents", "metadatas", "distances"],
            }
            active_where = uploaded_where_filter if col_name == UPLOADED_DOCUMENTS_COLLECTION else where_filter
            if active_where:
                query_kwargs["where"] = active_where

            try:
                raw = col.query(**query_kwargs)
            except Exception as exc:
                logger.debug("Dense query on %s returned no match or error: %s", col_name, exc)
                continue

            ids = raw.get("ids", [[]])[0]
            docs = raw.get("documents", [[]])[0]
            metas = raw.get("metadatas", [[]])[0]
            dists = raw.get("distances", [[]])[0]

            for cid, text, meta, dist in zip(ids, docs, metas, dists):
                rel = max(0.0, min(1.0, 1.0 - (float(dist) / 2.0)))
                hit = self._make_hit(
                    col_name,
                    cid,
                    str(text),
                    meta or {},
                    relevance_score=rel,
                    include_brochures=include_brochures,
                    penalize_brochures_when_included=penalize_brochures_when_included,
                )
                if not self._passes_negative_filters(hit, include_brochures, exclude_synthetic):
                    continue
                existing = by_chunk_id.get(hit.chunk_id)
                if existing is None or hit.priority_score > existing.priority_score:
                    by_chunk_id[hit.chunk_id] = hit

        dense_hits = list(by_chunk_id.values())
        dense_hits.sort(key=lambda h: (-h.priority_score, -h.relevance_score, h.chunk_id))
        return dense_hits[:dense_candidates]

    def _run_bm25_branch(
        self,
        query: str,
        target_names: list[str],
        where_filter: dict[str, Any] | None,
        bm25_candidates: int,
        use_contextual_bm25: bool,
        include_brochures: bool,
        penalize_brochures_when_included: bool,
        uploaded_where_filter: dict[str, Any] | None = None,
        exclude_synthetic: bool = False,
    ) -> list[KnowledgeChunkHit]:
        """Execute Okapi BM25 sparse retrieval over the exact same eligible chunks."""
        if bm25_candidates <= 0:
            return []

        eligible_by_chunk_id: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for col_name in target_names:
            col = self._get_collection(col_name)
            if col is None or col.count() == 0:
                continue
            get_kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
            active_where = uploaded_where_filter if col_name == UPLOADED_DOCUMENTS_COLLECTION else where_filter
            if active_where:
                get_kwargs["where"] = active_where
            try:
                raw = col.get(**get_kwargs)
            except Exception as exc:
                logger.debug("BM25 eligible fetch on %s returned no match or error: %s", col_name, exc)
                continue

            for cid, text, meta in zip(
                raw.get("ids") or [],
                raw.get("documents") or [],
                raw.get("metadatas") or [],
            ):
                safe_meta = meta or {}
                if col_name == UPLOADED_DOCUMENTS_COLLECTION:
                    tmp_hit = self._make_hit(
                        col_name=col_name,
                        cid=cid,
                        text=str(text),
                        meta=safe_meta,
                        relevance_score=0.0,
                        include_brochures=include_brochures,
                        penalize_brochures_when_included=penalize_brochures_when_included,
                    )
                    if not self._passes_negative_filters(tmp_hit, include_brochures, exclude_synthetic):
                        continue
                stable_cid = str(safe_meta.get("chunk_id", cid))
                if stable_cid not in eligible_by_chunk_id:
                    eligible_by_chunk_id[stable_cid] = (col_name, str(text), safe_meta)

        if not eligible_by_chunk_id:
            return []

        entries = list(eligible_by_chunk_id.items())
        bm25_texts: list[str] = []
        for _, (_, orig_text, meta) in entries:
            if use_contextual_bm25:
                ctx_suffix = build_deduplicated_bm25_context(meta)
                bm25_texts.append(f"{orig_text}\n{ctx_suffix}" if ctx_suffix else orig_text)
            else:
                bm25_texts.append(orig_text)

        bm25_index = BM25Index(bm25_texts)
        ranked = bm25_index.rank(query, top_n=bm25_candidates)

        sparse_hits: list[KnowledgeChunkHit] = []
        for idx, score in ranked:
            stable_cid, (col_name, orig_text, meta) = entries[idx]
            hit = self._make_hit(
                col_name=col_name,
                cid=stable_cid,
                text=orig_text,
                meta=meta,
                relevance_score=0.0,
                bm25_score=score,
                include_brochures=include_brochures,
                penalize_brochures_when_included=penalize_brochures_when_included,
            )
            sparse_hits.append(hit)
        return sparse_hits

    @staticmethod
    def _apply_diversification(
        ordered_hits: list[KnowledgeChunkHit],
        top_k: int,
        max_chunks_per_doc: int | None,
        versions_requested: list[str] | None = None,
    ) -> list[KnowledgeChunkHit]:
        """Select top_k hits while capping per-document saturation and preserving version-comparison coverage."""
        if not ordered_hits or top_k <= 0:
            return []

        selected: list[KnowledgeChunkHit] = []
        selected_cids: set[str] = set()
        doc_counts: dict[str, int] = {}

        # Step 1: For explicit multi-version comparison queries, reserve top candidate per requested version
        if versions_requested and len(versions_requested) > 1:
            for req_ver in versions_requested:
                for hit in ordered_hits:
                    if hit.chunk_id in selected_cids:
                        continue
                    if hit.document_version == req_ver:
                        selected.append(hit)
                        selected_cids.add(hit.chunk_id)
                        doc_counts[hit.document_id] = doc_counts.get(hit.document_id, 0) + 1
                        break
                if len(selected) >= top_k:
                    return selected[:top_k]

        # Step 2: Fill remaining slots respecting max_chunks_per_doc
        overflow: list[KnowledgeChunkHit] = []
        for hit in ordered_hits:
            if hit.chunk_id in selected_cids:
                continue
            cnt = doc_counts.get(hit.document_id, 0)
            if max_chunks_per_doc is not None and cnt >= max_chunks_per_doc:
                overflow.append(hit)
                continue
            selected.append(hit)
            selected_cids.add(hit.chunk_id)
            doc_counts[hit.document_id] = cnt + 1
            if len(selected) >= top_k:
                return selected

        # Step 3: Backfill from overflow so relevant passages are never dropped when few docs match
        for hit in overflow:
            if len(selected) >= top_k:
                break
            selected.append(hit)

        return selected

    def _execute_retrieval_pass(
        self,
        query: str,
        target_names: list[str],
        where_filter: dict[str, Any] | None,
        final_top_k: int,
        hybrid_active: bool,
        dense_n: int,
        bm25_n: int,
        fusion_k: int,
        deduplicate: bool,
        use_contextual_bm25: bool,
        include_brochures: bool,
        penalize_brochures: bool,
        max_chunks_per_doc: int | None,
        versions_requested: list[str] | None,
        uploaded_where_filter: dict[str, Any] | None = None,
        exclude_synthetic: bool = False,
    ) -> tuple[list[KnowledgeChunkHit], dict[str, Any]]:
        if not hybrid_active:
            dense_hits = self._run_dense_branch(
                query=query,
                target_names=target_names,
                where_filter=where_filter,
                dense_candidates=max(final_top_k * 2, dense_n),
                include_brochures=include_brochures,
                penalize_brochures_when_included=penalize_brochures,
                uploaded_where_filter=uploaded_where_filter,
                exclude_synthetic=exclude_synthetic,
            )
            deduped: list[KnowledgeChunkHit] = []
            seen: set[str] = set()
            for rank_idx, hit in enumerate(dense_hits, start=1):
                if deduplicate and hit.chunk_id in seen:
                    continue
                seen.add(hit.chunk_id)
                hit.dense_rank = rank_idx
                hit.retrieval_branches = ["dense"]
                deduped.append(hit)

            final_hits = self._apply_diversification(
                deduped,
                top_k=final_top_k,
                max_chunks_per_doc=max_chunks_per_doc,
                versions_requested=versions_requested,
            )
            dense_log = [
                {
                    "rank": idx,
                    "chunk_id": h.chunk_id,
                    "filename": h.filename,
                    "page_number": h.page_number,
                    "relevance_score": round(h.relevance_score, 4),
                    "priority_score": round(h.priority_score, 4),
                }
                for idx, h in enumerate(final_hits, start=1)
            ]
            return final_hits, {"dense_branch": dense_log, "bm25_branch": [], "fused_ranking": dense_log}

        dense_hits = self._run_dense_branch(
            query=query,
            target_names=target_names,
            where_filter=where_filter,
            dense_candidates=dense_n,
            include_brochures=include_brochures,
            penalize_brochures_when_included=penalize_brochures,
            uploaded_where_filter=uploaded_where_filter,
            exclude_synthetic=exclude_synthetic,
        )
        bm25_hits = self._run_bm25_branch(
            query=query,
            target_names=target_names,
            where_filter=where_filter,
            bm25_candidates=bm25_n,
            use_contextual_bm25=use_contextual_bm25,
            include_brochures=include_brochures,
            penalize_brochures_when_included=penalize_brochures,
            uploaded_where_filter=uploaded_where_filter,
            exclude_synthetic=exclude_synthetic,
        )

        dense_by_id = {h.chunk_id: h for h in dense_hits}
        bm25_by_id = {h.chunk_id: h for h in bm25_hits}

        fused_entries = reciprocal_rank_fusion(
            dense_chunk_ids=[h.chunk_id for h in dense_hits],
            bm25_chunk_ids=[h.chunk_id for h in bm25_hits],
            rrf_k=fusion_k,
        )

        ordered_merged: list[KnowledgeChunkHit] = []
        seen_cids: set[str] = set()
        for entry in fused_entries:
            cid = entry["chunk_id"]
            if deduplicate and cid in seen_cids:
                continue
            seen_cids.add(cid)

            d_hit = dense_by_id.get(cid)
            b_hit = bm25_by_id.get(cid)
            base = d_hit or b_hit
            if base is None:
                continue

            branches: list[str] = []
            if d_hit is not None:
                branches.append("dense")
            if b_hit is not None:
                branches.append("bm25")

            ordered_merged.append(
                KnowledgeChunkHit(
                    collection=base.collection,
                    chunk_id=base.chunk_id,
                    document_id=base.document_id,
                    source_id=base.source_id,
                    filename=base.filename,
                    title=base.title,
                    document_type=base.document_type,
                    insurer=base.insurer,
                    product=base.product,
                    product_uin=base.product_uin,
                    jurisdiction=base.jurisdiction,
                    publication_date=base.publication_date,
                    effective_date=base.effective_date,
                    document_version=base.document_version,
                    page_number=base.page_number,
                    section=base.section,
                    verification_status=base.verification_status,
                    data_origin=base.data_origin,
                    text=base.text,
                    context_header=base.context_header,
                    relevance_score=d_hit.relevance_score if d_hit is not None else 0.0,
                    priority_score=d_hit.priority_score if d_hit is not None else base.priority_score,
                    bm25_score=b_hit.bm25_score if b_hit is not None else None,
                    rrf_score=entry["rrf_score"],
                    dense_rank=entry["dense_rank"],
                    bm25_rank=entry["bm25_rank"],
                    retrieval_branches=branches,
                )
            )

        final_hits = self._apply_diversification(
            ordered_merged,
            top_k=final_top_k,
            max_chunks_per_doc=max_chunks_per_doc,
            versions_requested=versions_requested,
        )

        dense_log = [
            {
                "rank": idx,
                "chunk_id": h.chunk_id,
                "filename": h.filename,
                "page_number": h.page_number,
                "relevance_score": round(h.relevance_score, 4),
            }
            for idx, h in enumerate(dense_hits, start=1)
        ]
        bm25_log = [
            {
                "rank": idx,
                "chunk_id": h.chunk_id,
                "filename": h.filename,
                "page_number": h.page_number,
                "bm25_score": round(h.bm25_score or 0.0, 4),
            }
            for idx, h in enumerate(bm25_hits, start=1)
        ]
        fused_log = [
            {
                "final_rank": idx,
                "chunk_id": h.chunk_id,
                "filename": h.filename,
                "page_number": h.page_number,
                "rrf_score": round(h.rrf_score or 0.0, 6),
                "dense_rank": h.dense_rank,
                "bm25_rank": h.bm25_rank,
                "branches": h.retrieval_branches,
            }
            for idx, h in enumerate(final_hits, start=1)
        ]
        return final_hits, {
            "dense_branch": dense_log,
            "bm25_branch": bm25_log,
            "fused_ranking": fused_log,
        }

    def search(
        self,
        query: str,
        collections: list[str] | None = None,
        jurisdiction: str | None = None,
        insurer: str | None = None,
        product: str | None = None,
        product_uin: str | None = None,
        document_version: str | None = None,
        document_type: str | None = None,
        document_id: str | None = None,
        data_origin: str | None = None,
        exclude_synthetic: bool = False,
        include_brochures: bool = False,
        top_k: int | None = None,
        deduplicate: bool = True,
        use_hybrid: bool | None = None,
        dense_candidates: int | None = None,
        bm25_candidates: int | None = None,
        rrf_k: int | None = None,
        use_query_understanding: bool | None = None,
        use_contextual_bm25: bool | None = None,
        max_chunks_per_doc: int | None = None,
        penalize_brochures_when_included: bool | None = None,
        llm_service: Any | None = None,
    ) -> dict[str, Any]:
        """Perform metadata-filtered dense or hybrid retrieval with query understanding and diversification."""
        cfg = get_settings()
        final_top_k = top_k if top_k is not None else cfg.RETRIEVAL_TOP_K
        hybrid_active = cfg.RETRIEVAL_HYBRID_ENABLED if use_hybrid is None else use_hybrid
        dense_n = dense_candidates if dense_candidates is not None else max(cfg.RETRIEVAL_DENSE_CANDIDATES, final_top_k)
        bm25_n = bm25_candidates if bm25_candidates is not None else max(cfg.RETRIEVAL_BM25_CANDIDATES, final_top_k)
        fusion_k = rrf_k if rrf_k is not None else cfg.RETRIEVAL_RRF_K
        query_filter_active = (
            cfg.RETRIEVAL_QUERY_FILTERING_ENABLED
            if use_query_understanding is None
            else use_query_understanding
        )
        contextual_bm25_active = (
            cfg.RETRIEVAL_USE_CONTEXTUAL_BM25
            if use_contextual_bm25 is None
            else use_contextual_bm25
        )
        penalize_brochures = (
            cfg.RETRIEVAL_PENALIZE_BROCHURES_WHEN_INCLUDED
            if penalize_brochures_when_included is None
            else penalize_brochures_when_included
        )
        div_limit = (
            max_chunks_per_doc
            if max_chunks_per_doc is not None
            else (cfg.RETRIEVAL_MAX_CHUNKS_PER_DOC if cfg.RETRIEVAL_DIVERSIFICATION_ENABLED else None)
        )
        if div_limit is not None and div_limit <= 0:
            div_limit = None

        if not query or not query.strip() or final_top_k <= 0:
            return {
                "results": [],
                "warnings": [],
                "retrieval_mode": "hybrid_rrf" if hybrid_active else "dense_only",
                "applied_query_filters": {},
                "retrieval_logs": {"dense_branch": [], "bm25_branch": [], "fused_ranking": []},
            }

        target_names = collections or list(SEARCHABLE_COLLECTIONS)

        # Phase 4: Conservative query-aware metadata extraction (explicit caller args always win)
        plan = QueryFilterPlan()
        if query_filter_active:
            known_products, known_insurers, known_juris = self._collect_known_vocab(target_names)
            plan = analyze_query_metadata(
                query=query,
                known_products=known_products,
                known_insurers=known_insurers,
                known_jurisdictions=known_juris,
                llm_service=llm_service,
                allow_llm=cfg.RETRIEVAL_LLM_QUERY_UNDERSTANDING,
            )

        eff_jurisdiction = jurisdiction if jurisdiction is not None else plan.jurisdiction
        eff_insurer = insurer if insurer is not None else plan.insurer
        eff_product = product if product is not None else plan.product
        eff_uin = product_uin if product_uin is not None else plan.product_uin
        eff_version = document_version if document_version is not None else plan.document_version
        eff_doc_type = document_type if document_type is not None else plan.document_type
        eff_versions_req = None if document_version is not None else (plan.versions_requested or None)
        eff_include_brochures = include_brochures or (
            eff_doc_type == DocumentClassificationType.PRODUCT_BROCHURES.value
        )

        applied_filters = {
            k: v
            for k, v in {
                "jurisdiction": eff_jurisdiction,
                "insurer": eff_insurer,
                "product": eff_product,
                "product_uin": eff_uin,
                "document_version": eff_version,
                "versions_requested": eff_versions_req if (eff_versions_req and len(eff_versions_req) > 1) else None,
                "document_type": eff_doc_type,
            }.items()
            if v is not None
        }

        where_filter = self._build_where_filter(
            jurisdiction=eff_jurisdiction,
            insurer=eff_insurer,
            product=eff_product,
            product_uin=eff_uin,
            document_version=eff_version,
            versions_requested=eff_versions_req,
            document_type=eff_doc_type,
            document_id=document_id,
            data_origin=data_origin,
            exclude_synthetic=exclude_synthetic,
            include_brochures=eff_include_brochures,
        )
        uploaded_where_filter = self._build_where_filter(
            jurisdiction=eff_jurisdiction,
            insurer=eff_insurer,
            product=eff_product,
            product_uin=eff_uin,
            document_version=eff_version,
            versions_requested=eff_versions_req,
            document_type=eff_doc_type,
            document_id=document_id,
            data_origin=data_origin,
            exclude_synthetic=False,
            include_brochures=True,
        )

        final_hits, logs = self._execute_retrieval_pass(
            query=query,
            target_names=target_names,
            where_filter=where_filter,
            final_top_k=final_top_k,
            hybrid_active=hybrid_active,
            dense_n=dense_n,
            bm25_n=bm25_n,
            fusion_k=fusion_k,
            deduplicate=deduplicate,
            use_contextual_bm25=contextual_bm25_active,
            include_brochures=eff_include_brochures,
            penalize_brochures=penalize_brochures,
            max_chunks_per_doc=div_limit,
            versions_requested=eff_versions_req,
            uploaded_where_filter=uploaded_where_filter,
            exclude_synthetic=exclude_synthetic,
        )

        # Unfiltered fallback: if query-inferred filters produced 0 results, fall back to caller-only filters
        fallback_used = False
        has_inferred_filters = any(
            [
                jurisdiction is None and plan.jurisdiction is not None,
                insurer is None and plan.insurer is not None,
                product is None and plan.product is not None,
                product_uin is None and plan.product_uin is not None,
                document_version is None and (plan.document_version is not None or bool(plan.versions_requested)),
                document_type is None and plan.document_type is not None,
            ]
        )
        if not final_hits and has_inferred_filters:
            fallback_used = True
            logger.info("Query-inferred filters %s returned 0 hits; falling back to caller-only filters.", applied_filters)
            caller_where = self._build_where_filter(
                jurisdiction=jurisdiction,
                insurer=insurer,
                product=product,
                product_uin=product_uin,
                document_version=document_version,
                document_type=document_type,
                document_id=document_id,
                data_origin=data_origin,
                exclude_synthetic=exclude_synthetic,
                include_brochures=include_brochures,
            )
            caller_uploaded_where = self._build_where_filter(
                jurisdiction=jurisdiction,
                insurer=insurer,
                product=product,
                product_uin=product_uin,
                document_version=document_version,
                document_type=document_type,
                document_id=document_id,
                data_origin=data_origin,
                exclude_synthetic=False,
                include_brochures=True,
            )
            final_hits, logs = self._execute_retrieval_pass(
                query=query,
                target_names=target_names,
                where_filter=caller_where,
                final_top_k=final_top_k,
                hybrid_active=hybrid_active,
                dense_n=dense_n,
                bm25_n=bm25_n,
                fusion_k=fusion_k,
                deduplicate=deduplicate,
                use_contextual_bm25=contextual_bm25_active,
                include_brochures=include_brochures,
                penalize_brochures=penalize_brochures,
                max_chunks_per_doc=div_limit,
                versions_requested=None,
                uploaded_where_filter=caller_uploaded_where,
                exclude_synthetic=exclude_synthetic,
            )
            applied_filters = {}

        logger.info(
            "%s retrieval query=%r filters=%s fallback=%s final_count=%d | dense=%s | bm25=%s | fused=%s",
            "Hybrid RRF" if hybrid_active else "Dense-only",
            query,
            applied_filters,
            fallback_used,
            len(final_hits),
            logs["dense_branch"][:5],
            logs["bm25_branch"][:5],
            logs["fused_ranking"],
        )

        return {
            "results": [h.to_dict() for h in final_hits],
            "warnings": self._version_warnings(final_hits),
            "retrieval_mode": "hybrid_rrf" if hybrid_active else "dense_only",
            "applied_query_filters": applied_filters,
            "query_filter_fallback": fallback_used,
            "retrieval_logs": logs,
        }

    @staticmethod
    def _version_warnings(hits: list[KnowledgeChunkHit]) -> list[str]:
        warnings: list[str] = []
        versions_by_product: dict[str, set[str]] = {}
        for h in hits:
            if h.product and h.product != "Not specified" and h.document_version != "unknown":
                versions_by_product.setdefault(h.product, set()).add(h.document_version)
        for prod, vers in versions_by_product.items():
            if len(vers) > 1:
                warnings.append(
                    f"Multiple document versions retrieved for '{prod}': {', '.join(sorted(vers))}. Review version applicability before combining clauses."
                )
        return warnings
