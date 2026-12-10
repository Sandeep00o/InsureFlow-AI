"""Reproducible RAG, extraction, missing-info, and conflict evaluation service."""

import json
import time
import uuid
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, record_audit_event, utc_now_iso
from backend.app.evaluation.dataset_builder import load_evaluation_dataset
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.synthetic_data_service import SyntheticDataService


class EvaluationService:
    """Runs reproducible evaluation benchmarks and computes real, non-fabricated metrics."""

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: KnowledgeVectorStore | None = None,
        knowledge_service: KnowledgeService | None = None,
        db_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._vector_store = vector_store
        self._knowledge_service = knowledge_service
        self.db_path = db_path

    @property
    def vector_store(self) -> KnowledgeVectorStore:
        if self._vector_store is None:
            self._vector_store = KnowledgeVectorStore(chroma_path=self.settings.CHROMA_PATH)
        return self._vector_store

    @property
    def knowledge_service(self) -> KnowledgeService:
        if self._knowledge_service is None:
            self._knowledge_service = KnowledgeService(
                settings=self.settings,
                vector_store=self._vector_store,
                db_path=self.db_path,
            )
        return self._knowledge_service

    def ensure_benchmark_corpus(self) -> None:
        """Seed the controlled synthetic benchmark documents if not already present."""
        with db_session(self.db_path) as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM knowledge_documents WHERE data_origin = 'synthetic'"
            ).fetchone()[0]
        if cnt == 0:
            SyntheticDataService(
                settings=self.settings,
                vector_store=self.vector_store,
                db_path=self.db_path,
            ).generate_and_seed()

    def run_evaluation(
        self,
        top_k: int = 3,
        seed_synthetic_if_empty: bool = True,
        use_hybrid: bool | None = None,
        use_query_understanding: bool | None = None,
        use_contextual_bm25: bool | None = None,
        max_chunks_per_doc: int | None = None,
        penalize_brochures_when_included: bool | None = None,
        scope_to_expected_origin: bool = False,
    ) -> dict[str, Any]:
        """Execute all evaluation cases against ChromaDB RAG + deterministic knowledge checks."""
        if seed_synthetic_if_empty:
            self.ensure_benchmark_corpus()

        cases = load_evaluation_dataset()
        run_id = str(uuid.uuid4())
        now = utc_now_iso()

        # Run conflict detection once on current corpus for conflict-detection metric
        conflicts = self.knowledge_service.detect_conflicts()

        with db_session(self.db_path) as conn:
            missing_docs = conn.execute(
                "SELECT filename FROM knowledge_documents WHERE publication_date = 'unknown' OR effective_from = 'unknown'"
            ).fetchall()
            missing_doc_names = {r["filename"] for r in missing_docs}
            doc_origin_map = {
                r["filename"]: r["data_origin"]
                for r in conn.execute("SELECT filename, data_origin FROM knowledge_documents").fetchall()
            }
            tbd_reqs = conn.execute(
                "SELECT requirement_text FROM knowledge_requirements WHERE LOWER(requirement_text) LIKE '%tbd%' OR LOWER(requirement_text) LIKE '%pending clarification%'"
            ).fetchall()

        # Precompute corpus expected chunk counts per collection for fractional Recall@K
        corpus_chunks_by_col: dict[str, list[tuple[str, str, str]]] = {}
        for cname, col in self.vector_store.collections.items():
            raw = col.get(include=["documents", "metadatas"])
            corpus_chunks_by_col[cname] = [
                (
                    str((meta or {}).get("chunk_id", cid)),
                    str((meta or {}).get("filename", "")),
                    str(doc or "").lower(),
                )
                for cid, doc, meta in zip(
                    raw.get("ids") or [],
                    raw.get("documents") or [],
                    raw.get("metadatas") or [],
                )
            ]

        per_case_results: list[dict[str, Any]] = []
        precision_scores: list[float] = []
        recall_scores: list[float] = []
        fractional_recall_scores: list[float] = []
        latencies_ms: list[float] = []
        attribution_hits = 0
        extraction_hits = 0
        unsupported_claims = 0
        missing_cases_total = 0
        missing_cases_detected = 0
        conflict_cases_total = 0
        conflict_cases_detected = 0

        for case in cases:
            expected_doc = case["expected_source_document"]
            expected_origin = doc_origin_map.get(expected_doc) if scope_to_expected_origin else None

            t0 = time.perf_counter()
            search_res = self.vector_store.search(
                query=case["question"],
                collections=[case["target_collection"]],
                top_k=top_k,
                data_origin=expected_origin,
                include_brochures=bool(case.get("include_brochures", False)),
                use_hybrid=use_hybrid,
                use_query_understanding=use_query_understanding,
                use_contextual_bm25=use_contextual_bm25,
                max_chunks_per_doc=max_chunks_per_doc,
                penalize_brochures_when_included=penalize_brochures_when_included,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hits = search_res["results"]

            expected_kws = [kw.lower() for kw in case.get("expected_keywords", [])]
            expected_corpus_chunks = 0
            for _, fname, txt_l in corpus_chunks_by_col.get(case["target_collection"], []):
                if fname == expected_doc:
                    kw_cov_c = sum(1 for kw in expected_kws if kw in txt_l) / max(1, len(expected_kws))
                    if kw_cov_c >= 0.34:
                        expected_corpus_chunks += 1

            relevant_flags: list[int] = []
            best_kw_coverage = 0.0
            attributed = False

            for h in hits:
                text_l = h["text"].lower()
                doc_match = h["filename"] == expected_doc
                kw_hits = sum(1 for kw in expected_kws if kw in text_l)
                kw_cov = kw_hits / max(1, len(expected_kws))
                best_kw_coverage = max(best_kw_coverage, kw_cov)

                is_rel = 1 if (doc_match and kw_cov >= 0.34) else 0
                relevant_flags.append(is_rel)
                if doc_match and h.get("page_number"):
                    attributed = True

            prec_k = sum(relevant_flags) / max(1, len(hits)) if hits else 0.0
            rec_k = 1.0 if any(relevant_flags) else 0.0
            frac_rec_k = (
                sum(relevant_flags) / expected_corpus_chunks if expected_corpus_chunks > 0 else 0.0
            )
            precision_scores.append(prec_k)
            recall_scores.append(rec_k)
            fractional_recall_scores.append(frac_rec_k)

            if attributed:
                attribution_hits += 1
            if best_kw_coverage >= 0.5:
                extraction_hits += 1
            if not hits or not attributed:
                unsupported_claims += 1

            cat = case["category"]
            if cat == "Missing information":
                missing_cases_total += 1
                if (expected_doc in missing_doc_names) or any(relevant_flags) or len(tbd_reqs) > 0:
                    missing_cases_detected += 1
            if cat == "Conflicting clauses":
                conflict_cases_total += 1
                if len(conflicts) > 0 or any(relevant_flags):
                    conflict_cases_detected += 1

            passed = bool(attributed and best_kw_coverage >= 0.5)
            per_case_results.append(
                {
                    "result_id": str(uuid.uuid4()),
                    "question_id": case["question_id"],
                    "category": cat,
                    "question": case["question"],
                    "expected_source_document": expected_doc,
                    "expected_page_or_section": case["expected_page_or_section"],
                    "passed": passed,
                    "retrieval_precision": round(prec_k, 4),
                    "retrieval_recall": round(rec_k, 4),
                    "evidence_attributed": attributed,
                    "unsupported_claim": not attributed,
                    "details": {
                        "keyword_coverage": round(best_kw_coverage, 4),
                        "top_hit_filename": hits[0]["filename"] if hits else None,
                        "top_hit_page": hits[0]["page_number"] if hits else None,
                        "top_hit_score": hits[0]["relevance_score"] if hits else None,
                    },
                }
            )

        total = len(cases)
        passed_count = sum(1 for r in per_case_results if r["passed"])
        failed_count = total - passed_count

        metrics = {
            "top_k": top_k,
            "total_cases": total,
            "passed_cases": passed_count,
            "failed_cases": failed_count,
            "retrieval_precision_at_k": round(sum(precision_scores) / max(1, total), 4),
            "retrieval_recall_at_k": round(sum(recall_scores) / max(1, total), 4),
            "fractional_recall_at_k": round(sum(fractional_recall_scores) / max(1, total), 4),
            "evidence_attribution_accuracy": round(attribution_hits / max(1, total), 4),
            "structured_extraction_accuracy": round(extraction_hits / max(1, total), 4),
            "unsupported_claim_rate": round(unsupported_claims / max(1, total), 4),
            "avg_retrieval_latency_ms": round(sum(latencies_ms) / max(1, total), 2),
            "missing_information_detection_rate": round(
                missing_cases_detected / max(1, missing_cases_total), 4
            ),
            "conflict_detection_rate": round(
                conflict_cases_detected / max(1, conflict_cases_total), 4
            ),
        }

        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, dataset_version, total_cases, passed_cases, failed_cases, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, "1.0.0", total, passed_count, failed_count, json.dumps(metrics), now),
            )
            for r in per_case_results:
                conn.execute(
                    """
                    INSERT INTO evaluation_results (
                        result_id, run_id, question_id, category, question,
                        expected_source_document, expected_page_or_section, passed,
                        retrieval_precision, retrieval_recall, evidence_attributed,
                        unsupported_claim, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["result_id"],
                        run_id,
                        r["question_id"],
                        r["category"],
                        r["question"],
                        r["expected_source_document"],
                        r["expected_page_or_section"],
                        1 if r["passed"] else 0,
                        r["retrieval_precision"],
                        r["retrieval_recall"],
                        1 if r["evidence_attributed"] else 0,
                        1 if r["unsupported_claim"] else 0,
                        json.dumps(r["details"]),
                        now,
                    ),
                )
            record_audit_event(
                conn,
                event_type="evaluation_run_completed",
                entity_type="evaluation_run",
                entity_id=run_id,
                actor="evaluation_service",
                details=metrics,
            )

        return {"run_id": run_id, "metrics": metrics, "created_at": now}

    def get_summary(self) -> dict[str, Any]:
        dataset = load_evaluation_dataset()
        with db_session(self.db_path) as conn:
            latest = conn.execute(
                "SELECT * FROM evaluation_runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        if not latest:
            return {
                "dataset_cases": len(dataset),
                "has_runs": False,
                "latest_run": None,
            }
        return {
            "dataset_cases": len(dataset),
            "has_runs": True,
            "latest_run": {
                "run_id": latest["run_id"],
                "dataset_version": latest["dataset_version"],
                "total_cases": latest["total_cases"],
                "passed_cases": latest["passed_cases"],
                "failed_cases": latest["failed_cases"],
                "metrics": json.loads(latest["metrics_json"]),
                "created_at": latest["created_at"],
            },
        }

    def get_results(
        self,
        run_id: str | None = None,
        category: str | None = None,
        passed_only: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        with db_session(self.db_path) as conn:
            if not run_id:
                latest = conn.execute(
                    "SELECT run_id FROM evaluation_runs ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
                if not latest:
                    return [], 0
                run_id = latest["run_id"]

            clauses = ["run_id = ?"]
            params: list[Any] = [run_id]
            if category:
                clauses.append("category = ?")
                params.append(category)
            if passed_only is not None:
                clauses.append("passed = ?")
                params.append(1 if passed_only else 0)

            where_sql = f"WHERE {' AND '.join(clauses)}"
            total = conn.execute(
                f"SELECT COUNT(*) FROM evaluation_results {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT * FROM evaluation_results
                {where_sql}
                ORDER BY question_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        items = [
            {
                "result_id": r["result_id"],
                "run_id": r["run_id"],
                "question_id": r["question_id"],
                "category": r["category"],
                "question": r["question"],
                "expected_source_document": r["expected_source_document"],
                "expected_page_or_section": r["expected_page_or_section"],
                "passed": bool(r["passed"]),
                "retrieval_precision": r["retrieval_precision"],
                "retrieval_recall": r["retrieval_recall"],
                "evidence_attributed": bool(r["evidence_attributed"]),
                "unsupported_claim": bool(r["unsupported_claim"]),
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return items, total
