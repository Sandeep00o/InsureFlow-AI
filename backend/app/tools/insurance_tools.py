"""Deterministic and RAG-backed tools invoked by the LangGraph agent."""

import json
import re
from typing import Any
from pydantic import BaseModel, Field

from backend.app.database.database import db_session
from backend.app.models.schemas import ValidationStatus
from backend.app.rag.retrieval import VectorStore


class SearchRequirementsInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    analysis_id: str | None = None


class RetrieveEvidenceInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class ValidateRequirementInput(BaseModel):
    requirement: dict[str, Any]
    evidence_chunks: list[dict[str, Any]] = Field(default_factory=list)


class MissingInfoInput(BaseModel):
    requirements: list[dict[str, Any]]
    evidence_map: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


AMBIGUOUS_MARKERS = (
    "tbd",
    "to be decided",
    "to be determined",
    "pending clarification",
    "unclear",
    "not specified",
    "as appropriate",
    "etc.",
    "to be confirmed",
)

QUANTITATIVE_CATEGORIES = {"Premium calculation", "Coverage", "Renewals"}


def search_requirements(
    query: str,
    analysis_id: str | None = None,
    requirements: list[dict[str, Any]] | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Search extracted requirements by keyword across description, category, or ID."""
    parsed = SearchRequirementsInput(query=query, analysis_id=analysis_id)
    terms = [t.lower() for t in re.findall(r"\w+", parsed.query) if len(t) > 1]

    candidates: list[dict[str, Any]] = []
    if requirements is not None:
        candidates = requirements
    else:
        with db_session(db_path) as conn:
            if parsed.analysis_id:
                rows = conn.execute(
                    "SELECT * FROM requirements WHERE analysis_id = ?",
                    (parsed.analysis_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM requirements").fetchall()
            candidates = [dict(r) for r in rows]

    if not terms:
        return candidates

    scored: list[tuple[int, dict[str, Any]]] = []
    for req in candidates:
        haystack = " ".join(
            [
                str(req.get("requirement_code") or req.get("requirement_id") or ""),
                str(req.get("description") or ""),
                str(req.get("category") or ""),
                str(req.get("supporting_evidence") or ""),
            ]
        ).lower()
        hits = sum(1 for t in terms if t in haystack)
        if hits > 0:
            scored.append((hits, req))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored]


def retrieve_document_evidence(
    query: str,
    document_id: str | None = None,
    top_k: int = 5,
    vector_store: VectorStore | None = None,
) -> list[dict[str, Any]]:
    """Retrieve semantically relevant document chunks with source metadata."""
    parsed = RetrieveEvidenceInput(query=query, document_id=document_id, top_k=top_k)
    store = vector_store or VectorStore()
    chunks = store.search(
        query=parsed.query,
        document_id=parsed.document_id,
        top_k=parsed.top_k,
    )
    return [c.to_dict() for c in chunks]


def validate_requirement(
    requirement: dict[str, Any],
    evidence_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically validate a requirement against business completeness & evidence rules."""
    parsed = ValidateRequirementInput(
        requirement=requirement,
        evidence_chunks=evidence_chunks or [],
    )
    req = parsed.requirement
    req_id = str(req.get("requirement_code") or req.get("requirement_id") or "UNKNOWN")
    desc = str(req.get("description") or "").strip()
    evidence = str(req.get("supporting_evidence") or "").strip()
    category = str(req.get("category") or "").strip()
    source_page = req.get("source_page")

    issues: list[str] = []
    status = ValidationStatus.VALID.value

    if len(desc) < 15:
        issues.append("Requirement description is too short or missing actionable detail.")
        status = ValidationStatus.INCOMPLETE.value

    if not isinstance(source_page, int) or source_page < 1:
        issues.append("Missing or invalid 1-based source_page reference.")
        status = ValidationStatus.INCOMPLETE.value

    if len(evidence) < 8:
        issues.append("Missing direct supporting_evidence excerpt.")
        status = ValidationStatus.INCOMPLETE.value

    lower_combined = f"{desc} {evidence}".lower()
    for marker in AMBIGUOUS_MARKERS:
        if marker in lower_combined:
            issues.append(f"Contains ambiguous placeholder or unresolved term: '{marker}'.")
            if status == ValidationStatus.VALID.value:
                status = ValidationStatus.NEEDS_CLARIFICATION.value

    if category in QUANTITATIVE_CATEGORIES:
        has_number_or_rule = bool(
            re.search(r"(\d+|percent|%|days|months|years|amount|formula|tier|rate)", lower_combined)
        )
        if not has_number_or_rule:
            issues.append(
                f"Category '{category}' typically requires explicit thresholds, rates, or formulas."
            )
            if status == ValidationStatus.VALID.value:
                status = ValidationStatus.NEEDS_CLARIFICATION.value

    evidence_supported = False
    if parsed.evidence_chunks:
        # Check token overlap between requirement/evidence and retrieved chunks
        req_tokens = set(re.findall(r"[a-z0-9]{4,}", f"{desc} {evidence}".lower()))
        best_overlap = 0.0
        for chunk in parsed.evidence_chunks:
            chunk_tokens = set(re.findall(r"[a-z0-9]{4,}", str(chunk.get("text", "")).lower()))
            if req_tokens and chunk_tokens:
                overlap = len(req_tokens & chunk_tokens) / max(1, min(len(req_tokens), 12))
                best_overlap = max(best_overlap, overlap)
        if best_overlap >= 0.25:
            evidence_supported = True
        else:
            issues.append("Retrieved RAG chunks show weak lexical grounding for this requirement.")
            if status == ValidationStatus.VALID.value:
                status = ValidationStatus.NEEDS_CLARIFICATION.value
    elif evidence:
        # Without RAG chunks passed explicitly, require non-trivial evidence
        evidence_supported = len(evidence) >= 15

    return {
        "requirement_id": req_id,
        "validation_status": status,
        "is_supported": status == ValidationStatus.VALID.value and evidence_supported,
        "issues": issues,
        "notes": "; ".join(issues) if issues else "Validated against deterministic rules and document evidence.",
    }


def _detect_rule_conflicts(requirements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect deterministic conflicts across requirements (opposing modalities or mismatched numbers)."""
    conflicts: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = {}
    for req in requirements:
        cat = str(req.get("category") or "Other")
        by_category.setdefault(cat, []).append(req)

    for cat, items in by_category.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                r1, r2 = items[i], items[j]
                d1 = str(r1.get("description") or "").lower()
                d2 = str(r2.get("description") or "").lower()
                tokens1 = set(re.findall(r"[a-z]{5,}", d1))
                tokens2 = set(re.findall(r"[a-z]{5,}", d2))
                shared = tokens1 & tokens2
                if len(shared) < 2:
                    continue

                # Check opposing coverage/eligibility directives on shared subject
                pos_terms = ("covered", "eligible", "mandatory", "allowed", "included")
                neg_terms = ("excluded", "ineligible", "optional", "prohibited", "not covered")
                r1_pos = any(t in d1 for t in pos_terms)
                r1_neg = any(t in d1 for t in neg_terms)
                r2_pos = any(t in d2 for t in pos_terms)
                r2_neg = any(t in d2 for t in neg_terms)
                if (r1_pos and r2_neg) or (r1_neg and r2_pos):
                    conflicts.append(
                        {
                            "category": cat,
                            "requirement_ids": [
                                r1.get("requirement_code") or r1.get("requirement_id"),
                                r2.get("requirement_code") or r2.get("requirement_id"),
                            ],
                            "reason": f"Potentially conflicting directives in '{cat}' over shared subject ({', '.join(sorted(shared)[:4])}).",
                        }
                    )
                    continue

                # Check conflicting numeric limits on same unit (e.g. days, years, %)
                nums1 = set(re.findall(r"\b\d+(?:\.\d+)?\s*(?:days?|months?|years?|%)\b", d1))
                nums2 = set(re.findall(r"\b\d+(?:\.\d+)?\s*(?:days?|months?|years?|%)\b", d2))
                if nums1 and nums2 and nums1 != nums2 and len(shared) >= 3:
                    conflicts.append(
                        {
                            "category": cat,
                            "requirement_ids": [
                                r1.get("requirement_code") or r1.get("requirement_id"),
                                r2.get("requirement_code") or r2.get("requirement_id"),
                            ],
                            "reason": (
                                f"Differing numeric thresholds in '{cat}' "
                                f"({', '.join(sorted(nums1))} vs {', '.join(sorted(nums2))}) on shared topic."
                            ),
                        }
                    )
    return conflicts


def identify_missing_information(
    requirements: list[dict[str, Any]],
    evidence_map: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Identify incomplete requirements, missing evidence, and rule conflicts."""
    parsed = MissingInfoInput(
        requirements=requirements,
        evidence_map=evidence_map or {},
    )
    missing_items: list[dict[str, Any]] = []
    valid_count = 0

    for req in parsed.requirements:
        req_id = str(req.get("requirement_code") or req.get("requirement_id") or "UNKNOWN")
        chunks = parsed.evidence_map.get(req_id, [])
        val = validate_requirement(req, evidence_chunks=chunks)
        if val["is_supported"]:
            valid_count += 1
        else:
            missing_items.append(
                {
                    "requirement_id": req_id,
                    "status": val["validation_status"],
                    "issues": val["issues"],
                }
            )

    conflicts = _detect_rule_conflicts(parsed.requirements)
    total = len(parsed.requirements)
    sufficient_support = total > 0 and valid_count > 0 and len(missing_items) < total and len(conflicts) == 0

    # If majority are invalid/incomplete or there are zero valid requirements, mark insufficient
    if total > 0 and (valid_count / total) < 0.5:
        sufficient_support = False

    return {
        "total_requirements": total,
        "supported_count": valid_count,
        "missing_items": missing_items,
        "conflicts": conflicts,
        "sufficient_support": sufficient_support,
    }


def generate_test_cases(
    requirements: list[dict[str, Any]],
    llm_service: Any | None = None,
) -> list[dict[str, Any]]:
    """Generate structured test cases for extracted requirements via GeminiService."""
    if not requirements:
        return []
    if llm_service is None:
        from backend.app.services.llm_service import GeminiService

        llm_service = GeminiService()

    batch = llm_service.generate_test_cases(requirements)
    return [tc.model_dump(mode="json") for tc in batch.test_cases]
