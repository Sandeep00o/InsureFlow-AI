"""Conservative query-aware metadata extraction for InsureFlow AI RAG retrieval."""

from dataclasses import dataclass, field
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from backend.app.models.knowledge_schemas import DocumentClassificationType

logger = logging.getLogger(__name__)


class QueryMetadataLLM(BaseModel):
    """Optional structured LLM output for explicit query metadata (never guessed)."""

    insurer: str | None = None
    product: str | None = None
    product_uin: str | None = None
    versions_requested: list[str] = Field(default_factory=list)
    jurisdiction: str | None = None
    document_type: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


@dataclass
class QueryFilterPlan:
    insurer: str | None = None
    product: str | None = None
    product_uin: str | None = None
    document_version: str | None = None
    versions_requested: list[str] = field(default_factory=list)
    jurisdiction: str | None = None
    document_type: str | None = None
    is_comparison: bool = False
    confidence: float = 0.0
    explanation: str = "No high-confidence explicit metadata filters detected; using unfiltered retrieval."


DEFAULT_KNOWN_JURISDICTIONS: tuple[str, ...] = ("India", "US", "UK")


def _match_known_term(query_lower: str, candidates: list[str]) -> str | None:
    """Match the longest explicit known term on word boundaries (never partial guesses)."""
    sorted_cands = sorted(
        {c.strip() for c in candidates if c and c.strip() and c.strip().lower() not in {"unknown", "not specified"}},
        key=len,
        reverse=True,
    )
    for cand in sorted_cands:
        # Ignore overly generic single words
        if len(cand) < 4:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(cand.lower())}(?![a-z0-9])"
        if re.search(pattern, query_lower):
            return cand
        # Normalize parenthetical add-on qualifiers like "Unlimited Restore (Add on)" -> "unlimited restore add-on"
        cand_norm = re.sub(r"\s*\((add[\s-]?on)\)\s*$", "", cand.lower()).strip()
        if cand_norm != cand.lower() and len(cand_norm) >= 8:
            addon_pattern = rf"(?<![a-z0-9]){re.escape(cand_norm)}(?:\s+(?:add[\s-]?on|addon))?(?![a-z0-9])"
            if re.search(addon_pattern, query_lower):
                return cand
    return None


def analyze_query_metadata(
    query: str,
    known_products: list[str] | None = None,
    known_insurers: list[str] | None = None,
    known_jurisdictions: list[str] | None = None,
    llm_service: Any | None = None,
    allow_llm: bool = False,
    min_confidence: float = 0.85,
) -> QueryFilterPlan:
    """Conservatively extract explicitly stated metadata filters from a query.

    Never guesses a product or version; returns empty filters when ambiguous.
    """
    if not query or not query.strip():
        return QueryFilterPlan()

    q_text = query.strip()
    q_lower = q_text.lower()
    reasons: list[str] = []
    plan = QueryFilterPlan()

    # 1. Explicit UIN (e.g., HDFHLIA2762V022627 or SYNHLIP26001V022627)
    uin_match = re.search(r"\b([A-Z]{4,8}\d{3,6}[VP]\d{4,8})\b", q_text.upper())
    if uin_match:
        plan.product_uin = uin_match.group(1)
        plan.confidence = max(plan.confidence, 0.98)
        reasons.append(f"uin={plan.product_uin}")

    # 2. Explicit version tags (e.g., v1.0, v2.0, Version 2.0)
    raw_versions = re.findall(r"\b(?:version\s+|v)(\d+(?:\.\d+)?)\b", q_lower)
    normalized_versions: list[str] = []
    for v in raw_versions:
        ver_str = f"v{v}" if "." in v else f"v{v}.0"
        if ver_str not in normalized_versions:
            normalized_versions.append(ver_str)

    if len(normalized_versions) == 1:
        plan.document_version = normalized_versions[0]
        plan.versions_requested = normalized_versions
        plan.confidence = max(plan.confidence, 0.92)
        reasons.append(f"version={plan.document_version}")
    elif len(normalized_versions) > 1:
        plan.versions_requested = normalized_versions
        plan.is_comparison = True
        plan.confidence = max(plan.confidence, 0.92)
        reasons.append(f"version_comparison={normalized_versions}")

    # 3. Explicit known product name
    if known_products:
        matched_prod = _match_known_term(q_lower, known_products)
        if matched_prod:
            plan.product = matched_prod
            plan.confidence = max(plan.confidence, 0.95)
            reasons.append(f"product={matched_prod}")

    # 4. Explicit known insurer name (plus short well-known aliases)
    insurer_candidates = list(known_insurers or [])
    matched_insurer = _match_known_term(q_lower, insurer_candidates)
    if not matched_insurer:
        if re.search(r"\bhdfc\s+ergo\b", q_lower):
            for cand in insurer_candidates:
                if "hdfc ergo" in cand.lower():
                    matched_insurer = cand
                    break
    if matched_insurer:
        plan.insurer = matched_insurer
        plan.confidence = max(plan.confidence, 0.92)
        reasons.append(f"insurer={matched_insurer}")

    # 5. Explicit jurisdiction
    juris_list = list(known_jurisdictions or DEFAULT_KNOWN_JURISDICTIONS)
    matched_juris = _match_known_term(q_lower, juris_list)
    if not matched_juris:
        # Word-boundary match even for short 2-letter codes like US / UK
        for j in juris_list:
            if re.search(rf"\b{re.escape(j.lower())}\b", q_lower):
                matched_juris = j
                break
    if matched_juris:
        plan.jurisdiction = matched_juris
        plan.confidence = max(plan.confidence, 0.90)
        reasons.append(f"jurisdiction={matched_juris}")

    # 6. Explicit document type only when unambiguous
    explicit_doc_types: list[tuple[str, str]] = [
        ("customer information sheet", DocumentClassificationType.CUSTOMER_INFO_SHEET.value),
        ("irdai regulation", DocumentClassificationType.IRDAI_REGULATIONS.value),
        ("irdai circular", DocumentClassificationType.IRDAI_CIRCULARS.value),
        ("product brochure", DocumentClassificationType.PRODUCT_BROCHURES.value),
    ]
    for phrase, dtype in explicit_doc_types:
        if phrase in q_lower and not plan.is_comparison:
            plan.document_type = dtype
            plan.confidence = max(plan.confidence, 0.88)
            reasons.append(f"document_type={dtype}")
            break

    # Optional structured LLM fallback only if deterministic rules found nothing & explicitly enabled
    if not reasons and allow_llm and llm_service is not None:
        try:
            llm_service.ensure_configured()
            llm_plan = llm_service._generate_structured(
                system_instruction=(
                    "Extract ONLY explicitly stated metadata filters from the query. "
                    "Never guess a product, insurer, or version if not explicitly named. "
                    "Return confidence < 0.85 if ambiguous."
                ),
                user_prompt=(
                    f"Query: {q_text}\n"
                    f"Known products: {known_products or []}\n"
                    f"Known insurers: {known_insurers or []}"
                ),
                response_schema=QueryMetadataLLM,
            )
            if llm_plan.confidence >= min_confidence:
                plan.insurer = llm_plan.insurer if (llm_plan.insurer in (known_insurers or [])) else None
                plan.product = llm_plan.product if (llm_plan.product in (known_products or [])) else None
                plan.product_uin = llm_plan.product_uin
                plan.versions_requested = llm_plan.versions_requested
                if len(llm_plan.versions_requested) == 1:
                    plan.document_version = llm_plan.versions_requested[0]
                elif len(llm_plan.versions_requested) > 1:
                    plan.is_comparison = True
                plan.jurisdiction = llm_plan.jurisdiction
                plan.document_type = llm_plan.document_type
                plan.confidence = llm_plan.confidence
                reasons.append("llm_verified_explicit_filters")
        except Exception as exc:
            logger.debug("Optional LLM query understanding skipped/failed: %s", exc)

    if reasons and plan.confidence >= min_confidence:
        plan.explanation = f"Applied high-confidence explicit query filters: {', '.join(reasons)}."
    else:
        return QueryFilterPlan()

    return plan
