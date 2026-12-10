"""Evidence validation, conflict detection, and independent claim-level verification."""

from dataclasses import dataclass, field
import hashlib
import re
import uuid
from typing import Any

from backend.app.database.database import db_session
from backend.app.models.answer_schemas import (
    ClaimVerificationStatus,
    ConflictClassification,
    ConflictingEvidenceRecord,
    GroundedClaim,
    GroundedClaimLLM,
    RetrievedEvidence,
)
from backend.app.models.knowledge_schemas import DocumentClassificationType
from backend.app.rag.retrieval import COLLECTION_NAME

CONTENT_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "act", "after", "against", "all", "also", "among", "and", "another", "any",
        "applicant", "apply", "applies", "are", "authority", "because", "been", "before",
        "being", "between", "both", "but", "can", "clause", "clauses", "could", "data",
        "days", "does", "during", "each", "either", "entities", "entity", "following",
        "for", "from", "had", "has", "have", "having", "hereof", "herein", "information",
        "into", "its", "maintained", "maintain", "may", "merits", "months", "more", "most",
        "must", "not", "only", "other", "our", "out", "over", "per", "plan", "policy",
        "provided", "provision", "provisions", "pursuant", "records", "regulated",
        "regulation", "regulations", "schedule", "section", "see", "shall", "should",
        "specified", "sub", "subsection", "such", "than", "that", "the", "their", "them",
        "then", "there", "thereof", "these", "they", "this", "those", "through", "time",
        "under", "until", "upon", "very", "was", "what", "when", "where", "which",
        "while", "who", "will", "with", "within", "without", "would", "years", "you",
    }
)

CONFLICT_GENERIC_TOKENS: frozenset[str] = frozenset(
    {
        "000", "2025", "2026", "annual", "benefit", "benefits", "brochure", "calendar",
        "capped", "charges", "cin", "claim", "claims", "company", "cover", "covered",
        "day", "demonstration", "document", "documents", "event", "general", "health",
        "hospital", "hospitalization", "hour", "hours", "increased", "inr", "insured",
        "irdai", "limit", "limits", "limited", "maximum", "minimum", "month", "name",
        "official", "patient", "period", "periods", "plans", "policies", "procedures",
        "product", "reduced", "reg", "reimbursed", "reimbursement", "rupees", "shield",
        "sub", "sum", "synthetic", "treatment", "uin", "version", "year",
    }
)

PROVISION_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("air_ambulance", re.compile(r"\bair\s+ambulance\b", re.IGNORECASE)),
    ("road_ambulance", re.compile(r"\b(?:road\s+)?(?:ambulance|mbulance)\b", re.IGNORECASE)),
    ("icu_sub_limit", re.compile(r"\b(?:icu|intensive\s+care)\b", re.IGNORECASE)),
    (
        "base_sum_insured",
        re.compile(r"\b(?:base\s+sum\s+insured|in-?patient\s+hospitalization)\b", re.IGNORECASE),
    ),
    (
        "ped_waiting_period",
        re.compile(r"\b(?:pre-?existing\s+diseases?|ped)\b", re.IGNORECASE),
    ),
    (
        "specified_disease_waiting_period",
        re.compile(r"\b(?:specified\s+disease|cataract|hernia|joint\s+replacement)\b", re.IGNORECASE),
    ),
    ("initial_waiting_period", re.compile(r"\binitial\s+waiting\s+period\b", re.IGNORECASE)),
    ("day_care_procedures", re.compile(r"\bday[-\s]?care\b", re.IGNORECASE)),
    ("dental_implant", re.compile(r"\bdental(?:\s+implant)?\b", re.IGNORECASE)),
    ("maternity_benefit", re.compile(r"\bmaternity\b", re.IGNORECASE)),
    ("free_look_period", re.compile(r"\bfree[-\s]?look\b", re.IGNORECASE)),
    ("grace_period", re.compile(r"\bgrace\s+period\b", re.IGNORECASE)),
    ("pre_authorization", re.compile(r"\bpre-?authorization\b", re.IGNORECASE)),
)

STATUTORY_DOC_TYPES: frozenset[str] = frozenset(
    {
        DocumentClassificationType.REGULATORY_LEGISLATION.value,
        DocumentClassificationType.IRDAI_REGULATIONS.value,
        DocumentClassificationType.IRDAI_CIRCULARS.value,
        "Regulatory circulars / notifications",
    }
)

MISSING_INFO_MARKERS: tuple[str, ...] = (
    "tbd",
    "to be decided",
    "to be determined",
    "pending clarification",
    "not specified",
    "pending actuarial",
)


@dataclass
class EvidenceValidationReport:
    valid_evidence: list[RetrievedEvidence] = field(default_factory=list)
    rejected_hits: list[dict[str, Any]] = field(default_factory=list)
    incompatible_versions: list[str] = field(default_factory=list)
    jurisdiction_mismatches: list[str] = field(default_factory=list)
    unverified_evidence_ids: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    duplicates_removed: int = 0


def _normalize_number_tokens(text: str) -> set[str]:
    """Extract numeric tokens normalized for commas (e.g., 5,00,000 -> 500000) and version tags (v1.0 -> 1.0)."""
    normalized = re.sub(r"\bv(\d+(?:\.\d+)*)\b", r" \1 ", text.lower())
    nums: set[str] = set()
    for match in re.findall(r"(?<![a-z0-9.])\d+(?:[.,]\d+)*%?(?![a-z0-9])", normalized):
        cleaned = match.replace(",", "").rstrip(".")
        if cleaned:
            nums.add(cleaned)
    return nums


def _extract_content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in CONTENT_STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    """Split text into coherent clause lines while preserving wrapped PDF continuation lines."""
    parts = re.split(
        r"(?<=[.!?;])\s+|\n+(?=(?:\d+\.\d+\b|Section\s+\d+|Regulation\s+\d+|-\s|\*|\[))",
        text.strip(),
    )
    cleaned: list[str] = []
    for p in parts:
        norm = re.sub(r"\s*\n\s*", " ", p).strip()
        if norm:
            cleaned.append(norm)
    return cleaned


def _identify_provision_topic(text: str) -> str | None:
    """Identify the specific insurance benefit or clause category a sentence addresses."""
    for topic, pat in PROVISION_TOPIC_PATTERNS:
        if pat.search(text):
            return topic
    return None


def _identify_distinct_topics(text: str) -> set[str]:
    """Return all specific benefit/clause topics present across a multi-clause passage."""
    return {topic for topic, pat in PROVISION_TOPIC_PATTERNS if pat.search(text)}


def _extract_unit_quantities(text: str) -> dict[str, set[str]]:
    """Extract comparable unit-typed quantitative terms while normalizing transitional 'from X to Y' updates."""
    low = text.lower()
    # In explicit update phrasing ("reduced from 36 months to 24 months"), retain target value "to Y"
    low = re.sub(
        r"\b(?:reduced|increased|changed|revised)\s+from\s+(?:inr|rs\.?|rupees?)?\s*[\d,]+(?:\.\d+)?\s*(?:%|hours?|days?|months?|years?)?\s+to\s+",
        "to ",
        low,
    )
    quantities: dict[str, set[str]] = {}

    for amt in re.findall(r"(?:inr|rs\.?|rupees?)\s*([\d,]+(?:\.\d+)?)", low):
        cleaned = amt.replace(",", "").rstrip(".")
        if cleaned:
            quantities.setdefault("currency", set()).add(cleaned)

    for pct in re.findall(r"\b(\d+(?:\.\d+)?)\s*%", low):
        quantities.setdefault("percent", set()).add(pct)

    for unit, pat in (
        ("duration_hours", r"\b(\d+(?:\.\d+)?)\s*(?:-|\s)?hours?\b"),
        ("duration_days", r"\b(\d+(?:\.\d+)?)\s*(?:-|\s)?days?\b"),
        ("duration_months", r"\b(\d+(?:\.\d+)?)\s*(?:-|\s)?months?\b"),
        ("duration_years", r"\b(\d+(?:\.\d+)?)\s*(?:-|\s)?years?\b"),
    ):
        for val in re.findall(pat, low):
            quantities.setdefault(unit, set()).add(val)

    if any(p in low for p in ("at actuals", "no daily sub-limit", "no daily icu sub-limit", "no sub-limit", "without sub-limit")):
        quantities.setdefault("actuals", set()).add("actuals")

    return quantities


def _is_statutory_doc(doc_type: str) -> bool:
    low = (doc_type or "").lower()
    return doc_type in STATUTORY_DOC_TYPES or "regulatory" in low or "irdai" in low


def _evaluate_passage_pair(
    a: RetrievedEvidence,
    b: RetrievedEvidence,
) -> list[tuple[bool, str | None, set[str], str]]:
    """Assess substantive provision-level conflicts or differences between two distinct documents.

    Returns a list of (is_confirmed, provision_topic, shared_tokens, diff_desc) tuples.
    Unrelated benefit categories (e.g., Base Sum Insured vs. Road Ambulance) are never compared.
    """
    pos_words = ("covered", "100%", "reimbursed", "allowed", "eligible", "guaranteed")
    neg_words = ("excluded", "not covered", "ineligible", "prohibited")

    sents_a = _split_sentences(a.original_excerpt) or [a.original_excerpt]
    sents_b = _split_sentences(b.original_excerpt) or [b.original_excerpt]
    both_statutory = _is_statutory_doc(a.document_type) and _is_statutory_doc(b.document_type)
    min_shared_tokens = 3 if both_statutory else 2

    confirmed_findings: list[tuple[bool, str | None, set[str], str]] = []
    seen_topics: set[str | None] = set()
    best_potential: tuple[str | None, set[str], str] | None = None

    for sa in sents_a:
        ta = _extract_content_tokens(sa) - CONFLICT_GENERIC_TOKENS
        if not ta:
            continue
        topic_a = _identify_provision_topic(sa)
        qa = _extract_unit_quantities(sa)
        sa_low = sa.lower()
        a_pos = any(w in sa_low for w in pos_words) and not any(w in sa_low for w in neg_words)
        a_neg = any(w in sa_low for w in neg_words)

        for sb in sents_b:
            topic_b = _identify_provision_topic(sb)
            # Enforce benefit/provision compatibility before comparing quantities or polarity
            if topic_a is not None and topic_b is not None and topic_a != topic_b:
                continue
            if (topic_a is None) != (topic_b is None) and not both_statutory:
                continue

            tb = _extract_content_tokens(sb) - CONFLICT_GENERIC_TOKENS
            shared = ta & tb
            same_specific_topic = topic_a is not None and topic_a == topic_b
            if not same_specific_topic and len(shared) < min_shared_tokens:
                continue
            if both_statutory and len(shared) < min_shared_tokens:
                continue

            matched_topic = topic_a if same_specific_topic else None
            topic_key = matched_topic or "__general__"
            if topic_key in seen_topics:
                continue

            label_terms = ", ".join(sorted(shared)[:4]) if shared else (matched_topic or "provision")
            sb_low = sb.lower()
            b_pos = any(w in sb_low for w in pos_words) and not any(w in sb_low for w in neg_words)
            b_neg = any(w in sb_low for w in neg_words)

            # 1. Direct sentence-level polarity reversal on matching provision topic
            if (a_pos and b_neg) or (a_neg and b_pos):
                seen_topics.add(topic_key)
                confirmed_findings.append(
                    (
                        True,
                        matched_topic,
                        shared,
                        f"Opposing coverage/exclusion directives on provision topic ({label_terms}).",
                    )
                )
                continue

            # 2. Direct sentence-level comparable unit quantity discrepancy (or capped vs actuals)
            qb = _extract_unit_quantities(sb)
            matched_unit = False
            for unit in sorted(qa.keys() & qb.keys()):
                if qa[unit] != qb[unit]:
                    seen_topics.add(topic_key)
                    confirmed_findings.append(
                        (
                            True,
                            matched_topic,
                            shared,
                            f"Differing {unit.replace('_', ' ')} values ({', '.join(sorted(qa[unit]))} vs {', '.join(sorted(qb[unit]))}) "
                            f"on provision topic ({label_terms}).",
                        )
                    )
                    matched_unit = True
                    break
            if matched_unit:
                continue

            a_capped = bool({"currency", "percent"} & qa.keys())
            b_capped = bool({"currency", "percent"} & qb.keys())
            if ("actuals" in qa and b_capped) or ("actuals" in qb and a_capped):
                seen_topics.add(topic_key)
                confirmed_findings.append(
                    (
                        True,
                        matched_topic,
                        shared,
                        f"Capped sub-limit vs actuals coverage discrepancy on provision topic ({label_terms}).",
                    )
                )
                continue

            # 3. Same-provision ambiguous differing quantities across units -> potential conflict
            if not both_statutory and same_specific_topic and qa and qb and qa != qb and len(shared) >= 2 and best_potential is None:
                best_potential = (
                    matched_topic,
                    shared,
                    f"Potential discrepancy across differing quantitative provisions on topic ({label_terms}); human review required.",
                )

    if confirmed_findings:
        return confirmed_findings
    if best_potential is not None:
        return [(False, best_potential[0], best_potential[1], best_potential[2])]

    # Fallback chunk-level check strictly when passages address the SAME single specific topic (not mixed benefit chunks)
    if both_statutory:
        return []

    topics_a = _identify_distinct_topics(a.original_excerpt)
    topics_b = _identify_distinct_topics(b.original_excerpt)
    common_topics = topics_a & topics_b
    if len(common_topics) == 1 and len(topics_a) == 1 and len(topics_b) == 1:
        tok_a = _extract_content_tokens(a.original_excerpt) - CONFLICT_GENERIC_TOKENS
        tok_b = _extract_content_tokens(b.original_excerpt) - CONFLICT_GENERIC_TOKENS
        shared_chunk = tok_a & tok_b
        if len(shared_chunk) >= 3:
            qa_full = _extract_unit_quantities(a.original_excerpt)
            qb_full = _extract_unit_quantities(b.original_excerpt)
            for unit in sorted(qa_full.keys() & qb_full.keys()):
                if qa_full[unit] != qb_full[unit]:
                    return [
                        (
                            False,
                            next(iter(common_topics)),
                            shared_chunk,
                            f"Potential differing {unit.replace('_', ' ')} figures across passages ({', '.join(sorted(shared_chunk)[:4])}); human review required.",
                        )
                    ]

    return []


def validate_retrieved_evidence(
    raw_hits: list[dict[str, Any]],
    target_jurisdiction: str | None = None,
    target_version: str | None = None,
    is_version_comparison: bool = False,
) -> EvidenceValidationReport:
    """Validate metadata, page refs, excerpts, deduplicate, and flag version/jurisdiction/verification issues."""
    report = EvidenceValidationReport()
    seen_excerpt_hashes: set[str] = set()
    versions_by_product: dict[str, set[str]] = {}
    observed_jurisdictions: set[str] = set()

    for idx, hit in enumerate(raw_hits, start=1):
        doc_id = str(hit.get("document_id") or "").strip()
        title = str(hit.get("title") or hit.get("filename") or "").strip()
        excerpt = str(hit.get("text") or hit.get("original_excerpt") or "").strip()
        page_num = hit.get("page_number")
        juris = str(hit.get("jurisdiction") or "").strip()

        if not doc_id or not title or not excerpt:
            report.rejected_hits.append({"hit": hit, "reason": "Missing document_id, title, or excerpt."})
            report.limitations.append("Dropped retrieved chunk lacking valid document metadata or excerpt.")
            continue

        if not isinstance(page_num, int) or page_num < 1:
            report.rejected_hits.append({"hit": hit, "reason": "Missing or invalid 1-based page_number."})
            report.limitations.append(f"Excluded chunk from '{title}' due to invalid page reference.")
            continue

        # Jurisdiction mismatch check
        if target_jurisdiction and juris and juris.lower() != target_jurisdiction.lower():
            report.jurisdiction_mismatches.append(
                f"Excluded '{title}' (p.{page_num}): jurisdiction '{juris}' does not match requested '{target_jurisdiction}'."
            )
            continue

        # Deduplicate identical source excerpts
        norm_excerpt = re.sub(r"\s+", " ", excerpt.lower()).strip()
        ex_hash = hashlib.md5(norm_excerpt.encode("utf-8")).hexdigest()
        if ex_hash in seen_excerpt_hashes:
            report.duplicates_removed += 1
            continue
        seen_excerpt_hashes.add(ex_hash)

        ev_id = f"EV-{len(report.valid_evidence) + 1:03d}"
        ver_status = str(hit.get("verification_status") or "unverified")
        prod_name = str(hit.get("product") or hit.get("product_name") or "Not specified")
        doc_ver = str(hit.get("document_version") or "unknown")
        if juris and juris.lower() != "unknown":
            observed_jurisdictions.add(juris)

        is_uploaded_col = hit.get("collection") == COLLECTION_NAME
        ev = RetrievedEvidence(
            evidence_id=ev_id,
            document_id=doc_id,
            source_id=str(hit.get("source_id") or ("uploaded" if is_uploaded_col else "manual")),
            document_title=title,
            insurer=str(hit.get("insurer") or "Unknown"),
            product_name=prod_name,
            product_uin=None if hit.get("product_uin") in {None, "", "unknown"} else str(hit.get("product_uin")),
            document_version=doc_ver,
            document_type=str(hit.get("document_type") or ("Uploaded insurance document" if is_uploaded_col else "Other supporting material")),
            jurisdiction=juris or ("unknown" if is_uploaded_col else "India"),
            page_number=page_num,
            section=str(hit.get("section") or "General"),
            original_excerpt=excerpt,
            retrieval_rank=len(report.valid_evidence) + 1,
            dense_rank=hit.get("dense_rank"),
            bm25_rank=hit.get("bm25_rank"),
            rrf_score=hit.get("rrf_score"),
            verification_status=ver_status,
            data_origin=str(hit.get("data_origin") or ("uploaded" if is_uploaded_col else "real_official")),
            chunk_id=hit.get("chunk_id"),
            filename=hit.get("filename"),
        )
        report.valid_evidence.append(ev)

        if ver_status != "verified":
            report.unverified_evidence_ids.append(ev_id)

        if prod_name not in {"", "Not specified"} and doc_ver != "unknown":
            versions_by_product.setdefault(prod_name, set()).add(doc_ver)

        # Check for missing-info markers inside retrieved excerpt
        lower_ex = excerpt.lower()
        for marker in MISSING_INFO_MARKERS:
            if marker in lower_ex:
                report.missing_information.append(
                    f"{ev.document_title} (p.{ev.page_number}) contains unresolved placeholder '{marker}'."
                )
                break

    if len(observed_jurisdictions) > 1 and not target_jurisdiction:
        msg = f"Multiple jurisdictions retrieved ({', '.join(sorted(observed_jurisdictions))}); verify jurisdictional applicability."
        report.jurisdiction_mismatches.append(msg)
        report.limitations.append(msg)

    for prod, vers in versions_by_product.items():
        if len(vers) > 1 and not is_version_comparison:
            msg = f"Incompatible or multiple document versions retrieved for '{prod}': {', '.join(sorted(vers))}."
            report.incompatible_versions.append(msg)
            report.limitations.append(msg)

    if target_version and report.valid_evidence:
        matching_ver = [e for e in report.valid_evidence if e.document_version == target_version]
        if not matching_ver:
            report.limitations.append(
                f"No retrieved evidence explicitly carries requested document version '{target_version}'."
            )

    if report.unverified_evidence_ids:
        report.limitations.append(
            f"{len(report.unverified_evidence_ids)} retrieved evidence item(s) come from unverified documents ({', '.join(report.unverified_evidence_ids[:5])}) and cannot be treated as authoritative policy facts."
        )

    return report


def detect_passage_conflicts(
    evidence_list: list[RetrievedEvidence],
    db_path: str | None = None,
    is_version_comparison: bool = False,
) -> list[ConflictingEvidenceRecord]:
    """Detect conflicts or explicit version differences across retrieved evidence passages."""
    conflicts: list[ConflictingEvidenceRecord] = []
    seen_pair_topics: set[tuple[str, str, str]] = set()
    version_comparison_note = (
        "Explicit multi-version comparison requested: differences represent updates across requested versions "
        "rather than an unresolved contradiction."
    )

    # Check if an explicit precedence rule exists in any verified/official excerpt
    precedence_rule: str | None = None
    for ev in evidence_list:
        if "prevail over brochure" in ev.original_excerpt.lower() and (
            ev.verification_status == "verified" or ev.data_origin == "real_official"
        ):
            precedence_rule = (
                f"Explicit precedence statement in {ev.document_title} (p.{ev.page_number}): "
                "Policy wordings prevail over brochure summaries."
            )
            break

    # 1. Pairwise passage checks across distinct documents
    for i in range(len(evidence_list)):
        for j in range(i + 1, len(evidence_list)):
            a = evidence_list[i]
            b = evidence_list[j]
            if a.document_id == b.document_id:
                continue

            # Do not cross-compare unrelated products unless one is regulatory
            is_reg_pair = any(
                "regulatory" in t.lower() or "irdai" in t.lower()
                for t in (a.document_type, b.document_type)
            )
            prod_a = a.product_name.strip().lower()
            prod_b = b.product_name.strip().lower()
            unspecified = {"", "not specified"}
            if not is_reg_pair and (
                (prod_a not in unspecified and prod_b not in unspecified and prod_a != prod_b)
                or ((prod_a in unspecified) != (prod_b in unspecified))
            ):
                continue

            pair_findings = _evaluate_passage_pair(a, b)
            for is_confirmed, prov_topic, _shared, diff_desc in pair_findings:
                pair_topic_key = tuple(sorted([a.evidence_id, b.evidence_id])) + (prov_topic or "__general__",)
                if pair_topic_key in seen_pair_topics:
                    continue

                # Determine conflict type & classification
                types = {a.document_type, b.document_type}
                if DocumentClassificationType.PRODUCT_BROCHURES.value in types and (
                    DocumentClassificationType.POLICY_WORDINGS.value in types
                ):
                    ctype = "policy_vs_brochure"
                    rule = precedence_rule
                    human_req = precedence_rule is None
                    classification = (
                        ConflictClassification.PRECEDENCE_RULE.value
                        if precedence_rule
                        else (
                            ConflictClassification.CONFIRMED_CONFLICT.value
                            if is_confirmed
                            else ConflictClassification.POTENTIAL_CONFLICT.value
                        )
                    )
                elif DocumentClassificationType.CUSTOMER_INFO_SHEET.value in types:
                    ctype = "policy_vs_cis"
                    rule = None
                    human_req = True
                    classification = (
                        ConflictClassification.CONFIRMED_CONFLICT.value
                        if is_confirmed
                        else ConflictClassification.POTENTIAL_CONFLICT.value
                    )
                elif (
                    a.product_name == b.product_name
                    and a.document_version != b.document_version
                    and a.document_version != "unknown"
                    and b.document_version != "unknown"
                ):
                    ctype = "version_mismatch"
                    if is_version_comparison and is_confirmed:
                        classification = ConflictClassification.VERSION_COMPARISON.value
                        rule = version_comparison_note
                        human_req = False
                    elif is_confirmed:
                        classification = ConflictClassification.CONFIRMED_CONFLICT.value
                        rule = None
                        human_req = True
                    else:
                        classification = ConflictClassification.POTENTIAL_CONFLICT.value
                        rule = None
                        human_req = True
                else:
                    ctype = "clause_contradiction"
                    rule = None
                    human_req = True
                    classification = (
                        ConflictClassification.CONFIRMED_CONFLICT.value
                        if is_confirmed
                        else ConflictClassification.POTENTIAL_CONFLICT.value
                    )

                seen_pair_topics.add(pair_topic_key)
                prefix = "Version comparison" if classification == ConflictClassification.VERSION_COMPARISON.value else ""
                summary_text = (
                    f"{prefix + ': ' if prefix else ''}{a.document_title} ({a.document_version}) vs "
                    f"{b.document_title} ({b.document_version}): {diff_desc}"
                )
                conflicts.append(
                    ConflictingEvidenceRecord(
                        conflict_id=str(uuid.uuid4()),
                        conflict_type=ctype,
                        conflict_classification=classification,
                        provision_topic=prov_topic,
                        summary=summary_text,
                        passage_a={
                            "evidence_id": a.evidence_id,
                            "document_id": a.document_id,
                            "document_title": a.document_title,
                            "document_type": a.document_type,
                            "document_version": a.document_version,
                            "page_number": a.page_number,
                            "excerpt": a.original_excerpt,
                        },
                        passage_b={
                            "evidence_id": b.evidence_id,
                            "document_id": b.document_id,
                            "document_title": b.document_title,
                            "document_type": b.document_type,
                            "document_version": b.document_version,
                            "page_number": b.page_number,
                            "excerpt": b.original_excerpt,
                        },
                        precedence_rule=rule,
                        human_review_required=human_req,
                    )
                )

    # 2. Also surface any persisted DB conflicts involving retrieved documents (if not already captured)
    if evidence_list:
        doc_ids = {ev.document_id for ev in evidence_list}
        try:
            with db_session(db_path) as conn:
                rows = conn.execute("SELECT * FROM knowledge_conflicts").fetchall()
            for r in rows:
                if r["document_a_id"] in doc_ids and (
                    r["document_b_id"] in doc_ids or r["document_b_id"] is None
                ):
                    if not any(r["summary"] in c.summary for c in conflicts):
                        if r["conflict_type"] == "policy_vs_brochure" and precedence_rule:
                            db_rule = precedence_rule
                            db_cls = ConflictClassification.PRECEDENCE_RULE.value
                            db_human = False
                        elif r["conflict_type"] == "version_mismatch" and is_version_comparison:
                            db_rule = version_comparison_note
                            db_cls = ConflictClassification.VERSION_COMPARISON.value
                            db_human = False
                        else:
                            db_rule = None
                            db_cls = ConflictClassification.CONFIRMED_CONFLICT.value
                            db_human = True
                        conflicts.append(
                            ConflictingEvidenceRecord(
                                conflict_id=r["conflict_id"],
                                conflict_type=r["conflict_type"],
                                conflict_classification=db_cls,
                                summary=r["summary"],
                                passage_a={"document_id": r["document_a_id"], "excerpt": r["evidence_a"]},
                                passage_b={"document_id": r["document_b_id"], "excerpt": r["evidence_b"]},
                                precedence_rule=db_rule,
                                human_review_required=db_human,
                            )
                        )
        except Exception:
            pass

    return conflicts


def classify_document_relationships(
    evidence_list: list[RetrievedEvidence],
    conflicts: list[ConflictingEvidenceRecord] | None = None,
) -> list[dict[str, Any]]:
    """Identify distinct co-retrieved documents that are related/complementary rather than conflicting."""
    conflict_doc_ids: set[str] = set()
    for c in conflicts or []:
        if c.passage_a.get("document_id"):
            conflict_doc_ids.add(str(c.passage_a["document_id"]))
        if c.passage_b.get("document_id"):
            conflict_doc_ids.add(str(c.passage_b["document_id"]))

    unique_docs: dict[str, RetrievedEvidence] = {}
    for ev in evidence_list:
        unique_docs.setdefault(ev.document_id, ev)

    if len(unique_docs) < 2:
        return []

    related: list[dict[str, Any]] = []
    for doc_id, ev in unique_docs.items():
        if doc_id in conflict_doc_ids:
            continue
        relationship = (
            "complementary_statutory_document"
            if _is_statutory_doc(ev.document_type)
            else "related_supporting_document"
        )
        related.append(
            {
                "document_id": ev.document_id,
                "document_title": ev.document_title,
                "filename": ev.filename,
                "document_type": ev.document_type,
                "document_version": ev.document_version,
                "classification": ConflictClassification.RELATED_DOCUMENTS.value,
                "relationship": relationship,
            }
        )
    return related


def verify_claims_against_evidence(
    claims_llm: list[GroundedClaimLLM],
    evidence_list: list[RetrievedEvidence],
    target_product: str | None = None,
    target_version: str | None = None,
    is_version_comparison: bool = False,
    conflicts: list[ConflictingEvidenceRecord] | None = None,
) -> list[GroundedClaim]:
    """Independently verify every LLM claim against validated retrieved excerpts and provenance."""
    ev_map = {ev.evidence_id: ev for ev in evidence_list}
    unresolved_classifications = {
        ConflictClassification.CONFIRMED_CONFLICT.value,
        ConflictClassification.POTENTIAL_CONFLICT.value,
        ConflictClassification.PRECEDENCE_RULE.value,
    }
    conflict_doc_ids = set()
    for c in conflicts or []:
        if c.conflict_classification not in unresolved_classifications:
            continue
        if c.passage_a.get("document_id"):
            conflict_doc_ids.add(c.passage_a["document_id"])
        if c.passage_b.get("document_id"):
            conflict_doc_ids.add(c.passage_b["document_id"])

    verified_claims: list[GroundedClaim] = []

    for c in claims_llm:
        cited_ids = list(dict.fromkeys(c.supporting_evidence_ids))

        # Special handling for explicit insufficiency claims when no evidence exists
        if c.claim_type == "insufficient_evidence" and not cited_ids:
            verified_claims.append(
                GroundedClaim(
                    claim_id=c.claim_id,
                    claim_text=c.claim_text,
                    claim_type=c.claim_type,
                    supporting_evidence_ids=[],
                    confidence=c.confidence,
                    verification_status=ClaimVerificationStatus.INSUFFICIENT_EVIDENCE,
                    verification_notes="Claim explicitly states evidence is insufficient.",
                )
            )
            continue

        if not cited_ids:
            verified_claims.append(
                GroundedClaim(
                    claim_id=c.claim_id,
                    claim_text=c.claim_text,
                    claim_type=c.claim_type,
                    supporting_evidence_ids=[],
                    confidence=c.confidence,
                    verification_status=ClaimVerificationStatus.UNSUPPORTED_CLAIM,
                    verification_notes="Rejected: claim cites zero evidence IDs.",
                )
            )
            continue

        missing_ids = [eid for eid in cited_ids if eid not in ev_map]
        if missing_ids:
            verified_claims.append(
                GroundedClaim(
                    claim_id=c.claim_id,
                    claim_text=c.claim_text,
                    claim_type=c.claim_type,
                    supporting_evidence_ids=cited_ids,
                    confidence=c.confidence,
                    verification_status=ClaimVerificationStatus.UNSUPPORTED_CLAIM,
                    verification_notes=f"Rejected: nonexistent evidence ID(s) cited: {', '.join(missing_ids)}.",
                )
            )
            continue

        cited_evs = [ev_map[eid] for eid in cited_ids]

        # Product appropriateness check
        if target_product:
            if not any(ev.product_name.lower() == target_product.lower() for ev in cited_evs):
                verified_claims.append(
                    GroundedClaim(
                        claim_id=c.claim_id,
                        claim_text=c.claim_text,
                        claim_type=c.claim_type,
                        supporting_evidence_ids=cited_ids,
                        confidence=c.confidence,
                        verification_status=ClaimVerificationStatus.UNSUPPORTED_CLAIM,
                        verification_notes=f"Rejected: cited evidence does not match requested product '{target_product}'.",
                    )
                )
                continue

        # Version appropriateness check
        if target_version and not is_version_comparison:
            wrong_ver = [
                ev.document_version
                for ev in cited_evs
                if ev.document_version not in {"unknown", target_version}
            ]
            if wrong_ver:
                verified_claims.append(
                    GroundedClaim(
                        claim_id=c.claim_id,
                        claim_text=c.claim_text,
                        claim_type=c.claim_type,
                        supporting_evidence_ids=cited_ids,
                        confidence=c.confidence,
                        verification_status=ClaimVerificationStatus.UNSUPPORTED_CLAIM,
                        verification_notes=(
                            f"Rejected: cited evidence version ({', '.join(wrong_ver)}) "
                            f"does not match requested version '{target_version}'."
                        ),
                    )
                )
                continue

        combined_excerpt = " ".join(ev.original_excerpt for ev in cited_evs)
        excerpt_nums = _normalize_number_tokens(combined_excerpt)
        claim_nums = _normalize_number_tokens(c.claim_text)

        # Strip explicit version numbers like "1.0", "2.0" or section numbers like "2.1" if matched in metadata/version
        meta_nums = _normalize_number_tokens(
            " ".join(
                f"{ev.document_version.lstrip('vV')} {ev.section} p.{ev.page_number}"
                for ev in cited_evs
            )
        )
        allowed_nums = excerpt_nums | meta_nums

        if c.claim_type not in {"insufficient_evidence", "conflict_notice"}:
            ungrounded_nums = {n for n in claim_nums if n not in allowed_nums}
            if ungrounded_nums:
                verified_claims.append(
                    GroundedClaim(
                        claim_id=c.claim_id,
                        claim_text=c.claim_text,
                        claim_type=c.claim_type,
                        supporting_evidence_ids=cited_ids,
                        confidence=c.confidence,
                        verification_status=ClaimVerificationStatus.UNSUPPORTED_CLAIM,
                        verification_notes=(
                            f"Rejected: claim asserts numeric value(s) {sorted(ungrounded_nums)} "
                            "not present in cited source excerpts."
                        ),
                    )
                )
                continue

        # Polarity check (prevent claiming 'covered' when excerpt says 'excluded' without exception framing)
        claim_l = c.claim_text.lower()
        excerpt_l = combined_excerpt.lower()
        claim_asserts_covered = bool(
            re.search(r"\b(is covered|are covered|covered without|fully covered)\b", claim_l)
        ) and not any(w in claim_l for w in ("excluded", "not covered", "unless", "except", "conflict"))
        excerpt_is_excluded = bool(
            re.search(r"\b(excluded|not covered|permanently excluded)\b", excerpt_l)
        )
        if claim_asserts_covered and excerpt_is_excluded:
            verified_claims.append(
                GroundedClaim(
                    claim_id=c.claim_id,
                    claim_text=c.claim_text,
                    claim_type=c.claim_type,
                    supporting_evidence_ids=cited_ids,
                    confidence=c.confidence,
                    verification_status=ClaimVerificationStatus.UNSUPPORTED_CLAIM,
                    verification_notes="Rejected: claim asserts positive coverage where cited excerpt states an exclusion.",
                )
            )
            continue

        # Conservative propositional content overlap check (multi-token grounding)
        claim_tokens = _extract_content_tokens(c.claim_text)
        excerpt_tokens = _extract_content_tokens(combined_excerpt) | _extract_content_tokens(
            " ".join(f"{ev.product_name} {ev.document_title}" for ev in cited_evs)
        )
        overlap = claim_tokens & excerpt_tokens
        overlap_ratio = len(overlap) / max(1, min(len(claim_tokens), 10))

        if c.claim_type not in {"insufficient_evidence"} and (len(overlap) < 2 or overlap_ratio < 0.30):
            verified_claims.append(
                GroundedClaim(
                    claim_id=c.claim_id,
                    claim_text=c.claim_text,
                    claim_type=c.claim_type,
                    supporting_evidence_ids=cited_ids,
                    confidence=c.confidence,
                    verification_status=ClaimVerificationStatus.UNSUPPORTED_CLAIM,
                    verification_notes="Rejected: insufficient propositional alignment with cited source excerpts.",
                )
            )
            continue

        # Check whether cited evidence comes from unverified documents or conflicting documents
        any_unverified = any(ev.verification_status != "verified" for ev in cited_evs)
        touches_conflict = any(ev.document_id in conflict_doc_ids for ev in cited_evs)

        if any_unverified:
            status = ClaimVerificationStatus.UNVERIFIED_SOURCE
            note = "Excerpt matches claim, but cited source document is unverified; human review required before treating as authoritative."
        elif touches_conflict and c.claim_type == "conflict_notice":
            status = ClaimVerificationStatus.CONFLICTING
            note = "Explicitly reports detected conflict across retrieved evidence."
        elif touches_conflict:
            status = ClaimVerificationStatus.CONFLICTING
            note = "Grounded in cited excerpt, which participates in a detected conflict across retrieved documents."
        else:
            status = ClaimVerificationStatus.VERIFIED_GROUNDED
            note = "Claim numbers, polarity, metadata, and excerpt alignment verified against source evidence."

        verified_claims.append(
            GroundedClaim(
                claim_id=c.claim_id,
                claim_text=c.claim_text,
                claim_type=c.claim_type,
                supporting_evidence_ids=cited_ids,
                confidence=c.confidence,
                verification_status=status,
                verification_notes=note,
            )
        )

    return verified_claims
