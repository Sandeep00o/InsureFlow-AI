"""Insurance document classification and provenance metadata extraction."""

from dataclasses import dataclass
import re

from backend.app.models.knowledge_schemas import DocumentClassificationType


@dataclass
class ClassificationResult:
    document_type: str
    confidence: float
    explanation: str
    rag_collection: str
    insurer_name: str
    product_name: str
    product_uin: str | None
    publication_date: str
    effective_from: str
    document_version: str


COLLECTION_BY_TYPE: dict[str, str] = {
    DocumentClassificationType.REGULATORY_LEGISLATION.value: "regulatory_knowledge",
    DocumentClassificationType.IRDAI_REGULATIONS.value: "regulatory_knowledge",
    DocumentClassificationType.IRDAI_CIRCULARS.value: "regulatory_knowledge",
    DocumentClassificationType.POLICY_WORDINGS.value: "policy_wordings",
    DocumentClassificationType.CUSTOMER_INFO_SHEET.value: "customer_information_sheets",
    DocumentClassificationType.PRODUCT_BROCHURES.value: "policy_wordings",
    DocumentClassificationType.POLICY_SCHEDULES.value: "policy_wordings",
    DocumentClassificationType.CLAIMS_FORMS.value: "insurance_requirements",
    DocumentClassificationType.ANNUAL_REPORTS.value: "industry_statistics",
    DocumentClassificationType.INDUSTRY_STATISTICS.value: "industry_statistics",
    DocumentClassificationType.OTHER_SUPPORTING.value: "supporting_material",
}


def map_document_type_to_collection(document_type: str) -> str:
    """Map classification label to one of the ChromaDB RAG collections."""
    return COLLECTION_BY_TYPE.get(document_type, "supporting_material")


def _strip_urls(text: str) -> str:
    """Remove HTTP/HTTPS URLs so URL path slugs (e.g. '/policy-wordings/') do not skew classification."""
    if not text:
        return ""
    return re.sub(r"https?://\S+", " ", text, flags=re.IGNORECASE)


def _is_product_directory(
    filename: str,
    title: str,
    clean_text: str,
    raw_text: str,
) -> tuple[bool, list[str]]:
    """Detect product index/directory tables linking to policy documents rather than containing operative clauses."""
    combined_clean = f"{filename} {title} {clean_text[:6000]}".lower()
    url_count = len(re.findall(r"https?://", raw_text[:8000], flags=re.IGNORECASE))

    directory_markers = (
        "sr. no.",
        "name of the product",
        "name of product variant",
        "link to policy wordings",
        "previous versions of policy wordings",
        "revised product list",
        "revisedproductlist",
        "prospectus",
    )
    matched = [m for m in directory_markers if m in combined_clean]

    operative_markers = (
        "preamble",
        "section 1 - preface",
        "section 1 – preface",
        "permanent exclusions",
        "operative clause",
        "waiting period",
        "in-patient hospitalization",
        "we will provide insurance",
    )
    operative_hits = sum(1 for m in operative_markers if m in combined_clean)

    # A product directory has multiple tabular/index markers and embedded URLs without operative policy clauses
    is_dir = (len(matched) >= 2 and url_count >= 2 and operative_hits == 0) or (
        len(matched) >= 3 and operative_hits <= 1
    )
    return is_dir, matched


def _extract_uin(text: str) -> str | None:
    """Extract Indian IRDAI UIN (e.g., HDFHLIA2762V022627 or SYNHLIP26001V012526) if explicitly present."""
    # Match explicit UIN label possibly separated by product name (e.g. 'UIN: Optima Wellbeing (Add-on) - HDFHLIA2762V022627')
    for line in text[:4000].splitlines():
        if "uin" in line.lower():
            m_line = re.search(r"\b([A-Z]{4,8}\d{3,6}[VP]\d{4,8})\b", line)
            if m_line:
                return m_line.group(1).upper()

    match = re.search(r"\bUIN\s*[:\-\[\(]?\s*([A-Z]{4,8}\d{3,}[A-Z0-9]{2,})\b", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Standard IRDAI UIN format: 5-8 uppercase letters, 3-6 digits, V/P, 4-8 digits
    match2 = re.search(r"\b([A-Z]{5,8}\d{3,6}[VP]\d{4,8})\b", text)
    if match2:
        return match2.group(1).upper()
    return None


def _extract_verified_date(text: str, label_patterns: tuple[str, ...]) -> str:
    """Extract an explicitly labeled date (never guessing or fabricating)."""
    for label in label_patterns:
        pattern = (
            rf"{label}\s*[:\-]?\s*"
            r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})"
        )
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return "unknown"


def _extract_version(text: str, filename: str) -> str:
    m = re.search(
        r"\b(?:Version|Ver\.?|V)\s*[:\-]?\s*(\d+(?:\.\d+)*)\b",
        f"{filename} {text[:2500]}",
        re.IGNORECASE,
    )
    if m:
        return f"v{m.group(1)}"
    return "unknown"


def classify_document(
    filename: str,
    title: str,
    full_text: str,
    source_type: str | None = None,
    default_insurer: str | None = None,
) -> ClassificationResult:
    """Deterministically classify an insurance document and extract verifiable metadata."""
    # Strip URLs before checking classification keywords so URL paths never cause misclassification
    clean_text = _strip_urls(full_text)
    head = f"{filename} {title} {clean_text[:6000]}".lower()
    snippet = full_text[:8000]

    # Insurer detection (runs early so directories also preserve insurer attribution)
    insurer = default_insurer or "Unknown"
    if "hdfc ergo" in f"{head} {full_text[:3000].lower()}":
        insurer = "HDFC ERGO General Insurance"
    elif "irdai" in head or "insurance regulatory and development authority" in head:
        insurer = "IRDAI (Regulator)"
    elif "department of financial services" in head or "ministry of finance" in head:
        insurer = "Government of India (DFS)"

    uin = _extract_uin(snippet)
    pub_date = _extract_verified_date(snippet, ("Publication Date", "Published On", "Date of Issue", "Dated"))
    eff_from = _extract_verified_date(snippet, ("Effective From", "Effective Date", "W\\.e\\.f\\.?", "Commencement Date"))
    version = _extract_version(snippet, filename)

    # Check structural directory / index table BEFORE policy wording keyword rules
    is_directory, dir_markers = _is_product_directory(filename, title, clean_text, full_text)
    if is_directory:
        product_name = title.strip()[:100] if title and len(title.strip()) >= 4 else "Product Directory"
        return ClassificationResult(
            document_type=DocumentClassificationType.OTHER_SUPPORTING.value,
            confidence=0.93,
            explanation=(
                f"Identified product directory/index table ({', '.join(dir_markers[:4])}); "
                "classified as Other supporting material rather than operative policy wordings."
            ),
            rag_collection=map_document_type_to_collection(
                DocumentClassificationType.OTHER_SUPPORTING.value
            ),
            insurer_name=insurer,
            product_name=product_name,
            product_uin=uin,
            publication_date=pub_date,
            effective_from=eff_from,
            document_version=version,
        )

    rules: list[tuple[str, tuple[str, ...], float]] = [
        (
            DocumentClassificationType.CUSTOMER_INFO_SHEET.value,
            ("customer information sheet", "cis ", "key features of the policy", "basic information"),
            0.92,
        ),
        (
            DocumentClassificationType.IRDAI_CIRCULARS.value,
            ("circular", "ref: irdai", "irdai/"),
            0.89,
        ),
        (
            DocumentClassificationType.IRDAI_REGULATIONS.value,
            ("irdai (protection of policyholders", "irdai regulation", "insurance regulatory and development authority of india ("),
            0.90,
        ),
        (
            DocumentClassificationType.REGULATORY_LEGISLATION.value,
            ("the insurance act, 1938", "insurance act, 1938", "irdai act, 1999", "be it enacted by parliament", "gazette of india", "act no."),
            0.91,
        ),
        (
            DocumentClassificationType.INDUSTRY_STATISTICS.value,
            ("handbook on indian insurance statistics", "indian insurance statistics", "statistical table", "gross direct premium", "incurred claims ratio"),
            0.92,
        ),
        (
            DocumentClassificationType.ANNUAL_REPORTS.value,
            ("annual report", "board of directors", "financial highlights", "chairman's message"),
            0.86,
        ),
        (
            DocumentClassificationType.CLAIMS_FORMS.value,
            ("claim form", "reimbursement claim", "declaration by the insured", "hospitalization claim form"),
            0.87,
        ),
        (
            DocumentClassificationType.POLICY_SCHEDULES.value,
            ("policy schedule", "schedule of benefits", "policy number:", "sum insured opted"),
            0.84,
        ),
        (
            DocumentClassificationType.PRODUCT_BROCHURES.value,
            ("brochure", "salient features", "why buy this plan", "product leaflet"),
            0.83,
        ),
        (
            DocumentClassificationType.POLICY_WORDINGS.value,
            ("policy wording", "policy wordings", "section ", "waiting period", "permanent exclusions", "standard terms and conditions", "definitions", "operative clause", "preamble"),
            0.88,
        ),
    ]

    best_type = DocumentClassificationType.OTHER_SUPPORTING.value
    best_conf = 0.55
    matched_terms: list[str] = []

    for doc_type, keywords, base_conf in rules:
        hits = [kw for kw in keywords if kw in head]
        if hits:
            score = min(0.98, base_conf + 0.02 * (len(hits) - 1))
            if source_type == "regulatory" and doc_type in {
                DocumentClassificationType.REGULATORY_LEGISLATION.value,
                DocumentClassificationType.IRDAI_REGULATIONS.value,
                DocumentClassificationType.IRDAI_CIRCULARS.value,
            }:
                score = min(0.99, score + 0.03)
            if len(hits) > len(matched_terms) or (len(hits) == len(matched_terms) and score > best_conf):
                best_type = doc_type
                best_conf = score
                matched_terms = hits

    if matched_terms:
        explanation = f"Matched domain indicators for '{best_type}': {', '.join(matched_terms[:4])}."
    else:
        explanation = "No specialized policy or regulatory markers detected; assigned Other supporting material."

    product_name = "Not specified"
    prod_match = re.search(
        r"(?:Product Name|Plan Name|Policy Name)\s*[:\-]\s*([^\n]{3,80})",
        snippet,
        re.IGNORECASE,
    )
    if prod_match:
        product_name = prod_match.group(1).strip()
    elif title and len(title.strip()) >= 4 and best_type in {
        DocumentClassificationType.POLICY_WORDINGS.value,
        DocumentClassificationType.CUSTOMER_INFO_SHEET.value,
        DocumentClassificationType.PRODUCT_BROCHURES.value,
    }:
        product_name = title.strip()[:100]

    return ClassificationResult(
        document_type=best_type,
        confidence=round(best_conf, 2),
        explanation=explanation,
        rag_collection=map_document_type_to_collection(best_type),
        insurer_name=insurer,
        product_name=product_name,
        product_uin=uin,
        publication_date=pub_date,
        effective_from=eff_from,
        document_version=version,
    )
