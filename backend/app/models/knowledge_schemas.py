"""Pydantic schemas for official source registry, document classification, structured insurance knowledge, and evaluation."""

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class DocumentClassificationType(str, Enum):
    REGULATORY_LEGISLATION = "Regulatory legislation"
    IRDAI_REGULATIONS = "IRDAI regulations"
    IRDAI_CIRCULARS = "IRDAI circulars"
    POLICY_WORDINGS = "Insurance policy wordings"
    CUSTOMER_INFO_SHEET = "Customer Information Sheets"
    PRODUCT_BROCHURES = "Product brochures"
    POLICY_SCHEDULES = "Policy schedules"
    CLAIMS_FORMS = "Claims forms"
    ANNUAL_REPORTS = "Annual reports"
    INDUSTRY_STATISTICS = "Industry statistics"
    OTHER_SUPPORTING = "Other supporting material"


class DataOrigin(str, Enum):
    REAL_OFFICIAL = "real_official"
    USER_UPLOAD = "user_upload"
    SYNTHETIC = "synthetic"


class VerificationStatus(str, Enum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    REJECTED = "rejected"


class RegulatoryCheckClassification(str, Enum):
    CONFORMANT = "Conformant"
    VIOLATION_CONFIRMED = "Violation confirmed"
    POTENTIAL_CONCERN = "Potential concern"
    REQUIRES_VERIFICATION = "Requires verification"
    INSUFFICIENT_EVIDENCE = "Insufficient evidence"


class SourceCreateRequest(BaseModel):
    source_name: str = Field(..., min_length=3, max_length=200)
    source_url: str = Field(..., min_length=10, max_length=1000)
    source_type: str = Field(default="insurer_policy")
    jurisdiction: str = Field(default="India")
    insurer_name: str | None = None
    product_category: str | None = None
    retrieval_method: str = Field(default="html_discovery")
    terms_or_license_notes: str = Field(default="")


class SourceRecord(BaseModel):
    source_id: str
    source_name: str
    source_url: str
    source_domain: str
    source_type: str
    jurisdiction: str
    insurer_name: str | None = None
    product_category: str | None = None
    retrieval_method: str
    last_checked_at: str | None = None
    status: str
    terms_or_license_notes: str
    created_at: str
    updated_at: str


class ManualURLImportRequest(BaseModel):
    document_url: str = Field(..., min_length=10, max_length=1500)
    title: str | None = None
    insurer_name: str | None = None
    product_name: str | None = None
    product_uin: str | None = None
    document_version: str = Field(default="unknown")
    jurisdiction: str = Field(default="India")


class ClassificationOverrideRequest(BaseModel):
    document_type: DocumentClassificationType
    explanation: str = Field(default="Human classification review", max_length=500)
    reviewer: str = Field(default="Insurance Analyst", min_length=2, max_length=100)


class KnowledgeVerifyRequest(BaseModel):
    record_type: str = Field(..., description="requirement, coverage, exclusion, regulation, or document")
    status: VerificationStatus
    reviewer: str = Field(default="Insurance Analyst", min_length=2, max_length=100)
    notes: str = Field(default="", max_length=1000)


class KnowledgeRequirementLLM(BaseModel):
    requirement_id: str
    requirement_text: str
    requirement_category: str
    requirement_type: str = Field(default="business_rule")
    applicable_conditions: str | None = None
    mandatory_or_optional: str = Field(default="mandatory")
    source_page: int = Field(..., ge=1)
    source_section: str | None = None
    exact_source_excerpt: str
    effective_date: str | None = None
    extraction_confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class CoverageItemLLM(BaseModel):
    coverage_name: str
    description: str
    coverage_limit: str | None = None
    sub_limit: str | None = None
    eligibility_conditions: str | None = None
    waiting_period: str | None = None
    applicable_exceptions: str | None = None
    source_page: int = Field(..., ge=1)
    source_section: str | None = None
    source_reference: str


class ExclusionItemLLM(BaseModel):
    exclusion_name: str
    exclusion_description: str
    exclusion_scope: str = Field(default="unspecified", description="standard, product_specific, or unspecified")
    applicability_conditions: str | None = None
    waiver_or_add_on_information: str | None = None
    source_page: int = Field(..., ge=1)
    source_section: str | None = None
    source_reference: str


class PolicyConditionsLLM(BaseModel):
    conditions_before_policy_issuance: str | None = None
    conditions_during_policy_period: str | None = None
    conditions_at_claim_time: str | None = None
    renewal_conditions: str | None = None
    cancellation_conditions: str | None = None
    grievance_conditions: str | None = None
    source_page: int = Field(default=1, ge=1)
    source_reference: str = Field(default="Not specified")


class RegulatoryObligationLLM(BaseModel):
    regulation_name: str
    section_or_regulation_number: str | None = None
    obligation: str
    regulated_entity: str | None = None
    applicability: str | None = None
    publication_date: str | None = None
    effective_date: str | None = None
    source_page: int = Field(..., ge=1)
    source_reference: str


class StructuredInsuranceKnowledgeBatch(BaseModel):
    """Comprehensive structured extraction output validated by Pydantic."""

    requirements: list[KnowledgeRequirementLLM] = Field(default_factory=list)
    coverages: list[CoverageItemLLM] = Field(default_factory=list)
    exclusions: list[ExclusionItemLLM] = Field(default_factory=list)
    policy_conditions: list[PolicyConditionsLLM] = Field(default_factory=list)
    regulatory_obligations: list[RegulatoryObligationLLM] = Field(default_factory=list)
    detected_product_name: str | None = None
    detected_product_uin: str | None = None
    detected_insurer_name: str | None = None
    detected_document_version: str | None = None
    detected_publication_date: str | None = None
    detected_effective_from: str | None = None


class KnowledgeDocumentResponse(BaseModel):
    document_id: str
    source_id: str | None = None
    title: str
    filename: str
    original_url: str | None = None
    checksum: str
    file_size: int
    page_count: int
    document_type: str
    classification_confidence: float
    classification_explanation: str
    classification_verified: bool
    jurisdiction: str
    insurer_name: str
    product_name: str
    product_uin: str | None = None
    effective_from: str
    effective_to: str
    publication_date: str
    retrieved_at: str
    document_version: str
    verification_status: str
    processing_status: str
    data_origin: str
    rag_collection: str | None = None
    chunk_count: int
    error_message: str | None = None
    created_at: str
    updated_at: str


class PaginatedResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int
    limit: int
    offset: int
