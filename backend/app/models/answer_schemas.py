"""Strict Pydantic schemas for evidence-grounded answer generation and claim verification."""

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class ClaimVerificationStatus(str, Enum):
    VERIFIED_GROUNDED = "verified_grounded"
    UNVERIFIED_SOURCE = "unverified_source"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    CONFLICTING = "conflicting"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class AnswerOverallStatus(str, Enum):
    GROUNDED = "grounded"
    GROUNDED_WITH_WARNINGS = "grounded_with_warnings"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    UNVERIFIED_EVIDENCE = "unverified_evidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ConflictClassification(str, Enum):
    RELATED_DOCUMENTS = "related_documents"
    VERSION_COMPARISON = "version_comparison"
    POTENTIAL_CONFLICT = "potential_conflict"
    CONFIRMED_CONFLICT = "confirmed_conflict"
    PRECEDENCE_RULE = "precedence_rule"


class RetrievedEvidence(BaseModel):
    """Validated, provenance-preserving evidence chunk passed to generation and API callers."""

    evidence_id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    document_title: str = Field(..., min_length=1)
    insurer: str
    product_name: str
    product_uin: str | None = None
    document_version: str
    document_type: str
    jurisdiction: str
    page_number: int = Field(..., ge=1)
    section: str
    original_excerpt: str = Field(..., min_length=1)
    retrieval_rank: int = Field(..., ge=1)
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    verification_status: str
    data_origin: str
    chunk_id: str | None = None
    filename: str | None = None


class GroundedClaimLLM(BaseModel):
    """Structured claim emitted by Gemini prior to independent verification."""

    claim_id: str = Field(..., min_length=1)
    claim_text: str = Field(..., min_length=5)
    claim_type: str = Field(
        default="factual_policy",
        description="factual_policy, exclusion, eligibility, waiting_period, coverage_limit, regulatory, conflict_notice, or insufficient_evidence",
    )
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class GroundedAnswerLLM(BaseModel):
    """Structured answer payload produced by Gemini before independent claim verification."""

    answer_summary: str = Field(..., min_length=5)
    claims: list[GroundedClaimLLM] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False


class GroundedClaim(BaseModel):
    """Verified claim returned to API consumers."""

    claim_id: str
    claim_text: str
    claim_type: str
    supporting_evidence_ids: list[str]
    confidence: float = Field(..., ge=0.0, le=1.0)
    verification_status: ClaimVerificationStatus
    verification_notes: str = ""


class ConflictingEvidenceRecord(BaseModel):
    conflict_id: str
    conflict_type: str
    conflict_classification: str = ConflictClassification.CONFIRMED_CONFLICT.value
    provision_topic: str | None = None
    summary: str
    passage_a: dict[str, Any]
    passage_b: dict[str, Any]
    precedence_rule: str | None = None
    human_review_required: bool = True


class GroundedAnswer(BaseModel):
    """Complete evidence-grounded response with claim verification, conflicts, and limitations."""

    answer_id: str | None = None
    question: str
    answer_summary: str
    claims: list[GroundedClaim] = Field(default_factory=list)
    supporting_evidence: list[RetrievedEvidence] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_evidence: list[ConflictingEvidenceRecord] = Field(default_factory=list)
    related_documents: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    overall_status: AnswerOverallStatus
    execution_log: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str | None = None


class AnswerQuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    insurer: str | None = Field(default=None, max_length=120)
    product: str | None = Field(default=None, max_length=160)
    product_uin: str | None = Field(default=None, max_length=64)
    document_version: str | None = Field(default=None, max_length=32)
    jurisdiction: str | None = Field(default=None, max_length=64)
    document_type: str | None = Field(default=None, max_length=80)
    data_origin: str | None = Field(default=None, max_length=32)
    include_brochures: bool = False
    top_k: int = Field(default=5, ge=1, le=15)
