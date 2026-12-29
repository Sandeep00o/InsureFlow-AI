"""Pydantic data models for API requests, responses, and structured LLM outputs."""

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, field_validator


class RequirementCategory(str, Enum):
    POLICY_ELIGIBILITY = "Policy eligibility"
    PREMIUM_CALCULATION = "Premium calculation"
    COVERAGE = "Coverage"
    CLAIMS = "Claims"
    RENEWALS = "Renewals"
    EXCLUSIONS = "Exclusions"
    COMPLIANCE = "Compliance"
    CUSTOMER_INFO = "Customer information"
    OTHER = "Other"


class BusinessPriority(str, Enum):
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class ValidationStatus(str, Enum):
    VALID = "valid"
    NEEDS_CLARIFICATION = "needs_clarification"
    INCOMPLETE = "incomplete"
    CONFLICTING = "conflicting"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ScenarioType(str, Enum):
    VALID = "valid_input"
    INVALID = "invalid_input"
    BOUNDARY = "boundary_condition"
    MISSING = "missing_information"
    CONFLICTING = "conflicting_rules"


class AuthUserSummary(BaseModel):
    user_id: str
    username: str
    role: str


class HealthResponse(BaseModel):
    status: str
    app_env: str
    ai_configured: bool
    gemini_model: str
    message: str
    auth_user: AuthUserSummary | None = None
    public_demo_qa_enabled: bool = True
    docs_enabled: bool = True
    database_ready: bool = True
    demo_data_ready: bool = True
    onnx_model_cached: bool = False


class ReadinessResponse(BaseModel):
    status: str
    ready: bool
    app_env: str
    database_ready: bool
    official_sources_count: int
    synthetic_documents_count: int
    chroma_demo_chunks_count: int
    onnx_model_cached: bool
    onnx_loaded_in_memory: bool
    gemini_configured: bool
    message: str


class ErrorResponse(BaseModel):
    detail: str
    code: str = "error"


class DocumentMetadata(BaseModel):
    title: str = ""
    author: str = ""
    subject: str = ""
    creator: str = ""
    page_count: int = 0


class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_hash: str
    file_size: int
    page_count: int
    metadata: dict[str, Any]
    ingestion_status: str
    chunk_count: int
    created_at: str
    updated_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class DocumentIngestResponse(BaseModel):
    document_id: str
    ingestion_status: str
    chunk_count: int
    message: str


class ExtractedRequirementLLM(BaseModel):
    """Structured output schema returned by Gemini for each extracted requirement."""

    requirement_id: str = Field(..., description="Short unique ID such as REQ-001")
    description: str = Field(..., min_length=10, description="Clear business requirement statement")
    category: RequirementCategory = Field(..., description="Insurance requirement domain category")
    priority: BusinessPriority = Field(..., description="Business priority level")
    source_page: int = Field(..., ge=1, description="1-based page number where requirement appears")
    supporting_evidence: str = Field(..., min_length=5, description="Direct quote or grounded excerpt from document")

    @field_validator("requirement_id")
    @classmethod
    def sanitize_req_id(cls, v: str) -> str:
        return v.strip().upper()


class ExtractedRequirementsBatch(BaseModel):
    requirements: list[ExtractedRequirementLLM] = Field(default_factory=list)


class RequirementRecord(BaseModel):
    id: str
    analysis_id: str
    document_id: str
    requirement_code: str
    description: str
    category: str
    priority: str
    source_document: str
    source_page: int
    supporting_evidence: str
    validation_status: str
    validation_notes: str = ""
    created_at: str


class RecommendationLLM(BaseModel):
    """Structured output schema returned by Gemini for configuration recommendations."""

    requirement_id: str = Field(..., description="Matching requirement code like REQ-001")
    proposed_configuration: str = Field(..., min_length=10)
    business_justification: str = Field(..., min_length=10)
    supporting_evidence: str = Field(..., min_length=5)
    confidence_indicator: float = Field(..., ge=0.0, le=1.0)


class RecommendationsBatch(BaseModel):
    recommendations: list[RecommendationLLM] = Field(default_factory=list)


class RecommendationRecord(BaseModel):
    id: str
    analysis_id: str
    requirement_id: str
    requirement_code: str
    proposed_configuration: str
    business_justification: str
    supporting_evidence: str
    source_references: list[dict[str, Any]]
    confidence_indicator: float
    validation_status: str
    approval_status: str
    is_ai_generated: bool = True
    disclaimer: str = "AI-generated recommendation requiring human approval before production configuration."
    reviewer: str | None = None
    reviewer_notes: str | None = None
    reviewed_at: str | None = None
    created_at: str


class ApprovalActionRequest(BaseModel):
    reviewer: str = Field(default="Implementation Reviewer", min_length=2, max_length=100)
    notes: str = Field(default="", max_length=1000)


class ApprovalActionResponse(BaseModel):
    recommendation_id: str
    approval_status: str
    reviewer: str
    reviewer_notes: str
    reviewed_at: str
    message: str


class TestCaseLLM(BaseModel):
    test_case_id: str
    requirement_id: str
    scenario_type: ScenarioType
    description: str
    preconditions: str
    input_data: str
    expected_output: str
    priority: BusinessPriority


class TestCasesBatch(BaseModel):
    test_cases: list[TestCaseLLM] = Field(default_factory=list)


class TestCaseRecord(BaseModel):
    id: str
    analysis_id: str
    test_case_code: str
    requirement_id: str
    scenario_type: str
    description: str
    preconditions: str
    input_data: str
    expected_output: str
    priority: str
    created_at: str


class AnalysisRunRequest(BaseModel):
    top_k: int | None = Field(default=None, ge=1, le=20)


class AnalysisDetailResponse(BaseModel):
    id: str
    document_id: str
    status: str
    current_node: str | None = None
    retry_count: int
    execution_log: list[dict[str, Any]]
    missing_information: list[dict[str, Any]]
    final_report: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str


class ReportResponse(BaseModel):
    analysis_id: str
    document_id: str
    document_filename: str
    status: str
    summary: dict[str, Any]
    requirements: list[RequirementRecord]
    recommendations: list[RecommendationRecord]
    test_cases: list[TestCaseRecord]
    unresolved_requirements: list[dict[str, Any]]
    approval_history: list[dict[str, Any]]
    generated_at: str


class AuditEventRecord(BaseModel):
    id: str
    event_type: str
    entity_type: str
    entity_id: str
    actor: str
    details: dict[str, Any]
    created_at: str


class DashboardSummaryResponse(BaseModel):
    total_documents: int
    requirements_extracted: int
    pending_approvals: int
    completed_workflows: int
    recent_activity: list[AuditEventRecord]
