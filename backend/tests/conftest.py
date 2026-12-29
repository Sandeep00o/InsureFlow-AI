"""Shared pytest fixtures, deterministic embedder, and mocked Gemini service."""

import hashlib
import math
import re
from typing import Sequence

from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.app.api.dependencies import (
    get_analysis_service,
    get_answer_service,
    get_approval_service,
    get_auth_service,
    get_document_service,
    get_evaluation_service,
    get_knowledge_service,
    get_report_service,
    get_source_service,
)
from backend.app.config import Settings, get_settings
from backend.app.database.database import init_db
from backend.app.main import app
from backend.app.services.auth_service import AuthService, UserRole
from backend.app.services.rate_limiter import get_rate_limiter
from backend.app.models.answer_schemas import GroundedAnswerLLM, GroundedClaimLLM
from backend.app.models.knowledge_schemas import (
    CoverageItemLLM,
    ExclusionItemLLM,
    KnowledgeRequirementLLM,
    PolicyConditionsLLM,
    RegulatoryObligationLLM,
    StructuredInsuranceKnowledgeBatch,
)
from backend.app.models.schemas import (
    BusinessPriority,
    ExtractedRequirementLLM,
    ExtractedRequirementsBatch,
    RecommendationLLM,
    RecommendationsBatch,
    RequirementCategory,
    ScenarioType,
    TestCaseLLM,
    TestCasesBatch,
)
from backend.app.rag.knowledge_rag import KnowledgeVectorStore
from backend.app.rag.retrieval import VectorStore
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.answer_service import AnswerService
from backend.app.services.approval_service import ApprovalService
from backend.app.services.document_service import DocumentService
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.report_service import ReportService
from backend.app.services.source_service import SourceService


class DeterministicHashEmbedder:
    """Offline deterministic 64-dim bag-of-words cosine embedder for unit tests."""

    dim = 64

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]{2,}", query.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = digest[0] % self.dim
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class MockGeminiService:
    """Mocked GeminiService returning valid Pydantic structured objects without API calls."""

    def __init__(self, mode: str = "valid") -> None:
        self.mode = mode
        self.configured = True

    def ensure_configured(self) -> None:
        if not self.configured:
            from backend.app.services.llm_service import AIConfigurationError

            raise AIConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in .env to enable AI analysis."
            )

    def extract_requirements(self, document_text: str, filename: str) -> ExtractedRequirementsBatch:
        if self.mode == "incomplete":
            return ExtractedRequirementsBatch(
                requirements=[
                    ExtractedRequirementLLM(
                        requirement_id="REQ-101",
                        description="Outpatient therapy visits covered up to TBD visits per year pending clarification.",
                        category=RequirementCategory.COVERAGE,
                        priority=BusinessPriority.HIGH,
                        source_page=1,
                        supporting_evidence="Outpatient therapy visits are covered up to TBD visits",
                    ),
                    ExtractedRequirementLLM(
                        requirement_id="REQ-102",
                        description="Dental implant procedures are covered at 50% coinsurance after deductible.",
                        category=RequirementCategory.CLAIMS,
                        priority=BusinessPriority.MEDIUM,
                        source_page=1,
                        supporting_evidence="Dental implant procedures are covered at 50% coinsurance",
                    ),
                    ExtractedRequirementLLM(
                        requirement_id="REQ-103",
                        description="Dental implant procedures are excluded from standard group plans.",
                        category=RequirementCategory.CLAIMS,
                        priority=BusinessPriority.MEDIUM,
                        source_page=1,
                        supporting_evidence="Dental implant procedures are excluded from standard group plans.",
                    ),
                ]
            )

        return ExtractedRequirementsBatch(
            requirements=[
                ExtractedRequirementLLM(
                    requirement_id="REQ-001",
                    description="Commercial auto coverage is eligible for fleets with 2 to 150 commercial vehicles.",
                    category=RequirementCategory.POLICY_ELIGIBILITY,
                    priority=BusinessPriority.HIGH,
                    source_page=1,
                    supporting_evidence="Commercial auto coverage is eligible only for registered businesses operating fleets between 2 and 150 commercial vehicles.",
                ),
                ExtractedRequirementLLM(
                    requirement_id="REQ-002",
                    description="Combined Single Limit liability coverage must default to $1,000,000 per occurrence.",
                    category=RequirementCategory.COVERAGE,
                    priority=BusinessPriority.CRITICAL,
                    source_page=1,
                    supporting_evidence="Combined Single Limit (CSL) bodily injury and property damage liability coverage must default to $1,000,000 per occurrence.",
                ),
            ]
        )

    def generate_recommendations(self, requirements_with_evidence, filename: str) -> RecommendationsBatch:
        recs = []
        for item in requirements_with_evidence:
            req_id = item["requirement_id"]
            recs.append(
                RecommendationLLM(
                    requirement_id=req_id,
                    proposed_configuration=f"Configure policy rule engine parameter for {req_id} with strict schema bounds.",
                    business_justification=f"Enforces documented underwriting rule for {req_id} in {filename}.",
                    supporting_evidence=f"Grounded in page {item.get('source_page', 1)} evidence.",
                    confidence_indicator=0.91 if item.get("validation_status") == "valid" else 0.55,
                )
            )
        return RecommendationsBatch(recommendations=recs)

    def generate_test_cases(self, requirements) -> TestCasesBatch:
        req_id = requirements[0].get("requirement_code", "REQ-001") if requirements else "REQ-001"
        scenarios = [
            (ScenarioType.VALID, "TC-001", "Valid fleet size of 10 vehicles passes eligibility."),
            (ScenarioType.INVALID, "TC-002", "Fleet size of 1 vehicle fails minimum eligibility."),
            (ScenarioType.BOUNDARY, "TC-003", "Boundary fleet sizes 2 and 150 pass eligibility."),
            (ScenarioType.MISSING, "TC-004", "Missing USDOT number triggers validation error."),
            (ScenarioType.CONFLICTING, "TC-005", "Conflicting exclusion vs coverage rule flags manual review."),
        ]
        return TestCasesBatch(
            test_cases=[
                TestCaseLLM(
                    test_case_id=code,
                    requirement_id=req_id,
                    scenario_type=stype,
                    description=desc,
                    preconditions="Policy submission payload prepared",
                    input_data=f"scenario={stype.value}",
                    expected_output="Expected deterministic rule outcome",
                    priority=BusinessPriority.HIGH,
                )
                for stype, code, desc in scenarios
            ]
        )

    def extract_structured_insurance_knowledge(
        self,
        document_text: str,
        filename: str,
        document_type: str,
        jurisdiction: str = "India",
    ) -> StructuredInsuranceKnowledgeBatch:
        return StructuredInsuranceKnowledgeBatch(
            requirements=[
                KnowledgeRequirementLLM(
                    requirement_id="KREQ-001",
                    requirement_text="Hospitalization cover applies for minimum 24 hours inpatient stay.",
                    requirement_category="Coverage",
                    requirement_type="policy_clause",
                    mandatory_or_optional="mandatory",
                    source_page=1,
                    source_section="Section 2",
                    exact_source_excerpt="minimum 24 hours inpatient hospitalization",
                    effective_date=None,
                    extraction_confidence=0.9,
                )
            ],
            coverages=[
                CoverageItemLLM(
                    coverage_name="In-patient Hospitalization",
                    description="Covers hospitalization expenses for 24+ hours",
                    coverage_limit="INR 5,00,000",
                    sub_limit=None,
                    eligibility_conditions="Age 18 to 65",
                    waiting_period="30 days",
                    applicable_exceptions=None,
                    source_page=1,
                    source_section="Section 2",
                    source_reference="Section 2: In-patient Hospitalization up to INR 5,00,000",
                )
            ],
            exclusions=[
                ExclusionItemLLM(
                    exclusion_name="Cosmetic Surgery",
                    exclusion_description="Cosmetic treatments excluded unless accident reconstruction.",
                    exclusion_scope="standard",
                    applicability_conditions="All plans",
                    waiver_or_add_on_information=None,
                    source_page=1,
                    source_section="Section 4",
                    source_reference="Section 4: Cosmetic treatments excluded",
                )
            ],
            policy_conditions=[
                PolicyConditionsLLM(
                    conditions_at_claim_time="Submit claim within 30 days of discharge.",
                    renewal_conditions="30-day grace period.",
                    source_page=1,
                    source_reference="Section 5: Claim & Renewal Conditions",
                )
            ],
            regulatory_obligations=[
                RegulatoryObligationLLM(
                    regulation_name="IRDAI Protection of Policyholders Interests",
                    section_or_regulation_number="Regulation 12",
                    obligation="Provide 30-day free-look period.",
                    regulated_entity="Insurers",
                    applicability="Health policies >= 1 year",
                    publication_date=None,
                    effective_date=None,
                    source_page=1,
                    source_reference="Regulation 12: 30-day free-look period",
                )
            ],
            detected_product_name="Demo Health Policy",
            detected_product_uin=None,
            detected_insurer_name=None,
            detected_document_version=None,
            detected_publication_date=None,
            detected_effective_from=None,
        )

    def generate_grounded_answer(
        self,
        question: str,
        evidence_payload: list[dict],
        conflicts: list[dict],
        missing_info: list[str],
        limitations: list[str],
    ) -> GroundedAnswerLLM:
        self.ensure_configured()
        if self.mode == "malformed":
            from backend.app.services.llm_service import AIServiceError

            raise AIServiceError("Gemini returned malformed structured output: invalid JSON")
        if self.mode == "hallucinate_id":
            return GroundedAnswerLLM(
                answer_summary="Coverage is INR 5,00,000.",
                claims=[
                    GroundedClaimLLM(
                        claim_id="CLM-001",
                        claim_text="In-patient hospitalization is covered up to INR 5,00,000.",
                        claim_type="coverage_limit",
                        supporting_evidence_ids=["EV-999"],
                        confidence=0.95,
                    )
                ],
                insufficient_evidence=False,
            )
        if self.mode == "hallucinate_number":
            first_id = evidence_payload[0]["evidence_id"] if evidence_payload else "EV-001"
            return GroundedAnswerLLM(
                answer_summary="Coverage is INR 99,00,000.",
                claims=[
                    GroundedClaimLLM(
                        claim_id="CLM-001",
                        claim_text="In-patient hospitalization is covered up to INR 99,00,000.",
                        claim_type="coverage_limit",
                        supporting_evidence_ids=[first_id],
                        confidence=0.92,
                    )
                ],
                insufficient_evidence=False,
            )
        if self.mode == "insufficient":
            return GroundedAnswerLLM(
                answer_summary="The supplied evidence does not specify the requested benefit limit.",
                claims=[],
                missing_information=list(missing_info) or ["Requested limit not found in evidence."],
                insufficient_evidence=True,
            )

        # Refuse unsupported answers when retrieved chunks share no content terms with the question
        stop = {
            "what", "when", "where", "which", "this", "that", "does", "with", "from", "under",
            "about", "policy", "insurance", "coverage", "limit", "waiting", "period",
        }
        q_tokens = {t for t in re.findall(r"[a-z0-9]{4,}", question.lower()) if t not in stop}
        ev_text = " ".join(
            f"{e.get('document_title', '')} {e.get('source_excerpt', '')}" for e in evidence_payload
        ).lower()
        ev_tokens = set(re.findall(r"[a-z0-9]{4,}", ev_text))
        if q_tokens and not (q_tokens & ev_tokens):
            return GroundedAnswerLLM(
                answer_summary="Insufficient evidence in retrieved documents to answer this question.",
                claims=[],
                missing_information=list(missing_info) or [
                    "Retrieved passages do not contain information addressing the requested topic."
                ],
                limitations=list(limitations),
                insufficient_evidence=True,
            )

        # Default grounded mock: construct factual claims directly from supplied excerpts
        claims: list[GroundedClaimLLM] = []
        for idx, ev in enumerate(evidence_payload[:2], start=1):
            excerpt = ev["source_excerpt"]
            snippet = re.sub(r"\s+", " ", excerpt).strip()[:180]
            claims.append(
                GroundedClaimLLM(
                    claim_id=f"CLM-{idx:03d}",
                    claim_text=snippet,
                    claim_type="conflict_notice" if conflicts and idx == 1 else "factual_policy",
                    supporting_evidence_ids=[ev["evidence_id"]],
                    confidence=0.88,
                )
            )
        summary = " ".join(c.claim_text for c in claims) or "Grounded answer based on retrieved evidence."
        if conflicts:
            summary = f"Conflicting evidence detected across retrieved documents. {summary}"
        return GroundedAnswerLLM(
            answer_summary=summary,
            claims=claims,
            missing_information=list(missing_info),
            limitations=list(limitations),
            insufficient_evidence=False,
        )


def make_pdf_bytes(pages: list[str], title: str = "Synthetic Insurance Spec") -> bytes:
    """Create a real valid PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    doc.set_metadata({"title": title, "author": "Pytest Suite"})
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def make_empty_pdf_bytes() -> bytes:
    """Create a valid PDF with a blank page containing no text."""
    doc = pymupdf.open()
    doc.new_page()
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.fixture()
def test_env(tmp_path, monkeypatch):
    """Provide isolated SQLite, ChromaDB, uploads, and TestClient for each test."""
    db_file = tmp_path / "test_insureflow.db"
    chroma_dir = tmp_path / "chroma"
    upload_dir = tmp_path / "uploads"
    knowledge_dir = tmp_path / "knowledge"

    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("CHROMA_PATH", str(chroma_dir))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(knowledge_dir))
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-only-stage2-jwt-secret-key-32-bytes")
    monkeypatch.setenv("RATE_LIMIT_QA_PER_MINUTE", "100")
    monkeypatch.setenv("RATE_LIMIT_QA_PER_HOUR", "500")
    monkeypatch.setenv("RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("RATE_LIMIT_WRITES_PER_MINUTE", "200")
    monkeypatch.setenv("RATE_LIMIT_HEAVY_AI_PER_MINUTE", "100")
    monkeypatch.setenv("RATE_LIMIT_READS_PER_MINUTE", "500")
    get_settings.cache_clear()
    get_rate_limiter().reset()

    settings = Settings(
        GEMINI_API_KEY="",
        DATABASE_URL=f"sqlite:///{db_file}",
        CHROMA_PATH=str(chroma_dir),
        UPLOAD_DIR=str(upload_dir),
        KNOWLEDGE_DIR=str(knowledge_dir),
        SOURCE_RATE_LIMIT_SECONDS=0.0,
        AUTH_SECRET_KEY="test-only-stage2-jwt-secret-key-32-bytes",
        RATE_LIMIT_QA_PER_MINUTE=100,
        RATE_LIMIT_QA_PER_HOUR=500,
        RATE_LIMIT_QA_DUPLICATE_COOLDOWN_SECONDS=0,
        RATE_LIMIT_WRITES_PER_MINUTE=200,
        RATE_LIMIT_HEAVY_AI_PER_MINUTE=100,
        RATE_LIMIT_READS_PER_MINUTE=500,
    )
    settings.ensure_directories()
    init_db(str(db_file))

    auth_svc = AuthService(settings=settings, db_path=str(db_file))
    admin_pw = "TestAdmin#2026"
    reviewer_pw = "TestReviewer#2026"
    viewer_pw = "TestViewer#2026"
    admin_user = auth_svc.create_user("test-admin", admin_pw, role=UserRole.ADMIN)
    reviewer_user = auth_svc.create_user("test-reviewer", reviewer_pw, role=UserRole.REVIEWER)
    viewer_user = auth_svc.create_user("test-viewer", viewer_pw, role=UserRole.VIEWER)

    embedder = DeterministicHashEmbedder()
    vector_store = VectorStore(chroma_path=str(chroma_dir), embedder=embedder)
    knowledge_vs = KnowledgeVectorStore(chroma_path=str(chroma_dir), embedder=embedder)
    mock_llm = MockGeminiService(mode="valid")

    doc_svc = DocumentService(settings=settings, vector_store=vector_store, db_path=str(db_file))
    analysis_svc = AnalysisService(
        settings=settings,
        llm_service=mock_llm,
        vector_store=vector_store,
        document_service=doc_svc,
        db_path=str(db_file),
    )
    approval_svc = ApprovalService(db_path=str(db_file))
    report_svc = ReportService(db_path=str(db_file))
    source_svc = SourceService(settings=settings, db_path=str(db_file), resolve_dns=False)
    source_svc.seed_official_sources()
    knowledge_svc = KnowledgeService(
        settings=settings,
        llm_service=mock_llm,
        vector_store=knowledge_vs,
        source_service=source_svc,
        db_path=str(db_file),
    )
    eval_svc = EvaluationService(
        settings=settings,
        vector_store=knowledge_vs,
        knowledge_service=knowledge_svc,
        db_path=str(db_file),
    )
    answer_svc = AnswerService(
        settings=settings,
        vector_store=knowledge_vs,
        llm_service=mock_llm,
        db_path=str(db_file),
    )

    app.dependency_overrides[get_auth_service] = lambda: auth_svc
    app.dependency_overrides[get_document_service] = lambda: doc_svc
    app.dependency_overrides[get_analysis_service] = lambda: analysis_svc
    app.dependency_overrides[get_approval_service] = lambda: approval_svc
    app.dependency_overrides[get_report_service] = lambda: report_svc
    app.dependency_overrides[get_source_service] = lambda: source_svc
    app.dependency_overrides[get_knowledge_service] = lambda: knowledge_svc
    app.dependency_overrides[get_evaluation_service] = lambda: eval_svc
    app.dependency_overrides[get_answer_service] = lambda: answer_svc

    client = TestClient(app)
    login_resp = client.post(
        "/api/auth/login",
        json={"username": "test-admin", "password": admin_pw},
    )
    assert login_resp.status_code == 200
    anon_client = TestClient(app)

    yield {
        "client": client,
        "anon_client": anon_client,
        "settings": settings,
        "db_path": str(db_file),
        "chroma_dir": str(chroma_dir),
        "upload_dir": str(upload_dir),
        "knowledge_dir": str(knowledge_dir),
        "vector_store": vector_store,
        "knowledge_vs": knowledge_vs,
        "embedder": embedder,
        "mock_llm": mock_llm,
        "auth_service": auth_svc,
        "admin_creds": {"username": "test-admin", "password": admin_pw, **admin_user},
        "reviewer_creds": {"username": "test-reviewer", "password": reviewer_pw, **reviewer_user},
        "viewer_creds": {"username": "test-viewer", "password": viewer_pw, **viewer_user},
        "doc_service": doc_svc,
        "analysis_service": analysis_svc,
        "approval_service": approval_svc,
        "report_service": report_svc,
        "source_service": source_svc,
        "knowledge_service": knowledge_svc,
        "evaluation_service": eval_svc,
        "answer_service": answer_svc,
    }

    get_rate_limiter().reset()
    app.dependency_overrides.clear()
    get_settings.cache_clear()
