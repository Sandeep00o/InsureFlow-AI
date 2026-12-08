"""FastAPI dependency providers for services."""

from backend.app.config import get_settings
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.answer_service import AnswerService
from backend.app.services.approval_service import ApprovalService
from backend.app.services.document_service import DocumentService
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.knowledge_service import KnowledgeService
from backend.app.services.llm_service import GeminiService
from backend.app.services.report_service import ReportService
from backend.app.services.source_service import SourceService


def get_document_service() -> DocumentService:
    return DocumentService(settings=get_settings())


def get_analysis_service() -> AnalysisService:
    settings = get_settings()
    return AnalysisService(
        settings=settings,
        llm_service=GeminiService(settings=settings),
    )


def get_approval_service() -> ApprovalService:
    return ApprovalService()


def get_report_service() -> ReportService:
    return ReportService()


def get_source_service() -> SourceService:
    return SourceService(settings=get_settings())


def get_knowledge_service() -> KnowledgeService:
    settings = get_settings()
    return KnowledgeService(
        settings=settings,
        llm_service=GeminiService(settings=settings),
        source_service=SourceService(settings=settings),
    )


def get_evaluation_service() -> EvaluationService:
    settings = get_settings()
    return EvaluationService(settings=settings)


def get_answer_service() -> AnswerService:
    settings = get_settings()
    return AnswerService(
        settings=settings,
        llm_service=GeminiService(settings=settings),
    )
