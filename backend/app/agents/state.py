"""Typed LangGraph workflow state definition."""

from typing import Any, TypedDict


class AnalysisState(TypedDict, total=False):
    """Typed state passed through the InsureFlow LangGraph workflow."""

    analysis_id: str
    document_id: str
    filename: str
    document_text: str
    top_k: int

    # Workflow control
    current_node: str
    status: str
    retry_count: int
    max_retries: int
    resume_final_report: bool
    human_decision_complete: bool
    error_message: str | None

    # Domain artifacts
    requirements: list[dict[str, Any]]
    evidence_map: dict[str, list[dict[str, Any]]]
    validation_summary: dict[str, Any]
    missing_information: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]
    sufficient_support: bool

    recommendations: list[dict[str, Any]]
    test_cases: list[dict[str, Any]]
    approval_history: list[dict[str, Any]]
    final_report: dict[str, Any] | None

    # Audit log of node executions
    execution_log: list[dict[str, Any]]
