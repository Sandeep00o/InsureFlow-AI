"""LangGraph StateGraph construction and conditional routing."""

from langgraph.graph import END, START, StateGraph

from backend.app.agents.nodes import InsuranceWorkflowNodes
from backend.app.agents.state import AnalysisState
from backend.app.rag.retrieval import VectorStore
from backend.app.services.llm_service import GeminiService


def route_entry(state: AnalysisState) -> str:
    """Route either to full extraction pipeline or directly to final report after human review."""
    if state.get("resume_final_report"):
        return "final_report"
    return "requirement_extraction"


def route_after_validation(state: AnalysisState) -> str:
    """Conditional routing based on evidence sufficiency and retry budget."""
    if state.get("sufficient_support"):
        return "configuration_recommendation"

    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 1))
    reqs = state.get("requirements", [])

    if reqs and retry_count < max_retries:
        return "retry_retrieval"
    return "mark_missing_information"


def route_after_missing(state: AnalysisState) -> str:
    """If requirements exist, still generate flagged recommendations for review; else skip to review prep."""
    reqs = state.get("requirements", [])
    if reqs:
        return "configuration_recommendation"
    return "human_review_preparation"


def route_after_human_prep(state: AnalysisState) -> str:
    """Proceed to final report only when human decisions are complete."""
    if state.get("human_decision_complete"):
        return "final_report"
    return "await_approval"


def build_insurance_workflow(
    llm_service: GeminiService | None = None,
    vector_store: VectorStore | None = None,
):
    """Build and compile the LangGraph StateGraph for InsureFlow AI."""
    nodes = InsuranceWorkflowNodes(
        llm_service=llm_service,
        vector_store=vector_store,
    )

    graph = StateGraph(AnalysisState)

    graph.add_node("requirement_extraction", nodes.requirement_extraction_node)
    graph.add_node("document_retrieval", nodes.document_retrieval_node)
    graph.add_node("requirement_validation", nodes.requirement_validation_node)
    graph.add_node("retry_retrieval", nodes.retry_retrieval_prep_node)
    graph.add_node("mark_missing_information", nodes.mark_missing_information_node)
    graph.add_node("configuration_recommendation", nodes.configuration_recommendation_node)
    graph.add_node("human_review_preparation", nodes.human_review_preparation_node)
    graph.add_node("final_report", nodes.final_report_node)

    graph.add_conditional_edges(
        START,
        route_entry,
        {
            "requirement_extraction": "requirement_extraction",
            "final_report": "final_report",
        },
    )

    graph.add_edge("requirement_extraction", "document_retrieval")
    graph.add_edge("document_retrieval", "requirement_validation")

    graph.add_conditional_edges(
        "requirement_validation",
        route_after_validation,
        {
            "configuration_recommendation": "configuration_recommendation",
            "retry_retrieval": "retry_retrieval",
            "mark_missing_information": "mark_missing_information",
        },
    )

    graph.add_edge("retry_retrieval", "document_retrieval")

    graph.add_conditional_edges(
        "mark_missing_information",
        route_after_missing,
        {
            "configuration_recommendation": "configuration_recommendation",
            "human_review_preparation": "human_review_preparation",
        },
    )

    graph.add_edge("configuration_recommendation", "human_review_preparation")

    graph.add_conditional_edges(
        "human_review_preparation",
        route_after_human_prep,
        {
            "final_report": "final_report",
            "await_approval": END,
        },
    )

    graph.add_edge("final_report", END)

    return graph.compile()
