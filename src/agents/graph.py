from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from src.agents.state import AgentState
from src.agents.nodes import (
    parse_jd_node,
    extract_requirements_node,
    search_resumes_node,
    rank_candidates_node,
    generate_report_node
)

def route_after_report(state: AgentState) -> str:
    """
    Conditional router to either exit the workflow or route back to search and re-ranking
    based on human feedback.
    """
    feedback = state.get("feedback", "").strip().lower()

    # If approved or no feedback, complete the pipeline
    if not feedback or feedback in ["approve", "approved", "yes", "ok", "done", "finish"]:
        return "end"

    # If feedback is provided, route back to search and re-evaluation
    return "search_resumes"

def create_agent_graph(checkpointer=None):
    """
    Builds and compiles the StateGraph workflow for Agentic Profile Matching.

    Defaults to an in-memory checkpointer. The CLI passes a SqliteSaver so a
    session survives quitting; the default stays in-memory deliberately, so the
    test suite cannot resume state from a previous run through a shared file and
    quietly stop being hermetic.
    """
    workflow = StateGraph(AgentState)

    # Register workflow nodes
    workflow.add_node("parse_jd", parse_jd_node)
    workflow.add_node("extract_requirements", extract_requirements_node)
    workflow.add_node("search_resumes", search_resumes_node)
    workflow.add_node("rank_candidates", rank_candidates_node)
    workflow.add_node("generate_report", generate_report_node)

    # Establish linear transitions
    workflow.add_edge(START, "parse_jd")
    workflow.add_edge("parse_jd", "extract_requirements")
    workflow.add_edge("extract_requirements", "search_resumes")
    workflow.add_edge("search_resumes", "rank_candidates")
    workflow.add_edge("rank_candidates", "generate_report")

    # Add interactive feedback routing edge
    workflow.add_conditional_edges(
        "generate_report",
        route_after_report,
        {
            "end": END,
            "search_resumes": "search_resumes"
        }
    )

    return workflow.compile(checkpointer=checkpointer or MemorySaver())
