"""
app/agents/graph.py — LangGraph workflow definition.
Flow: START -> retrieve -> analyse -> generate -> END
      Any node error -> error_handler -> END

Node names are intentionally different from AgentState keys
(LangGraph 0.1.x rejects node names that clash with state keys).
"""
from langgraph.graph import END, StateGraph

from app.agents.analysis_agent import analysis_node
from app.agents.report_agent import report_node
from app.agents.retrieval_agent import retrieval_node
from app.agents.state import AgentState
from app.services.cache_service import cache_service
from app.utils.logger import get_logger

logger = get_logger(__name__)


async def error_handler_node(state: AgentState) -> AgentState:
    """
    Catch-all error handler node.

    Logs the pipeline error and marks the job as failed in Redis.
    """
    job_id = state.get("job_id", "unknown")
    error = state.get("error", "Unknown pipeline error")
    logger.error("[%s] Pipeline error handler triggered: %s", job_id, error)
    await cache_service.set_job_status(job_id, "failed", "")
    return state


def _route_after_retrieval(state: AgentState) -> str:
    """Route to error_handler if retrieval set an error, else proceed to analyse."""
    return "error_handler" if state.get("error") else "analyse"


def _route_after_analysis(state: AgentState) -> str:
    """Route to error_handler if analysis set an error, else proceed to generate."""
    return "error_handler" if state.get("error") else "generate"


def build_graph():
    """
    Build and compile the LangGraph StateGraph.

    Node names avoid collision with AgentState TypedDict keys:
        retrieve  (not 'retrieval' or 'retrieved_papers')
        analyse   (not 'analysis')
        generate  (not 'report')
        error_handler

    Graph topology:
        retrieve -> (conditional) -> analyse -> (conditional) -> generate -> END
        retrieve -> (on error)    -> error_handler -> END
        analyse  -> (on error)    -> error_handler -> END
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", retrieval_node)
    workflow.add_node("analyse", analysis_node)
    workflow.add_node("generate", report_node)
    workflow.add_node("error_handler", error_handler_node)

    workflow.set_entry_point("retrieve")

    workflow.add_conditional_edges("retrieve", _route_after_retrieval)
    workflow.add_conditional_edges("analyse", _route_after_analysis)
    workflow.add_edge("generate", END)
    workflow.add_edge("error_handler", END)

    return workflow.compile()


_graph = None


def get_graph():
    """Return the compiled LangGraph singleton (lazy-initialized)."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


async def run_pipeline(initial_state: AgentState) -> AgentState:
    """
    Run the full research pipeline and return the final state.

    This is the primary entry point for both the HTTP route and tests.
    """
    graph = get_graph()
    final_state = await graph.ainvoke(initial_state)
    return final_state
