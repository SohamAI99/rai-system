"""
app/agents/state.py — LangGraph AgentState TypedDict.
Field names match Backend Schema Document §3 exactly.
"""
import time
from typing import Any, Dict, List, Optional

from typing_extensions import TypedDict

from app.models import AnalysisOutput, PaperChunk, VectorResult


class AgentState(TypedDict):
    """
    Shared mutable state passed between every node in the LangGraph pipeline.

    All fields must be JSON-serialisable (no heavy objects like open file handles).
    """

    query: str
    job_id: str
    max_papers: int
    sources: List[str]
    retrieved_papers: List[PaperChunk]
    vector_results: List[VectorResult]
    analysis: Optional[AnalysisOutput]
    report: Optional[str]
    error: Optional[str]
    metadata: Dict[str, Any]
    start_time: float  # time.time() at job start for latency tracking


def initial_state(
    job_id: str,
    query: str,
    max_papers: int,
    sources: List[str],
) -> AgentState:
    """Create a fresh AgentState for a new job."""
    return AgentState(
        query=query,
        job_id=job_id,
        max_papers=max_papers,
        sources=sources,
        retrieved_papers=[],
        vector_results=[],
        analysis=None,
        report=None,
        error=None,
        metadata={"token_usage": 0, "sources": []},
        start_time=time.time(),
    )
