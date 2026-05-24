"""
app/agents/retrieval_agent.py — LangGraph retrieval node.
Calls arXiv + Semantic Scholar concurrently, merges, embeds, stores in Qdrant.
"""
import asyncio
from typing import List

from app.agents.state import AgentState
from app.models import PaperChunk
from app.rag.retrieval import hybrid_retrieve
from app.services.arxiv_service import search_arxiv
from app.services.cache_service import cache_service
from app.services.dedup import merge_results
from app.services.qdrant_service import qdrant_service
from app.services.semantic_scholar import search_semantic_scholar
from app.utils.logger import get_logger

logger = get_logger(__name__)


async def _empty_list() -> List[PaperChunk]:
    """Async helper that returns an empty list (used when a source is disabled)."""
    return []


async def retrieval_node(state: AgentState) -> AgentState:
    """
    LangGraph node: retrieve papers from arXiv and/or Semantic Scholar.

    - Fires source API calls concurrently via asyncio.gather
    - Merges and deduplicates results
    - Upserts PaperChunks into Qdrant for vector indexing
    - Runs hybrid retrieval (semantic + BM25) to populate vector_results
    - Updates job status in Redis at each major step
    """
    job_id = state["job_id"]
    query = state["query"]
    max_papers = state["max_papers"]
    sources = state["sources"]

    try:
        await cache_service.set_job_status(job_id, "retrieving", "Retrieval Agent")
        logger.info("[%s] Retrieval agent starting for query: %r", job_id, query)

        # ── Concurrent API calls ────────────────────────────────────────────
        arxiv_task = (
            search_arxiv(query, max_papers)
            if "arxiv" in sources
            else _empty_list()
        )
        ss_task = (
            search_semantic_scholar(query, max_papers)
            if "semantic_scholar" in sources
            else _empty_list()
        )

        results = await asyncio.gather(arxiv_task, ss_task, return_exceptions=True)

        arxiv_papers: List[PaperChunk] = (
            results[0] if not isinstance(results[0], Exception) else []
        )
        ss_papers: List[PaperChunk] = (
            results[1] if not isinstance(results[1], Exception) else []
        )

        if isinstance(results[0], Exception):
            logger.warning("[%s] arXiv retrieval error: %s", job_id, results[0])
        if isinstance(results[1], Exception):
            logger.warning(
                "[%s] Semantic Scholar retrieval error: %s", job_id, results[1]
            )

        merged = merge_results(arxiv_papers, ss_papers)

        if not merged:
            state["error"] = (
                "No papers found for this query. Try broader terms."
            )
            await cache_service.set_job_status(job_id, "failed", "")
            return state

        logger.info("[%s] Retrieved %d papers total.", job_id, len(merged))

        # ── Upsert into Qdrant ──────────────────────────────────────────────
        await qdrant_service.upsert_papers(merged)

        # ── Hybrid retrieval ────────────────────────────────────────────────
        vector_results = await hybrid_retrieve(query, merged, top_k=20)

        state["retrieved_papers"] = merged
        state["vector_results"] = vector_results
        state["metadata"]["paper_count"] = len(merged)
        state["metadata"]["sources"] = [
            {
                "paper_id": p.paper_id,
                "title": p.title,
                "authors": p.authors,
                "year": p.year,
                "url": p.url,
                "source": p.source,
                "citation_count": p.citation_count,
            }
            for p in merged
        ]

        logger.info(
            "[%s] Retrieval complete: %d vector results.", job_id, len(vector_results)
        )
        return state

    except Exception as exc:
        logger.error(
            "[%s] Retrieval node error: %s", job_id, exc, exc_info=True
        )
        state["error"] = f"Retrieval failed: {str(exc)}"
        await cache_service.set_job_status(job_id, "failed", "")
        return state
