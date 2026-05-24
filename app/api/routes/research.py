"""
app/api/routes/research.py — POST /api/v1/research endpoint.

Accepts a ResearchRequest, checks the Redis query cache, and either returns
a cached result immediately or enqueues a background pipeline job.
"""
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks

from app.agents.graph import run_pipeline
from app.agents.state import initial_state
from app.api.schemas.request import ResearchRequest
from app.api.schemas.response import JobResponse
from app.services.cache_service import cache_service
from app.utils.logger import get_logger
from app.utils.text_utils import sanitize_query

logger = get_logger(__name__)
router = APIRouter()


async def _run_research_pipeline(
    job_id: str, query: str, max_papers: int, sources: list
) -> None:
    """Background task: executes the full LangGraph pipeline for a research job."""
    try:
        state = initial_state(
            job_id=job_id,
            query=sanitize_query(query),
            max_papers=max_papers,
            sources=sources,
        )
        await run_pipeline(state)
    except Exception as exc:
        logger.error(
            "[%s] Pipeline background task crashed: %s", job_id, exc, exc_info=True
        )
        await cache_service.set_job_status(job_id, "failed", "")


@router.post(
    "/research",
    response_model=JobResponse,
    summary="Trigger research pipeline",
    tags=["Research"],
)
async def create_research_job(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
) -> JobResponse:
    """
    Submit a research topic to trigger the multi-agent pipeline.

    Returns a job_id immediately. The client should poll
    GET /api/v1/status/{job_id} until status == 'completed', then fetch
    the report from GET /api/v1/report/{job_id}.

    If an identical (normalised) query was completed recently, the cached
    result is returned instantly with estimated_time=0.
    """
    # ── Cache hit path ──────────────────────────────────────────────────────
    cached = await cache_service.get_cached_query(request.query)
    if cached:
        logger.info("Cache hit for query: %r", request.query)
        job_id = str(uuid4())
        cached["cached"] = True
        await cache_service.set_job_report(job_id, cached)
        await cache_service.set_job_status(job_id, "completed", "")
        return JobResponse(job_id=job_id, status="completed", estimated_time=0)

    # ── Fresh job path ──────────────────────────────────────────────────────
    job_id = str(uuid4())
    await cache_service.set_job_status(job_id, "queued", "")
    background_tasks.add_task(
        _run_research_pipeline,
        job_id=job_id,
        query=request.query,
        max_papers=request.max_papers,
        sources=request.sources,
    )
    logger.info("Job %s queued for query: %r", job_id, request.query)
    return JobResponse(job_id=job_id, status="queued", estimated_time=60)
