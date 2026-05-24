"""
app/api/routes/upload.py — POST /api/v1/upload

Accepts a PDF file, extracts and chunks text, runs the full LangGraph
research pipeline treating the PDF as the primary source.
File size limit: 10 MB.
"""
import os
import re
import tempfile
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from app.agents.graph import run_pipeline
from app.agents.state import initial_state
from app.api.schemas.response import JobResponse
from app.rag.ingestion import ingest_pdf
from app.services.cache_service import cache_service
from app.services.qdrant_service import qdrant_service
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB


def _safe_filename(name: str) -> str:
    """Strip dangerous characters from an uploaded filename."""
    name = re.sub(r"[^\w\-_. ]", "_", name or "upload")
    return name[:100]


async def _run_upload_pipeline(
    job_id: str,
    filepath: str,
    query: str | None,
    max_papers: int,
) -> None:
    """Background task: ingest PDF → embed → run agent graph."""
    try:
        chunks = await ingest_pdf(filepath, job_id)
        if not chunks:
            logger.error("[%s] PDF ingestion produced 0 chunks.", job_id)
            await cache_service.set_job_status(job_id, "failed", "")
            return

        # Embed and store PDF chunks in Qdrant
        await qdrant_service.upsert_papers(chunks)

        # Use PDF title as query if caller didn't supply one
        effective_query = query or chunks[0].title or "research paper analysis"
        # If a supplemental query is given, also search external APIs
        sources = ["arxiv", "semantic_scholar"] if query else []

        state = initial_state(
            job_id=job_id,
            query=effective_query,
            max_papers=max_papers,
            sources=sources,
        )
        # Pre-populate retrieved_papers with the PDF chunks so the
        # Analysis Agent has content even without external API calls
        state["retrieved_papers"] = chunks

        await run_pipeline(state)

    except Exception as exc:
        logger.error("[%s] Upload pipeline error: %s", job_id, exc, exc_info=True)
        await cache_service.set_job_status(job_id, "failed", "")
    finally:
        if os.path.exists(filepath):
            try:
                os.unlink(filepath)
            except OSError:
                pass


@router.post(
    "/upload",
    response_model=JobResponse,
    summary="Upload a PDF paper for analysis",
    tags=["Upload"],
)
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file — max 10 MB"),
    query: str | None = Form(None, description="Optional supplemental research topic"),
    max_papers: int = Form(5, ge=1, le=10, description="Max external papers to retrieve"),
) -> JobResponse:
    """
    Upload a PDF research paper.

    The pipeline will:
    1. Extract and chunk the PDF text
    2. Embed chunks into Qdrant
    3. Optionally search arXiv / Semantic Scholar if a supplemental query is given
    4. Run Analysis + Report agents
    """
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")

    content = await file.read()
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 10 MB size limit.")

    safe_name = _safe_filename(file.filename or "upload")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", prefix=f"rai_{safe_name}_") as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    job_id = str(uuid4())
    await cache_service.set_job_status(job_id, "queued", "")
    background_tasks.add_task(
        _run_upload_pipeline,
        job_id=job_id,
        filepath=tmp_path,
        query=query,
        max_papers=max_papers,
    )

    logger.info("[%s] PDF upload job queued. file=%s size=%d bytes", job_id, safe_name, len(content))
    return JobResponse(job_id=job_id, status="queued", estimated_time=90)
