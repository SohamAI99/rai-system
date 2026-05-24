"""
app/api/routes/status.py — GET /api/v1/status/{job_id}

Returns the current status and step of a research pipeline job.
"""
import json
import time

from fastapi import APIRouter, HTTPException

from app.api.schemas.response import StatusResponse
from app.services.cache_service import cache_service
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get(
    "/status/{job_id}",
    response_model=StatusResponse,
    summary="Get job status",
    tags=["Research"],
)
async def get_job_status(job_id: str) -> StatusResponse:
    """
    Poll the current status of a research pipeline job.

    Returns 404 if the job_id is not found in Redis.
    """
    raw = await cache_service.get_job_status(job_id)
    if raw is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    # Parse stored JSON; fall back to treating raw as the status string
    try:
        data = json.loads(raw)
        status = data.get("status", "unknown")
        current_step = data.get("current_step", "")
    except Exception:
        status = raw
        current_step = ""

    meta = await cache_service.get_job_metadata(job_id) or {}
    created_at = meta.get("created_at", time.time())
    elapsed = time.time() - created_at

    return StatusResponse(
        job_id=job_id,
        status=status,
        current_step=current_step,
        elapsed_seconds=round(elapsed, 1),
        error=meta.get("error"),
    )
