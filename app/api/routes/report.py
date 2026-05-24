"""
app/api/routes/report.py — GET /api/v1/report/{job_id}

Returns the completed markdown report stored in Redis.
Returns 202 if still processing, 404 if not found, 422 if failed.
"""
import json

from fastapi import APIRouter, HTTPException

from app.api.schemas.response import PaperSource, ReportResponse
from app.services.cache_service import cache_service
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get(
    "/report/{job_id}",
    response_model=ReportResponse,
    summary="Get completed research report",
    tags=["Research"],
)
async def get_job_report(job_id: str) -> ReportResponse:
    """
    Retrieve the completed research report for a job.

    Returns 404 if job_id unknown, 202 if still processing, 422 if failed.
    """
    status_raw = await cache_service.get_job_status(job_id)
    if status_raw is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    report_data = await cache_service.get_job_report(job_id)

    if report_data is None:
        # Parse current status to give a helpful response code
        try:
            status_obj = json.loads(status_raw)
            current_status = status_obj.get("status", status_raw)
        except Exception:
            current_status = status_raw

        if current_status == "failed":
            raise HTTPException(
                status_code=422,
                detail="Job failed — no report available. Check /status for error details.",
            )
        raise HTTPException(
            status_code=202,
            detail="Report not ready yet. Keep polling /status/{job_id}.",
        )

    sources = [
        PaperSource(
            paper_id=s.get("paper_id", ""),
            title=s.get("title", ""),
            authors=s.get("authors", []),
            year=s.get("year", 0),
            url=s.get("url", ""),
            source=s.get("source", ""),
            citation_count=s.get("citation_count"),
        )
        for s in report_data.get("sources", [])
    ]

    return ReportResponse(
        job_id=job_id,
        status="completed",
        report=report_data.get("report", ""),
        sources=sources,
        token_usage=report_data.get("token_usage", 0),
        latency_ms=report_data.get("latency_ms", 0),
        cached=report_data.get("cached", False),
    )
