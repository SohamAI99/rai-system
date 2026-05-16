"""
app/api/schemas/response.py — Pydantic v2 response models.

Field names, types, and status values are taken directly from
Backend Schema Document §2.2 and §4.
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

# Valid status values — matches Redis key schema and polling state machine
JOB_STATUSES = {
    "queued",
    "retrieving",
    "analysing",
    "generating",
    "completed",
    "failed",
}


class PaperSource(BaseModel):
    """Slim reference to a paper used in a report."""

    paper_id: str
    title: str
    authors: List[str]
    year: int
    url: str
    source: str  # "arxiv" | "semantic_scholar"
    citation_count: Optional[int] = None


class JobResponse(BaseModel):
    """
    Returned immediately after POST /api/v1/research or /api/v1/upload.

    The client must poll /api/v1/status/{job_id} for progress.
    """

    job_id: str = Field(description="UUID4 identifier for this job.")
    status: str = Field(default="queued", description="Initial job status.")
    estimated_time: int = Field(
        default=60,
        description="Rough estimate of seconds until completion.",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="ISO 8601 UTC timestamp of job creation.",
    )


class StatusResponse(BaseModel):
    """Returned by GET /api/v1/status/{job_id}."""

    job_id: str
    status: str = Field(description=f"One of: {', '.join(sorted(JOB_STATUSES))}")
    current_step: str = Field(
        default="",
        description="Human-readable name of the currently executing agent node.",
    )
    elapsed_seconds: float = Field(
        default=0.0,
        description="Seconds elapsed since job creation.",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if status is 'failed'.",
    )


class ReportResponse(BaseModel):
    """Returned by GET /api/v1/report/{job_id} when status is 'completed'."""

    job_id: str
    status: str = Field(default="completed")
    report: str = Field(description="Full markdown report content.")
    sources: List[PaperSource] = Field(default_factory=list)
    token_usage: int = Field(default=0, description="Total tokens consumed by LLM.")
    latency_ms: int = Field(
        default=0,
        description="Total pipeline wall-clock time in milliseconds.",
    )
    cached: bool = Field(
        default=False,
        description="True if this result was served from Redis cache.",
    )


class HealthResponse(BaseModel):
    """Returned by GET /api/v1/health."""

    status: str = "ok"
    environment: str
    qdrant_reachable: bool
    redis_reachable: bool
    version: str = "1.0.0"
