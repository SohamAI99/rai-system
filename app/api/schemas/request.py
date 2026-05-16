"""
app/api/schemas/request.py — Pydantic v2 request models.

Field names, types, and validation rules are taken directly from
Backend Schema Document §2.1.
"""

from typing import Annotated, List

from pydantic import BaseModel, Field, field_validator

# Allowed paper sources
ALLOWED_SOURCES = {"arxiv", "semantic_scholar"}


class ResearchRequest(BaseModel):
    """Request body for POST /api/v1/research."""

    query: Annotated[
        str,
        Field(
            min_length=3,
            max_length=500,
            description="Research topic to search for.",
            examples=["transformer attention mechanisms in NLP"],
        ),
    ]

    max_papers: Annotated[
        int,
        Field(
            default=5,
            ge=1,
            le=10,
            description="Maximum number of papers to retrieve (1-10).",
        ),
    ] = 5

    sources: Annotated[
        List[str],
        Field(
            default_factory=lambda: ["arxiv", "semantic_scholar"],
            description="Data sources to query.",
        ),
    ] = ["arxiv", "semantic_scholar"]

    @field_validator("sources")
    @classmethod
    def validate_sources(cls, v: List[str]) -> List[str]:
        invalid = set(v) - ALLOWED_SOURCES
        if invalid:
            raise ValueError(
                f"Invalid sources: {invalid}. Allowed: {ALLOWED_SOURCES}"
            )
        if not v:
            raise ValueError("At least one source must be specified.")
        return v


class UploadRequest(BaseModel):
    """
    Supplementary fields for POST /api/v1/upload (multipart form).

    The `file` field itself is handled by FastAPI's UploadFile parameter
    directly on the route function; these fields accompany it as form data.
    """

    query: Annotated[
        str | None,
        Field(
            default=None,
            max_length=500,
            description="Optional supplementary topic query for the uploaded PDF.",
        ),
    ] = None

    max_papers: Annotated[
        int,
        Field(
            default=5,
            ge=1,
            le=10,
            description="Maximum number of external papers to supplement the PDF.",
        ),
    ] = 5
