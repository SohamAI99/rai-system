"""
tests/test_api.py — FastAPI endpoint integration tests.

Uses TestClient (synchronous) — no real services needed (all mocked).

Tests:
1. test_health_endpoint               — GET /health returns 200
2. test_post_research_returns_job     — POST /research → job_id + queued
3. test_research_input_validation     — short query → 422
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch


@pytest.fixture(scope="module")
def client():
    """Create a TestClient for the full FastAPI app."""
    from app.main import app
    return TestClient(app)


# ── Test 1: Health endpoint ───────────────────────────────────────────────────

def test_health_endpoint(client: TestClient):
    """
    GIVEN the health endpoint
    WHEN  GET /api/v1/health is called
    THEN  returns 200 with status 'ok' and environment fields.
    """
    with patch("app.api.routes.health._check_qdrant", new_callable=AsyncMock, return_value=False), \
         patch("app.api.routes.health._check_redis",  new_callable=AsyncMock, return_value=False):
        resp = client.get("/api/v1/health")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "qdrant_reachable" in data
    assert "redis_reachable" in data
    assert "version" in data


# ── Test 2: POST /research → queued job ──────────────────────────────────────

def test_post_research_returns_job(client: TestClient):
    """
    GIVEN a valid research request
    WHEN  POST /api/v1/research is called
    THEN  returns 200 with a job_id and status 'queued' or 'completed'.
    """
    with patch("app.services.cache_service.cache_service.get_cached_query",
               new_callable=AsyncMock, return_value=None), \
         patch("app.services.cache_service.cache_service.set_job_status",
               new_callable=AsyncMock), \
         patch("app.agents.graph.run_pipeline", new_callable=AsyncMock):

        resp = client.post("/api/v1/research", json={
            "query": "transformer attention mechanisms in NLP",
            "max_papers": 5,
            "sources": ["arxiv"],
        })

    assert resp.status_code == 200
    data = resp.json()
    assert "job_id" in data
    assert data["status"] in ("queued", "completed")
    assert "estimated_time" in data


# ── Test 3: Input validation rejects short query ──────────────────────────────

def test_research_input_validation(client: TestClient):
    """
    GIVEN a query shorter than the minimum length (3 chars)
    WHEN  POST /api/v1/research is called
    THEN  returns 422 Unprocessable Entity.
    """
    resp = client.post("/api/v1/research", json={
        "query": "ab",   # too short (min_length=3 in ResearchRequest)
        "max_papers": 5,
    })
    assert resp.status_code == 422
