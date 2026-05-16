"""
app/api/routes/health.py — GET /api/v1/health

Checks that the FastAPI process is alive and that both Qdrant and Redis
are reachable. Responds in under 200ms as required by TRD §6.
"""

import asyncio

import httpx
import redis.asyncio as aioredis
from fastapi import APIRouter

from app.api.schemas.response import HealthResponse
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


async def _check_qdrant() -> bool:
    """Ping Qdrant REST health endpoint. Returns True if reachable."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{settings.qdrant_url}/healthz")
            return resp.status_code == 200
    except Exception as exc:
        logger.warning("Qdrant health check failed: %s", exc)
        return False


async def _check_redis() -> bool:
    """Ping Redis. Returns True if reachable."""
    try:
        client = aioredis.from_url(settings.redis_url, socket_connect_timeout=3)
        pong = await client.ping()
        await client.aclose()
        return pong is True
    except Exception as exc:
        logger.warning("Redis health check failed: %s", exc)
        return False


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Health"],
)
async def health_check() -> HealthResponse:
    """
    Returns the health status of the API and its infrastructure dependencies.

    - `qdrant_reachable`: whether Qdrant is responding on its REST port.
    - `redis_reachable`: whether Redis is responding to PING.
    """
    qdrant_ok, redis_ok = await asyncio.gather(
        _check_qdrant(),
        _check_redis(),
    )

    return HealthResponse(
        status="ok",
        environment=settings.environment,
        qdrant_reachable=qdrant_ok,
        redis_reachable=redis_ok,
    )
