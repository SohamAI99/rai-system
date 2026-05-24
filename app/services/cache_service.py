"""
app/services/cache_service.py — Redis cache operations.
Key schema from Backend Schema Document §6.
"""
import hashlib
import json
from typing import Any, Dict, Optional

import redis.asyncio as aioredis

from app.config import settings
from app.utils.logger import get_logger
from app.utils.text_utils import normalize_query_for_cache

logger = get_logger(__name__)

STATUS_TTL = 3600       # seconds — job status lives for 1 hour
REPORT_TTL = 7200       # seconds — completed reports live for 2 hours
QUERY_CACHE_TTL = 3600  # seconds — query result cache


class CacheService:
    """Async Redis wrapper for job tracking and query caching."""

    def __init__(self):
        self._client: aioredis.Redis | None = None

    def _get_client(self) -> aioredis.Redis:
        if self._client is None:
            self._client = aioredis.from_url(
                settings.redis_url, decode_responses=True
            )
        return self._client

    def _query_hash(self, query: str) -> str:
        """SHA-256 hash of the normalised query string for stable cache keys."""
        normalized = normalize_query_for_cache(query)
        return hashlib.sha256(normalized.encode()).hexdigest()

    async def is_available(self) -> bool:
        """Return True if Redis responds to PING."""
        try:
            await self._get_client().ping()
            return True
        except Exception:
            return False

    # ── Internal helpers ────────────────────────────────────────────────────

    async def _safe_get(self, key: str) -> Optional[str]:
        try:
            return await self._get_client().get(key)
        except Exception as exc:
            logger.debug("Redis GET failed for key '%s': %s", key, exc)
            return None

    async def _safe_set(self, key: str, value: str, ttl: int) -> None:
        try:
            await self._get_client().setex(key, ttl, value)
        except Exception as exc:
            logger.debug("Redis SET failed for key '%s': %s", key, exc)

    # ── Job status ──────────────────────────────────────────────────────────

    async def get_job_status(self, job_id: str) -> Optional[str]:
        """Retrieve raw JSON string for job status key, or None if missing."""
        return await self._safe_get(f"job:{job_id}:status")

    async def set_job_status(
        self, job_id: str, status: str, current_step: str = ""
    ) -> None:
        """Store job status and current step as JSON."""
        data = json.dumps({"status": status, "current_step": current_step})
        await self._safe_set(f"job:{job_id}:status", data, STATUS_TTL)

    # ── Job metadata ────────────────────────────────────────────────────────

    async def get_job_metadata(self, job_id: str) -> Optional[Dict]:
        """Return deserialized metadata dict for a job, or None."""
        raw = await self._safe_get(f"job:{job_id}:meta")
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                return None
        return None

    async def set_job_metadata(self, job_id: str, data: Dict) -> None:
        """Persist arbitrary metadata dict for a job."""
        await self._safe_set(
            f"job:{job_id}:meta", json.dumps(data), STATUS_TTL
        )

    # ── Job report ──────────────────────────────────────────────────────────

    async def get_job_report(self, job_id: str) -> Optional[Dict]:
        """Return deserialized report dict for a completed job, or None."""
        raw = await self._safe_get(f"job:{job_id}:report")
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                return None
        return None

    async def set_job_report(self, job_id: str, report_data: Dict) -> None:
        """Store completed report for a job."""
        await self._safe_set(
            f"job:{job_id}:report", json.dumps(report_data), REPORT_TTL
        )

    # ── Query cache ─────────────────────────────────────────────────────────

    async def get_cached_query(self, query: str) -> Optional[Dict]:
        """Return a cached report dict for a query if one exists."""
        key = f"cache:query:{self._query_hash(query)}"
        raw = await self._safe_get(key)
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                return None
        return None

    async def set_cached_query(self, query: str, result: Dict) -> None:
        """Cache a completed report keyed by normalised query hash."""
        key = f"cache:query:{self._query_hash(query)}"
        await self._safe_set(key, json.dumps(result), QUERY_CACHE_TTL)


# Module-level singleton
cache_service = CacheService()
