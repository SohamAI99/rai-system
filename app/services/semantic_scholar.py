"""
app/services/semantic_scholar.py — Semantic Scholar Graph API client.

Public interface:
    search_semantic_scholar(query, max_results) → List[PaperChunk]

Implementation details:
- Calls https://api.semanticscholar.org/graph/v1/paper/search
- Fields fetched: paperId, title, abstract, authors, year, citationCount, externalIds, url
- Rate limit: 100 req/5 min on unauthenticated tier (TRD §2.5)
  → On HTTP 429 the response Retry-After header is respected;
    falls back to a 60 s sleep if the header is absent.
- Retries up to 3× on transient errors (timeout / connection refused).
- Returns an empty list (never raises) so the pipeline can fall back
  to arXiv-only results.
- All errors logged to rai.services.semantic_scholar logger → errors.log
"""

import asyncio
from typing import List, Optional

import httpx

from app.models import PaperChunk
from app.utils.logger import get_logger
from app.utils.text_utils import clean_text

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
SS_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

# Fields requested from the API (App Flow Document §4, Step 4)
SS_FIELDS = "paperId,title,abstract,authors,year,citationCount,externalIds,url"

REQUEST_TIMEOUT = 20.0          # seconds — SS can be slower than arXiv
RETRY_DELAYS = (3, 6, 12)       # seconds between retries on transient errors
MAX_RESULTS_CAP = 10            # hard ceiling
RATE_LIMIT_DEFAULT_WAIT = 60    # seconds to wait if Retry-After header absent


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_paper_url(paper: dict) -> str:
    """
    Build a canonical URL for a Semantic Scholar paper.

    Preference order:
    1. Direct `url` field from the API
    2. arXiv ID from externalIds → https://arxiv.org/abs/{id}
    3. Semantic Scholar web page → https://www.semanticscholar.org/paper/{id}
    """
    url = paper.get("url", "")
    if url:
        return url

    external = paper.get("externalIds") or {}
    arxiv_id = external.get("ArXiv")
    if arxiv_id:
        return f"https://arxiv.org/abs/{arxiv_id}"

    paper_id = paper.get("paperId", "")
    return f"https://www.semanticscholar.org/paper/{paper_id}"


def _extract_authors(paper: dict) -> List[str]:
    """Return a list of author name strings from the SS authors field."""
    return [
        a.get("name", "").strip()
        for a in (paper.get("authors") or [])
        if a.get("name")
    ]


def _paper_to_chunk(paper: dict) -> Optional[PaperChunk]:
    """
    Convert a single Semantic Scholar paper dict into a PaperChunk.

    Returns None if essential fields (title or abstract) are missing —
    partial records are not useful for the RAG pipeline.
    """
    try:
        title = clean_text(paper.get("title") or "")
        abstract = clean_text(paper.get("abstract") or "")

        if not title or not abstract:
            logger.debug(
                "Skipping SS paper with missing title or abstract: %s",
                paper.get("paperId"),
            )
            return None

        paper_id = paper.get("paperId") or ""
        year = int(paper.get("year") or 0)
        citation_count = paper.get("citationCount")

        return PaperChunk(
            paper_id=paper_id,
            title=title,
            authors=_extract_authors(paper),
            year=year,
            abstract=abstract,
            chunk_text=abstract,    # single-chunk mode for retrieval phase
            chunk_index=0,
            source="semantic_scholar",
            url=_build_paper_url(paper),
            citation_count=int(citation_count) if citation_count is not None else None,
        )
    except Exception as exc:
        logger.warning("Failed to parse SS paper record: %s", exc)
        return None


async def _handle_rate_limit(response: httpx.Response) -> None:
    """
    Respect a 429 response from Semantic Scholar.

    Reads the Retry-After header (seconds) and sleeps accordingly.
    Falls back to RATE_LIMIT_DEFAULT_WAIT if the header is absent.
    """
    retry_after_raw = response.headers.get("Retry-After")
    try:
        wait_seconds = int(retry_after_raw) if retry_after_raw else RATE_LIMIT_DEFAULT_WAIT
    except ValueError:
        wait_seconds = RATE_LIMIT_DEFAULT_WAIT

    logger.warning(
        "Semantic Scholar rate limit hit (429). Waiting %d s before retry…",
        wait_seconds,
    )
    await asyncio.sleep(wait_seconds)


# ── Public API ─────────────────────────────────────────────────────────────────

async def search_semantic_scholar(
    query: str,
    max_results: int = 5,
) -> List[PaperChunk]:
    """
    Search Semantic Scholar for papers matching *query*.

    Args:
        query:       Research topic or keywords.
        max_results: Number of results to request (capped at MAX_RESULTS_CAP).

    Returns:
        List[PaperChunk] — may be empty on failure. Never raises.

    Rate-limit behaviour (TRD §2.5 — 100 req/5 min):
        On HTTP 429: sleep Retry-After seconds (or 60 s), then retry.
        On timeout / connection error: exponential backoff 3/6/12 s, up to 3×.
    """
    max_results = min(max_results, MAX_RESULTS_CAP)

    params = {
        "query": query,
        "limit": max_results,
        "fields": SS_FIELDS,
    }

    last_exc: Exception | None = None

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT,
        follow_redirects=True,
        headers={
            "User-Agent": "RAI-System/1.0 (research assistant; mailto:dev@rai-system.dev)"
        },
    ) as client:

        for attempt, delay in enumerate(RETRY_DELAYS, start=1):
            try:
                logger.info(
                    "Semantic Scholar search attempt %d/%d | query=%r max=%d",
                    attempt,
                    len(RETRY_DELAYS),
                    query,
                    max_results,
                )

                response = await client.get(SS_SEARCH_URL, params=params)

                # ── Rate limit ─────────────────────────────────────────────
                if response.status_code == 429:
                    await _handle_rate_limit(response)
                    continue  # retry immediately after sleeping

                response.raise_for_status()

                payload = response.json()
                raw_papers = payload.get("data", [])

                if not raw_papers:
                    logger.info(
                        "Semantic Scholar returned 0 papers for query=%r", query
                    )
                    return []

                results: List[PaperChunk] = []
                for paper in raw_papers:
                    chunk = _paper_to_chunk(paper)
                    if chunk:
                        results.append(chunk)

                logger.info(
                    "Semantic Scholar search succeeded on attempt %d — %d papers returned.",
                    attempt,
                    len(results),
                )
                return results

            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning(
                    "Semantic Scholar request timed out (attempt %d/%d): %s",
                    attempt, len(RETRY_DELAYS), exc,
                )

            except httpx.HTTPStatusError as exc:
                last_exc = exc
                logger.warning(
                    "Semantic Scholar returned HTTP %d (attempt %d/%d): %s",
                    exc.response.status_code, attempt, len(RETRY_DELAYS), exc,
                )

            except httpx.RequestError as exc:
                last_exc = exc
                logger.warning(
                    "Semantic Scholar connection error (attempt %d/%d): %s",
                    attempt, len(RETRY_DELAYS), exc,
                )

            # Don't sleep after the last attempt
            if attempt < len(RETRY_DELAYS):
                logger.info(
                    "Waiting %d s before next Semantic Scholar retry…", delay
                )
                await asyncio.sleep(delay)

    logger.error(
        "All %d Semantic Scholar attempts failed. Last error: %s",
        len(RETRY_DELAYS),
        last_exc,
    )
    return []
