"""
app/services/arxiv_service.py — arXiv API client.

Public interface:
    search_arxiv(query, max_results) → List[PaperChunk]

Implementation details:
- Calls http://export.arxiv.org/api/query (free, no auth)
- Parses Atom XML response with feedparser
- Retries 3× on timeout / connection error with 2 s / 4 s / 8 s backoff
  (App Flow Document §4.1)
- Returns an empty list (never raises) so the pipeline can fall back to
  Semantic Scholar results only
- All errors logged to rai.services.arxiv_service logger → errors.log
"""

import asyncio
import re
from datetime import datetime, timezone
from typing import List

import feedparser
import httpx

from app.models import PaperChunk
from app.utils.logger import get_logger
from app.utils.text_utils import clean_text

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
ARXIV_BASE_URL = "https://export.arxiv.org/api/query"
REQUEST_TIMEOUT = 15.0          # seconds per attempt
RETRY_DELAYS = (2, 4, 8)        # seconds between retries (App Flow §4.1)
MAX_RESULTS_CAP = 10            # hard ceiling regardless of caller input


# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_arxiv_id(entry_id: str) -> str:
    """
    Extract the bare arXiv ID from a full entry URL.

    Examples:
        'http://arxiv.org/abs/2301.00001v2' → '2301.00001'
        'http://arxiv.org/abs/cs/0601007v1' → 'cs/0601007'
    """
    # Strip version suffix (vN) then grab the ID portion after /abs/
    match = re.search(r"/abs/(.+?)(?:v\d+)?$", entry_id.strip())
    if match:
        return match.group(1)
    # Fallback: return as-is (still useful for dedup)
    return entry_id.strip()


def _extract_year(entry) -> int:
    """
    Parse the publication year from a feedparser entry.

    Tries `published` first, then `updated`, defaults to current year.
    """
    for attr in ("published", "updated"):
        raw = getattr(entry, attr, None)
        if raw:
            try:
                return datetime.strptime(raw[:10], "%Y-%m-%d").year
            except ValueError:
                pass
    return datetime.now(timezone.utc).year


def _entry_to_paper_chunk(entry) -> PaperChunk | None:
    """
    Convert a single feedparser entry into a PaperChunk.

    Returns None if the entry is missing required fields (title/abstract).
    """
    try:
        title = clean_text(entry.get("title", ""))
        abstract = clean_text(entry.get("summary", ""))

        if not title or not abstract:
            logger.debug("Skipping arXiv entry with missing title or abstract.")
            return None

        paper_id = _extract_arxiv_id(entry.get("id", ""))
        year = _extract_year(entry)

        authors = [
            a["name"] for a in entry.get("authors", []) if a.get("name")
        ]

        # Canonical arXiv URL
        url = f"https://arxiv.org/abs/{paper_id}"

        return PaperChunk(
            paper_id=paper_id,
            title=title,
            authors=authors,
            year=year,
            abstract=abstract,
            chunk_text=abstract,   # full abstract as the initial chunk
            chunk_index=0,
            source="arxiv",
            url=url,
            citation_count=None,   # not provided by arXiv
        )
    except Exception as exc:
        logger.warning("Failed to parse arXiv entry: %s", exc)
        return None


def _parse_feed(xml_content: str) -> List[PaperChunk]:
    """
    Parse Atom XML from arXiv and return a list of PaperChunks.

    feedparser.parse() never raises — it returns a dict with bozo=True
    on malformed XML, which we handle gracefully.
    """
    feed = feedparser.parse(xml_content)

    if feed.get("bozo"):
        bozo_exc = feed.get("bozo_exception")
        logger.warning(
            "feedparser reported malformed XML (bozo=True): %s", bozo_exc
        )
        # Still attempt to parse — feedparser often recovers partial feeds

    entries = feed.get("entries", [])
    if not entries:
        logger.info("arXiv returned 0 entries for this query.")
        return []

    results: List[PaperChunk] = []
    for entry in entries:
        chunk = _entry_to_paper_chunk(entry)
        if chunk:
            results.append(chunk)

    logger.info("Parsed %d valid papers from arXiv feed.", len(results))
    return results


# ── Public API ─────────────────────────────────────────────────────────────────

async def search_arxiv(
    query: str,
    max_results: int = 5,
) -> List[PaperChunk]:
    """
    Search arXiv for papers matching *query*.

    Args:
        query:       Research topic or keywords. Will be URL-encoded.
        max_results: Number of results to request (capped at MAX_RESULTS_CAP).

    Returns:
        List[PaperChunk] — may be empty if arXiv is unreachable or returns
        no results. Never raises an exception to the caller.

    Retry behaviour (App Flow Document §4.1):
        Attempt 1 → wait 2 s → Attempt 2 → wait 4 s → Attempt 3 → wait 8 s
        → return [] if all fail.
    """
    max_results = min(max_results, MAX_RESULTS_CAP)

    params = {
        "search_query": f"all:{query}",
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    last_exc: Exception | None = None

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT,
        follow_redirects=True,
        headers={"User-Agent": "RAI-System/1.0 (research assistant; mailto:dev@rai-system.dev)"},
    ) as client:
        for attempt, delay in enumerate(RETRY_DELAYS, start=1):
            try:
                logger.info(
                    "arXiv search attempt %d/%d | query=%r max=%d",
                    attempt,
                    len(RETRY_DELAYS),
                    query,
                    max_results,
                )
                response = await client.get(ARXIV_BASE_URL, params=params)
                response.raise_for_status()
                papers = _parse_feed(response.text)
                logger.info(
                    "arXiv search succeeded on attempt %d — %d papers returned.",
                    attempt,
                    len(papers),
                )
                return papers

            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning(
                    "arXiv request timed out (attempt %d/%d): %s",
                    attempt,
                    len(RETRY_DELAYS),
                    exc,
                )

            except httpx.HTTPStatusError as exc:
                last_exc = exc
                logger.warning(
                    "arXiv returned HTTP %d (attempt %d/%d): %s",
                    exc.response.status_code,
                    attempt,
                    len(RETRY_DELAYS),
                    exc,
                )

            except httpx.RequestError as exc:
                last_exc = exc
                logger.warning(
                    "arXiv connection error (attempt %d/%d): %s",
                    attempt,
                    len(RETRY_DELAYS),
                    exc,
                )

            # Don't sleep after the last attempt
            if attempt < len(RETRY_DELAYS):
                logger.info("Waiting %d s before next arXiv retry…", delay)
                await asyncio.sleep(delay)

    logger.error(
        "All %d arXiv attempts failed. Last error: %s",
        len(RETRY_DELAYS),
        last_exc,
    )
    return []
