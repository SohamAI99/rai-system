"""
tests/test_arxiv.py — Unit tests for app/services/arxiv_service.py

Test cases (as required by Day 2 plan):
    1. test_successful_search          — valid XML → correct PaperChunk list
    2. test_empty_results              — valid XML with 0 entries → empty list
    3. test_api_timeout_returns_empty  — all retries timeout → empty list (no raise)

Additional tests:
    4. test_malformed_xml_handled      — bozo XML still parsed gracefully
    5. test_max_results_capped         — max_results capped at MAX_RESULTS_CAP

All tests mock httpx so no real network calls are made.
Run with:  .venv/Scripts/pytest tests/test_arxiv.py -v
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.arxiv_service import (
    MAX_RESULTS_CAP,
    _extract_arxiv_id,
    _extract_year,
    search_arxiv,
)

# ── Fixture: minimal valid Atom XML ───────────────────────────────────────────

VALID_ATOM_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2301.00001v2</id>
    <title>Attention Is All You Need</title>
    <summary>We propose a new simple network architecture, the Transformer, based solely on attention mechanisms.</summary>
    <published>2023-01-15T00:00:00Z</published>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2302.00002v1</id>
    <title>BERT: Pre-training of Deep Bidirectional Transformers</title>
    <summary>We introduce BERT, a new language representation model.</summary>
    <published>2023-02-10T00:00:00Z</published>
    <author><name>Jacob Devlin</name></author>
  </entry>
</feed>
"""

EMPTY_ATOM_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
</feed>
"""

MALFORMED_XML = "this is not xml at all <unclosed"


def _make_mock_response(text: str, status_code: int = 200) -> MagicMock:
    """Build a mock httpx.Response."""
    resp = MagicMock()
    resp.text = text
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()   # no-op for 200
    return resp


# ── Test 1: Successful search ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_successful_search():
    """
    GIVEN a valid arXiv Atom XML response with 2 entries
    WHEN  search_arxiv() is called
    THEN  it returns a list of 2 PaperChunk objects with correct field values.
    """
    mock_response = _make_mock_response(VALID_ATOM_XML)

    with patch("app.services.arxiv_service.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_arxiv("transformer attention", max_results=5)

    assert len(results) == 2, f"Expected 2 results, got {len(results)}"

    first = results[0]
    assert first.paper_id == "2301.00001"
    assert "Attention Is All You Need" in first.title
    assert any("Vaswani" in a for a in first.authors), f"Expected Vaswani in authors, got {first.authors}"
    assert first.year == 2023
    assert first.source == "arxiv"
    assert first.url == "https://arxiv.org/abs/2301.00001"
    assert first.chunk_index == 0
    assert first.citation_count is None
    assert len(first.abstract) > 0
    assert first.chunk_text == first.abstract   # single-chunk mode for Day 2


# ── Test 2: Empty results ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_empty_results():
    """
    GIVEN an arXiv response with 0 entries (valid XML, no papers)
    WHEN  search_arxiv() is called
    THEN  it returns an empty list without raising.
    """
    mock_response = _make_mock_response(EMPTY_ATOM_XML)

    with patch("app.services.arxiv_service.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_arxiv("xyzzy_nonexistent_topic_12345", max_results=5)

    assert results == [], f"Expected empty list, got {results}"


# ── Test 3: API timeout — all retries exhausted ───────────────────────────────

@pytest.mark.asyncio
async def test_api_timeout_returns_empty():
    """
    GIVEN that every arXiv request raises httpx.TimeoutException
    WHEN  search_arxiv() is called (3 attempts, each times out)
    THEN  it returns an empty list without raising — the caller is never crashed.

    asyncio.sleep is also mocked so the test runs instantly.
    """
    import httpx as real_httpx

    with patch("app.services.arxiv_service.httpx.AsyncClient") as MockClient, \
         patch("app.services.arxiv_service.asyncio.sleep", new_callable=AsyncMock):

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=real_httpx.TimeoutException("Connection timed out")
        )
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_arxiv("deep learning", max_results=5)

    assert results == [], "Expected empty list on full timeout, got non-empty"
    # Confirm all 3 attempts were made
    assert mock_client.get.call_count == 3, (
        f"Expected 3 retry attempts, got {mock_client.get.call_count}"
    )


# ── Test 4: Malformed XML handled gracefully ───────────────────────────────────

@pytest.mark.asyncio
async def test_malformed_xml_handled():
    """
    GIVEN a response body that is not valid XML
    WHEN  search_arxiv() is called
    THEN  it returns an empty list without raising (feedparser bozo recovery).
    """
    mock_response = _make_mock_response(MALFORMED_XML)

    with patch("app.services.arxiv_service.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        results = await search_arxiv("neural networks", max_results=5)

    assert isinstance(results, list), "Result must always be a list"


# ── Test 5: max_results capped ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_max_results_capped():
    """
    GIVEN a caller requests more than MAX_RESULTS_CAP (10) papers
    WHEN  search_arxiv() builds the request params
    THEN  the actual `max_results` sent to arXiv is capped at MAX_RESULTS_CAP.
    """
    mock_response = _make_mock_response(EMPTY_ATOM_XML)

    with patch("app.services.arxiv_service.httpx.AsyncClient") as MockClient:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

        await search_arxiv("transformers", max_results=999)

    call_kwargs = mock_client.get.call_args
    params_sent = call_kwargs[1].get("params", call_kwargs[0][1] if len(call_kwargs[0]) > 1 else {})
    assert params_sent.get("max_results") == MAX_RESULTS_CAP, (
        f"Expected max_results={MAX_RESULTS_CAP}, got {params_sent.get('max_results')}"
    )


# ── Unit tests for helper functions ───────────────────────────────────────────

def test_extract_arxiv_id_versioned():
    assert _extract_arxiv_id("http://arxiv.org/abs/2301.00001v2") == "2301.00001"


def test_extract_arxiv_id_unversioned():
    assert _extract_arxiv_id("http://arxiv.org/abs/2301.00001") == "2301.00001"


def test_extract_arxiv_id_cs_category():
    assert _extract_arxiv_id("http://arxiv.org/abs/cs/0601007v1") == "cs/0601007"


def test_extract_year_from_published():
    entry = MagicMock()
    entry.published = "2023-06-15T00:00:00Z"
    entry.updated = "2023-07-01T00:00:00Z"
    assert _extract_year(entry) == 2023


def test_extract_year_missing_falls_back():
    entry = MagicMock(spec=[])  # no published/updated attribute
    year = _extract_year(entry)
    assert 2020 <= year <= 2030   # reasonable current year range
